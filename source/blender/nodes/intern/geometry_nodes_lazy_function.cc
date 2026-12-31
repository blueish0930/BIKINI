/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup nodes
 *
 * This file mainly converts a #bNodeTree into a lazy-function graph, that can then be evaluated to
 * execute geometry nodes. This generally works by creating a lazy-function for every node, which
 * is then put into the lazy-function graph. Then the nodes in the new graph are linked based on
 * links in the original #bNodeTree. Some additional nodes are inserted for things like type
 * conversions and multi-input sockets.
 *
 * If the #bNodeTree contains zones, those are turned into separate lazy-functions first.
 * Essentially, a separate lazy-function graph is created for every zone that is than called by the
 * parent zone or by the root graph.
 *
 * Currently, lazy-functions are even created for nodes that don't strictly require it, like
 * reroutes or muted nodes. In the future we could avoid that at the cost of additional code
 * complexity. So far, this does not seem to be a performance issue.
 */

#include "NOD_expression_to_nodes.hh"
#include "NOD_geo_viewer.hh"
#include "NOD_geometry_exec.hh"
#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_geometry_nodes_closure.hh"
#include "NOD_geometry_nodes_lazy_function.hh"
#include "NOD_geometry_nodes_list.hh"
#include "NOD_geometry_nodes_output_cache.hh"
#include "NOD_multi_function.hh"
#include "NOD_node_declaration.hh"
#include "NOD_shader_nodes_multi_function.hh"
#include "NOD_socket_declarations.hh"

#include <cstdlib>
#include <optional>

#include "BKE_colortools.hh"
#include "BKE_geometry_nodes_reference_set.hh"

#include "BLI_array_utils.hh"
#include "BLI_color_types.hh"
#include "BLI_hash.hh"
#include "BLI_math_matrix.hh"

#include "NOD_menu_value.hh"
#include "BLI_bit_group_vector.hh"
#include "BLI_bit_span_ops.hh"
#include "BLI_lazy_threading.hh"
#include "BLI_map.hh"
#include "BLI_set.hh"
#include "BLI_stack.hh"

#include "DNA_ID.h"
#include "DNA_meshdata_types.h"

#include "BKE_anonymous_attribute_make.hh"
#include "BKE_compute_contexts.hh"
#include "BKE_geometry_nodes_gizmos_transforms.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_set.hh"
#include "BKE_grease_pencil.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"
#include "BKE_lib_id.hh"
#include "BKE_library.hh"
#include "BKE_node_enum.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"
#include "BKE_node_socket_value.hh"

#include "NOD_menu_value.hh"
#include "BKE_node_socket_value_iter.hh"
#include "BKE_node_tree_reference_lifetimes.hh"
#include "BKE_node_tree_zones.hh"
#include "BKE_scene.hh"
#include "BKE_type_conversions.hh"

#include "ED_node.hh"

#include "FN_lazy_function_execute.hh"
#include "FN_lazy_function_graph_executor.hh"

#include "DEG_depsgraph_query.hh"

#include "GEO_foreach_geometry.hh"

#include "list_function_eval.hh"
#include "volume_grid_function_eval.hh"

#include <chrono>
#include <fmt/format.h>
#include <iostream>
#include <sstream>

namespace blender::nodes {

using bke::bNodeTreeZone;
using bke::bNodeTreeZones;
using bke::SocketValueVariant;
using bke::node_tree_reference_lifetimes::ReferenceLifetimesInfo;
using bke::node_tree_reference_lifetimes::ReferenceSetInfo;
using bke::node_tree_reference_lifetimes::ReferenceSetType;

/**
 * Checks which sockets of the node are available and creates corresponding inputs/outputs on the
 * lazy-function.
 */
static void lazy_function_interface_from_node(const bNode &node,
                                              Vector<lf::Input> &r_inputs,
                                              Vector<lf::Output> &r_outputs,
                                              MutableSpan<int> r_lf_index_by_bsocket)
{
  const lf::ValueUsage input_usage = lf::ValueUsage::Used;
  for (const bNodeSocket *socket : node.input_sockets()) {
    if (!socket->is_available()) {
      continue;
    }
    if (!socket->typeinfo->geometry_nodes_default_value) {
      continue;
    }
    r_lf_index_by_bsocket[socket->index_in_tree()] = r_inputs.append_and_get_index_as(
        socket->name, CPPType::get<SocketValueVariant>(), input_usage);
  }
  for (const bNodeSocket *socket : node.output_sockets()) {
    if (!socket->is_available()) {
      continue;
    }
    if (!socket->typeinfo->geometry_nodes_default_value) {
      continue;
    }
    r_lf_index_by_bsocket[socket->index_in_tree()] = r_outputs.append_and_get_index_as(
        socket->name, CPPType::get<SocketValueVariant>());
  }
}

/**
 * Forwards to the real lazy-function params, copying cacheable outputs at #output_set time.
 * After #output_set the executor forwards the value and nulls the buffer, so a post-execute
 * read is not possible.
 */
class GeometryNodeOutputCacheCaptureParams final : public lf::Params {
 private:
  lf::Params &base_;
  const bNode &node_;
  Span<int> lf_index_by_bsocket_;
  Span<bool> is_attribute_output_;
  Vector<void *> constructed_ptrs_;
  Vector<GeometryNodesOutputCache::CachedSocket> captured_;

 public:
  GeometryNodeOutputCacheCaptureParams(const LazyFunction &fn,
                                       lf::Params &base,
                                       const bNode &node,
                                       const Span<int> lf_index_by_bsocket,
                                       const Span<bool> is_attribute_output)
      : Params(fn, true),
        base_(base),
        node_(node),
        lf_index_by_bsocket_(lf_index_by_bsocket),
        is_attribute_output_(is_attribute_output),
        constructed_ptrs_(fn.outputs().size(), nullptr)
  {
  }

  Vector<GeometryNodesOutputCache::CachedSocket> &captured()
  {
    return captured_;
  }

  void *try_get_input_data_ptr_impl(const int index) const override
  {
    return base_.try_get_input_data_ptr(index);
  }
  void *try_get_input_data_ptr_or_request_impl(const int index) override
  {
    return base_.try_get_input_data_ptr_or_request(index);
  }
  void *get_output_data_ptr_impl(const int index) override
  {
    void *ptr = base_.get_output_data_ptr(index);
    if (index >= 0 && index < constructed_ptrs_.size()) {
      constructed_ptrs_[index] = ptr;
    }
    return ptr;
  }
  void output_set_impl(const int index) override
  {
    void *ptr = nullptr;
    if (index >= 0 && index < constructed_ptrs_.size()) {
      ptr = constructed_ptrs_[index];
    }
    if (ptr == nullptr) {
      ptr = base_.get_output_data_ptr(index);
    }
    geometry_nodes_output_cache_capture_constructed(captured_, fn_.outputs(), index, ptr);
    if (!base_.output_was_set(index)) {
      base_.output_set(index);
    }
  }
  bool output_was_set_impl(const int index) const override
  {
    return base_.output_was_set(index);
  }
  lf::ValueUsage get_output_usage_impl(const int index) const override
  {
    return base_.get_output_usage(index);
  }
  void set_input_unused_impl(const int index) override
  {
    base_.set_input_unused(index);
  }
  bool try_enable_multi_threading_impl() override
  {
    return base_.try_enable_multi_threading();
  }
};

/**
 * Used for most normal geometry nodes like Subdivision Surface and Set Position.
 */
class LazyFunctionForGeometryNode : public LazyFunction {
 private:
  const bNode &node_;
  const GeometryNodesLazyFunctionGraphInfo &own_lf_graph_info_;
  /**
   * A bool for every output bsocket. If true, the socket just outputs a field containing an
   * anonymous attribute id. If only such outputs are requested by other nodes, the node itself
   * does not have to execute.
   */
  Vector<bool> is_attribute_output_bsocket_;

 public:
  /**
   * Set after the lazy-function node is inserted into the graph. Used when this geometry node can
   * be force-evaluated as a side-effect (e.g. Select Elements interactive edit).
   */
  const lf::FunctionNode *self_node = nullptr;

  LazyFunctionForGeometryNode(const bNode &node,
                              GeometryNodesLazyFunctionGraphInfo &own_lf_graph_info)
      : node_(node),
        own_lf_graph_info_(own_lf_graph_info),
        is_attribute_output_bsocket_(node.output_sockets().size(), false)
  {
    BLI_assert(node.typeinfo->geometry_node_execute != nullptr);
    debug_name_ = node.name;
    lazy_function_interface_from_node(
        node, inputs_, outputs_, own_lf_graph_info.mapping.lf_index_by_bsocket);

    /* Bake-style cache hits skip requesting these, so the executor must not pull them eagerly. */
    const auto make_data_inputs_maybe = [&]() {
      for (lf::Input &input : inputs_) {
        if (input.type == &CPPType::get<SocketValueVariant>()) {
          input.usage = lf::ValueUsage::Maybe;
        }
      }
    };

    const NodeDeclaration &node_decl = *node.declaration();
    const rl::RelationsInNode *relations = node_decl.reference_lifetime_relations();
    if (relations == nullptr) {
      make_data_inputs_maybe();
      return;
    }
    bool has_anonymous_attribute_output = false;
    for (const int output_i : node_decl.outputs.index_range()) {
      const SocketDeclaration *socket_decl = node_decl.outputs[output_i];
      if (socket_decl->is_anonymous_attribute_output) {
        const bNodeSocket &output = node.output_socket(output_i);
        has_anonymous_attribute_output = true;
        is_attribute_output_bsocket_[output_i] = true;
        const int lf_index = inputs_.append_and_get_index_as("Output Used", CPPType::get<bool>());
        own_lf_graph_info.mapping
            .lf_input_index_for_output_bsocket_usage[output.index_in_all_outputs()] = lf_index;
      }
    }
    if (has_anonymous_attribute_output) {
      /* Inputs are only used when an output is used that is not just outputting an anonymous
       * attribute field. */
      for (lf::Input &input : inputs_) {
        input.usage = lf::ValueUsage::Maybe;
      }
    }

    Vector<const bNodeSocket *> handled_data_outputs;
    for (const rl::DataPropagation &relation : relations->data_propagations) {
      const bNodeSocket &output_bsocket = node.output_socket(relation.to_output);
      if (output_bsocket.is_available() && !handled_data_outputs.contains(&output_bsocket)) {
        handled_data_outputs.append(&output_bsocket);
        const int lf_index = inputs_.append_and_get_index_as(
            "Propagate to Output", CPPType::get<GeometryNodesReferenceSet>());
        own_lf_graph_info.mapping
            .lf_input_index_for_reference_set_for_output[output_bsocket.index_in_all_outputs()] =
            lf_index;
      }
    }
    make_data_inputs_maybe();
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    BLI_assert(user_data != nullptr);

    bool used_non_attribute_output_exists = false;
    for (const int output_bsocket_index : node_.output_sockets().index_range()) {
      const bNodeSocket &output_bsocket = node_.output_socket(output_bsocket_index);
      const int lf_index =
          own_lf_graph_info_.mapping.lf_index_by_bsocket[output_bsocket.index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      const lf::ValueUsage output_usage = params.get_output_usage(lf_index);
      if (output_usage == lf::ValueUsage::Unused) {
        continue;
      }
      if (is_attribute_output_bsocket_[output_bsocket_index]) {
        if (params.output_was_set(lf_index)) {
          continue;
        }
        this->output_anonymous_attribute_field(params, *user_data, lf_index, output_bsocket);
      }
      else {
        if (output_usage == lf::ValueUsage::Used) {
          used_non_attribute_output_exists = true;
        }
      }
    }

    /* Select Elements must always fully evaluate when scheduled (including as a side-effect with
     * all outputs Unused) so its Geometry input is cached for Enter-to-edit. Same for any other
     * geometry node explicitly listed in side_effect_nodes for this compute context (including
     * physics solvers that contain an active Viewer inside a Physics Custom Effector closure). */
    bool is_listed_side_effect = false;
    if (self_node != nullptr && user_data->call_data->side_effect_nodes != nullptr) {
      const Span<const lf::FunctionNode *> side_effect_nodes =
          user_data->call_data->side_effect_nodes->nodes_by_context.lookup(
              user_data->compute_context->hash());
      is_listed_side_effect = side_effect_nodes.contains(self_node);
    }
    if (!used_non_attribute_output_exists) {
      if (node_.is_type("GeometryNodeSelectElements"_ustr) ||
          node_.is_type("GeometryNodeEditElements"_ustr) || is_listed_side_effect)
      {
        used_non_attribute_output_exists = true;
      }
    }

    if (!used_non_attribute_output_exists) {
      /* Only attribute outputs are used currently, no need to evaluate the full node and its
       * inputs. */
      return;
    }

    /* These nodes read or write state outside their socket inputs, or host an active inner
     * side-effect (such as a Viewer inside a Physics Custom Effector closure). */
    const bool skip_output_cache = is_listed_side_effect ||
                                   node_.is_type("GeometryNodeSelectElements"_ustr) ||
                                   node_.is_type("GeometryNodeEditElements"_ustr) ||
                                   node_.is_type("GeometryNodeBoneDeform"_ustr);
    const OutputCacheSite cache_site{&node_.owner_tree(), &node_};
    /* The node cooks in one pass once its inputs are there, and nothing is consumed before
     * that, so every earlier pass reaches the same decision without keeping it. */
    OutputCacheSession cache_session;
    if (skip_output_cache ||
        !geometry_nodes_output_cache_site_enabled(*user_data, cache_site) ||
        this->is_nested_in_loop_or_simulation(*user_data))
    {
      cache_session.status = OutputCacheSession::Status::Disabled;
    }
    switch (geometry_nodes_output_cache_restore(context, params, cache_site, cache_session)) {
      case OutputCacheLookup::Hit:
      case OutputCacheLookup::Pending:
        return;
      case OutputCacheLookup::Miss:
      case OutputCacheLookup::Disabled:
        break;
    }

    bool missing_input = false;
    for (const int lf_index : inputs_.index_range()) {
      if (params.try_get_input_data_ptr_or_request(lf_index) == nullptr) {
        missing_input = true;
      }
    }
    if (missing_input) {
      /* Wait until all inputs are available. Do not log a cook time for this request-only pass. */
      return;
    }

    const ScopedNodeTimer node_timer{context, node_};

    auto get_anonymous_attribute_name = [&](const int i) {
      return this->anonymous_attribute_name_for_output(*user_data, i);
    };

    GeometryNodeOutputCacheCaptureParams capture_params{
        *this,
        params,
        node_,
        own_lf_graph_info_.mapping.lf_index_by_bsocket,
        is_attribute_output_bsocket_};

    GeoNodeExecParams geo_params{
        node_,
        capture_params,
        context,
        own_lf_graph_info_.mapping.lf_input_index_for_output_bsocket_usage,
        own_lf_graph_info_.mapping.lf_input_index_for_reference_set_for_output,
        get_anonymous_attribute_name};

    node_.typeinfo->geometry_node_execute(geo_params);
    int64_t cook_ns = node_timer.elapsed_ns();
    geometry_nodes_output_cache_store(
        context, params, cache_site, cache_session, std::move(capture_params.captured()), cook_ns);
  }

  bool is_nested_in_loop_or_simulation(const GeoNodesUserData &user_data) const
  {
    if (user_data.call_data->root_ntree == nullptr) {
      return false;
    }
    const std::optional<FoundNestedNodeID> nested = find_nested_node_id(user_data,
                                                                        node_.identifier);
    return nested.has_value() && (nested->is_in_loop || nested->is_in_simulation);
  }

  std::string input_name(const int index) const override
  {
    for (const bNodeSocket *bsocket : node_.output_sockets()) {
      {
        const int lf_index =
            own_lf_graph_info_.mapping
                .lf_input_index_for_output_bsocket_usage[bsocket->index_in_all_outputs()];
        if (index == lf_index) {
          return StringRef("Use Output '") + bsocket->name + "'";
        }
      }
      {
        const int lf_index =
            own_lf_graph_info_.mapping
                .lf_input_index_for_reference_set_for_output[bsocket->index_in_all_outputs()];
        if (index == lf_index) {
          return StringRef("Propagate to '") + bsocket->name + "'";
        }
      }
    }
    return inputs_[index].debug_name;
  }

  std::string output_name(const int index) const override
  {
    return outputs_[index].debug_name;
  }

  void output_anonymous_attribute_field(lf::Params &params,
                                        const GeoNodesUserData &user_data,
                                        const int lf_index,
                                        const bNodeSocket &socket) const
  {
    std::string attribute_name = this->anonymous_attribute_name_for_output(user_data,
                                                                           socket.index());
    std::string socket_inspection_name = make_anonymous_attribute_socket_inspection_string(socket);

    /* Geometry string attributes are stored as #MStringProperty, but String sockets use
     * #std::string. Look up with the storage type and convert to the socket field type (same
     * pattern as Named Attribute). Using #std::string as the attribute type maps to no AttrType
     * and breaks Capture Attribute / other anonymous String outputs. */
    const CPPType *attribute_cpp_type = socket.typeinfo->base_cpp_type;
    if (socket.type == SOCK_STRING) {
      attribute_cpp_type = &CPPType::get<MStringProperty>();
    }

    GField field = GField::from_input<AttributeFieldInput>(
        std::move(attribute_name), *attribute_cpp_type, std::move(socket_inspection_name));
    if (socket.type == SOCK_STRING) {
      field = *bke::get_implicit_type_conversions().try_convert(std::move(field),
                                                               CPPType::get<std::string>());
    }

    void *r_value = params.get_output_data_ptr(lf_index);
    SocketValueVariant::construct_in(r_value, std::move(field));
    params.output_set(lf_index);
  }

  std::string anonymous_attribute_name_for_output(const GeoNodesUserData &user_data,
                                                  const int output_index) const
  {
    /* Self object may be null when Geometry Nodes runs outside a modifier (e.g. Image Process
     * Import Points nested evaluation). Fall back to the root node tree name for a stable hash. */
    const char *self_name = "";
    if (const Object *self_object = user_data.call_data->self_object()) {
      self_name = self_object->id.name;
    }
    else if (user_data.call_data->root_ntree) {
      self_name = user_data.call_data->root_ntree->id.name;
    }
    return bke::hash_to_anonymous_attribute_name(self_name,
                                                 user_data.compute_context->hash(),
                                                 node_.identifier,
                                                 node_.output_socket(output_index).identifier);
  }
};

/**
 * Used to gather all inputs of a multi-input socket. A separate node is necessary because
 * multi-inputs are not supported in lazy-function graphs.
 */
class LazyFunctionForMultiInput : public LazyFunction {
 public:
  Vector<const bNodeLink *> links;

  LazyFunctionForMultiInput(const bNodeSocket &socket)
  {
    debug_name_ = "Multi Input";
    BLI_assert(socket.is_multi_input());
    for (const bNodeLink *link : socket.directly_linked_links()) {
      if (link->is_muted() || !link->fromsock->is_available() ||
          link->fromnode->is_dangling_reroute())
      {
        continue;
      }
      inputs_.append({"Input", CPPType::get<SocketValueVariant>()});
      this->links.append(link);
    }
    outputs_.append({"Output", CPPType::get<SocketValueVariant>()});
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    const int inputs_num = inputs_.size();
    if (inputs_num == 0) {
      params.set_output(0, SocketValueVariant::from(GListPtr{}));
      return;
    }

    Array<SocketValueVariant> values(inputs_num);
    for (const int i : IndexRange(inputs_num)) {
      values[i] = params.extract_input<SocketValueVariant>(i);
    }
    params.set_output(0, SocketValueVariant::from(GList::from_container(std::move(values))));
  }
};

/**
 * Simple lazy-function that just forwards the input.
 */
class LazyFunctionForRerouteNode : public LazyFunction {
 public:
  LazyFunctionForRerouteNode()
  {
    debug_name_ = "Reroute";
    inputs_.append({"Input", CPPType::get<SocketValueVariant>()});
    outputs_.append({"Output", CPPType::get<SocketValueVariant>()});
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    void *input_value = params.try_get_input_data_ptr(0);
    void *output_value = params.get_output_data_ptr(0);
    BLI_assert(input_value != nullptr);
    BLI_assert(output_value != nullptr);
    const CPPType &type = *inputs_[0].type;
    type.move_construct(input_value, output_value);
    params.output_set(0);
  }
};

/**
 * Lazy functions for nodes whose type cannot be found. An undefined function just outputs default
 * values. It's useful to have so other parts of the conversion don't have to care about undefined
 * nodes.
 */
class LazyFunctionForUndefinedNode : public LazyFunction {
  const bNode &node_;

 public:
  LazyFunctionForUndefinedNode(const bNode &node, MutableSpan<int> r_lf_index_by_bsocket)
      : node_(node)
  {
    debug_name_ = "Undefined";
    Vector<lf::Input> dummy_inputs;
    lazy_function_interface_from_node(node, dummy_inputs, outputs_, r_lf_index_by_bsocket);
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    set_default_remaining_node_outputs(params, node_);
  }
};

void construct_socket_default_value(const bke::bNodeSocketType &stype, void *r_value)
{
  if (stype.geometry_nodes_default_value == nullptr) {
    new (r_value) SocketValueVariant();
    return;
  }
  new (r_value) SocketValueVariant(*stype.geometry_nodes_default_value);
}

void set_default_value_for_output_socket(lf::Params &params,
                                         const int lf_index,
                                         const bNodeSocket &bsocket)
{
  void *output_value = params.get_output_data_ptr(lf_index);
  construct_socket_default_value(*bsocket.typeinfo, output_value);
  params.output_set(lf_index);
}

void set_default_remaining_node_outputs(lf::Params &params, const bNode &node)
{
  const bNodeTree &ntree = node.owner_tree();
  const Span<int> lf_index_by_bsocket =
      ntree.runtime->self_geometry_nodes_lazy_function_graph_info->mapping.lf_index_by_bsocket;
  for (const bNodeSocket *bsocket : node.output_sockets()) {
    const int lf_index = lf_index_by_bsocket[bsocket->index_in_tree()];
    if (lf_index == -1) {
      continue;
    }
    if (params.output_was_set(lf_index)) {
      continue;
    }
    set_default_value_for_output_socket(params, lf_index, *bsocket);
  }
}

std::string make_anonymous_attribute_socket_inspection_string(const bNodeSocket &socket)
{
  return make_anonymous_attribute_socket_inspection_string(socket.owner_node().label_or_name(),
                                                           socket.name);
}
std::string make_anonymous_attribute_socket_inspection_string(StringRef node_name,
                                                              StringRef socket_name)
{
  return fmt::format(fmt::runtime(TIP_("\"{}\" from {}")), socket_name, node_name);
}

static void execute_multi_function_on_value_variant__single(
    const MultiFunction &fn,
    const Span<SocketValueVariant *> input_values,
    const Span<SocketValueVariant *> output_values,
    GeoNodesUserData *user_data)
{
  /* In this case, the multi-function is evaluated directly. */
  const IndexMask mask(1);
  mf::ParamsBuilder params{fn, &mask};
  mf::ContextBuilder context;
  context.user_data(user_data);

  for (const int i : input_values.index_range()) {
    SocketValueVariant &input_variant = *input_values[i];
    const mf::ParamType param_type = fn.param_type(params.next_param_index());
    const CPPType &cpp_type = param_type.data_type().single_type();
    const void *value = input_variant.ensure_type(cpp_type);
    params.add_readonly_single_input(GPointer{cpp_type, value});
  }
  for (const int i : output_values.index_range()) {
    if (output_values[i] == nullptr) {
      params.add_ignored_single_output("");
      continue;
    }
    SocketValueVariant &output_variant = *output_values[i];
    const mf::ParamType param_type = fn.param_type(params.next_param_index());
    const CPPType &cpp_type = param_type.data_type().single_type();
    void *value = output_variant.allocate_single(cpp_type);
    params.add_uninitialized_single_output(GMutableSpan{cpp_type, value, 1});
  }
  fn.prepare_for_execution();
  fn.call(mask, params, context);
}

static void execute_multi_function_on_value_variant__field(
    const MultiFunction &fn,
    const std::shared_ptr<MultiFunction> &owned_fn,
    const Span<SocketValueVariant *> input_values,
    const Span<SocketValueVariant *> output_values)
{
  /* Convert all inputs into fields, so that they can be used as input in the new field. */
  Vector<GField> input_fields;
  for (const int i : input_values.index_range()) {
    input_fields.append(input_values[i]->extract<GField>());
  }

  /* Construct the new field node. */
  ImplicitSharingPtr<fn::FieldOperation> operation;
  if (owned_fn) {
    operation = fn::FieldOperation::from(owned_fn, std::move(input_fields));
  }
  else {
    operation = fn::FieldOperation::from(fn, std::move(input_fields));
  }

  /* Store the new fields in the output. */
  for (const int i : output_values.index_range()) {
    if (output_values[i] == nullptr) {
      continue;
    }
    *output_values[i] = bke::SocketValueVariant::from(GField{operation, i});
  }
}

/**
 * Executes a multi-function. If all inputs are single values, the results will also be single
 * values. If any input is a field, the outputs will also be fields.
 */
[[nodiscard]] bool execute_multi_function_on_value_variant(
    const MultiFunction &fn,
    const std::shared_ptr<MultiFunction> &owned_fn,
    const Span<SocketValueVariant *> input_values,
    const Span<SocketValueVariant *> output_values,
    GeoNodesUserData *user_data,
    std::string &r_error_message)
{
  /* Curve tables must exist before field evaluation fans out across threads. */
  for (SocketValueVariant *input_value : input_values) {
    if (input_value == nullptr) {
      continue;
    }
    if (CurveMapping **curve = input_value->get_if<CurveMapping *>()) {
      if (*curve) {
        BKE_curvemapping_init(*curve);
      }
    }
  }

  /* Check input types which determine how the function is evaluated. */
  bool any_input_is_field = false;
  bool any_input_is_volume_grid = false;
  bool any_input_is_list = false;
  for (const int i : input_values.index_range()) {
    const SocketValueVariant &value = *input_values[i];
    if (value.is_context_dependent_field()) {
      any_input_is_field = true;
    }
    else if (value.is_volume_grid()) {
      any_input_is_volume_grid = true;
    }
    else if (value.is_list()) {
      any_input_is_list = true;
    }
  }

  if (any_input_is_volume_grid) {
    return execute_multi_function_on_value_variant__volume_grid(
        fn, input_values, output_values, r_error_message);
  }
  if (any_input_is_list) {
    return execute_multi_function_on_value_variant__list(
        fn, owned_fn, input_values, output_values, user_data, r_error_message);
  }
  if (any_input_is_field) {
    execute_multi_function_on_value_variant__field(fn, owned_fn, input_values, output_values);
    return true;
  }
  execute_multi_function_on_value_variant__single(fn, input_values, output_values, user_data);
  return true;
}

std::optional<SocketValueVariant> implicitly_convert_socket_value(
    const bke::bNodeSocketType &from_type,
    const SocketValueVariant &from_value,
    const bke::bNodeSocketType &to_type)
{
  if (from_type.type == to_type.type) {
    return from_value;
  }
  const bke::DataTypeConversions &conversions = bke::get_implicit_type_conversions();
  const CPPType *from_cpp_type = from_type.base_cpp_type;
  const CPPType *to_cpp_type = to_type.base_cpp_type;
  if (!from_cpp_type || !to_cpp_type) {
    return std::nullopt;
  }
  if (conversions.is_convertible(*from_cpp_type, *to_cpp_type)) {
    const MultiFunction &multi_fn = *conversions.get_conversion_multi_function(
        mf::DataType::ForSingle(*from_cpp_type), mf::DataType::ForSingle(*to_cpp_type));
    SocketValueVariant input_variant = from_value;
    SocketValueVariant output_variant;
    std::string error_message;
    if (!execute_multi_function_on_value_variant(
            multi_fn, {&input_variant}, {&output_variant}, nullptr, error_message))
    {
      return std::nullopt;
    }
    return output_variant;
  }
  return std::nullopt;
}

class LazyFunctionForImplicitConversion : public LazyFunction {
 private:
  const MultiFunction &fn_;
  const bke::bNodeSocketType &dst_type_;

 public:
  LazyFunctionForImplicitConversion(const MultiFunction &fn, const bke::bNodeSocketType &dst_type)
      : fn_(fn), dst_type_(dst_type)
  {
    debug_name_ = "Convert";
    inputs_.append_as("From", CPPType::get<SocketValueVariant>());
    outputs_.append_as("To", CPPType::get<SocketValueVariant>());
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    SocketValueVariant *from_value = params.try_get_input_data_ptr<SocketValueVariant>(0);
    SocketValueVariant *to_value = new (params.get_output_data_ptr(0)) SocketValueVariant();
    BLI_assert(from_value != nullptr);
    BLI_assert(to_value != nullptr);
    std::string error_message;
    if (!execute_multi_function_on_value_variant(
            fn_, {from_value}, {to_value}, nullptr, error_message))
    {
      std::destroy_at(to_value);
      construct_socket_default_value(dst_type_, to_value);
    }
    params.output_set(0);
  }
};

const LazyFunction *build_implicit_conversion_lazy_function(const bke::bNodeSocketType &from_type,
                                                            const bke::bNodeSocketType &to_type,
                                                            ResourceScope &scope)
{
  if (!from_type.geometry_nodes_default_value || !to_type.geometry_nodes_default_value) {
    return nullptr;
  }
  if (from_type.type == to_type.type) {
    return &scope.construct<LazyFunctionForRerouteNode>();
  }
  const bke::DataTypeConversions &conversions = bke::get_implicit_type_conversions();
  const CPPType &from_base_type = *from_type.base_cpp_type;
  const CPPType &to_base_type = *to_type.base_cpp_type;
  if (conversions.is_convertible(from_base_type, to_base_type)) {
    const MultiFunction &multi_fn = *conversions.get_conversion_multi_function(
        mf::DataType::ForSingle(from_base_type), mf::DataType::ForSingle(to_base_type));
    return &scope.construct<LazyFunctionForImplicitConversion>(multi_fn, to_type);
  }
  return nullptr;
}

/**
 * Behavior of muted nodes:
 * - Some inputs are forwarded to outputs without changes.
 * - Some inputs are converted to a different type which becomes the output.
 * - Some outputs are value initialized because they don't have a corresponding input.
 */
class LazyFunctionForMutedNode : public LazyFunction {
 private:
  const bNode &node_;
  Span<int> lf_index_by_bsocket_;
  Array<const bNodeSocket *> input_by_output_index_;

 public:
  LazyFunctionForMutedNode(const bNode &node, MutableSpan<int> r_lf_index_by_bsocket)
      : node_(node), lf_index_by_bsocket_(r_lf_index_by_bsocket)
  {
    debug_name_ = "Muted";
    lazy_function_interface_from_node(node, inputs_, outputs_, r_lf_index_by_bsocket);
    for (lf::Input &fn_input : inputs_) {
      fn_input.usage = lf::ValueUsage::Maybe;
    }

    for (lf::Input &fn_input : inputs_) {
      fn_input.usage = lf::ValueUsage::Unused;
    }

    input_by_output_index_.reinitialize(node.output_sockets().size());
    input_by_output_index_.fill(nullptr);
    for (const bNodeInternalLink &internal_link : node.internal_links()) {
      const int input_i = r_lf_index_by_bsocket[internal_link.in->index_in_tree()];
      const int output_i = r_lf_index_by_bsocket[internal_link.out->index_in_tree()];
      if (ELEM(-1, input_i, output_i)) {
        continue;
      }
      input_by_output_index_[internal_link.out->index()] = internal_link.in;
      inputs_[input_i].usage = lf::ValueUsage::Maybe;
    }
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    for (const bNodeSocket *output_bsocket : node_.output_sockets()) {
      const int lf_output_index = lf_index_by_bsocket_[output_bsocket->index_in_tree()];
      if (lf_output_index == -1) {
        continue;
      }
      if (params.output_was_set(lf_output_index)) {
        continue;
      }
      if (params.get_output_usage(lf_output_index) != lf::ValueUsage::Used) {
        continue;
      }
      const bNodeSocket *input_bsocket = input_by_output_index_[output_bsocket->index()];
      if (input_bsocket == nullptr) {
        set_default_value_for_output_socket(params, lf_output_index, *output_bsocket);
        continue;
      }
      const int lf_input_index = lf_index_by_bsocket_[input_bsocket->index_in_tree()];
      const SocketValueVariant *input_value =
          params.try_get_input_data_ptr_or_request<SocketValueVariant>(lf_input_index);
      if (!input_value) {
        /* Wait for value to be available. */
        continue;
      }
      if (std::optional<SocketValueVariant> converted_value = implicitly_convert_socket_value(
              *input_bsocket->typeinfo, *input_value, *output_bsocket->typeinfo))
      {
        params.set_output(lf_output_index, std::move(*converted_value));
        continue;
      }
      set_default_value_for_output_socket(params, lf_output_index, *output_bsocket);
    }
  }
};

/**
 * This lazy-function wraps nodes that are implemented as multi-function (mostly math nodes).
 */
class LazyFunctionForMultiFunctionNode : public LazyFunction {
 private:
  const bNode &node_;
  const NodeMultiFunctions::Item fn_item_;

 public:
  LazyFunctionForMultiFunctionNode(const bNode &node,
                                   NodeMultiFunctions::Item fn_item,
                                   MutableSpan<int> r_lf_index_by_bsocket)
      : node_(node), fn_item_(std::move(fn_item))
  {
    BLI_assert(fn_item_.fn != nullptr);
    debug_name_ = node.name;
    lazy_function_interface_from_node(node, inputs_, outputs_, r_lf_index_by_bsocket);
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);

    Vector<SocketValueVariant *> input_values(inputs_.size());
    Vector<SocketValueVariant *> output_values(outputs_.size());
    for (const int i : inputs_.index_range()) {
      input_values[i] = params.try_get_input_data_ptr<SocketValueVariant>(i);
    }
    for (const int i : outputs_.index_range()) {
      if (params.get_output_usage(i) != lf::ValueUsage::Unused) {
        output_values[i] = new (params.get_output_data_ptr(i)) SocketValueVariant();
      }
      else {
        output_values[i] = nullptr;
      }
    }

    bke::NodeComputeContext eval_compute_context{
        user_data.compute_context, node_.identifier, &node_.owner_tree()};
    GeoNodesUserData eval_user_data = user_data;
    eval_user_data.compute_context = &eval_compute_context;

    std::string error_message;
    if (!execute_multi_function_on_value_variant(*fn_item_.fn,
                                                 fn_item_.owned_fn,
                                                 input_values,
                                                 output_values,
                                                 &eval_user_data,
                                                 error_message))
    {
      set_default_remaining_node_outputs(params, node_);
      if (!error_message.empty()) {
        const auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
        const auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(
            context.local_user_data);
        if (eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(user_data))
        {
          tree_logger->node_warnings.append(
              *tree_logger->allocator,
              {node_.identifier, {NodeWarningType::Error, error_message}});
        }
      }
      return;
    }

    for (const int i : outputs_.index_range()) {
      if (params.get_output_usage(i) != lf::ValueUsage::Unused) {
        params.output_set(i);
      }
    }
  }
};

/**
 * Some sockets have non-trivial implicit inputs (e.g. the Position input of the Set Position
 * node). Those are implemented as a separate node that outputs the value.
 */
class LazyFunctionForImplicitInput : public LazyFunction {
 private:
  /**
   * The function that generates the implicit input. The passed in memory is uninitialized.
   */
  std::function<void(void *)> init_fn_;

 public:
  LazyFunctionForImplicitInput(const CPPType &type, std::function<void(void *)> init_fn)
      : init_fn_(std::move(init_fn))
  {
    debug_name_ = "Input";
    outputs_.append({"Output", type});
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    void *value = params.get_output_data_ptr(0);
    init_fn_(value);
    params.output_set(0);
  }
};

template<typename T>
  requires std::is_integral_v<T> || std::is_floating_point_v<T>
class LazyFunctionForImplicitSceneFrame : public LazyFunction {
 public:
  LazyFunctionForImplicitSceneFrame()
  {
    debug_name_ = "Scene Time";
    outputs_.append({"Scene Time", CPPType::get<SocketValueVariant>()});
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const GeoNodesUserData &user_data = *static_cast<const GeoNodesUserData *>(context.user_data);
    const Depsgraph *depsgraph = nullptr;
    if (user_data.call_data->modifier_data) {
      depsgraph = user_data.call_data->modifier_data->depsgraph;
    }
    else if (user_data.call_data->operator_data) {
      depsgraph = user_data.call_data->operator_data->depsgraphs->active;
    }
    if (!depsgraph) {
      params.set_output(0, SocketValueVariant(T(0)));
      return;
    }
    const Scene *scene = DEG_get_input_scene(depsgraph);
    const float scene_ctime = BKE_scene_ctime_get(scene);
    params.set_output(0, SocketValueVariant(T(scene_ctime)));
  }
};

class LazyFunctionForImplicitSelfObject : public LazyFunction {
 public:
  LazyFunctionForImplicitSelfObject()
  {
    debug_name_ = "Self Object";
    outputs_.append({"Self Object", CPPType::get<SocketValueVariant>()});
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const GeoNodesUserData &user_data = *static_cast<const GeoNodesUserData *>(context.user_data);
    const Object *self_object = user_data.call_data->self_object();
    params.set_output(0, SocketValueVariant::from(const_cast<Object *>(self_object)));
  }
};

static constexpr int guide_geometry_max_elems = 2'000'000;

static void snapshot_guide_geometry(const bke::GeometrySet &geometry,
                                    const float4x4 &transform,
                                    eval_log::GuideGeometryNodeLog &log,
                                    const int depth = 0)
{
  if (depth > 8) {
    return;
  }
  if (const Mesh *mesh = geometry.get_mesh()) {
    if (mesh->runtime && mesh->verts_num > 0 && mesh->verts_num <= guide_geometry_max_elems) {
      const Span<float3> src = mesh->vert_positions();
      if (int(src.size()) == mesh->verts_num &&
          log.mesh_positions.size() + src.size() <= guide_geometry_max_elems)
      {
        const int vert_offset = log.mesh_positions.size();
        const int verts_num = int(src.size());
        log.mesh_positions.reserve(vert_offset + src.size());
        for (const float3 &p : src) {
          log.mesh_positions.append(math::transform_point(transform, p));
        }
        const Span<int2> edges = mesh->edges();
        log.mesh_edges.reserve(log.mesh_edges.size() + edges.size());
        for (const int2 e : edges) {
          if (e[0] < 0 || e[0] >= verts_num || e[1] < 0 || e[1] >= verts_num) {
            continue;
          }
          log.mesh_edges.append(int2(e[0] + vert_offset, e[1] + vert_offset));
        }
        /* Fan-triangulate faces. Do not call mesh->corner_tris(): that rebuilds a
         * cache and has crashed on half-evaluated Object Info meshes. */
        if (mesh->faces_num > 0 && mesh->corners_num >= 3) {
          const OffsetIndices<int> faces = mesh->faces();
          const Span<int> corner_verts = mesh->corner_verts();
          if (int(faces.size()) == mesh->faces_num &&
              int(corner_verts.size()) == mesh->corners_num)
          {
            for (const int face_i : faces.index_range()) {
              if (log.mesh_tris.size() >= guide_geometry_max_elems) {
                break;
              }
              const IndexRange face = faces[face_i];
              if (face.size() < 3 || face.one_after_last() > corner_verts.size()) {
                continue;
              }
              const int i0 = corner_verts[face[0]];
              if (i0 < 0 || i0 >= verts_num) {
                continue;
              }
              for (int k = 2; k < face.size(); k++) {
                const int i1 = corner_verts[face[k - 1]];
                const int i2 = corner_verts[face[k]];
                if (i1 < 0 || i1 >= verts_num || i2 < 0 || i2 >= verts_num) {
                  continue;
                }
                log.mesh_tris.append(int3(i0 + vert_offset, i1 + vert_offset, i2 + vert_offset));
                if (log.mesh_tris.size() >= guide_geometry_max_elems) {
                  break;
                }
              }
            }
          }
        }
      }
    }
  }
  if (const blender::Curves *curves_id = geometry.get_curves()) {
    const bke::CurvesGeometry &curves = curves_id->geometry.wrap();
    /* Control positions, not evaluated cache: evaluated_positions() can rebuild NURBS/Bezier
     * caches and has crashed on half-evaluated Object Info curves. */
    const Span<float3> src = curves.positions();
    const OffsetIndices<int> points_by_curve = curves.points_by_curve();
    if (!src.is_empty() && src.size() <= guide_geometry_max_elems &&
        log.curve_positions.size() + src.size() <= guide_geometry_max_elems &&
        points_by_curve.total_size() == src.size())
    {
      const int point_offset = log.curve_positions.size();
      log.curve_positions.reserve(point_offset + src.size());
      for (const float3 &p : src) {
        log.curve_positions.append(math::transform_point(transform, p));
      }
      const VArray<bool> cyclic = curves.cyclic();
      if (log.curve_offsets.is_empty()) {
        log.curve_offsets.append(0);
      }
      for (const int curve_i : points_by_curve.index_range()) {
        const int end = point_offset + points_by_curve[curve_i].one_after_last();
        if (end < log.curve_offsets.last() || end > log.curve_positions.size()) {
          continue;
        }
        log.curve_offsets.append(end);
        const bool is_cyclic = curve_i < cyclic.size() && cyclic[curve_i];
        log.curve_cyclic.append(uint8_t(is_cyclic));
      }
    }
  }
  if (const PointCloud *pointcloud = geometry.get_pointcloud()) {
    const Span<float3> src = pointcloud->positions();
    if (!src.is_empty() && src.size() <= guide_geometry_max_elems &&
        log.point_positions.size() + src.size() <= guide_geometry_max_elems)
    {
      log.point_positions.reserve(log.point_positions.size() + src.size());
      for (const float3 &p : src) {
        log.point_positions.append(math::transform_point(transform, p));
      }
    }
  }
  if (const bke::Instances *instances = geometry.get_instances()) {
    const Span<bke::InstanceReference> references = instances->references();
    const Span<int> handles = instances->reference_handles();
    const Span<float4x4> transforms = instances->transforms();
    if (handles.size() == transforms.size()) {
      const int max_instances = std::min<int>(int(transforms.size()), 4096);
      for (const int i : IndexRange(max_instances)) {
        const int handle = handles[i];
        if (!references.index_range().contains(handle)) {
          continue;
        }
        /* Only snapshot already-owned geometry. Object/Collection references alias
         * evaluated IDs and have crashed the overlay via dangling ImplicitSharingPtr. */
        if (references[handle].type() != bke::InstanceReference::Type::GeometrySet) {
          continue;
        }
        snapshot_guide_geometry(
            references[handle].geometry_set(), transform * transforms[i], log, depth + 1);
      }
    }
  }
}

/**
 * The guide geometry node has no outputs. It is executed as a side effect so the input geometry
 * can be logged and drawn as a viewport overlay.
 */
class LazyFunctionForGuideGeometryNode : public LazyFunction {
 private:
  const bNode &bnode_;
  Span<int> lf_index_by_bsocket_;

 public:
  LazyFunctionForGuideGeometryNode(const bNode &bnode, MutableSpan<int> r_lf_index_by_bsocket)
      : bnode_(bnode), lf_index_by_bsocket_(r_lf_index_by_bsocket)
  {
    debug_name_ = "Guide Geometry";
    lazy_function_interface_from_node(bnode, inputs_, outputs_, r_lf_index_by_bsocket);
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    const auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(context.local_user_data);
    eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(user_data);
    if (tree_logger == nullptr) {
      return;
    }

    auto get_input = [&](const int socket_i) -> bke::SocketValueVariant * {
      if (socket_i >= bnode_.input_sockets().size()) {
        return nullptr;
      }
      const int lf_index = lf_index_by_bsocket_[bnode_.input_socket(socket_i).index_in_tree()];
      if (lf_index < 0) {
        return nullptr;
      }
      return params.try_get_input_data_ptr<bke::SocketValueVariant>(lf_index);
    };

    bke::SocketValueVariant *show_variant = get_input(0);
    if (show_variant && show_variant->is_single() &&
        show_variant->get_single_ptr().is_type<bool>() && !show_variant->copy_as<bool>())
    {
      return;
    }

    bke::SocketValueVariant *geometry_variant = get_input(1);
    bke::SocketValueVariant *color_variant = get_input(2);
    bke::SocketValueVariant *display_variant = get_input(3);
    bke::SocketValueVariant *xray_variant = get_input(4);

    auto log = std::make_unique<eval_log::GuideGeometryNodeLog>();
    if (geometry_variant && geometry_variant->is_single() &&
        geometry_variant->get_single_ptr().is_type<bke::GeometrySet>())
    {
      /* Copy draw buffers only. Do not keep a GeometrySet and do not realize instances:
       * ensure_owns_all_data() on Object Info instances has crashed, and a stored
       * GeometrySet shares ImplicitSharingPtr with the eval result. */
      snapshot_guide_geometry(*geometry_variant->get_single_ptr().get<bke::GeometrySet>(),
                              float4x4::identity(),
                              *log);
    }
    if (color_variant && color_variant->is_single() &&
        color_variant->get_single_ptr().is_type<ColorGeometry4f>())
    {
      const ColorGeometry4f color = *color_variant->get_single_ptr().get<ColorGeometry4f>();
      log->color = float4(color.r, color.g, color.b, color.a);
    }
    if (display_variant && display_variant->is_single() &&
        display_variant->get_single_ptr().is_type<MenuValue>())
    {
      log->display_mode = int8_t(display_variant->copy_as<MenuValue>().value);
    }
    if (xray_variant && xray_variant->is_single() &&
        xray_variant->get_single_ptr().is_type<bool>())
    {
      log->xray = xray_variant->copy_as<bool>();
    }
    log->mark_ready();
    tree_logger->guide_geometry_node_logs.append({bnode_.identifier, std::move(log)});
  }
};

class LazyFunctionForGuideGeometryInputUsage : public LazyFunction {
 private:
  const lf::FunctionNode &lf_guide_node_;

 public:
  LazyFunctionForGuideGeometryInputUsage(const lf::FunctionNode &lf_guide_node)
      : lf_guide_node_(lf_guide_node)
  {
    debug_name_ = "Guide Geometry Input Usage";
    outputs_.append_as("Guide is Used", CPPType::get<bool>());
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    if (user_data == nullptr || user_data->call_data == nullptr ||
        user_data->compute_context == nullptr)
    {
      params.set_output<bool>(0, false);
      return;
    }
    if (!user_data->call_data->side_effect_nodes) {
      params.set_output<bool>(0, false);
      return;
    }
    const ComputeContextHash &context_hash = user_data->compute_context->hash();
    const Span<const lf::FunctionNode *> nodes_with_side_effects =
        user_data->call_data->side_effect_nodes->nodes_by_context.lookup(context_hash);
    const bool is_used = nodes_with_side_effects.contains(&lf_guide_node_);
    params.set_output(0, is_used);
  }
};

class LazyFunctionForViewerNode : public LazyFunction {
 private:
  const bNode &bnode_;
  Span<int> lf_index_by_bsocket_;

 public:
  LazyFunctionForViewerNode(const bNode &bnode, MutableSpan<int> r_lf_index_by_bsocket)
      : bnode_(bnode), lf_index_by_bsocket_(r_lf_index_by_bsocket)
  {
    debug_name_ = "Viewer";
    lazy_function_interface_from_node(bnode, inputs_, outputs_, r_lf_index_by_bsocket);
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    const auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(context.local_user_data);
    eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(user_data);
    if (tree_logger == nullptr) {
      return;
    }

    LinearAllocator<> &allocator = *tree_logger->allocator;

    const NodeGeometryViewer &storage = *static_cast<const NodeGeometryViewer *>(bnode_.storage);

    Vector<bke::SocketValueVariant *> values(storage.items_num, nullptr);

    for (const int i : IndexRange(storage.items_num)) {
      const bNodeSocket &bsocket = bnode_.input_socket(i);
      const int param_index = lf_index_by_bsocket_[bsocket.index_in_tree()];
      values[i] = params.try_get_input_data_ptr<bke::SocketValueVariant>(param_index);
    }

    auto log = allocator.construct<eval_log::ViewerNodeLog>();
    geo_viewer_node_log(bnode_, values, *log);
    static const bool debug_viewer = std::getenv("BLENDER_GN_VIEWER_DEBUG") != nullptr;
    if (debug_viewer) {
      if (const GeometrySet *geometry = log->main_geometry()) {
        if (const Mesh *mesh = geometry->get_mesh()) {
          const Span<float3> positions = mesh->vert_positions();
          const float3 first = positions.is_empty() ? float3(0) : positions.first();
          const ComputeContextHash &hash = user_data.compute_context->hash();
          fprintf(stderr, "GN_VIEWER node=\"%s\" hash=%llu:%llu points=%d first=%.9g,%.9g,%.9g\n",
                  bnode_.name, (unsigned long long)hash.v1, (unsigned long long)hash.v2,
                  int(positions.size()), double(first.x), double(first.y), double(first.z));
          fflush(stderr);
        }
      }
    }
    tree_logger->viewer_node_logs.append(allocator, {bnode_.identifier, std::move(log)});
  }
};

/**
 * Outputs true when a specific viewer node is used in the current context and false otherwise.
 */
class LazyFunctionForViewerInputUsage : public LazyFunction {
 private:
  const lf::FunctionNode &lf_viewer_node_;

 public:
  LazyFunctionForViewerInputUsage(const lf::FunctionNode &lf_viewer_node)
      : lf_viewer_node_(lf_viewer_node)
  {
    debug_name_ = "Viewer Input Usage";
    outputs_.append_as("Viewer is Used", CPPType::get<bool>());
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    BLI_assert(user_data != nullptr);
    if (!user_data->call_data->side_effect_nodes) {
      params.set_output<bool>(0, false);
      return;
    }
    const ComputeContextHash &context_hash = user_data->compute_context->hash();
    const Span<const lf::FunctionNode *> nodes_with_side_effects =
        user_data->call_data->side_effect_nodes->nodes_by_context.lookup(context_hash);

    const bool viewer_is_used = nodes_with_side_effects.contains(&lf_viewer_node_);
    params.set_output(0, viewer_is_used);
  }
};

/** Checks if the geometry nodes caller requested this gizmo to be evaluated. */
static bool gizmo_is_used(const GeoNodesUserData &user_data, const lf::FunctionNode &lf_gizmo_node)
{
  if (!user_data.call_data->side_effect_nodes) {
    return false;
  }
  const Span<const lf::FunctionNode *> nodes_with_side_effects =
      user_data.call_data->side_effect_nodes->nodes_by_context.lookup(
          user_data.compute_context->hash());
  const bool is_used = nodes_with_side_effects.contains(&lf_gizmo_node);
  return is_used;
}

/**
 * A lazy-function that is used for gizmo nodes. All inputs are only required if the node is a side
 * effect node. They are evaluated because their value has to be logged. The transform output
 * should only contain the transform if it is a side effect node as well.
 */
class LazyFunctionForGizmoNode : public LazyFunction {
 private:
  const bNode &bnode_;

 public:
  const lf::FunctionNode *self_node = nullptr;
  Vector<const bNodeLink *> gizmo_links;

  LazyFunctionForGizmoNode(const bNode &bnode, MutableSpan<int> r_lf_index_by_bsocket)
      : bnode_(bnode)
  {
    debug_name_ = bnode.name;
    const bNodeSocket &gizmo_socket = bnode.input_socket(0);
    /* Create inputs for every input of the multi-input socket to make sure that they can be
     * logged. */
    for (const bNodeLink *link : gizmo_socket.directly_linked_links()) {
      if (!link->is_used()) {
        continue;
      }
      if (link->fromnode->is_dangling_reroute()) {
        continue;
      }
      inputs_.append_and_get_index_as(
          gizmo_socket.identifier, CPPType::get<SocketValueVariant>(), lf::ValueUsage::Maybe);
      gizmo_links.append(link);
    }
    for (const bNodeSocket *socket : bnode.input_sockets().drop_front(1)) {
      if (!socket->is_available()) {
        continue;
      }
      r_lf_index_by_bsocket[socket->index_in_tree()] = inputs_.append_and_get_index_as(
          socket->identifier, CPPType::get<SocketValueVariant>(), lf::ValueUsage::Maybe);
    }
    r_lf_index_by_bsocket[bnode.output_socket(0).index_in_tree()] =
        outputs_.append_and_get_index_as("Transform", CPPType::get<SocketValueVariant>());
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    if (!gizmo_is_used(user_data, *this->self_node)) {
      set_default_remaining_node_outputs(params, bnode_);
      return;
    }
    if (!params.output_was_set(0)) {
      GeometrySet geometry;
      GeometryComponentEditData &edit_data =
          geometry.get_component_for_write<GeometryComponentEditData>();
      edit_data.gizmo_edit_hints_ = std::make_unique<bke::GizmoEditHints>();
      edit_data.gizmo_edit_hints_->gizmo_transforms.add(
          {user_data.compute_context->hash(), bnode_.identifier}, float4x4::identity());
      params.set_output(0, SocketValueVariant::from(std::move(geometry)));
    }

    /* Request all inputs so that their values can be logged. */
    for (const int i : inputs_.index_range()) {
      params.try_get_input_data_ptr_or_request(i);
    }

    const auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(context.local_user_data);
    if (eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(user_data)) {
      tree_logger->evaluated_gizmo_nodes.append(*tree_logger->allocator, {bnode_.identifier});
    }
  }
};

class LazyFunctionForGizmoInputsUsage : public LazyFunction {
 private:
  const lf::FunctionNode *lf_gizmo_node_ = nullptr;

 public:
  LazyFunctionForGizmoInputsUsage(const bNode &gizmo_node, const lf::FunctionNode &lf_gizmo_node)
      : lf_gizmo_node_(&lf_gizmo_node)
  {
    debug_name_ = gizmo_node.name;
    outputs_.append_as("Need Inputs", CPPType::get<bool>());
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    const bool is_used = gizmo_is_used(user_data, *lf_gizmo_node_);
    params.set_output(0, is_used);
  }
};

class LazyFunctionForSimulationInputsUsage : public LazyFunction {
 private:
  const bNode *output_bnode_;

 public:
  LazyFunctionForSimulationInputsUsage(const bNode &output_bnode) : output_bnode_(&output_bnode)
  {
    debug_name_ = "Simulation Inputs Usage";
    outputs_.append_as("Need Input Inputs", CPPType::get<bool>());
    outputs_.append_as("Need Output Inputs", CPPType::get<bool>());
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const GeoNodesUserData &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    const GeoNodesCallData &call_data = *user_data.call_data;
    if (!call_data.simulation_params) {
      this->set_default_outputs(params);
      return;
    }
    const std::optional<FoundNestedNodeID> found_id = find_nested_node_id(
        user_data, output_bnode_->identifier);
    if (!found_id) {
      this->set_default_outputs(params);
      return;
    }
    if (found_id->is_in_loop) {
      this->set_default_outputs(params);
      return;
    }
    SimulationZoneBehavior *zone_behavior = call_data.simulation_params->get(found_id->id);
    if (!zone_behavior) {
      this->set_default_outputs(params);
      return;
    }

    bool solve_contains_side_effect = false;
    if (call_data.side_effect_nodes) {
      const Span<const lf::FunctionNode *> side_effect_nodes =
          call_data.side_effect_nodes->nodes_by_context.lookup(user_data.compute_context->hash());
      solve_contains_side_effect = !side_effect_nodes.is_empty();
    }

    params.set_output(0, std::holds_alternative<sim_input::PassThrough>(zone_behavior->input));
    params.set_output(
        1,
        solve_contains_side_effect ||
            std::holds_alternative<sim_output::StoreNewState>(zone_behavior->output));
  }

  void set_default_outputs(lf::Params &params) const
  {
    params.set_output(0, false);
    params.set_output(1, false);
  }
};

class LazyFunctionForBakeInputsUsage : public LazyFunction {
 private:
  const bNode *bnode_;

 public:
  LazyFunctionForBakeInputsUsage(const bNode &bnode) : bnode_(&bnode)
  {
    debug_name_ = "Bake Inputs Usage";
    outputs_.append_as("Used", CPPType::get<bool>());
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const GeoNodesUserData &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    if (!user_data.call_data->bake_params) {
      this->set_default_outputs(params);
      return;
    }
    const std::optional<FoundNestedNodeID> found_id = find_nested_node_id(user_data,
                                                                          bnode_->identifier);
    if (!found_id) {
      this->set_default_outputs(params);
      return;
    }
    if (found_id->is_in_loop || found_id->is_in_simulation) {
      this->set_default_outputs(params);
      return;
    }
    BakeNodeBehavior *behavior = user_data.call_data->bake_params->get(found_id->id);
    if (!behavior) {
      this->set_default_outputs(params);
      return;
    }
    const bool need_inputs = std::holds_alternative<sim_output::PassThrough>(behavior->behavior) ||
                             std::holds_alternative<sim_output::StoreNewState>(behavior->behavior);
    params.set_output(0, need_inputs);
  }

  void set_default_outputs(lf::Params &params) const
  {
    params.set_output(0, false);
  }
};

bool should_log_verbose_in_context(const GeoNodesUserData &user_data,
                                   const ComputeContextHash hash)
{
  if (const Set<ComputeContextHash> *contexts = user_data.call_data->verbose_log_contexts) {
    return contexts->contains(hash);
  }
  if (user_data.call_data->operator_data) {
    return false;
  }
  return true;
}

struct GeometryNodesLazyFunctionBuildEntry {
  const bNodeTree *tree;
  std::weak_ptr<const GeometryNodesLazyFunctionGraphInfo> graph_info;
};

static Vector<GeometryNodesLazyFunctionBuildEntry> &geometry_nodes_lf_build_stack()
{
  static thread_local Vector<GeometryNodesLazyFunctionBuildEntry> stack;
  return stack;
}

static bool geometry_nodes_same_tree(const bNodeTree &a, const bNodeTree &b);

static int geometry_nodes_recursive_depth_limit(const bNodeTree &tree)
{
  return tree.recursive_depth > 0 ? std::min(tree.recursive_depth, 1024) : 16;
}

/** Count calls to this recursive group on the compute-context path. Unlike a thread-local
 * counter, the context remains correct when lazy evaluation resumes on another thread. */
static int geometry_nodes_recursive_call_depth(
    const ComputeContext *context, const uint32_t tree_uid, const bNodeTree &graph_tree)
{
  int depth = 0;
  for (const ComputeContext *ctx = context; ctx != nullptr; ctx = ctx->parent()) {
    const auto *group_ctx = dynamic_cast<const bke::GroupNodeComputeContext *>(ctx);
    if (group_ctx == nullptr || group_ctx->tree() == nullptr) {
      continue;
    }
    const bNode *caller = group_ctx->tree()->node_by_id(group_ctx->node_id());
    if (caller == nullptr || caller->id == nullptr || GS(caller->id->name) != ID_NT) {
      continue;
    }
    const bNodeTree *called = reinterpret_cast<const bNodeTree *>(caller->id);
    const bNodeTree *original = DEG_get_original(called);
    if (called == &graph_tree || (original ? original : called)->id.session_uid == tree_uid)
    {
      depth++;
    }
  }
  return depth;
}

static bool geometry_nodes_same_tree(const bNodeTree &a, const bNodeTree &b)
{
  if (&a == &b) {
    return true;
  }
  const bNodeTree *a_orig = DEG_get_original(&a);
  const bNodeTree *b_orig = DEG_get_original(&b);
  if (a_orig == nullptr) {
    a_orig = &a;
  }
  if (b_orig == nullptr) {
    b_orig = &b;
  }
  return a_orig == b_orig;
}

struct GeometryNodesRecursiveBuildTarget {
  std::weak_ptr<const GeometryNodesLazyFunctionGraphInfo> called_graph;
  std::weak_ptr<const GeometryNodesLazyFunctionGraphInfo> recursion_control_graph;
};

static GeometryNodesRecursiveBuildTarget geometry_nodes_graph_being_built(const bNodeTree &tree)
{
  const Vector<GeometryNodesLazyFunctionBuildEntry> &stack = geometry_nodes_lf_build_stack();
  for (int i = stack.size() - 1; i >= 0; i--) {
    const GeometryNodesLazyFunctionBuildEntry &building = stack[i];
    if (geometry_nodes_same_tree(*building.tree, tree)) {
      GeometryNodesRecursiveBuildTarget result;
      result.called_graph = building.graph_info;
      /* An indirect cycle may close on an unmarked forwarding group. Use the recursive
       * group's depth limit regardless of which member happened to be built first. */
      for (int j = i; j < stack.size(); j++) {
        if (stack[j].tree->type == NTREE_GEOMETRY &&
            (stack[j].tree->flag & NTREE_GEOMETRY_RECURSIVE))
        {
          result.recursion_control_graph = stack[j].graph_info;
          break;
        }
      }
      return result;
    }
  }
  return {};
}

struct GeometryNodesLazyFunctionBuildScope {
  int pushed = 0;

  GeometryNodesLazyFunctionBuildScope(
      const bNodeTree &tree,
      const std::shared_ptr<const GeometryNodesLazyFunctionGraphInfo> &graph_info)
  {
    Vector<GeometryNodesLazyFunctionBuildEntry> &stack = geometry_nodes_lf_build_stack();
    stack.append({&tree, graph_info});
    pushed++;
    if (const bNodeTree *orig = DEG_get_original(&tree)) {
      if (orig != &tree) {
        stack.append({orig, graph_info});
        pushed++;
      }
    }
  }

  ~GeometryNodesLazyFunctionBuildScope()
  {
    Vector<GeometryNodesLazyFunctionBuildEntry> &stack = geometry_nodes_lf_build_stack();
    for (int i = 0; i < pushed; i++) {
      stack.pop_last();
    }
    if (stack.is_empty()) {
      /* Release TLS scratch memory before Blender's shutdown allocation check. */
      stack.clear_and_shrink();
    }
  }
};

/** Capture recursive inputs before the called graph can move them into its outputs. */
class RecursiveInputCaptureParams : public lf::Params {
  lf::Params &base_;
  IndexRange main_inputs_;
  MutableSpan<std::optional<SocketValueVariant>> captured_;

  void capture_input(const int index, const void *value) const
  {
    if (value && main_inputs_.contains(index) && !captured_[index - main_inputs_.start()]) {
      auto &copy = captured_[index - main_inputs_.start()];
      copy = *static_cast<const SocketValueVariant *>(value);
      copy->ensure_owns_direct_data();
    }
  }

 public:
  RecursiveInputCaptureParams(const lf::LazyFunction &fn,
                              lf::Params &base,
                              const IndexRange main_inputs,
                              MutableSpan<std::optional<SocketValueVariant>> captured)
      : Params(fn, true), base_(base), main_inputs_(main_inputs), captured_(captured)
  {
  }

  void *try_get_input_data_ptr_impl(const int index) const override
  {
    void *value = base_.try_get_input_data_ptr(index);
    this->capture_input(index, value);
    return value;
  }
  void *try_get_input_data_ptr_or_request_impl(const int index) override
  {
    void *value = base_.try_get_input_data_ptr_or_request(index);
    this->capture_input(index, value);
    return value;
  }
  void *get_output_data_ptr_impl(const int index) override
  {
    return base_.get_output_data_ptr(index);
  }
  void output_set_impl(const int index) override { base_.output_set(index); }
  bool output_was_set_impl(const int index) const override { return base_.output_was_set(index); }
  lf::ValueUsage get_output_usage_impl(const int index) const override
  {
    return base_.get_output_usage(index);
  }
  void set_input_unused_impl(const int index) override { base_.set_input_unused(index); }
  bool try_enable_multi_threading_impl() override { return base_.try_enable_multi_threading(); }
};

/**
 * Runs a geometry node group that is already on the lazy-function build stack.
 * The group graph cannot be inlined here: building it is what reached this node.
 * At execution time the graph is finished, and each call gets its own compute context,
 * so two calls from the same invocation (a Fibonacci split) stay distinct.
 */
class LazyFunctionForRecursiveGroupNode : public LazyFunction {
 private:
  const bNode &group_node_;
  std::weak_ptr<const GeometryNodesLazyFunctionGraphInfo> group_graph_info_;
  std::weak_ptr<const GeometryNodesLazyFunctionGraphInfo> recursion_control_graph_info_;
  int main_inputs_num_ = 0;
  int main_outputs_num_ = 0;
  IndexRange output_usage_inputs_;
  IndexRange input_usage_outputs_;
  /** Interface output index for each geometry reference-set input, in input order. */
  Vector<int> geometry_output_indices_;

  struct Storage {
    LinearAllocator<> allocator;
    void *group_storage = nullptr;
    const GeometryNodesGroupFunction *group_fn = nullptr;
    OutputCacheSession cache_session;
    int64_t accumulated_cook_ns = 0;
  };

  class CallParams : public lf::Params {
   private:
    lf::Params &outer_;
    Span<int> input_to_outer_;
    Span<int> output_to_outer_;
    mutable bke::GeometryNodesReferenceSet empty_reference_set_;
    /** Copies of the main outputs as they are set, indexed like the outer outputs. */
    MutableSpan<std::optional<SocketValueVariant>> recorded_outputs_;

   public:
    CallParams(const LazyFunction &fn,
               lf::Params &outer,
               const Span<int> input_to_outer,
               const Span<int> output_to_outer,
               MutableSpan<std::optional<SocketValueVariant>> recorded_outputs = {})
        : lf::Params(fn, false),
          outer_(outer),
          input_to_outer_(input_to_outer),
          output_to_outer_(output_to_outer),
          recorded_outputs_(recorded_outputs)
    {
    }

   private:
    void *try_get_input_data_ptr_impl(const int index) const override
    {
      const int outer_index = input_to_outer_[index];
      if (outer_index == -1) {
        if (fn_.inputs()[index].type == &CPPType::get<bke::GeometryNodesReferenceSet>()) {
          return const_cast<bke::GeometryNodesReferenceSet *>(&empty_reference_set_);
        }
        return nullptr;
      }
      return outer_.try_get_input_data_ptr(outer_index);
    }

    void *try_get_input_data_ptr_or_request_impl(const int index) override
    {
      const int outer_index = input_to_outer_[index];
      if (outer_index == -1) {
        if (fn_.inputs()[index].type == &CPPType::get<bke::GeometryNodesReferenceSet>()) {
          return &empty_reference_set_;
        }
        return nullptr;
      }
      return outer_.try_get_input_data_ptr_or_request(outer_index);
    }

    void *get_output_data_ptr_impl(const int index) override
    {
      return outer_.get_output_data_ptr(output_to_outer_[index]);
    }

    void output_set_impl(const int index) override
    {
      const int outer_index = output_to_outer_[index];
      if (recorded_outputs_.index_range().contains(outer_index)) {
        recorded_outputs_[outer_index] = *static_cast<const SocketValueVariant *>(
            outer_.get_output_data_ptr(outer_index));
      }
      outer_.output_set(outer_index);
    }

    bool output_was_set_impl(const int index) const override
    {
      return outer_.output_was_set(output_to_outer_[index]);
    }

    lf::ValueUsage get_output_usage_impl(const int index) const override
    {
      return outer_.get_output_usage(output_to_outer_[index]);
    }

    void set_input_unused_impl(const int index) override
    {
      const int outer_index = input_to_outer_[index];
      if (outer_index != -1) {
        outer_.set_input_unused(outer_index);
      }
    }

    bool try_enable_multi_threading_impl() override
    {
      return outer_.try_enable_multi_threading();
    }
  };

 public:
  LazyFunctionForRecursiveGroupNode(const bNode &group_node,
                                    std::weak_ptr<const GeometryNodesLazyFunctionGraphInfo> group_graph_info,
                                    std::weak_ptr<const GeometryNodesLazyFunctionGraphInfo> recursion_control_graph_info,
                                    GeometryNodesLazyFunctionGraphInfo &own_lf_graph_info)
      : group_node_(group_node),
        group_graph_info_(std::move(group_graph_info)),
        recursion_control_graph_info_(std::move(recursion_control_graph_info))
  {
    debug_name_ = "Recursive Group";
    allow_missing_requested_inputs_ = true;

    for ([[maybe_unused]] const bNodeSocket *socket : group_node.input_sockets()) {
      inputs_.append({"Value", CPPType::get<SocketValueVariant>(), lf::ValueUsage::Maybe});
    }
    main_inputs_num_ = group_node.input_sockets().size();

    const int usage_in_start = inputs_.size();
    for (const int i : group_node.output_sockets().index_range()) {
      inputs_.append({"Usage", CPPType::get<bool>(), lf::ValueUsage::Maybe});
      own_lf_graph_info.mapping.lf_input_index_for_output_bsocket_usage
          [group_node.output_socket(i).index_in_all_outputs()] = usage_in_start + i;
    }
    output_usage_inputs_ = IndexRange::from_begin_size(usage_in_start,
                                                       group_node.output_sockets().size());

    for (const int i : group_node.output_sockets().index_range()) {
      const bNodeSocket &socket = group_node.output_socket(i);
      if (socket.type != SOCK_GEOMETRY) {
        continue;
      }
      geometry_output_indices_.append(i);
      inputs_.append({"Reference Set",
                      CPPType::get<bke::GeometryNodesReferenceSet>(),
                      lf::ValueUsage::Maybe});
      own_lf_graph_info.mapping.lf_input_index_for_reference_set_for_output
          [socket.index_in_all_outputs()] = inputs_.size() - 1;
    }

    for ([[maybe_unused]] const bNodeSocket *socket : group_node.output_sockets()) {
      outputs_.append({"Value", CPPType::get<SocketValueVariant>()});
    }
    main_outputs_num_ = group_node.output_sockets().size();

    const int usage_out_start = outputs_.size();
    for ([[maybe_unused]] const int i : IndexRange(main_inputs_num_)) {
      outputs_.append({"Usage", CPPType::get<bool>()});
    }
    input_usage_outputs_ = IndexRange::from_begin_size(usage_out_start, main_inputs_num_);
  }

  void *init_storage(LinearAllocator<> &allocator) const override
  {
    return allocator.construct<Storage>().release();
  }

  /**
   * When re-evaluating one recursive call on its own, the calls nested in it output what they
   * output in the full evaluation, without evaluating them again.
   */
  bool try_restore_recorded_call(lf::Params &params,
                                 eval_log::NodesEvalLog &recorded_log,
                                 const ComputeContextHash &call_hash) const
  {
    const eval_log::NodesEvalLog::RecursiveCall *call = recorded_log.find_recursive_call(
        call_hash);
    if (call == nullptr) {
      return false;
    }
    auto recorded_output = [&](const int i) -> const SocketValueVariant * {
      if (i < call->outputs.size() && call->outputs[i].has_value()) {
        return &*call->outputs[i];
      }
      return nullptr;
    };
    for (const int i : IndexRange(main_outputs_num_)) {
      if (params.output_was_set(i) || params.get_output_usage(i) == lf::ValueUsage::Unused) {
        continue;
      }
      if (recorded_output(i) == nullptr) {
        /* The full evaluation did not need this output, so it has to be computed now. */
        return false;
      }
    }
    for (const int i : IndexRange(main_outputs_num_)) {
      if (params.output_was_set(i) || params.get_output_usage(i) == lf::ValueUsage::Unused) {
        continue;
      }
      new (params.get_output_data_ptr(i)) SocketValueVariant(*recorded_output(i));
      params.output_set(i);
    }
    for (const int i : input_usage_outputs_) {
      if (!params.output_was_set(i)) {
        params.set_output(i, false);
      }
    }
    return true;
  }

  void destruct_storage(void *storage) const override
  {
    Storage *s = static_cast<Storage *>(storage);
    if (s->group_fn != nullptr && s->group_fn->function != nullptr && s->group_storage != nullptr)
    {
      s->group_fn->function->destruct_storage(s->group_storage);
    }
    std::destroy_at(s);
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(context.local_user_data);
    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    BLI_assert(user_data != nullptr);

    const auto set_fallback_outputs = [&]() {
      for (const int i : IndexRange(main_outputs_num_)) {
        set_default_value_for_output_socket(params, i, group_node_.output_socket(i));
      }
      for (const int lf_output : input_usage_outputs_) {
        params.set_output(lf_output, false);
      }
    };

    const std::shared_ptr<const GeometryNodesLazyFunctionGraphInfo> info =
        group_graph_info_.lock();
    const std::shared_ptr<const GeometryNodesLazyFunctionGraphInfo> control_info =
        recursion_control_graph_info_.lock();
    if (!info || !info->tree || !info->function.function || !control_info || !control_info->tree)
    {
      set_fallback_outputs();
      return;
    }
    const bNodeTree *control_btree = control_info->tree.get();

    const int call_depth = geometry_nodes_recursive_call_depth(user_data->compute_context,
                                                               control_info->original_tree_session_uid,
                                                               *control_btree);
    if (call_depth >= geometry_nodes_recursive_depth_limit(*control_btree) ||
        user_data->is_stack_limit_reached())
    {
      if (eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(*user_data))
      {
        tree_logger->node_warnings.append(
            *tree_logger->allocator,
            {group_node_.identifier,
             {NodeWarningType::Info, TIP_("Recursion depth reached. Group node is ignored.")}});
      }
      set_fallback_outputs();
      return;
    }
    lazy_threading::send_hint();

    Storage *storage = static_cast<Storage *>(context.storage);
    const OutputCacheSite cache_site{&group_node_.owner_tree(), &group_node_};
    bke::GroupNodeComputeContext compute_context{
        user_data->compute_context, group_node_.identifier, &group_node_.owner_tree()};
    const bool has_inner_side_effects = user_data->call_data->side_effect_nodes &&
        !user_data->call_data->side_effect_nodes->nodes_by_context.lookup(compute_context.hash())
             .is_empty();
    eval_log::NodesEvalLog *record_log = user_data->call_data->record_recursive_calls ?
                                             user_data->call_data->eval_log : nullptr;
    const std::shared_ptr<eval_log::NodesEvalLog> previous_log = record_log ?
        record_log->previous_cache_log.lock() : nullptr;
    OutputCacheSession &cache_session = storage->cache_session;
    if (const std::optional<FoundNestedNodeID> nested = find_nested_node_id(*user_data,
                                                                         group_node_.identifier))
    {
      if (nested->is_in_loop || nested->is_in_simulation) {
        cache_session.status = OutputCacheSession::Status::Disabled;
      }
    }
    /* A cache predating recursion inspection has no recorded call inputs. Cook it once to
     * record those; cached nodes in the body still reuse their outputs. */
    const bool record_missing_call = record_log &&
        (!previous_log || !previous_log->find_recursive_call(compute_context.hash()));
    bool body_only_for_side_effects = false;
    switch (geometry_nodes_output_cache_restore(
        context, params, cache_site, cache_session, has_inner_side_effects, record_missing_call))
    {
      case OutputCacheLookup::Pending:
        return;
      case OutputCacheLookup::Hit:
        if (record_log && previous_log) {
          record_log->inherit_cached_recursive_calls(*previous_log, compute_context.hash());
        }
        if (!has_inner_side_effects) {
          return;
        }
        body_only_for_side_effects = true;
        break;
      case OutputCacheLookup::Miss:
      case OutputCacheLookup::Disabled:
        break;
    }
    if (storage->group_fn == nullptr) {
      if (info->function.inputs.main.size() != main_inputs_num_ ||
          info->function.outputs.main.size() != main_outputs_num_ ||
          info->function.inputs.output_usages.size() != output_usage_inputs_.size() ||
          info->function.outputs.input_usages.size() != input_usage_outputs_.size())
      {
        set_fallback_outputs();
        return;
      }
      storage->group_fn = &info->function;
      storage->group_storage = info->function.function->init_storage(storage->allocator);
    }

    const GeometryNodesGroupFunction &group_fn = *storage->group_fn;
    Array<int> input_to_outer(group_fn.function->inputs().size(), -1);
    Array<int> output_to_outer(group_fn.function->outputs().size(), -1);
    for (const int i : group_fn.inputs.main.index_range()) {
      input_to_outer[group_fn.inputs.main[i]] = i;
    }
    for (const int i : group_fn.inputs.output_usages.index_range()) {
      input_to_outer[group_fn.inputs.output_usages[i]] = output_usage_inputs_[i];
    }
    for (const int i : group_fn.inputs.references_to_propagate.geometry_outputs.index_range()) {
      const int output_index = group_fn.inputs.references_to_propagate.geometry_outputs[i];
      const int local = geometry_output_indices_.as_span().first_index_try(output_index);
      if (local != -1) {
        input_to_outer[group_fn.inputs.references_to_propagate.range[i]] =
            output_usage_inputs_.one_after_last() + local;
      }
    }
    for (const int i : group_fn.outputs.main.index_range()) {
      output_to_outer[group_fn.outputs.main[i]] = i;
    }
    for (const int i : group_fn.outputs.input_usages.index_range()) {
      output_to_outer[group_fn.outputs.input_usages[i]] = input_usage_outputs_[i];
    }

    const ScopedNodeTimer node_timer{context, group_node_};
    /* The group node belongs to the localized caller tree. Keep that tree in the compute
     * context so the node identifier resolves correctly when inspecting a call. */
    if (eval_log::NodesEvalLog *recorded_log = user_data->call_data->recorded_recursive_calls) {
      if (!has_inner_side_effects &&
          this->try_restore_recorded_call(params, *recorded_log, compute_context.hash()))
      {
        return;
      }
    }
    GeoNodesUserData group_user_data = *user_data;
    group_user_data.compute_context = &compute_context;
    group_user_data.verbose_log = should_log_verbose_in_context(*user_data,
                                                                compute_context.hash());
    group_user_data.output_cache_caller_token = geometry_nodes_output_cache_child_token(
        *user_data, {&group_node_.owner_tree(), &group_node_});
    GeoNodesLocalUserData group_local_user_data{group_user_data};
    /* The Recursion Tree reads child compute contexts from the evaluation log. Record every
     * executed call even when socket-value logging is disabled for deeper group instances. */
    if (group_user_data.call_data->eval_log != nullptr) {
      (void)group_local_user_data.try_get_tree_logger(group_user_data);
    }
    lf::Context group_context{
        storage->group_storage, &group_user_data, &group_local_user_data};

    if (body_only_for_side_effects) {
      GeometryNodesOutputCacheSideEffectParams side_effect_params{*this, params};
      CallParams call_params{*group_fn.function, side_effect_params, input_to_outer, output_to_outer};
      ScopedComputeContextTimer timer(group_context);
      group_fn.function->execute(call_params, group_context);
      return;
    }
    Array<std::optional<SocketValueVariant>> recorded_outputs(record_log ? main_outputs_num_ :
                                                                           0);
    Array<std::optional<SocketValueVariant>> recorded_inputs(record_log ? main_inputs_num_ : 0);
    RecursiveInputCaptureParams input_capture{
        *this, params, record_log ? IndexRange(main_inputs_num_) : IndexRange(), recorded_inputs};
    GeometryNodesOutputCaptureParams capture{*this, record_log ? input_capture : params};
    CallParams call_params{
        *group_fn.function, capture, input_to_outer, output_to_outer, recorded_outputs};
    {
      ScopedComputeContextTimer timer(group_context);
      group_fn.function->execute(call_params, group_context);
    }
    storage->accumulated_cook_ns += node_timer.elapsed_ns();

    if (record_log != nullptr) {
      Array<const SocketValueVariant *> input_pointers(main_inputs_num_);
      for (const int i : IndexRange(main_inputs_num_)) {
        input_pointers[i] = recorded_inputs[i] ? &*recorded_inputs[i] : nullptr;
      }
      record_log->record_recursive_call(compute_context.hash(),
                                       input_pointers,
                                       recorded_outputs,
                                       group_user_data.output_cache_caller_token);
    }
    int64_t frozen_ns = storage->accumulated_cook_ns;
    geometry_nodes_output_cache_store(
        context, params, cache_site, cache_session, std::move(capture.captured()), frozen_ns);
  }

  std::string name() const override
  {
    return fmt::format(fmt::runtime(TIP_("Recursive group '{}' ({})")),
                       group_node_.id ? group_node_.id->name + 2 : "",
                       group_node_.name);
  }
};

/**
 * This lazy-function wraps a group node. Internally it just executes the lazy-function graph of
 * the referenced group.
 */
class LazyFunctionForGroupNode : public LazyFunction {
 private:
  const bNode &group_node_;
  const GeometryNodesGroupFunction &group_lazy_function_;
  const bNodeTree *recursive_tree_ = nullptr;
  uint32_t recursive_tree_uid_ = 0;
  bool has_many_nodes_ = false;

  struct Storage {
    void *group_storage = nullptr;
    int64_t accumulated_cook_ns = 0;
    /** Output-cache decision and captured outputs of this evaluation. */
    OutputCacheSession cache_session;
  };

 public:
  LazyFunctionForGroupNode(const bNode &group_node,
                           const GeometryNodesLazyFunctionGraphInfo &group_lf_graph_info,
                           GeometryNodesLazyFunctionGraphInfo &own_lf_graph_info)
      : group_node_(group_node), group_lazy_function_(group_lf_graph_info.function)
  {
    debug_name_ = group_node.name;
    allow_missing_requested_inputs_ = true;

    /* This wrapper has the same interface as the actual underlying node group. */
    inputs_ = group_lf_graph_info.function.function->inputs();
    outputs_ = group_lf_graph_info.function.function->outputs();

    has_many_nodes_ = group_lf_graph_info.num_inline_nodes_approximate > 1000;
    if (group_lf_graph_info.tree && group_lf_graph_info.tree->type == NTREE_GEOMETRY &&
        (group_lf_graph_info.tree->flag & NTREE_GEOMETRY_RECURSIVE))
    {
      recursive_tree_ = group_lf_graph_info.tree.get();
      recursive_tree_uid_ = group_lf_graph_info.original_tree_session_uid;
    }

    /* Cache hits skip requesting group inputs so unchanged upstream (and the group body) can freeze. */
    for (lf::Input &input : inputs_) {
      if (input.type == &CPPType::get<SocketValueVariant>()) {
        input.usage = lf::ValueUsage::Maybe;
      }
    }

    /* Add a boolean input for every output bsocket that indicates whether that socket is used. */
    for (const int i : group_node.output_sockets().index_range()) {
      own_lf_graph_info.mapping.lf_input_index_for_output_bsocket_usage
          [group_node.output_socket(i).index_in_all_outputs()] =
          group_lf_graph_info.function.inputs.output_usages[i];
    }

    /* Add an reference set input for every output geometry socket that can propagate data
     * from inputs. */
    for (const int i : group_lf_graph_info.function.inputs.references_to_propagate.geometry_outputs
                           .index_range())
    {
      const int lf_index = group_lf_graph_info.function.inputs.references_to_propagate.range[i];
      const int output_index =
          group_lf_graph_info.function.inputs.references_to_propagate.geometry_outputs[i];
      const bNodeSocket &output_bsocket = group_node_.output_socket(output_index);
      own_lf_graph_info.mapping
          .lf_input_index_for_reference_set_for_output[output_bsocket.index_in_all_outputs()] =
          lf_index;
    }
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    BLI_assert(user_data != nullptr);
    auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(context.local_user_data);

    const std::optional<FoundNestedNodeID> nested = find_nested_node_id(*user_data,
                                                                        group_node_.identifier);
    const bool skip_output_cache = nested.has_value() &&
                                   (nested->is_in_loop || nested->is_in_simulation);
    const bool recursion_limit_reached =
        recursive_tree_ &&
        geometry_nodes_recursive_call_depth(user_data->compute_context,
                                            recursive_tree_uid_,
                                            *recursive_tree_) >=
            geometry_nodes_recursive_depth_limit(*recursive_tree_);
    const bool group_has_inner_side_effects = [&]() {
      if (user_data->call_data == nullptr || user_data->call_data->side_effect_nodes == nullptr ||
          user_data->compute_context == nullptr)
      {
        return false;
      }
      bke::GroupNodeComputeContext inner_context{
          user_data->compute_context, group_node_.identifier, &group_node_.owner_tree()};
      return !user_data->call_data->side_effect_nodes->nodes_by_context.lookup(inner_context.hash())
                  .is_empty();
    }();
    Storage *storage = static_cast<Storage *>(context.storage);
    const OutputCacheSite cache_site{&group_node_.owner_tree(), &group_node_};
    bke::GroupNodeComputeContext compute_context{
        user_data->compute_context, group_node_.identifier, &group_node_.owner_tree()};
    eval_log::NodesEvalLog *recursive_log =
        recursive_tree_ && user_data->call_data->record_recursive_calls ?
            user_data->call_data->eval_log : nullptr;
    const std::shared_ptr<eval_log::NodesEvalLog> previous_log = recursive_log ?
        recursive_log->previous_cache_log.lock() : nullptr;
    OutputCacheSession &cache_session = storage->cache_session;
    if (recursion_limit_reached || skip_output_cache) {
      cache_session.status = OutputCacheSession::Status::Disabled;
    }
    const bool record_missing_call = recursive_log &&
        (!previous_log || !previous_log->find_recursive_call(compute_context.hash()));
    /* An inner viewer needs the group body, but only what the viewer pulls: the group's own
     * outputs still come from the cache. */
    bool body_only_for_side_effects = false;
    switch (geometry_nodes_output_cache_restore(
        context, params, cache_site, cache_session, group_has_inner_side_effects, record_missing_call))
    {
      case OutputCacheLookup::Pending:
        return;
      case OutputCacheLookup::Hit:
        if (recursive_log && previous_log) {
          recursive_log->inherit_cached_recursive_calls(*previous_log, compute_context.hash());
        }
        if (!group_has_inner_side_effects) {
          return;
        }
        body_only_for_side_effects = true;
        break;
      case OutputCacheLookup::Miss:
      case OutputCacheLookup::Disabled:
        break;
    }

    const ScopedNodeTimer node_timer{context, group_node_};

    if (recursion_limit_reached || user_data->is_stack_limit_reached()) {
      if (eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(*user_data))
      {
        tree_logger->node_warnings.append(
            *tree_logger->allocator,
            {group_node_.identifier,
             {recursion_limit_reached ? NodeWarningType::Info : NodeWarningType::Error,
              recursion_limit_reached ? TIP_("Recursion depth reached. Group node is ignored.") :
                                        TIP_("Stack limit reached. Group node is ignored.")}});
      }
      for (const int i : group_lazy_function_.outputs.main.index_range()) {
        const bNodeSocket &socket = group_node_.output_socket(i);
        set_default_value_for_output_socket(params, group_lazy_function_.outputs.main[i], socket);
      }
      for (const int lf_output_i : group_lazy_function_.outputs.input_usages) {
        params.set_output(lf_output_i, false);
      }
      return;
    }
    if (has_many_nodes_) {
      /* If the called node group has many nodes, it's likely that executing it takes a while even
       * if every individual node is very small. */
      lazy_threading::send_hint();
    }

    GeoNodesUserData group_user_data = *user_data;
    group_user_data.compute_context = &compute_context;
    group_user_data.verbose_log = should_log_verbose_in_context(*user_data,
                                                                compute_context.hash());
    group_user_data.output_cache_caller_token = geometry_nodes_output_cache_child_token(
        *user_data, cache_site);

    GeoNodesLocalUserData group_local_user_data{group_user_data};
    lf::Context group_context{storage->group_storage, &group_user_data, &group_local_user_data};

    ScopedComputeContextTimer timer(group_context);
    if (body_only_for_side_effects) {
      GeometryNodesOutputCacheSideEffectParams side_effect_params{*this, params};
      group_lazy_function_.function->execute(side_effect_params, group_context);
      return;
    }
    Array<std::optional<SocketValueVariant>> recorded_inputs(
        recursive_log ? group_lazy_function_.inputs.main.size() : 0);
    RecursiveInputCaptureParams input_capture{*this,
                                              params,
                                              recursive_log ? group_lazy_function_.inputs.main :
                                                              IndexRange(),
                                              recorded_inputs};
    GeometryNodesOutputCaptureParams capture{*this, recursive_log ? input_capture : params};
    group_lazy_function_.function->execute(capture, group_context);

    storage->accumulated_cook_ns += node_timer.elapsed_ns();
    const int64_t cook_ns = storage->accumulated_cook_ns;

    /* The outermost call of a recursion, the nested calls are recorded by
     * #LazyFunctionForRecursiveGroupNode. */
    if (recursive_tree_ && user_data->call_data->record_recursive_calls &&
        user_data->call_data->eval_log)
    {
      const IndexRange main_inputs = group_lazy_function_.inputs.main;
      const IndexRange main_outputs = group_lazy_function_.outputs.main;
      Array<const SocketValueVariant *> input_pointers(main_inputs.size());
      for (const int i : main_inputs.index_range()) {
        input_pointers[i] = recorded_inputs[i] ? &*recorded_inputs[i] : nullptr;
      }
      Array<std::optional<SocketValueVariant>> recorded_outputs(main_outputs.size());
      for (const GeometryNodesOutputCache::CachedSocket &socket : capture.captured()) {
        if (main_outputs.contains(socket.output_index)) {
          recorded_outputs[socket.output_index - main_outputs.start()] = socket.value;
        }
      }
      user_data->call_data->eval_log->record_recursive_call(
          compute_context.hash(),
          input_pointers,
          recorded_outputs,
          group_user_data.output_cache_caller_token);
    }

    int64_t frozen_ns = cook_ns;
    geometry_nodes_output_cache_store(
        context, params, cache_site, cache_session, std::move(capture.captured()), frozen_ns);
  }

  void *init_storage(LinearAllocator<> &allocator) const override
  {
    Storage *s = allocator.construct<Storage>().release();
    s->group_storage = group_lazy_function_.function->init_storage(allocator);
    return s;
  }

  void destruct_storage(void *storage) const override
  {
    Storage *s = static_cast<Storage *>(storage);
    group_lazy_function_.function->destruct_storage(s->group_storage);
    std::destroy_at(s);
  }

  std::string name() const override
  {
    return fmt::format(
        fmt::runtime(TIP_("Group '{}' ({})")), group_node_.id->name + 2, group_node_.name);
  }

  std::string input_name(const int i) const override
  {
    return group_lazy_function_.function->input_name(i);
  }

  std::string output_name(const int i) const override
  {
    return group_lazy_function_.function->output_name(i);
  }
};

LazyFunctionForLogicalOr::LazyFunctionForLogicalOr(const int inputs_num)
{
  debug_name_ = "Logical Or";
  for ([[maybe_unused]] const int i : IndexRange(inputs_num)) {
    inputs_.append_as("Input", CPPType::get<bool>(), lf::ValueUsage::Maybe);
  }
  outputs_.append_as("Output", CPPType::get<bool>());
}

void LazyFunctionForLogicalOr::execute_impl(lf::Params &params,
                                            const lf::Context & /*context*/) const
{
  Vector<int, 16> unavailable_inputs;
  /* First check all inputs for available values without requesting more inputs. If any of the
   * available inputs is true already, the others don't have to be requested anymore. */
  for (const int i : inputs_.index_range()) {
    if (const bool *value = params.try_get_input_data_ptr<bool>(i)) {
      if (*value) {
        params.set_output(0, true);
        return;
      }
    }
    else {
      unavailable_inputs.append(i);
    }
  }
  if (unavailable_inputs.is_empty()) {
    params.set_output(0, false);
    return;
  }
  /* Request the next unavailable input. Note that a value might be available now even if it was
   * not available before, because it might have been computed in the mean-time. */
  for (const int i : unavailable_inputs) {
    if (const bool *value = params.try_get_input_data_ptr_or_request<bool>(i)) {
      if (*value) {
        params.set_output(0, true);
        return;
      }
    }
    else {
      /* The input has been requested and it's not available yet, so wait until it is ready. */
      return;
    }
  }
  /* All inputs were available now and all of them were false, so the final output is false. */
  params.set_output(0, false);
}

/**
 * Outputs booleans that indicate which inputs of a switch node are used. Note that it's possible
 * that both inputs are used when the condition is a field.
 */
class LazyFunctionForSwitchSocketUsage : public lf::LazyFunction {
 public:
  LazyFunctionForSwitchSocketUsage()
  {
    debug_name_ = "Switch Socket Usage";
    inputs_.append_as("Condition", CPPType::get<SocketValueVariant>());
    outputs_.append_as("False", CPPType::get<bool>());
    outputs_.append_as("True", CPPType::get<bool>());
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    const SocketValueVariant &condition_variant = params.get_input<SocketValueVariant>(0);
    if (condition_variant.is_context_dependent_field()) {
      params.set_output(0, true);
      params.set_output(1, true);
    }
    else {
      const bool value = condition_variant.copy_as<bool>();
      params.set_output(0, !value);
      params.set_output(1, value);
    }
  }
};

class LazyFunctionForEnableOutputSocketUsage : public lf::LazyFunction {
 public:
  LazyFunctionForEnableOutputSocketUsage()
  {
    debug_name_ = "Enable Output Socket Usage";
    inputs_.append_as("Enable", CPPType::get<SocketValueVariant>());
    outputs_.append_as("Usage", CPPType::get<bool>());
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    const SocketValueVariant &keep_variant = params.get_input<SocketValueVariant>(0);
    if (keep_variant.is_single()) {
      if (keep_variant.copy_as<bool>() == true) {
        params.set_output(0, true);
        return;
      }
    }
    params.set_output(0, false);
  }
};

/**
 * Outputs booleans that indicate which inputs of a switch node are used. Note that it's possible
 * that all inputs are used when the index input is a field.
 */
class LazyFunctionForIndexSwitchSocketUsage : public lf::LazyFunction {
 public:
  LazyFunctionForIndexSwitchSocketUsage(const bNode &bnode)
  {
    debug_name_ = "Index Switch Socket Usage";
    inputs_.append_as("Index", CPPType::get<SocketValueVariant>());
    for (const bNodeSocket *socket : bnode.input_sockets().drop_front(1)) {
      outputs_.append_as(socket->identifier, CPPType::get<bool>());
    }
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    const SocketValueVariant &index_variant = params.get_input<SocketValueVariant>(0);
    if (index_variant.is_context_dependent_field()) {
      for (const int i : outputs_.index_range()) {
        params.set_output(i, true);
      }
    }
    else {
      const int value = index_variant.copy_as<int>();
      for (const int i : outputs_.index_range()) {
        params.set_output(i, i == value);
      }
    }
  }
};

/**
 * Takes a socket value as input and extracts the set of anonymous attribute names that it
 * references.
 */
class LazyFunctionForExtractingReferenceSet : public lf::LazyFunction {
 private:
  /**
   * Where the value comes from. With it, the output cache remembers the references so that a
   * cached node asking what it has to propagate does not compute the value (e.g. a whole zone).
   */
  std::optional<OutputCacheReferenceSource> cache_source_;

  struct Storage {
    /** Once the value was asked for, the node has to wait for it. */
    bool value_requested = false;
  };

 public:
  LazyFunctionForExtractingReferenceSet(
      std::optional<OutputCacheReferenceSource> cache_source = std::nullopt)
      : cache_source_(cache_source)
  {
    debug_name_ = "Extract References";
    inputs_.append_as("Use", CPPType::get<bool>());
    inputs_.append_as("Value", CPPType::get<SocketValueVariant>(), lf::ValueUsage::Maybe);
    outputs_.append_as("References", CPPType::get<GeometryNodesReferenceSet>());
  }

  void *init_storage(LinearAllocator<> &allocator) const override
  {
    return allocator.construct<Storage>().release();
  }

  void destruct_storage(void *storage) const override
  {
    std::destroy_at(static_cast<Storage *>(storage));
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    const bool use = params.get_input<bool>(0);
    if (!use) {
      params.set_output<GeometryNodesReferenceSet>(0, {});
      return;
    }
    const GeoNodesUserData &user_data = *static_cast<const GeoNodesUserData *>(context.user_data);
    Storage &storage = *static_cast<Storage *>(context.storage);
    if (cache_source_ && !storage.value_requested) {
      GeometryNodesReferenceSet known_references;
      if (geometry_nodes_output_cache_restore_references(
              user_data, *cache_source_, known_references.names))
      {
        params.set_input_unused(1);
        params.set_output(0, std::move(known_references));
        return;
      }
    }
    storage.value_requested = true;
    const SocketValueVariant *value_variant =
        params.try_get_input_data_ptr_or_request<SocketValueVariant>(1);
    if (value_variant == nullptr) {
      /* Wait until the field is computed. */
      return;
    }

    using namespace bke::socket_value_visitor;
    GeometryNodesReferenceSet references;
    auto scan_field = [&](const GField &field) {
      this->gather_references_from_field(field, references);
      return VisitParams::continue_check(true);
    };
    VisitParams visit_params;
    visit_params.check_non_editable = true;
    visit_params.ignore_non_geometry_instances = true;
    visit_params.check_GField = scan_field;
    check_recursive(*value_variant, visit_params);

    if (cache_source_) {
      geometry_nodes_output_cache_store_references(user_data, *cache_source_, references.names);
    }
    params.set_output(0, std::move(references));
  }

  void gather_references_from_field(const GField &field,
                                    GeometryNodesReferenceSet &r_references) const
  {
    Stack<fn::GFieldRef> fields_to_check;
    fields_to_check.push(field);
    while (!fields_to_check.is_empty()) {
      const fn::GFieldRef &field_to_check = fields_to_check.pop();
      const fn::FieldInputsPtr &field_inputs = field_to_check.field_inputs();
      if (field_inputs) {
        for (const fn::FieldInput &field_input : field_inputs->inputs) {
          field_input.foreach_recursive_field(
              [&](const GField &recursive_field) { fields_to_check.push(recursive_field); });
          if (const auto *attr_field_input = dynamic_cast<const AttributeFieldInput *>(
                  &field_input))
          {
            const StringRef name = attr_field_input->attribute_name();
            if (bke::attribute_name_is_anonymous(name)) {
              if (!r_references.names) {
                r_references.names = std::make_shared<Set<std::string>>();
              }
              r_references.names->add_as(name);
            }
          }
        }
      }
    }
  }
};

/**
 * Conditionally joins multiple attribute sets. Each input attribute set can be disabled with a
 * corresponding boolean input.
 */
class LazyFunctionForJoinReferenceSets : public lf::LazyFunction {
  const int amount_;

 public:
  LazyFunctionForJoinReferenceSets(const int amount) : amount_(amount)
  {
    debug_name_ = "Join Reference Sets";
    for ([[maybe_unused]] const int i : IndexRange(amount)) {
      inputs_.append_as("Use", CPPType::get<bool>());
      inputs_.append_as(
          "Reference Set", CPPType::get<GeometryNodesReferenceSet>(), lf::ValueUsage::Maybe);
    }
    outputs_.append_as("Reference Set", CPPType::get<GeometryNodesReferenceSet>());
  }

  void execute_impl(lf::Params &params, const lf::Context & /*context*/) const override
  {
    Vector<GeometryNodesReferenceSet *> sets;
    bool set_is_missing = false;
    for (const int i : IndexRange(amount_)) {
      if (params.get_input<bool>(this->get_use_input(i))) {
        if (GeometryNodesReferenceSet *set =
                params.try_get_input_data_ptr_or_request<GeometryNodesReferenceSet>(
                    this->get_reference_set_input(i)))
        {
          sets.append(set);
        }
        else {
          set_is_missing = true;
        }
      }
    }
    if (set_is_missing) {
      return;
    }
    GeometryNodesReferenceSet joined_set;
    if (sets.is_empty()) {
      /* Nothing to do. */
    }
    else if (sets.size() == 1) {
      joined_set.names = std::move(sets[0]->names);
    }
    else {
      joined_set.names = std::make_shared<Set<std::string>>();
      for (const GeometryNodesReferenceSet *set : sets) {
        if (set->names) {
          for (const std::string &name : *set->names) {
            joined_set.names->add(name);
          }
        }
      }
    }
    params.set_output(0, std::move(joined_set));
  }

  int get_use_input(const int i) const
  {
    return 2 * i;
  }

  int get_reference_set_input(const int i) const
  {
    return 2 * i + 1;
  }

  /**
   * Cache for functions small amounts to avoid to avoid building them many times.
   */
  static const LazyFunctionForJoinReferenceSets &get_cached(const int amount, ResourceScope &scope)
  {
    constexpr int cache_amount = 16;
    static std::array<LazyFunctionForJoinReferenceSets, cache_amount> cached_functions = get_cache(
        std::make_index_sequence<cache_amount>{});
    if (amount < cached_functions.size()) {
      return cached_functions[amount];
    }

    return scope.construct<LazyFunctionForJoinReferenceSets>(amount);
  }

 private:
  template<size_t... I>
  static std::array<LazyFunctionForJoinReferenceSets, sizeof...(I)> get_cache(
      std::index_sequence<I...> /*indices*/)
  {
    return {LazyFunctionForJoinReferenceSets(I)...};
  }
};

class LazyFunctionForSimulationZone : public LazyFunction {
 private:
  const bNode &sim_output_bnode_;
  const LazyFunction &fn_;

 public:
  LazyFunctionForSimulationZone(const bNode &sim_output_bnode, const LazyFunction &fn)
      : sim_output_bnode_(sim_output_bnode), fn_(fn)
  {
    debug_name_ = "Simulation Zone";
    inputs_ = fn.inputs();
    outputs_ = fn.outputs();
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    GeoNodesUserData &user_data = *static_cast<GeoNodesUserData *>(context.user_data);

    ScopedNodeTimer node_timer{context, sim_output_bnode_};

    bke::SimulationZoneComputeContext compute_context{user_data.compute_context,
                                                      sim_output_bnode_};

    GeoNodesUserData zone_user_data = user_data;
    zone_user_data.compute_context = &compute_context;
    zone_user_data.verbose_log = should_log_verbose_in_context(user_data, compute_context.hash());

    GeoNodesLocalUserData zone_local_user_data{zone_user_data};
    lf::Context zone_context{context.storage, &zone_user_data, &zone_local_user_data};
    fn_.execute(params, zone_context);
  }

  void *init_storage(LinearAllocator<> &allocator) const override
  {
    return fn_.init_storage(allocator);
  }

  void destruct_storage(void *storage) const override
  {
    fn_.destruct_storage(storage);
  }

  std::string input_name(const int i) const override
  {
    return fn_.input_name(i);
  }

  std::string output_name(const int i) const override
  {
    return fn_.output_name(i);
  }
};

class LazyFunctionForExpressionNode : public LazyFunction {
 private:
  const bNode &bnode_;
  const NodeExpression &bnode_storage_;
  const int expr_index_;
  const int variables_num_;
  const NodeExpressionItem &expr_item_;

  int expression_input_i_;
  int expression_usage_output_i_;
  int result_output_i_;
  int result_usage_input_i_;
  IndexRange variable_inputs_;
  IndexRange variable_usage_outputs_;

  friend struct GeometryNodesLazyFunctionBuilder;

  struct EvalStorage {
    ResourceScope scope;
    std::shared_ptr<expression::ExpressionNodeGroup> expression_node_group;
    std::shared_ptr<const GeometryNodesLazyFunctionGraphInfo> group_graph_info;
    void *group_storage = nullptr;
    Vector<int> inputs_index_map;
    Vector<int> output_index_map;
    bool multi_threading_enabled = false;
  };

 public:
  LazyFunctionForExpressionNode(const bNode &bnode, const int expr_index)
      : bnode_(bnode),
        bnode_storage_(*static_cast<const NodeExpression *>(bnode_.storage)),
        expr_index_(expr_index),
        variables_num_(bnode_storage_.input_items.items_num),
        expr_item_(bnode_storage_.expression_items.items[expr_index_])
  {
    /* Add variable inputs and their usage outputs. */
    for (const int i : IndexRange(variables_num_)) {
      const NodeExpressionInputItem &item = bnode_storage_.input_items.items[i];
      const bke::bNodeSocketType *socket_type = bke::node_socket_type_find_static(
          item.socket_type);
      BLI_assert(socket_type);
      inputs_.append_as(item.name, CPPType::get<SocketValueVariant>(), lf::ValueUsage::Maybe);
      outputs_.append_as("Usage", CPPType::get<bool>());
    }
    variable_inputs_ = IndexRange(variables_num_);
    variable_usage_outputs_ = IndexRange(variables_num_);

    /* Add expression input and its usage output. */
    expression_input_i_ = inputs_.append_and_get_index_as(
        "Expression", CPPType::get<SocketValueVariant>(), lf::ValueUsage::Used);
    expression_usage_output_i_ = outputs_.append_and_get_index_as("Expression Usage",
                                                                  CPPType::get<bool>());

    /* Add result output and its input usage. */
    result_output_i_ = outputs_.append_and_get_index_as(expr_item_.name,
                                                        CPPType::get<SocketValueVariant>());
    result_usage_input_i_ = inputs_.append_and_get_index_as(
        "Usage", CPPType::get<bool>(), lf::ValueUsage::Maybe);
  }

  void execute_impl(lf::Params &params, const lf::Context &context) const override
  {
    GeoNodesUserData &user_data = *static_cast<GeoNodesUserData *>(context.user_data);

    EvalStorage &eval_storage = *static_cast<EvalStorage *>(context.storage);
    if (!eval_storage.expression_node_group) {
      const std::string expression =
          params.get_input<SocketValueVariant>(expression_input_i_).copy_as<std::string>();
      eval_storage.expression_node_group = expression::expression_node_to_group(
          nullptr, bnode_, bnode_.owner_tree().idname, {expression}, {expr_index_});
      /* Check if creating the node group failed. */
      if (!eval_storage.expression_node_group->tree) {
        this->output_fallbacks(params);
        this->log_error(context, eval_storage.expression_node_group->error);
        return;
      }

      eval_storage.group_graph_info = ensure_geometry_nodes_lazy_function_graph(
          *eval_storage.expression_node_group->tree);
      if (!eval_storage.group_graph_info) {
        this->output_fallbacks(params);
        this->log_error(context, "Invalid expression");
        return;
      }

      const GeometryNodesGroupFunction &group_fn = eval_storage.group_graph_info->function;

      /* Types containing referenced data are not supported yet. */
      BLI_assert(group_fn.inputs.references_to_propagate.range.is_empty());

      eval_storage.group_storage = group_fn.function->init_storage(eval_storage.scope.allocator());

      eval_storage.inputs_index_map.reinitialize(inputs_.size() - 1);
      eval_storage.output_index_map.reinitialize(outputs_.size());
      for (const int i : variable_inputs_.index_range()) {
        eval_storage.inputs_index_map[group_fn.inputs.main[i]] = variable_inputs_[i];
        eval_storage.output_index_map[group_fn.outputs.input_usages[i]] =
            variable_usage_outputs_[i];
      }
      eval_storage.inputs_index_map[group_fn.inputs.output_usages[0]] = result_usage_input_i_;
      eval_storage.output_index_map[group_fn.outputs.main[0]] = result_output_i_;
    }

    bke::ExpressionNodeOutputComputeContext compute_context{
        user_data.compute_context, bnode_.identifier, expr_index_, &bnode_.owner_tree()};

    GeoNodesUserData group_user_data = user_data;
    group_user_data.compute_context = &compute_context;
    group_user_data.verbose_log = should_log_verbose_in_context(user_data, compute_context.hash());

    GeoNodesLocalUserData group_local_user_data{group_user_data};
    lf::Context group_context{
        eval_storage.group_storage, &group_user_data, &group_local_user_data};

    lf::RemappedParams group_params{*eval_storage.group_graph_info->function.function,
                                    params,
                                    eval_storage.inputs_index_map,
                                    eval_storage.output_index_map,
                                    eval_storage.multi_threading_enabled};

    ScopedComputeContextTimer timer(group_context);
    eval_storage.group_graph_info->function.function->execute(group_params, group_context);
  }

  void output_fallbacks(lf::Params &params) const
  {
    set_default_value_for_output_socket(
        params, result_output_i_, bnode_.output_socket(expr_index_));
    for (const int lf_i : variable_usage_outputs_) {
      params.set_output(lf_i, false);
    }
  }

  void log_error(const lf::Context &context, const StringRef error) const
  {
    GeoNodesUserData &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    GeoNodesLocalUserData &local_user_data = *static_cast<GeoNodesLocalUserData *>(
        context.local_user_data);

    if (eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(user_data)) {
      tree_logger->node_warnings.append(*tree_logger->allocator,
                                        {bnode_.identifier, {NodeWarningType::Error, error}});
    }
  }

  void *init_storage(LinearAllocator<> &allocator) const override
  {
    return allocator.construct<EvalStorage>().release();
  }

  void destruct_storage(void *storage) const override
  {
    EvalStorage *eval_storage = static_cast<EvalStorage *>(storage);
    if (eval_storage->group_storage) {
      eval_storage->group_graph_info->function.function->destruct_storage(
          eval_storage->group_storage);
    }
    std::destroy_at(eval_storage);
  }
};

void report_from_multi_function(const mf::Context &context,
                                NodeWarningType type,
                                std::string message)
{
  if (auto *shader_nodes_user_data = dynamic_cast<ShaderNodesMultiFunctionUserData *>(
          context.user_data))
  {
    shader_nodes_user_data->warnings.append({type, std::move(message)});
    return;
  }

  const auto *user_data = dynamic_cast<const GeoNodesUserData *>(context.user_data);
  if (!user_data) {
    return;
  }
  eval_log::NodesEvalLog *log = user_data->call_data->eval_log;
  if (!log) {
    return;
  }
  const bke::NodeComputeContext *node_context = nullptr;
  for (const ComputeContext *compute_context = user_data->compute_context; compute_context;
       compute_context = compute_context->parent())
  {
    node_context = dynamic_cast<const bke::NodeComputeContext *>(compute_context);
    if (node_context) {
      break;
    }
  }
  if (!node_context) {
    return;
  }
  const auto *tree_context = node_context->parent();
  if (!tree_context) {
    return;
  }
  eval_log::NodeTreeLogger &logger = log->get_local_tree_logger(*tree_context);
  logger.node_warnings.append(*logger.allocator,
                              {node_context->node_id(), {type, std::move(message)}});
}

using JoinReferenceSetsCache = Map<Vector<lf::OutputSocket *>, lf::OutputSocket *>;

struct BuildGraphParams {
  /** Lazy-function graph that nodes and links should be inserted into. */
  lf::Graph &lf_graph;
  /** Map #bNodeSocket to newly generated sockets. Those maps are later used to insert links. */
  MultiValueMap<const bNodeSocket *, lf::InputSocket *> lf_inputs_by_bsocket;
  Map<const bNodeSocket *, lf::OutputSocket *> lf_output_by_bsocket;
  /**
   * Maps sockets to corresponding generated boolean sockets that indicate whether the socket is
   * used or not.
   */
  Map<const bNodeSocket *, lf::OutputSocket *> usage_by_bsocket;
  /**
   * Nodes that propagate anonymous attributes have to know which of those attributes to propagate.
   * For that they have an input for each output that specifies what data to propagate.
   */
  Map<const bNodeSocket *, lf::InputSocket *> lf_reference_set_input_by_output;
  /**
   * Multi-input sockets are split into separate sockets, once for each incoming link.
   */
  Map<const bNodeLink *, lf::InputSocket *> lf_input_by_multi_input_link;
  /**
   * #insert_links_from_socket should not wire these inputs. Used so Set Group Input Default
   * can take the interface group-input directly without forming a cycle after remapping.
   */
  Set<const bNodeSocket *> skip_insert_links_to_bsockets;
  /**
   * This is similar to #lf_inputs_by_bsocket but contains more relevant information when border
   * links are linked to multi-input sockets.
   */
  Map<const bNodeLink *, lf::InputSocket *> lf_input_by_border_link;
  /**
   * Keeps track of all boolean inputs that indicate whether a socket is used. Links to those
   * sockets may be replaced with a constant-true if necessary to break dependency cycles in
   * #fix_link_cycles.
   */
  Set<lf::InputSocket *> socket_usage_inputs;
  MultiValueMap<ReferenceSetIndex, lf::InputSocket *> lf_reference_set_inputs;
  /** Cache to avoid building the same socket combinations multiple times. */
  Map<Vector<lf::OutputSocket *>, lf::OutputSocket *> socket_usages_combination_cache;

  /** Store/reader sockets for hidden named-portal value links in this lazy-function graph. */
  Map<std::string, lf::OutputSocket *> store_named_portal_outputs;
  Vector<std::pair<std::string, lf::InputSocket *>> named_portal_inputs;

  BuildGraphParams(lf::Graph &lf_graph) : lf_graph(lf_graph) {}
};

static bool ignore_zone_bsocket(const bNodeSocket &bsocket)
{
  if (!bsocket.is_available()) {
    return true;
  }
  if (!bsocket.typeinfo->geometry_nodes_default_value) {
    /* These are typically extend sockets. */
    return true;
  }
  return false;
}

void initialize_zone_wrapper(const bNodeTreeZone &zone,
                             ZoneBuildInfo &zone_info,
                             const ZoneBodyFunction &body_fn,
                             const bool expose_all_reference_sets,
                             Vector<lf::Input> &r_inputs,
                             Vector<lf::Output> &r_outputs)
{
  for (const bNodeSocket *socket : zone.input_node()->input_sockets()) {
    if (ignore_zone_bsocket(*socket)) {
      continue;
    }
    zone_info.indices.inputs.main.append(r_inputs.append_and_get_index_as(
        socket->name, CPPType::get<SocketValueVariant>(), lf::ValueUsage::Maybe));
  }

  for (const bNodeLink *link : zone.border_links) {
    zone_info.indices.inputs.border_links.append(r_inputs.append_and_get_index_as(
        link->fromsock->name, CPPType::get<SocketValueVariant>(), lf::ValueUsage::Maybe));
  }

  for (const bNodeSocket *socket : zone.output_node()->output_sockets()) {
    if (ignore_zone_bsocket(*socket)) {
      continue;
    }
    zone_info.indices.inputs.output_usages.append(
        r_inputs.append_and_get_index_as("Usage", CPPType::get<bool>(), lf::ValueUsage::Maybe));
    zone_info.indices.outputs.main.append(
        r_outputs.append_and_get_index_as(socket->name, CPPType::get<SocketValueVariant>()));
  }

  for ([[maybe_unused]] const bNodeSocket *socket : zone.input_node()->input_sockets()) {
    if (ignore_zone_bsocket(*socket)) {
      continue;
    }
    zone_info.indices.outputs.input_usages.append(
        r_outputs.append_and_get_index_as("Usage", CPPType::get<bool>()));
  }

  for ([[maybe_unused]] const bNodeLink *link : zone.border_links) {
    zone_info.indices.outputs.border_link_usages.append(
        r_outputs.append_and_get_index_as("Border Link Usage", CPPType::get<bool>()));
  }

  /* Some zone types (e.g. the closure zone) do not expose all reference sets. */
  if (expose_all_reference_sets) {
    for (const auto item : body_fn.indices.inputs.reference_sets.items()) {
      zone_info.indices.inputs.reference_sets.add_new(
          item.key,
          r_inputs.append_and_get_index_as(
              "Reference Set", CPPType::get<GeometryNodesReferenceSet>(), lf::ValueUsage::Maybe));
    }
  }
}

std::string zone_wrapper_input_name(const ZoneBuildInfo &zone_info,
                                    const bNodeTreeZone &zone,
                                    const Span<lf::Input> inputs,
                                    const int lf_socket_i)
{
  if (zone_info.indices.inputs.output_usages.contains(lf_socket_i)) {
    const int output_usage_i = lf_socket_i - zone_info.indices.inputs.output_usages.first();
    int current_valid_i = 0;
    for (const bNodeSocket *bsocket : zone.output_node()->output_sockets()) {
      if (ignore_zone_bsocket(*bsocket)) {
        continue;
      }
      if (current_valid_i == output_usage_i) {
        return "Usage: " + StringRef(bsocket->name);
      }
      current_valid_i++;
    }
  }
  return inputs[lf_socket_i].debug_name;
}

std::string zone_wrapper_output_name(const ZoneBuildInfo &zone_info,
                                     const bNodeTreeZone &zone,
                                     const Span<lf::Output> outputs,
                                     const int lf_socket_i)
{
  if (zone_info.indices.outputs.input_usages.contains(lf_socket_i)) {
    const int input_usage_i = lf_socket_i - zone_info.indices.outputs.input_usages.first();
    int current_valid_i = 0;
    for (const bNodeSocket *bsocket : zone.input_node()->input_sockets()) {
      if (ignore_zone_bsocket(*bsocket)) {
        continue;
      }
      if (current_valid_i == input_usage_i) {
        return "Usage: " + StringRef(bsocket->name);
      }
      current_valid_i++;
    }
  }
  return outputs[lf_socket_i].debug_name;
}

/**
 * Logs intermediate values from the lazy-function graph evaluation into #NodesEvalLog based on
 * the mapping between the lazy-function graph and the corresponding #bNodeTree.
 */
class GeometryNodesLazyFunctionLogger : public lf::GraphExecutor::Logger {
 private:
  const GeometryNodesLazyFunctionGraphInfo &lf_graph_info_;

 public:
  GeometryNodesLazyFunctionLogger(const GeometryNodesLazyFunctionGraphInfo &lf_graph_info)
      : lf_graph_info_(lf_graph_info)
  {
  }

  LoggingEnabledState get_logging_enabled_state(const lf::Context &context) const override
  {
    auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    return LoggingEnabledState{user_data.verbose_log};
  }

  void log_socket_value(const lf::Socket &lf_socket,
                        const GPointer value,
                        const lf::Context &context) const override
  {
    auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    if (!user_data.verbose_log) {
      return;
    }
    auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(context.local_user_data);
    eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(user_data);
    if (tree_logger == nullptr) {
      return;
    }

    Span<const bNodeSocket *> bsockets = lf_graph_info_.mapping.bsockets_by_lf_socket_map.lookup(
        &lf_socket);
    if (bsockets.is_empty()) {
      return;
    }
    if (bsockets[0]->owner_node().is_group_input()) {
      /* Only log a group input once instead of for every group input node separately. */
      bsockets = bsockets.take_front(1);
    }

    for (const bNodeSocket *bsocket : bsockets) {
      /* Avoid logging to some sockets when the same value will also be logged to a linked socket.
       * This reduces the number of logged values without losing information. */
      if (bsocket->is_input() && bsocket->is_directly_linked()) {
        continue;
      }
      const bNode &bnode = bsocket->owner_node();
      if (bnode.is_reroute()) {
        continue;
      }
      tree_logger->log_value(bsocket->owner_node(), *bsocket, value);
    }
  }

  static inline Mutex dump_error_context_mutex;

  void dump_when_outputs_are_missing(const lf::FunctionNode &node,
                                     Span<const lf::OutputSocket *> missing_sockets,
                                     const lf::Context &context) const override
  {
    std::lock_guard lock{dump_error_context_mutex};

    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    BLI_assert(user_data != nullptr);
    user_data->compute_context->print_stack(std::cout, node.name());
    std::cout << "Missing outputs:\n";
    for (const lf::OutputSocket *socket : missing_sockets) {
      std::cout << "  " << socket->name() << "\n";
    }
  }

  void dump_when_input_is_set_twice(const lf::InputSocket &target_socket,
                                    const lf::OutputSocket &from_socket,
                                    const lf::Context &context) const override
  {
    std::lock_guard lock{dump_error_context_mutex};

    std::stringstream ss;
    ss << from_socket.node().name() << ":" << from_socket.name() << " -> "
       << target_socket.node().name() << ":" << target_socket.name();

    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    BLI_assert(user_data != nullptr);
    user_data->compute_context->print_stack(std::cout, ss.str());
  }

  void log_before_node_execute(const lf::FunctionNode &node,
                               const lf::Params & /*params*/,
                               const lf::Context &context) const override
  {
    /* Enable this to see the threads that invoked a node. */
    if constexpr (false) {
      this->add_thread_id_debug_message(node, context);
    }
  }

  void add_thread_id_debug_message(const lf::FunctionNode &node, const lf::Context &context) const
  {
    static std::atomic<int> thread_id_source = 0;
    static thread_local const int thread_id = thread_id_source.fetch_add(1);
    static thread_local const std::string thread_id_str = "Thread: " + std::to_string(thread_id);

    const auto &user_data = *static_cast<GeoNodesUserData *>(context.user_data);
    const auto &local_user_data = *static_cast<GeoNodesLocalUserData *>(context.local_user_data);
    eval_log::NodeTreeLogger *tree_logger = local_user_data.try_get_tree_logger(user_data);
    if (tree_logger == nullptr) {
      return;
    }

    /* Find corresponding node based on the socket mapping. */
    auto check_sockets = [&](const Span<const lf::Socket *> lf_sockets) {
      for (const lf::Socket *lf_socket : lf_sockets) {
        const Span<const bNodeSocket *> bsockets =
            lf_graph_info_.mapping.bsockets_by_lf_socket_map.lookup(lf_socket);
        if (!bsockets.is_empty()) {
          const bNodeSocket &bsocket = *bsockets[0];
          const bNode &bnode = bsocket.owner_node();
          tree_logger->debug_messages.append(*tree_logger->allocator,
                                             {bnode.identifier, thread_id_str});
          return true;
        }
      }
      return false;
    };

    if (check_sockets(node.inputs().cast<const lf::Socket *>())) {
      return;
    }
    check_sockets(node.outputs().cast<const lf::Socket *>());
  }
};

/**
 * Tells the lazy-function graph evaluator which nodes have side effects based on the current
 * context. For example, the same viewer node can have side effects in one context, but not in
 * another (depending on e.g. which tree path is currently viewed in the node editor).
 */
class GeometryNodesLazyFunctionSideEffectProvider : public lf::GraphExecutor::SideEffectProvider {
 private:
  Span<const lf::FunctionNode *> local_side_effect_nodes_;

 public:
  GeometryNodesLazyFunctionSideEffectProvider(
      Span<const lf::FunctionNode *> local_side_effect_nodes = {})
      : local_side_effect_nodes_(local_side_effect_nodes)
  {
  }

  Vector<const lf::FunctionNode *> get_nodes_with_side_effects(
      const lf::Context &context) const override
  {
    GeoNodesUserData *user_data = dynamic_cast<GeoNodesUserData *>(context.user_data);
    BLI_assert(user_data != nullptr);
    Vector<const lf::FunctionNode *> side_effect_nodes;
    /* Local side effects (Select/Edit Elements, unlinked Warning, …) must always run when the
     * group is evaluated — even if the caller did not supply a side-effect map. */
    side_effect_nodes.extend(local_side_effect_nodes_);
    const GeoNodesCallData &call_data = *user_data->call_data;
    if (call_data.side_effect_nodes) {
      const ComputeContextHash &context_hash = user_data->compute_context->hash();
      side_effect_nodes.extend(
          call_data.side_effect_nodes->nodes_by_context.lookup(context_hash));
    }
    return side_effect_nodes;
  }
};

/**
 * Utility class to build a lazy-function based on a geometry nodes tree.
 * This is mainly a separate class because it makes it easier to have variables that can be
 * accessed by many functions.
 */
struct GeometryNodesLazyFunctionBuilder {
 private:
  const bNodeTree &btree_;
  const ReferenceLifetimesInfo &reference_lifetimes_;
  ResourceScope &scope_;
  NodeMultiFunctions &node_multi_functions_;
  std::shared_ptr<GeometryNodesLazyFunctionGraphInfo> lf_graph_info_;
  GeometryNodeLazyFunctionGraphMapping *mapping_;
  const bke::DataTypeConversions *conversions_;

  /**
   * A #LazyFunctionForSimulationInputsUsage for each simulation zone.
   */
  Map<const bNode *, lf::Node *> simulation_inputs_usage_nodes_;

  const bNodeTreeZones *tree_zones_;
  MutableSpan<ZoneBuildInfo> zone_build_infos_;

  std::optional<BuildGraphParams> root_graph_build_params_;

  /**
   * The inputs sockets in the graph. Multiple group input nodes are combined into one in the
   * lazy-function graph.
   */
  Vector<lf::GraphInputSocket *> group_input_sockets_;
  /**
   * Interface output sockets that correspond to the active group output node. If there is no such
   * node, defaulted fallback outputs are created.
   */
  Vector<lf::GraphOutputSocket *> standard_group_output_sockets_;
  /**
   * Interface boolean sockets that have to be passed in from the outside and indicate whether a
   * specific output will be used.
   */
  Vector<lf::GraphInputSocket *> group_output_used_sockets_;
  /**
   * Interface boolean sockets that can be used as group output that indicate whether a specific
   * input will be used (this may depend on the used outputs as well as other inputs).
   */
  Vector<lf::GraphOutputSocket *> group_input_usage_sockets_;
  /**
   * If the node group propagates attributes from an input to the output, it has to know
   * which attributes should be propagated and which can be removed (for optimization purposes).
   */
  Map<int, lf::GraphInputSocket *> reference_set_by_output_;

  friend class UsedSocketVisualizeOptions;

 public:
  GeometryNodesLazyFunctionBuilder(
      std::shared_ptr<GeometryNodesLazyFunctionGraphInfo> &lf_graph_info)
      : btree_(*lf_graph_info->tree),
        reference_lifetimes_(*lf_graph_info->tree->runtime->reference_lifetimes_info),
        scope_(lf_graph_info->scope),
        node_multi_functions_(
            lf_graph_info->scope.construct<NodeMultiFunctions>(btree_, lf_graph_info->tree)),
        lf_graph_info_(lf_graph_info)
  {
  }

  void build()
  {
    btree_.ensure_topology_cache();
    btree_.ensure_interface_cache();

    mapping_ = &lf_graph_info_->mapping;
    conversions_ = &bke::get_implicit_type_conversions();
    tree_zones_ = btree_.zones();

    this->initialize_mapping_arrays();
    this->build_zone_functions();
    this->build_root_graph();
    this->build_geometry_nodes_group_function();
  }

 private:
  void initialize_mapping_arrays()
  {
    mapping_->lf_input_index_for_output_bsocket_usage.reinitialize(
        btree_.all_output_sockets().size());
    mapping_->lf_input_index_for_output_bsocket_usage.fill(-1);
    mapping_->lf_input_index_for_reference_set_for_output.reinitialize(
        btree_.all_output_sockets().size());
    mapping_->lf_input_index_for_reference_set_for_output.fill(-1);
    mapping_->lf_index_by_bsocket.reinitialize(btree_.all_sockets().size());
    mapping_->lf_index_by_bsocket.fill(-1);
  }

  /**
   * Builds lazy-functions for all zones in the node tree.
   */
  void build_zone_functions()
  {
    zone_build_infos_ = scope_.construct<Array<ZoneBuildInfo>>(tree_zones_->zones.size());

    const Array<int> zone_build_order = this->compute_zone_build_order();

    for (const int zone_i : zone_build_order) {
      const bNodeTreeZone &zone = *tree_zones_->zones[zone_i];
      switch (zone.output_node()->type_legacy) {
        case GEO_NODE_SIMULATION_OUTPUT: {
          this->build_simulation_zone_function(zone);
          break;
        }
        case GEO_NODE_REPEAT_OUTPUT: {
          this->build_repeat_zone_function(zone);
          break;
        }
        case GEO_NODE_FOREACH_GEOMETRY_ELEMENT_OUTPUT:
          this->build_foreach_geometry_element_zone_function(zone);
          break;
        case NODE_CLOSURE_OUTPUT:
          this->build_closure_zone_function(zone);
          break;
        default: {
          BLI_assert_unreachable();
          break;
        }
      }
    }
  }

  Array<int> compute_zone_build_order()
  {
    /* Build nested zones first. */
    Array<int> zone_build_order(tree_zones_->zones.size());
    array_utils::fill_index_range<int>(zone_build_order);
    std::ranges::sort(zone_build_order, [&](const int zone_a, const int zone_b) {
      return tree_zones_->zones[zone_a]->depth > tree_zones_->zones[zone_b]->depth;
    });
    return zone_build_order;
  }

  /**
   * Builds a lazy-function for a simulation zone.
   * Internally, the generated lazy-function is just another graph.
   */
  void build_simulation_zone_function(const bNodeTreeZone &zone)
  {
    const int zone_i = zone.index;
    ZoneBuildInfo &zone_info = zone_build_infos_[zone_i];
    lf::Graph &lf_graph = scope_.construct<lf::Graph>("Simulation Zone");
    const auto &sim_output_storage = *static_cast<const NodeGeometrySimulationOutput *>(
        zone.output_node()->storage);

    Vector<lf::GraphInputSocket *> lf_zone_inputs;
    Vector<lf::GraphOutputSocket *> lf_zone_outputs;

    if (zone.input_node() != nullptr) {
      for (const bNodeSocket *bsocket : zone.input_node()->input_sockets().drop_back(1)) {
        zone_info.indices.inputs.main.append(lf_zone_inputs.append_and_get_index(
            &lf_graph.add_input(CPPType::get<SocketValueVariant>(), bsocket->name)));
        zone_info.indices.outputs.input_usages.append(lf_zone_outputs.append_and_get_index(
            &lf_graph.add_output(CPPType::get<bool>(), "Usage: " + StringRef(bsocket->name))));
      }
    }

    this->build_zone_border_links_inputs(
        zone, lf_graph, lf_zone_inputs, zone_info.indices.inputs.border_links);
    this->build_zone_border_link_input_usages(
        zone, lf_graph, lf_zone_outputs, zone_info.indices.outputs.border_link_usages);

    for (const bNodeSocket *bsocket : zone.output_node()->output_sockets().drop_back(1)) {
      zone_info.indices.outputs.main.append(lf_zone_outputs.append_and_get_index(
          &lf_graph.add_output(CPPType::get<SocketValueVariant>(), bsocket->name)));
      zone_info.indices.inputs.output_usages.append(lf_zone_inputs.append_and_get_index(
          &lf_graph.add_input(CPPType::get<bool>(), "Usage: " + StringRef(bsocket->name))));
    }

    lf::Node &lf_simulation_usage_node = [&]() -> lf::Node & {
      auto &lazy_function = scope_.construct<LazyFunctionForSimulationInputsUsage>(
          *zone.output_node());
      lf::Node &lf_node = lf_graph.add_function(lazy_function);

      for (const int i : zone_info.indices.outputs.input_usages) {
        lf_graph.add_link(lf_node.output(0), *lf_zone_outputs[i]);
      }

      return lf_node;
    }();

    BuildGraphParams graph_params{lf_graph};

    lf::FunctionNode *lf_simulation_input = nullptr;
    if (zone.input_node()) {
      lf_simulation_input = this->insert_simulation_input_node(
          btree_, *zone.input_node(), graph_params);
    }
    lf::FunctionNode &lf_simulation_output = this->insert_simulation_output_node(
        *zone.output_node(), graph_params);

    for (const bNodeSocket *bsocket : zone.output_node()->input_sockets().drop_back(1)) {
      graph_params.usage_by_bsocket.add(bsocket, &lf_simulation_usage_node.output(1));
    }

    /* Link simulation input node directly to simulation output node for skip behavior. */
    for (const int i : IndexRange(sim_output_storage.items_num)) {
      lf::InputSocket &lf_to = lf_simulation_output.input(i + 1);
      if (lf_simulation_input) {
        lf::OutputSocket &lf_from = lf_simulation_input->output(i + 1);
        lf_graph.add_link(lf_from, lf_to);
      }
      else {
        const bNodeSocket &bsocket = zone.output_node()->input_socket(i + 1);
        lf_to.set_default_value(bsocket.typeinfo->geometry_nodes_default_value);
      }
    }

    this->insert_nodes_and_zones(zone.child_nodes(), zone.child_zones, graph_params);
    this->link_named_portals(graph_params);

    if (zone.input_node()) {
      this->build_output_socket_usages(*zone.input_node(), graph_params);
    }
    for (const auto item : graph_params.lf_output_by_bsocket.items()) {
      this->insert_links_from_socket(*item.key, *item.value, graph_params);
    }

    this->link_border_link_inputs_and_usages(zone,
                                             lf_zone_inputs,
                                             zone_info.indices.inputs.border_links,
                                             lf_zone_outputs,
                                             zone_info.indices.outputs.border_link_usages,
                                             graph_params);

    for (const int i : zone_info.indices.inputs.main) {
      lf_graph.add_link(*lf_zone_inputs[i], lf_simulation_input->input(i));
    }

    for (const int i : zone_info.indices.outputs.main.index_range()) {
      lf_graph.add_link(lf_simulation_output.output(i),
                        *lf_zone_outputs[zone_info.indices.outputs.main[i]]);
    }

    this->add_default_inputs(graph_params);

    Map<ReferenceSetIndex, lf::OutputSocket *> lf_reference_sets;
    this->build_reference_set_for_zone(graph_params, lf_reference_sets);
    for (const auto item : lf_reference_sets.items()) {
      lf::OutputSocket &lf_attribute_set_socket = *item.value;
      if (lf_attribute_set_socket.node().is_interface()) {
        zone_info.indices.inputs.reference_sets.add_new(
            item.key, lf_zone_inputs.append_and_get_index(&lf_attribute_set_socket));
      }
    }
    this->link_reference_sets(graph_params, lf_reference_sets);
    this->fix_link_cycles(lf_graph, graph_params.socket_usage_inputs);

    lf_graph.update_node_indices();

    auto &logger = scope_.construct<GeometryNodesLazyFunctionLogger>(*lf_graph_info_);
    auto &side_effect_provider = scope_.construct<GeometryNodesLazyFunctionSideEffectProvider>();

    const auto &lf_graph_fn = scope_.construct<lf::GraphExecutor>(lf_graph,
                                                                  lf_zone_inputs.as_span(),
                                                                  lf_zone_outputs.as_span(),
                                                                  &logger,
                                                                  &side_effect_provider,
                                                                  nullptr);
    const auto &zone_function = scope_.construct<LazyFunctionForSimulationZone>(
        *zone.output_node(), lf_graph_fn);
    zone_info.lazy_function = &zone_function;

    lf_graph_info_->debug_zone_body_graphs.add(zone.output_node()->identifier, &lf_graph);
    // std::cout << "\n\n" << lf_graph.to_dot() << "\n\n";
  }

  /**
   * Builds a #LazyFunction for a repeat zone.
   */
  void build_repeat_zone_function(const bNodeTreeZone &zone)
  {
    ZoneBuildInfo &zone_info = zone_build_infos_[zone.index];
    /* Build a function for the loop body. */
    ZoneBodyFunction &body_fn = this->build_zone_body_function(
        zone, "Repeat Body", &scope_.construct<GeometryNodesLazyFunctionSideEffectProvider>());
    /* Wrap the loop body by another function that implements the repeat behavior. */
    auto &zone_fn = build_repeat_zone_lazy_function(scope_, btree_, zone, zone_info, body_fn);
    zone_info.lazy_function = &zone_fn;
  }

  void build_foreach_geometry_element_zone_function(const bNodeTreeZone &zone)
  {
    ZoneBuildInfo &zone_info = zone_build_infos_[zone.index];
    /* Build a function for the loop body. */
    ZoneBodyFunction &body_fn = this->build_zone_body_function(
        zone, "Foreach Body", &scope_.construct<GeometryNodesLazyFunctionSideEffectProvider>());
    /* Wrap the loop body in another function that implements the foreach behavior. */
    auto &zone_fn = build_foreach_geometry_element_zone_lazy_function(
        scope_, btree_, zone, zone_info, body_fn);
    zone_info.lazy_function = &zone_fn;
  }

  void build_closure_zone_function(const bNodeTreeZone &zone)
  {
    ZoneBuildInfo &zone_info = zone_build_infos_[zone.index];
    /* Build a function for the closure body. */
    ZoneBodyFunction &body_fn = this->build_zone_body_function(
        zone, "Closure Body", &scope_.construct<GeometryNodesLazyFunctionSideEffectProvider>());
    auto &zone_fn = build_closure_zone_lazy_function(
        scope_, btree_, zone, zone_info, body_fn, lf_graph_info_);
    zone_info.lazy_function = &zone_fn;
  }

  /**
   * Build a lazy-function for the "body" of a zone, i.e. for all the nodes within the zone.
   */
  ZoneBodyFunction &build_zone_body_function(
      const bNodeTreeZone &zone,
      const StringRef name,
      const lf::GraphExecutorSideEffectProvider *side_effect_provider)
  {
    lf::Graph &lf_body_graph = scope_.construct<lf::Graph>(name);

    BuildGraphParams graph_params{lf_body_graph};

    Vector<lf::GraphInputSocket *> lf_body_inputs;
    Vector<lf::GraphOutputSocket *> lf_body_outputs;
    ZoneBodyFunction &body_fn = scope_.construct<ZoneBodyFunction>();

    for (const bNodeSocket *bsocket : zone.input_node()->output_sockets()) {
      if (ignore_zone_bsocket(*bsocket)) {
        continue;
      }
      lf::GraphInputSocket &lf_input = lf_body_graph.add_input(CPPType::get<SocketValueVariant>(),
                                                               bsocket->name);
      lf::GraphOutputSocket &lf_input_usage = lf_body_graph.add_output(
          CPPType::get<bool>(), "Usage: " + StringRef(bsocket->name));
      body_fn.indices.inputs.main.append(lf_body_inputs.append_and_get_index(&lf_input));
      body_fn.indices.outputs.input_usages.append(
          lf_body_outputs.append_and_get_index(&lf_input_usage));
      graph_params.lf_output_by_bsocket.add_new(bsocket, &lf_input);
    }

    this->build_zone_border_links_inputs(
        zone, lf_body_graph, lf_body_inputs, body_fn.indices.inputs.border_links);
    this->build_zone_border_link_input_usages(
        zone, lf_body_graph, lf_body_outputs, body_fn.indices.outputs.border_link_usages);

    for (const bNodeSocket *bsocket : zone.output_node()->input_sockets()) {
      if (ignore_zone_bsocket(*bsocket)) {
        continue;
      }
      lf::GraphOutputSocket &lf_output = lf_body_graph.add_output(
          CPPType::get<SocketValueVariant>(), bsocket->name);
      lf::GraphInputSocket &lf_output_usage = lf_body_graph.add_input(
          CPPType::get<bool>(), "Usage: " + StringRef(bsocket->name));
      graph_params.lf_inputs_by_bsocket.add(bsocket, &lf_output);
      graph_params.usage_by_bsocket.add(bsocket, &lf_output_usage);
      body_fn.indices.outputs.main.append(lf_body_outputs.append_and_get_index(&lf_output));
      body_fn.indices.inputs.output_usages.append(
          lf_body_inputs.append_and_get_index(&lf_output_usage));
    }

    this->insert_nodes_and_zones(zone.child_nodes(), zone.child_zones, graph_params);
    this->link_named_portals(graph_params);

    this->build_output_socket_usages(*zone.input_node(), graph_params);

    {
      int valid_socket_i = 0;
      for (const bNodeSocket *bsocket : zone.input_node()->output_sockets()) {
        if (ignore_zone_bsocket(*bsocket)) {
          continue;
        }
        lf::OutputSocket *lf_usage = graph_params.usage_by_bsocket.lookup_default(bsocket,
                                                                                  nullptr);
        lf::GraphOutputSocket &lf_usage_output =
            *lf_body_outputs[body_fn.indices.outputs.input_usages[valid_socket_i]];
        if (lf_usage) {
          lf_body_graph.add_link(*lf_usage, lf_usage_output);
        }
        else {
          static const bool static_false = false;
          lf_usage_output.set_default_value(&static_false);
        }
        valid_socket_i++;
      }
    }

    for (const auto item : graph_params.lf_output_by_bsocket.items()) {
      this->insert_links_from_socket(*item.key, *item.value, graph_params);
    }

    this->link_border_link_inputs_and_usages(zone,
                                             lf_body_inputs,
                                             body_fn.indices.inputs.border_links,
                                             lf_body_outputs,
                                             body_fn.indices.outputs.border_link_usages,
                                             graph_params);

    this->add_default_inputs(graph_params);

    Map<int, lf::OutputSocket *> lf_reference_sets;
    this->build_reference_set_for_zone(graph_params, lf_reference_sets);
    for (const auto item : lf_reference_sets.items()) {
      lf::OutputSocket &lf_attribute_set_socket = *item.value;
      if (lf_attribute_set_socket.node().is_interface()) {
        body_fn.indices.inputs.reference_sets.add_new(
            item.key, lf_body_inputs.append_and_get_index(&lf_attribute_set_socket));
      }
    }
    this->link_reference_sets(graph_params, lf_reference_sets);
    this->fix_link_cycles(lf_body_graph, graph_params.socket_usage_inputs);

    lf_body_graph.update_node_indices();

    auto &logger = scope_.construct<GeometryNodesLazyFunctionLogger>(*lf_graph_info_);

    body_fn.function = &scope_.construct<lf::GraphExecutor>(lf_body_graph,
                                                            lf_body_inputs.as_span(),
                                                            lf_body_outputs.as_span(),
                                                            &logger,
                                                            side_effect_provider,
                                                            nullptr);

    lf_graph_info_->debug_zone_body_graphs.add(zone.output_node()->identifier, &lf_body_graph);

    // std::cout << "\n\n" << lf_body_graph.to_dot() << "\n\n";

    return body_fn;
  }

  void build_zone_border_links_inputs(const bNodeTreeZone &zone,
                                      lf::Graph &lf_graph,
                                      Vector<lf::GraphInputSocket *> &r_lf_graph_inputs,
                                      Vector<int> &r_indices)
  {
    for (const bNodeLink *border_link : zone.border_links) {
      r_indices.append(r_lf_graph_inputs.append_and_get_index(
          &lf_graph.add_input(CPPType::get<SocketValueVariant>(),
                              StringRef("Link from ") + border_link->fromsock->name)));
    }
  }

  void build_zone_border_link_input_usages(const bNodeTreeZone &zone,
                                           lf::Graph &lf_graph,
                                           Vector<lf::GraphOutputSocket *> &r_lf_graph_outputs,
                                           Vector<int> &r_indices)
  {
    for (const bNodeLink *border_link : zone.border_links) {
      r_indices.append(r_lf_graph_outputs.append_and_get_index(&lf_graph.add_output(
          CPPType::get<bool>(), StringRef("Usage: Link from ") + border_link->fromsock->name)));
    }
  }

  void build_reference_set_for_zone(BuildGraphParams &graph_params,
                                    Map<ReferenceSetIndex, lf::OutputSocket *> &lf_reference_sets)
  {
    const Vector<ReferenceSetIndex> all_required_reference_sets =
        this->find_all_required_reference_sets(graph_params.lf_reference_set_input_by_output,
                                               graph_params.lf_reference_set_inputs);

    auto add_reference_set_zone_input = [&](const ReferenceSetIndex reference_set_i) {
      lf::GraphInputSocket &lf_graph_input = graph_params.lf_graph.add_input(
          CPPType::get<GeometryNodesReferenceSet>(), "Reference Set");
      lf_reference_sets.add(reference_set_i, &lf_graph_input);
    };

    VectorSet<ReferenceSetIndex> input_reference_sets;
    for (const ReferenceSetIndex reference_set_i : all_required_reference_sets) {
      const ReferenceSetInfo &reference_set = reference_lifetimes_.reference_sets[reference_set_i];
      switch (reference_set.type) {
        case ReferenceSetType::GroupOutputData:
        case ReferenceSetType::GroupInputReferenceSet: {
          add_reference_set_zone_input(reference_set_i);
          break;
        }
        case ReferenceSetType::LocalReferenceSet:
        case ReferenceSetType::ClosureOutputData:
        case ReferenceSetType::ClosureInputReferenceSet: {
          const bNodeSocket &bsocket = *reference_set.socket;
          if (lf::OutputSocket *lf_socket = graph_params.lf_output_by_bsocket.lookup_default(
                  &bsocket, nullptr))
          {
            lf::OutputSocket *lf_usage_socket = graph_params.usage_by_bsocket.lookup_default(
                &bsocket, nullptr);
            /* Values that enter a closure are not described by the state of a node. */
            const std::optional<OutputCacheReferenceSource> cache_source =
                reference_set.type == ReferenceSetType::LocalReferenceSet ?
                    std::make_optional(this->reference_source_for_socket(bsocket)) :
                    std::nullopt;
            lf::OutputSocket &lf_reference_set_socket = this->get_extracted_reference_set(
                *lf_socket, lf_usage_socket, graph_params, cache_source);
            lf_reference_sets.add(reference_set_i, &lf_reference_set_socket);
          }
          else {
            /* The reference was not created in the zone, so it needs to come from the input. */
            add_reference_set_zone_input(reference_set_i);
          }
          break;
        }
      }
    }
  }

  /**
   * Build the graph that contains all nodes that are not contained in any zone. This graph is
   * called when this geometry nodes node group is evaluated.
   */
  void build_root_graph()
  {
    lf::Graph &lf_graph = lf_graph_info_->graph;

    this->build_main_group_inputs(lf_graph);
    if (btree_.group_output_node() == nullptr) {
      this->build_fallback_group_outputs(lf_graph);
    }

    for (const bNodeTreeInterfaceSocket *interface_input : btree_.interface_inputs()) {
      lf::GraphOutputSocket &lf_socket = lf_graph.add_output(
          CPPType::get<bool>(), StringRef("Usage: ") + interface_input->name());
      group_input_usage_sockets_.append(&lf_socket);
    }

    Vector<lf::GraphInputSocket *> lf_output_usages;
    for (const bNodeTreeInterfaceSocket *interface_output : btree_.interface_outputs()) {
      lf::GraphInputSocket &lf_socket = lf_graph.add_input(
          CPPType::get<bool>(), StringRef("Usage: ") + interface_output->name());
      group_output_used_sockets_.append(&lf_socket);
      lf_output_usages.append(&lf_socket);
    }

    BuildGraphParams &graph_params = root_graph_build_params_.emplace(lf_graph);
    if (const bNode *group_output_bnode = btree_.group_output_node()) {
      for (const bNodeSocket *bsocket : group_output_bnode->input_sockets().drop_back(1)) {
        graph_params.usage_by_bsocket.add(bsocket, lf_output_usages[bsocket->index()]);
      }
    }

    this->insert_nodes_and_zones(
        tree_zones_->nodes_outside_zones(), tree_zones_->root_zones, graph_params);
    this->link_named_portals(graph_params);
    this->apply_set_group_input_defaults(graph_params);

    for (const auto item : graph_params.lf_output_by_bsocket.items()) {
      this->insert_links_from_socket(*item.key, *item.value, graph_params);
    }
    this->build_group_input_usages(graph_params);
    this->add_default_inputs(graph_params);

    this->build_root_reference_set_inputs(lf_graph);

    Map<ReferenceSetIndex, lf::OutputSocket *> lf_reference_sets;
    this->build_reference_sets_outside_of_zones(graph_params, lf_reference_sets);
    this->link_reference_sets(graph_params, lf_reference_sets);

    this->fix_link_cycles(lf_graph, graph_params.socket_usage_inputs);

    // std::cout << "\n\n" << lf_graph.to_dot() << "\n\n";

    lf_graph.update_node_indices();
    lf_graph_info_->num_inline_nodes_approximate += lf_graph.nodes().size();
  }

  /**
   * Build a lazy-function from the generated graph. This is then the lazy-function that must be
   * executed by others to run a geometry node group.
   */
  void build_geometry_nodes_group_function()
  {
    GeometryNodesGroupFunction &function = lf_graph_info_->function;

    Vector<const lf::GraphInputSocket *> lf_graph_inputs;
    Vector<const lf::GraphOutputSocket *> lf_graph_outputs;

    lf_graph_inputs.extend(group_input_sockets_);
    function.inputs.main = lf_graph_inputs.index_range().take_back(group_input_sockets_.size());

    lf_graph_inputs.extend(group_output_used_sockets_);
    function.inputs.output_usages = lf_graph_inputs.index_range().take_back(
        group_output_used_sockets_.size());

    for (auto [output_index, lf_socket] : reference_set_by_output_.items()) {
      lf_graph_inputs.append(lf_socket);
      function.inputs.references_to_propagate.geometry_outputs.append(output_index);
    }
    function.inputs.references_to_propagate.range = lf_graph_inputs.index_range().take_back(
        reference_set_by_output_.size());

    lf_graph_outputs.extend(standard_group_output_sockets_);
    function.outputs.main = lf_graph_outputs.index_range().take_back(
        standard_group_output_sockets_.size());

    lf_graph_outputs.extend(group_input_usage_sockets_);
    function.outputs.input_usages = lf_graph_outputs.index_range().take_back(
        group_input_usage_sockets_.size());

    Vector<const lf::FunctionNode *> &local_side_effect_nodes =
        scope_.construct<Vector<const lf::FunctionNode *>>();
    for (const bNode *bnode : btree_.nodes_by_type("GeometryNodeWarning"_ustr)) {
      if (bnode->output_socket(0).is_directly_linked()) {
        /* The warning node is not a side-effect node. Instead, the user explicitly used the output
         * socket to specify when the warning node should be used. */
        continue;
      }
      if (tree_zones_->get_zone_by_node(bnode->identifier)) {
        /* "Global" warning nodes that are evaluated whenever the node group is evaluated must not
         * be in a zone. */
        continue;
      }
      /* Add warning node as side-effect node so that it is always evaluated if the node group is
       * evaluated. */
      const lf::Socket *lf_socket = root_graph_build_params_->lf_inputs_by_bsocket.lookup(
          &bnode->input_socket(0))[0];
      const lf::FunctionNode &lf_node = static_cast<const lf::FunctionNode &>(lf_socket->node());
      local_side_effect_nodes.append(&lf_node);
    }
    /* Select/Edit Elements: always evaluate outside zones so Enter can read cached Geometry input
     * even when the node is not linked to Group Output (lazy evaluation would otherwise skip it). */
    for (const bNode *bnode : btree_.nodes_by_type("GeometryNodeSelectElements"_ustr)) {
      if (tree_zones_->get_zone_by_node(bnode->identifier)) {
        continue;
      }
      const Span<lf::InputSocket *> lf_inputs =
          root_graph_build_params_->lf_inputs_by_bsocket.lookup(&bnode->input_socket(0));
      if (lf_inputs.is_empty()) {
        continue;
      }
      const lf::FunctionNode &lf_node = static_cast<const lf::FunctionNode &>(lf_inputs[0]->node());
      local_side_effect_nodes.append(&lf_node);
    }
    for (const bNode *bnode : btree_.nodes_by_type("GeometryNodeEditElements"_ustr)) {
      if (tree_zones_->get_zone_by_node(bnode->identifier)) {
        continue;
      }
      const Span<lf::InputSocket *> lf_inputs =
          root_graph_build_params_->lf_inputs_by_bsocket.lookup(&bnode->input_socket(0));
      if (lf_inputs.is_empty()) {
        continue;
      }
      const lf::FunctionNode &lf_node = static_cast<const lf::FunctionNode &>(lf_inputs[0]->node());
      local_side_effect_nodes.append(&lf_node);
    }
    /* The modal nodes have to be evaluated whenever the node group is evaluated, because they
     * control whether the tool keeps running. Their outputs are often unused. */
    auto add_modal_side_effect_nodes = [&](const Span<const bNode *> bnodes) {
      for (const bNode *bnode : bnodes) {
        if (bnode->is_muted()) {
          /* A muted node should not keep the tool running. */
          continue;
        }
        if (tree_zones_->get_zone_by_node(bnode->identifier)) {
          /* Modal nodes in zones are not supported yet, because zones build their own graph
           * executor which does not know about these side-effect nodes. */
          continue;
        }
        const Span<lf::InputSocket *> lf_sockets =
            root_graph_build_params_->lf_inputs_by_bsocket.lookup(&bnode->input_socket(0));
        if (lf_sockets.is_empty()) {
          continue;
        }
        const lf::FunctionNode &lf_node = static_cast<const lf::FunctionNode &>(
            lf_sockets[0]->node());
        local_side_effect_nodes.append(&lf_node);
      }
    };
    add_modal_side_effect_nodes(btree_.nodes_by_type("GeometryNodeModalTimer"_ustr));
    add_modal_side_effect_nodes(btree_.nodes_by_type("GeometryNodeModalEvent"_ustr));

    function.function = &scope_.construct<lf::GraphExecutor>(
        lf_graph_info_->graph,
        std::move(lf_graph_inputs),
        std::move(lf_graph_outputs),
        &scope_.construct<GeometryNodesLazyFunctionLogger>(*lf_graph_info_),
        &scope_.construct<GeometryNodesLazyFunctionSideEffectProvider>(local_side_effect_nodes),
        nullptr);
  }

  void build_reference_sets_outside_of_zones(
      BuildGraphParams &graph_params,
      Map<ReferenceSetIndex, lf::OutputSocket *> &lf_reference_sets)
  {
    const Vector<ReferenceSetIndex> all_required_reference_sets =
        this->find_all_required_reference_sets(graph_params.lf_reference_set_input_by_output,
                                               graph_params.lf_reference_set_inputs);
    for (const ReferenceSetIndex reference_set_i : all_required_reference_sets) {
      const ReferenceSetInfo &reference_set = reference_lifetimes_.reference_sets[reference_set_i];
      switch (reference_set.type) {
        case ReferenceSetType::LocalReferenceSet: {
          const bNodeSocket &bsocket = *reference_set.socket;
          lf::OutputSocket &lf_socket = *graph_params.lf_output_by_bsocket.lookup(&bsocket);
          lf::OutputSocket *lf_usage_socket = graph_params.usage_by_bsocket.lookup_default(
              &bsocket, nullptr);
          lf::OutputSocket &lf_reference_set_socket = this->get_extracted_reference_set(
              lf_socket, lf_usage_socket, graph_params, this->reference_source_for_socket(bsocket));
          lf_reference_sets.add_new(reference_set_i, &lf_reference_set_socket);
          break;
        }
        case ReferenceSetType::GroupInputReferenceSet: {
          const int group_input_i = reference_set.index;
          lf::GraphInputSocket &lf_socket = *group_input_sockets_[group_input_i];
          lf::OutputSocket *lf_usage_socket = group_input_usage_sockets_[group_input_i]->origin();
          /* A recursive call gets its inputs from nodes of this same tree, which the token of
           * the outermost caller does not describe. */
          std::optional<OutputCacheReferenceSource> cache_source;
          if ((btree_.flag & NTREE_GEOMETRY_RECURSIVE) == 0) {
            cache_source = OutputCacheReferenceSource{&btree_, nullptr, nullptr, group_input_i};
          }
          lf::OutputSocket &lf_reference_set_socket = this->get_extracted_reference_set(
              lf_socket, lf_usage_socket, graph_params, cache_source);
          lf_reference_sets.add_new(reference_set_i, &lf_reference_set_socket);
          break;
        }
        case ReferenceSetType::GroupOutputData: {
          const int group_output_i = reference_set.index;
          lf::GraphInputSocket *lf_reference_set_socket = reference_set_by_output_.lookup(
              group_output_i);
          lf_reference_sets.add_new(reference_set_i, lf_reference_set_socket);
          break;
        }
        case ReferenceSetType::ClosureOutputData:
        case ReferenceSetType::ClosureInputReferenceSet: {
          /* These reference sets are not used outside of zones. */
          BLI_assert_unreachable();
          break;
        }
      }
    }
  }

  Vector<ReferenceSetIndex> find_all_required_reference_sets(
      const Map<const bNodeSocket *, lf::InputSocket *> &lf_reference_set_input_by_output,
      const MultiValueMap<ReferenceSetIndex, lf::InputSocket *> &lf_reference_set_inputs)
  {
    BitVector<> all_required_reference_sets(reference_lifetimes_.reference_sets.size(), false);
    for (const bNodeSocket *bsocket : lf_reference_set_input_by_output.keys()) {
      all_required_reference_sets |=
          reference_lifetimes_.required_data_by_socket[bsocket->index_in_tree()];
    }
    for (const ReferenceSetIndex reference_set_i : lf_reference_set_inputs.keys()) {
      all_required_reference_sets[reference_set_i].set();
    }
    Vector<ReferenceSetIndex> indices;
    bits::foreach_1_index(all_required_reference_sets,
                          [&](const int index) { indices.append(index); });
    return indices;
  }

  void link_reference_sets(BuildGraphParams &graph_params,
                           const Map<ReferenceSetIndex, lf::OutputSocket *> &lf_reference_sets)
  {
    JoinReferenceSetsCache join_reference_sets_cache;
    /* Pass reference sets to nodes so that they know which attributes to propagate. */
    for (const auto &item : graph_params.lf_reference_set_input_by_output.items()) {
      const bNodeSocket &output_bsocket = *item.key;
      lf::InputSocket &lf_reference_set_input = *item.value;

      Vector<lf::OutputSocket *> lf_reference_sets_to_join;
      const BoundedBitSpan required_reference_sets =
          reference_lifetimes_.required_data_by_socket[output_bsocket.index_in_tree()];
      bits::foreach_1_index(required_reference_sets, [&](const ReferenceSetIndex reference_set_i) {
        const ReferenceSetInfo &reference_set =
            reference_lifetimes_.reference_sets[reference_set_i];
        if (reference_set.type == ReferenceSetType::LocalReferenceSet) {
          if (&reference_set.socket->owner_node() == &output_bsocket.owner_node()) {
            /* This reference is created in the current node, so it should not be an input. */
            return;
          }
        }
        lf_reference_sets_to_join.append(lf_reference_sets.lookup(reference_set_i));
      });

      if (lf::OutputSocket *lf_joined_reference_set = this->join_reference_sets(
              lf_reference_sets_to_join,
              join_reference_sets_cache,
              graph_params.lf_graph,
              graph_params.socket_usage_inputs))
      {
        graph_params.lf_graph.add_link(*lf_joined_reference_set, lf_reference_set_input);
      }
      else {
        static const GeometryNodesReferenceSet empty_reference_set;
        lf_reference_set_input.set_default_value(&empty_reference_set);
      }
    }

    /* Pass reference sets to e.g. sub-zones. */
    for (const auto &item : graph_params.lf_reference_set_inputs.items()) {
      const ReferenceSetIndex reference_set_i = item.key;
      lf::OutputSocket &lf_reference_set = *lf_reference_sets.lookup(reference_set_i);
      for (lf::InputSocket *lf_reference_set_input : item.value) {
        graph_params.lf_graph.add_link(lf_reference_set, *lf_reference_set_input);
      }
    }
  }

  void insert_nodes_and_zones(const Span<const bNode *> bnodes,
                              const Span<const bNodeTreeZone *> zones,
                              BuildGraphParams &graph_params)
  {
    Vector<const bNode *> nodes_to_insert = bnodes;
    Map<const bNode *, const bNodeTreeZone *> zone_by_output;
    for (const bNodeTreeZone *zone : zones) {
      nodes_to_insert.append(zone->output_node());
      zone_by_output.add(zone->output_node(), zone);
    }
    /* Insert nodes from right to left so that usage sockets can be build in the same pass. */
    std::ranges::sort(nodes_to_insert, [](const bNode *a, const bNode *b) {
      return a->runtime->toposort_right_to_left_index < b->runtime->toposort_right_to_left_index;
    });

    for (const bNode *bnode : nodes_to_insert) {
      this->build_output_socket_usages(*bnode, graph_params);
      if (const bNodeTreeZone *zone = zone_by_output.lookup_default(bnode, nullptr)) {
        this->insert_child_zone_node(*zone, graph_params);
      }
      else {
        this->insert_node_in_graph(*bnode, graph_params);
      }
    }
  }

  void link_border_link_inputs_and_usages(const bNodeTreeZone &zone,
                                          const Span<lf::GraphInputSocket *> lf_inputs,
                                          const Span<int> lf_border_link_input_indices,
                                          const Span<lf::GraphOutputSocket *> lf_usages,
                                          const Span<int> lf_border_link_usage_indices,
                                          BuildGraphParams &graph_params)
  {
    lf::Graph &lf_graph = graph_params.lf_graph;
    for (const int border_link_i : zone.border_links.index_range()) {
      const bNodeLink &border_link = *zone.border_links[border_link_i];
      lf::GraphInputSocket &lf_from = *lf_inputs[lf_border_link_input_indices[border_link_i]];
      const Vector<lf::InputSocket *> lf_link_targets = this->find_link_targets(border_link,
                                                                                graph_params);
      for (lf::InputSocket *lf_to : lf_link_targets) {
        lf_graph.add_link(lf_from, *lf_to);
      }
      lf::GraphOutputSocket &lf_usage_output =
          *lf_usages[lf_border_link_usage_indices[border_link_i]];
      if (lf::OutputSocket *lf_usage = graph_params.usage_by_bsocket.lookup_default(
              border_link.tosock, nullptr))
      {
        lf_graph.add_link(*lf_usage, lf_usage_output);
      }
      else {
        static const bool static_false = false;
        lf_usage_output.set_default_value(&static_false);
      }
    }
  }

  /** Describes a node output for #LazyFunctionForExtractingReferenceSet. */
  OutputCacheReferenceSource reference_source_for_socket(const bNodeSocket &bsocket) const
  {
    const bNode &bnode = bsocket.owner_node();
    OutputCacheReferenceSource source;
    source.tree = &btree_;
    source.node = &bnode;
    source.index = bsocket.index();
    /* What a zone outputs also depends on the unlinked values of its input node. */
    if (const bke::bNodeZoneType *zone_type = bke::zone_type_by_node_type(bnode.type_legacy)) {
      if (bnode.type_legacy == zone_type->output_type) {
        source.sockets_node = zone_type->get_corresponding_input(btree_, bnode);
      }
    }
    return source;
  }

  lf::OutputSocket &get_extracted_reference_set(
      lf::OutputSocket &lf_field_socket,
      lf::OutputSocket *lf_usage_socket,
      BuildGraphParams &graph_params,
      const std::optional<OutputCacheReferenceSource> &cache_source = std::nullopt)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForExtractingReferenceSet>(cache_source);
    lf::Node &lf_node = graph_params.lf_graph.add_function(lazy_function);
    lf::InputSocket &lf_use_input = lf_node.input(0);
    lf::InputSocket &lf_field_input = lf_node.input(1);
    graph_params.socket_usage_inputs.add_new(&lf_use_input);
    if (lf_usage_socket) {
      graph_params.lf_graph.add_link(*lf_usage_socket, lf_use_input);
    }
    else {
      static const bool static_false = false;
      lf_use_input.set_default_value(&static_false);
    }
    graph_params.lf_graph.add_link(lf_field_socket, lf_field_input);
    return lf_node.output(0);
  }

  /**
   * Join multiple reference sets into a single one that can be passed into a node.
   */
  lf::OutputSocket *join_reference_sets(const Span<lf::OutputSocket *> lf_reference_set_sockets,
                                        JoinReferenceSetsCache &cache,
                                        lf::Graph &lf_graph,
                                        Set<lf::InputSocket *> &socket_usage_inputs)
  {
    if (lf_reference_set_sockets.is_empty()) {
      return nullptr;
    }
    if (lf_reference_set_sockets.size() == 1) {
      return lf_reference_set_sockets[0];
    }

    Vector<lf::OutputSocket *, 16> key = lf_reference_set_sockets;
    std::ranges::sort(key);
    return cache.lookup_or_add_cb(key, [&]() {
      const auto &lazy_function = LazyFunctionForJoinReferenceSets::get_cached(
          lf_reference_set_sockets.size(), scope_);
      lf::Node &lf_node = lf_graph.add_function(lazy_function);
      for (const int i : lf_reference_set_sockets.index_range()) {
        lf::OutputSocket &lf_reference_set_socket = *lf_reference_set_sockets[i];
        lf::InputSocket &lf_use_input = lf_node.input(lazy_function.get_use_input(i));

        /* Some reference sets could potentially be set unused in the future based on more dynamic
         * analysis of the node tree. */
        static const bool static_true = true;
        lf_use_input.set_default_value(&static_true);

        socket_usage_inputs.add(&lf_use_input);
        lf::InputSocket &lf_reference_set_input = lf_node.input(
            lazy_function.get_reference_set_input(i));
        lf_graph.add_link(lf_reference_set_socket, lf_reference_set_input);
      }
      return &lf_node.output(0);
    });
  }

  void insert_child_zone_node(const bNodeTreeZone &child_zone, BuildGraphParams &graph_params)
  {
    const int child_zone_i = child_zone.index;
    ZoneBuildInfo &child_zone_info = zone_build_infos_[child_zone_i];
    lf::FunctionNode &child_zone_node = graph_params.lf_graph.add_function(
        *child_zone_info.lazy_function);
    mapping_->zone_node_map.add_new(*child_zone.output_node_id, &child_zone_node);

    {
      int valid_socket_i = 0;
      for (const bNodeSocket *bsocket : child_zone.input_node()->input_sockets()) {
        if (ignore_zone_bsocket(*bsocket)) {
          continue;
        }
        lf::InputSocket &lf_input_socket = child_zone_node.input(
            child_zone_info.indices.inputs.main[valid_socket_i]);
        lf::OutputSocket &lf_usage_socket = child_zone_node.output(
            child_zone_info.indices.outputs.input_usages[valid_socket_i]);
        this->add_to_socket_map(graph_params, *bsocket, lf_input_socket);
        graph_params.usage_by_bsocket.add(bsocket, &lf_usage_socket);
        valid_socket_i++;
      }
    }
    {
      int valid_socket_i = 0;
      for (const bNodeSocket *bsocket : child_zone.output_node()->output_sockets()) {
        if (ignore_zone_bsocket(*bsocket)) {
          continue;
        }
        lf::OutputSocket &lf_output_socket = child_zone_node.output(
            child_zone_info.indices.outputs.main[valid_socket_i]);
        lf::InputSocket &lf_usage_input = child_zone_node.input(
            child_zone_info.indices.inputs.output_usages[valid_socket_i]);
        this->add_to_socket_map(graph_params, *bsocket, lf_output_socket);
        graph_params.socket_usage_inputs.add(&lf_usage_input);
        if (lf::OutputSocket *lf_usage = graph_params.usage_by_bsocket.lookup_default(bsocket,
                                                                                      nullptr))
        {
          graph_params.lf_graph.add_link(*lf_usage, lf_usage_input);
        }
        else {
          static const bool static_false = false;
          lf_usage_input.set_default_value(&static_false);
        }
        valid_socket_i++;
      }
    }

    const Span<const bNodeLink *> child_border_links = child_zone.border_links;
    for (const int child_border_link_i : child_border_links.index_range()) {
      lf::InputSocket &child_border_link_input = child_zone_node.input(
          child_zone_info.indices.inputs.border_links[child_border_link_i]);
      const bNodeLink &link = *child_border_links[child_border_link_i];
      graph_params.lf_input_by_border_link.add(&link, &child_border_link_input);
      lf::OutputSocket &lf_usage = child_zone_node.output(
          child_zone_info.indices.outputs.border_link_usages[child_border_link_i]);
      graph_params.lf_inputs_by_bsocket.add(link.tosock, &child_border_link_input);
      graph_params.usage_by_bsocket.add(link.tosock, &lf_usage);
    }

    for (const auto &item : child_zone_info.indices.inputs.reference_sets.items()) {
      const ReferenceSetIndex reference_set_i = item.key;
      const int child_zone_input_i = item.value;
      lf::InputSocket &lf_reference_set_input = child_zone_node.input(child_zone_input_i);
      BLI_assert(lf_reference_set_input.type().is<GeometryNodesReferenceSet>());
      graph_params.lf_reference_set_inputs.add(reference_set_i, &lf_reference_set_input);
    }
  }

  void build_main_group_inputs(lf::Graph &lf_graph)
  {
    const Span<const bNodeTreeInterfaceSocket *> interface_inputs = btree_.interface_inputs();
    for (const bNodeTreeInterfaceSocket *interface_input : interface_inputs) {
      lf::GraphInputSocket &lf_socket = lf_graph.add_input(CPPType::get<SocketValueVariant>(),
                                                           interface_input->name());
      group_input_sockets_.append(&lf_socket);
    }
  }

  /**
   * Build an output node that just outputs default values in the case when there is no Group
   * Output node in the tree.
   */
  void build_fallback_group_outputs(lf::Graph &lf_graph)
  {
    for (const bNodeTreeInterfaceSocket *interface_output : btree_.interface_outputs()) {
      const bke::bNodeSocketType &typeinfo = interface_output->socket_typeinfo();
      lf::GraphOutputSocket &lf_socket = lf_graph.add_output(CPPType::get<SocketValueVariant>(),
                                                             interface_output->name());
      if (typeinfo.geometry_nodes_default_value != nullptr) {
        lf_socket.set_default_value(typeinfo.geometry_nodes_default_value);
      }
      standard_group_output_sockets_.append(&lf_socket);
    }
  }

  void insert_node_in_graph(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const bke::bNodeType *node_type = bnode.typeinfo;
    if (node_type == nullptr) {
      return;
    }
    if (bnode.is_muted()) {
      this->build_muted_node(bnode, graph_params);
      return;
    }
    if (bnode.is_group()) {
      /* Have special handling because `bnode.type_legacy` and `node_type.type_legacy` can be
       * different for custom node groups. In other cases they should be identical. */
      this->build_group_node(bnode, graph_params);
      return;
    }
    switch (node_type->type_legacy) {
      case NODE_FRAME: {
        /* Ignored. */
        break;
      }
      case NODE_REROUTE: {
        this->build_reroute_node(bnode, graph_params);
        break;
      }
      case NODE_GROUP_INPUT: {
        this->handle_group_input_node(bnode, graph_params);
        break;
      }
      case NODE_GROUP_OUTPUT: {
        this->build_group_output_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_VIEWER: {
        this->build_viewer_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_STORE_NAMED_PORTAL: {
        this->build_store_named_portal_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_NAMED_PORTAL: {
        this->build_named_portal_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_SWITCH: {
        this->build_switch_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_INDEX_SWITCH: {
        this->build_index_switch_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_WARNING: {
        this->build_warning_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_GIZMO_SLIDER:
      case GEO_NODE_GIZMO_TOGGLE:
      case GEO_NODE_GIZMO_JOYSTICK:
      case GEO_NODE_GIZMO_LINEAR:
      case GEO_NODE_GIZMO_DIAL:
      case GEO_NODE_GIZMO_TRANSFORM: {
        this->build_gizmo_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_GUIDE_GEOMETRY: {
        this->build_guide_geometry_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_BAKE: {
        this->build_bake_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_MENU_SWITCH: {
        this->build_menu_switch_node(bnode, graph_params);
        break;
      }
      case GEO_NODE_SET_GROUP_INPUT_DEFAULT: {
        this->build_set_group_input_default_node(bnode, graph_params);
        break;
      }
      case NODE_EVALUATE_CLOSURE: {
        this->build_evaluate_closure_node(bnode, graph_params);
        break;
      }
      default: {
        if (node_type->geometry_node_execute) {
          this->build_geometry_node(bnode, graph_params);
          break;
        }
        const NodeMultiFunctions::Item &fn_item = node_multi_functions_.try_get(bnode);
        if (fn_item.fn != nullptr) {
          this->build_multi_function_node(bnode, fn_item, graph_params);
          break;
        }
        if (bnode.is_type("NodeEnableInput"_ustr)) {
          this->build_enable_input_node(bnode, graph_params);
          break;
        }

        if (bnode.is_type("NodeEnableOutput"_ustr)) {
          this->build_enable_output_node(bnode, graph_params);
          break;
        }
        if (bnode.is_type("NodeExpression"_ustr)) {
          this->build_expression_node(bnode, graph_params);
          break;
        }
        if (bnode.is_type("GeometryNodeModalTimer"_ustr)) {
          this->build_modal_node_tool_node(
              bnode, get_modal_timer_node_lazy_function(bnode, *lf_graph_info_), graph_params);
          break;
        }
        if (bnode.is_type("GeometryNodeModalEvent"_ustr)) {
          this->build_modal_node_tool_node(
              bnode, get_modal_event_node_lazy_function(bnode, *lf_graph_info_), graph_params);
          break;
        }
        if (bnode.is_undefined()) {
          this->build_undefined_node(bnode, graph_params);
          break;
        }
        /* Nodes that don't match any of the criteria above are just ignored. */
        break;
      }
    }
  }

  void build_muted_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForMutedNode>(
        bnode, mapping_->lf_index_by_bsocket);
    lf::Node &lf_node = graph_params.lf_graph.add_function(lazy_function);
    for (const bNodeSocket *bsocket : bnode.input_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      this->add_to_socket_map(graph_params, *bsocket, lf_node.input(lf_index));
    }
    for (const bNodeSocket *bsocket : bnode.output_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      this->add_to_socket_map(graph_params, *bsocket, lf_node.output(lf_index));
    }

    this->build_muted_node_usages(bnode, graph_params);
  }

  /**
   * An input of a muted node is used when any of its internally linked outputs is used.
   */
  void build_muted_node_usages(const bNode &bnode, BuildGraphParams &graph_params)
  {
    /* Find all outputs that use a specific input. */
    MultiValueMap<const bNodeSocket *, const bNodeSocket *> outputs_by_input;
    for (const bNodeInternalLink &blink : bnode.internal_links()) {
      outputs_by_input.add(blink.in, blink.out);
    }
    for (const auto item : outputs_by_input.items()) {
      const bNodeSocket &input_bsocket = *item.key;
      const Span<const bNodeSocket *> output_bsockets = item.value;

      /* The input is used if any of the internally linked outputs is used. */
      Vector<lf::OutputSocket *> lf_socket_usages;
      for (const bNodeSocket *output_bsocket : output_bsockets) {
        if (lf::OutputSocket *lf_socket = graph_params.usage_by_bsocket.lookup_default(
                output_bsocket, nullptr))
        {
          lf_socket_usages.append(lf_socket);
        }
      }
      graph_params.usage_by_bsocket.add(&input_bsocket,
                                        this->or_socket_usages(lf_socket_usages, graph_params));
    }
  }

  void build_reroute_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const bNodeSocket &input_bsocket = bnode.input_socket(0);
    const bNodeSocket &output_bsocket = bnode.output_socket(0);
    if (!input_bsocket.typeinfo->geometry_nodes_default_value) {
      return;
    }

    auto &lazy_function = scope_.construct<LazyFunctionForRerouteNode>();
    lf::Node &lf_node = graph_params.lf_graph.add_function(lazy_function);

    this->add_to_socket_map(graph_params, input_bsocket, lf_node.input(0));
    this->add_to_socket_map(graph_params, output_bsocket, lf_node.output(0));

    if (lf::OutputSocket *lf_usage = graph_params.usage_by_bsocket.lookup_default(
            &bnode.output_socket(0), nullptr))
    {
      graph_params.usage_by_bsocket.add(&bnode.input_socket(0), lf_usage);
    }
  }

  static StringRef portal_name(const bNode &bnode)
  {
    if (!bnode.storage) {
      return {};
    }
    return static_cast<const NodeGeometryPortal *>(bnode.storage)->name;
  }

  const bNode *find_unique_store_named_portal(const StringRef name) const
  {
    if (name.is_empty()) {
      return nullptr;
    }
    const bNode *found = nullptr;
    for (const bNode *store : btree_.nodes_by_type("GeometryNodeStoreNamedPortal"_ustr)) {
      if (portal_name(*store) != name) {
        continue;
      }
      if (found) {
        return nullptr;
      }
      found = store;
    }
    return found;
  }

  void build_store_named_portal_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForRerouteNode>();
    lf::Node &lf_node = graph_params.lf_graph.add_function(lazy_function);
    this->add_to_socket_map(graph_params, bnode.input_socket(0), lf_node.input(0));
    this->add_to_socket_map(graph_params, bnode.output_socket(0), lf_node.output(0));

    const std::string name = portal_name(bnode);
    if (!name.empty() && this->find_unique_store_named_portal(name) == &bnode) {
      graph_params.store_named_portal_outputs.add_new(name, &lf_node.output(0));
    }
    if (lf::OutputSocket *usage = graph_params.usage_by_bsocket.lookup_default(
            &bnode.output_socket(0), nullptr))
    {
      graph_params.usage_by_bsocket.add(&bnode.input_socket(0), usage);
    }
  }

  void build_named_portal_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForRerouteNode>();
    lf::Node &lf_node = graph_params.lf_graph.add_function(lazy_function);
    this->add_to_socket_map(graph_params, bnode.output_socket(0), lf_node.output(0));

    const std::string name = portal_name(bnode);
    graph_params.named_portal_inputs.append({name, &lf_node.input(0)});

    if (btree_.has_available_link_cycle()) {
      return;
    }
    if (const bNode *store = this->find_unique_store_named_portal(name)) {
      if (lf::OutputSocket *usage = graph_params.usage_by_bsocket.lookup_default(
              &bnode.output_socket(0), nullptr))
      {
        graph_params.usage_by_bsocket.add(&store->output_socket(0), usage);
      }
    }
  }

  void link_named_portals(BuildGraphParams &graph_params)
  {
    for (const auto &[name, input] : graph_params.named_portal_inputs) {
      if (lf::OutputSocket *source = graph_params.store_named_portal_outputs.lookup_default(name,
                                                                                            nullptr))
      {
        graph_params.lf_graph.add_link(*source, *input);
      }
      else {
        static const SocketValueVariant empty_geometry = SocketValueVariant::from(GeometrySet());
        input->set_default_value(&empty_geometry);
      }
    }
  }

  void handle_group_input_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    for (const int i : btree_.interface_inputs().index_range()) {
      const bNodeSocket &bsocket = bnode.output_socket(i);
      lf::OutputSocket *lf_socket = const_cast<lf::GraphInputSocket *>(group_input_sockets_[i]);
      /* Right-to-left insert usually builds SetDefault first. Route every Group Input of that
       * identifier through it so Default applies even when the SetDefault output is unused. */
      if (const bNode *set_default = find_set_group_input_default_for_identifier(
              btree_, bsocket.identifier))
      {
        if (!set_default->is_muted()) {
          if (lf::OutputSocket *resolved = graph_params.lf_output_by_bsocket.lookup_default(
                  &set_default->output_socket(0), nullptr))
          {
            lf_socket = resolved;
          }
        }
      }
      this->add_to_socket_map(graph_params, bsocket, *lf_socket);
    }
  }

  void build_group_output_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    Vector<lf::GraphOutputSocket *> lf_graph_outputs;

    for (const int i : btree_.interface_outputs().index_range()) {
      const bNodeTreeInterfaceSocket &interface_output = *btree_.interface_outputs()[i];
      const bNodeSocket &bsocket = bnode.input_socket(i);
      /* TODO: Fix: only add group outputs for main output. */
      lf::GraphOutputSocket &lf_socket = graph_params.lf_graph.add_output(
          CPPType::get<SocketValueVariant>(), interface_output.name());
      lf_graph_outputs.append(&lf_socket);
      this->add_to_socket_map(graph_params, bsocket, lf_socket);
    }

    if (&bnode == btree_.group_output_node()) {
      standard_group_output_sockets_ = lf_graph_outputs.as_span();
    }
  }

  void build_recursive_group_node(
      const bNode &bnode,
      BuildGraphParams &graph_params,
      const GeometryNodesRecursiveBuildTarget &target)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForRecursiveGroupNode>(
        bnode, target.called_graph, target.recursion_control_graph, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(lazy_function);
    for (const int i : bnode.input_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.input_socket(i), lf_node.input(i));
    }
    for (const int i : bnode.output_sockets().index_range()) {
      this->add_to_socket_map(
          graph_params, bnode.output_socket(i), lf_node.output(i));
    }
    mapping_->group_node_map.add(bnode.identifier, &lf_node);
    lf_graph_info_->num_inline_nodes_approximate += 1;

    const int input_usage_output_start = bnode.output_sockets().size();
    for (const bNodeSocket *input_bsocket : bnode.input_sockets()) {
      graph_params.usage_by_bsocket.add(
          input_bsocket, &lf_node.output(input_usage_output_start + input_bsocket->index()));
    }
    static const bool static_false = false;
    for (const bNodeSocket *output_bsocket : bnode.output_sockets()) {
      const int lf_input_index =
          mapping_
              ->lf_input_index_for_output_bsocket_usage[output_bsocket->index_in_all_outputs()];
      if (lf_input_index == -1) {
        continue;
      }
      lf::InputSocket &lf_socket = lf_node.input(lf_input_index);
      if (lf::OutputSocket *lf_output_is_used = graph_params.usage_by_bsocket.lookup_default(
              output_bsocket, nullptr))
      {
        graph_params.lf_graph.add_link(*lf_output_is_used, lf_socket);
      }
      else {
        lf_socket.set_default_value(&static_false);
      }
      graph_params.socket_usage_inputs.add(&lf_socket);
      const int reference_index =
          mapping_->lf_input_index_for_reference_set_for_output[output_bsocket->index_in_all_outputs()];
      if (reference_index != -1) {
        graph_params.lf_reference_set_input_by_output.add(output_bsocket,
                                                          &lf_node.input(reference_index));
      }
    }
  }

  void build_group_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const bNodeTree *group_btree = reinterpret_cast<bNodeTree *>(bnode.id);
    if (group_btree == nullptr) {
      return;
    }
    const GeometryNodesRecursiveBuildTarget building_graph =
        geometry_nodes_graph_being_built(*group_btree);
    if (!building_graph.called_graph.expired()) {
      if (group_btree->type == NTREE_GEOMETRY &&
          !building_graph.recursion_control_graph.expired())
      {
        this->build_recursive_group_node(bnode, graph_params, building_graph);
      }
      return;
    }
    const std::shared_ptr<const GeometryNodesLazyFunctionGraphInfo> &group_lf_graph_info =
        ensure_geometry_nodes_lazy_function_graph(*group_btree);
    if (!group_lf_graph_info) {
      return;
    }
    /* Take ownership of the nested group. */
    scope_.add(group_lf_graph_info);

    auto &lazy_function = scope_.construct<LazyFunctionForGroupNode>(
        bnode, *group_lf_graph_info, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(lazy_function);

    for (const int i : bnode.input_sockets().index_range()) {
      const bNodeSocket &bsocket = bnode.input_socket(i);
      BLI_assert(!bsocket.is_multi_input());
      lf::InputSocket &lf_socket = lf_node.input(group_lf_graph_info->function.inputs.main[i]);
      this->add_to_socket_map(graph_params, bsocket, lf_socket);
    }
    for (const int i : bnode.output_sockets().index_range()) {
      const bNodeSocket &bsocket = bnode.output_socket(i);
      lf::OutputSocket &lf_socket = lf_node.output(group_lf_graph_info->function.outputs.main[i]);
      this->add_to_socket_map(graph_params, bsocket, lf_socket);
    }
    mapping_->group_node_map.add(bnode.identifier, &lf_node);
    lf_graph_info_->num_inline_nodes_approximate +=
        group_lf_graph_info->num_inline_nodes_approximate;
    static const bool static_false = false;
    for (const bNodeSocket *bsocket : bnode.output_sockets()) {
      {
        const int lf_input_index =
            mapping_->lf_input_index_for_output_bsocket_usage[bsocket->index_in_all_outputs()];
        if (lf_input_index != -1) {
          lf::InputSocket &lf_input = lf_node.input(lf_input_index);
          lf_input.set_default_value(&static_false);
          graph_params.socket_usage_inputs.add(&lf_input);
        }
      }
      {
        /* Keep track of reference set inputs that need to be populated later. */
        const int lf_input_index =
            mapping_->lf_input_index_for_reference_set_for_output[bsocket->index_in_all_outputs()];
        if (lf_input_index != -1) {
          lf::InputSocket &lf_input = lf_node.input(lf_input_index);
          graph_params.lf_reference_set_input_by_output.add(bsocket, &lf_input);
        }
      }
    }

    this->build_group_node_socket_usage(bnode, lf_node, graph_params, *group_lf_graph_info);
  }

  void build_group_node_socket_usage(const bNode &bnode,
                                     lf::FunctionNode &lf_group_node,
                                     BuildGraphParams &graph_params,
                                     const GeometryNodesLazyFunctionGraphInfo &group_lf_graph_info)
  {
    for (const bNodeSocket *input_bsocket : bnode.input_sockets()) {
      const int input_index = input_bsocket->index();
      const InputUsageHint &input_usage_hint =
          group_lf_graph_info.mapping.group_input_usage_hints[input_index];
      switch (input_usage_hint.type) {
        case InputUsageHintType::Never: {
          /* Nothing to do. */
          break;
        }
        case InputUsageHintType::DependsOnOutput: {
          Vector<lf::OutputSocket *> output_usages;
          for (const int i : input_usage_hint.output_dependencies) {
            if (lf::OutputSocket *lf_socket = graph_params.usage_by_bsocket.lookup_default(
                    &bnode.output_socket(i), nullptr))
            {
              output_usages.append(lf_socket);
            }
          }
          graph_params.usage_by_bsocket.add(input_bsocket,
                                            this->or_socket_usages(output_usages, graph_params));
          break;
        }
        case InputUsageHintType::DynamicSocket: {
          graph_params.usage_by_bsocket.add(
              input_bsocket,
              &lf_group_node.output(
                  group_lf_graph_info.function.outputs.input_usages[input_index]));
          break;
        }
      }
    }

    for (const bNodeSocket *output_bsocket : bnode.output_sockets()) {
      const int lf_input_index =
          mapping_
              ->lf_input_index_for_output_bsocket_usage[output_bsocket->index_in_all_outputs()];
      BLI_assert(lf_input_index >= 0);
      lf::InputSocket &lf_socket = lf_group_node.input(lf_input_index);
      if (lf::OutputSocket *lf_output_is_used = graph_params.usage_by_bsocket.lookup_default(
              output_bsocket, nullptr))
      {
        graph_params.lf_graph.add_link(*lf_output_is_used, lf_socket);
      }
      else {
        static const bool static_false = false;
        lf_socket.set_default_value(&static_false);
      }
    }
  }

  void build_geometry_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForGeometryNode>(bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(lazy_function);

    /* Interactive editing, baking, and physics solvers evaluating Physics Custom Effector
     * closures must be addressable as side-effect nodes so inner Viewers execute. */
    if (bnode.is_type("GeometryNodeSelectElements"_ustr) ||
        bnode.is_type("GeometryNodeEditElements"_ustr) ||
        bnode.is_type("GeometryNodeBoneDeform"_ustr) ||
        bnode.is_type("GeometryNodeVellumSolver"_ustr) ||
        bnode.is_type("GeometryNodeFlipSolver"_ustr) ||
        bnode.is_type("GeometryNodePyroSolver"_ustr) ||
        bnode.is_type("GeometryNodeJoltSolver"_ustr) ||
        bnode.is_type("GeometryNodeMpmSolver"_ustr) ||
        bnode.is_type("GeometryNodeMultiPhysicsSolver"_ustr))
    {
      lazy_function.self_node = &lf_node;
      mapping_->possible_side_effect_node_map.add(bnode.identifier, &lf_node);
    }

    for (const bNodeSocket *bsocket : bnode.input_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      lf::InputSocket &lf_socket = lf_node.input(lf_index);

      if (bsocket->is_multi_input()) {
        auto &multi_input_lazy_function = scope_.construct<LazyFunctionForMultiInput>(*bsocket);
        lf::Node &lf_multi_input_node = graph_params.lf_graph.add_function(
            multi_input_lazy_function);
        graph_params.lf_graph.add_link(lf_multi_input_node.output(0), lf_socket);
        for (const int i : multi_input_lazy_function.links.index_range()) {
          lf::InputSocket &lf_multi_input_socket = lf_multi_input_node.input(i);
          const bNodeLink *link = multi_input_lazy_function.links[i];
          graph_params.lf_input_by_multi_input_link.add(link, &lf_multi_input_socket);
          mapping_->bsockets_by_lf_socket_map.add(&lf_multi_input_socket, bsocket);
          lf_multi_input_socket.set_default_value(bsocket->typeinfo->geometry_nodes_default_value);
        }
      }
      else {
        this->add_to_socket_map(graph_params, *bsocket, lf_socket);
      }
    }
    for (const bNodeSocket *bsocket : bnode.output_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      lf::OutputSocket &lf_socket = lf_node.output(lf_index);
      this->add_to_socket_map(graph_params, *bsocket, lf_socket);
    }

    for (const bNodeSocket *bsocket : bnode.output_sockets()) {
      {
        const int lf_input_index =
            mapping_->lf_input_index_for_output_bsocket_usage[bsocket->index_in_all_outputs()];
        if (lf_input_index != -1) {
          lf::InputSocket &lf_input_socket = lf_node.input(lf_input_index);
          if (lf::OutputSocket *lf_usage = graph_params.usage_by_bsocket.lookup_default(bsocket,
                                                                                        nullptr))
          {
            graph_params.lf_graph.add_link(*lf_usage, lf_input_socket);
          }
          else {
            static const bool static_false = false;
            lf_input_socket.set_default_value(&static_false);
          }
          graph_params.socket_usage_inputs.add_new(&lf_node.input(lf_input_index));
        }
      }
      {
        /* Keep track of reference inputs that need to be populated later. */
        const int lf_input_index =
            mapping_->lf_input_index_for_reference_set_for_output[bsocket->index_in_all_outputs()];
        if (lf_input_index != -1) {
          graph_params.lf_reference_set_input_by_output.add(bsocket,
                                                            &lf_node.input(lf_input_index));
        }
      }
    }

    this->build_standard_node_input_socket_usage(bnode, graph_params);
  }

  void build_standard_node_input_socket_usage(const bNode &bnode, BuildGraphParams &graph_params)
  {
    if (bnode.input_sockets().is_empty()) {
      return;
    }

    Vector<lf::OutputSocket *> output_usages;
    for (const bNodeSocket *output_socket : bnode.output_sockets()) {
      if (!output_socket->is_available()) {
        continue;
      }
      if (lf::OutputSocket *is_used_socket = graph_params.usage_by_bsocket.lookup_default(
              output_socket, nullptr))
      {
        output_usages.append_non_duplicates(is_used_socket);
      }
    }

    /* Assume every input is used when any output is used. */
    lf::OutputSocket *lf_usage = this->or_socket_usages(output_usages, graph_params);
    if (lf_usage == nullptr) {
      return;
    }

    for (const bNodeSocket *input_socket : bnode.input_sockets()) {
      if (input_socket->is_available()) {
        graph_params.usage_by_bsocket.add(input_socket, lf_usage);
      }
    }
  }

  void build_multi_function_node(const bNode &bnode,
                                 const NodeMultiFunctions::Item &fn_item,
                                 BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForMultiFunctionNode>(
        bnode, fn_item, mapping_->lf_index_by_bsocket);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(lazy_function);

    for (const bNodeSocket *bsocket : bnode.input_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      BLI_assert(!bsocket->is_multi_input());
      this->add_to_socket_map(graph_params, *bsocket, lf_node.input(lf_index));
    }
    for (const bNodeSocket *bsocket : bnode.output_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      this->add_to_socket_map(graph_params, *bsocket, lf_node.output(lf_index));
    }

    this->build_standard_node_input_socket_usage(bnode, graph_params);
  }

  void build_viewer_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForViewerNode>(
        bnode, mapping_->lf_index_by_bsocket);
    lf::FunctionNode &lf_viewer_node = graph_params.lf_graph.add_function(lazy_function);

    for (const bNodeSocket *bsocket : bnode.input_sockets().drop_back(1)) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      this->add_to_socket_map(graph_params, *bsocket, lf_viewer_node.input(lf_index));
    }

    mapping_->possible_side_effect_node_map.add(bnode.identifier, &lf_viewer_node);

    {
      auto &usage_lazy_function = scope_.construct<LazyFunctionForViewerInputUsage>(
          lf_viewer_node);
      lf::FunctionNode &lf_usage_node = graph_params.lf_graph.add_function(usage_lazy_function);

      for (const bNodeSocket *bsocket : bnode.input_sockets().drop_back(1)) {
        graph_params.usage_by_bsocket.add(bsocket, &lf_usage_node.output(0));
      }
    }
  }

  void build_guide_geometry_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForGuideGeometryNode>(
        bnode, mapping_->lf_index_by_bsocket);
    lf::FunctionNode &lf_guide_node = graph_params.lf_graph.add_function(lazy_function);

    for (const bNodeSocket *bsocket : bnode.input_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index < 0) {
        continue;
      }
      this->add_to_socket_map(graph_params, *bsocket, lf_guide_node.input(lf_index));
    }

    mapping_->possible_side_effect_node_map.add(bnode.identifier, &lf_guide_node);

    {
      auto &usage_lazy_function = scope_.construct<LazyFunctionForGuideGeometryInputUsage>(
          lf_guide_node);
      lf::FunctionNode &lf_usage_node = graph_params.lf_graph.add_function(usage_lazy_function);
      for (const bNodeSocket *bsocket : bnode.input_sockets()) {
        graph_params.usage_by_bsocket.add(bsocket, &lf_usage_node.output(0));
      }
    }
  }

  void build_gizmo_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForGizmoNode>(
        bnode, mapping_->lf_index_by_bsocket);
    lf::FunctionNode &lf_gizmo_node = graph_params.lf_graph.add_function(lazy_function);
    lazy_function.self_node = &lf_gizmo_node;

    for (const int i : lazy_function.gizmo_links.index_range()) {
      const bNodeLink &link = *lazy_function.gizmo_links[i];
      lf::InputSocket &lf_socket = lf_gizmo_node.input(i);
      graph_params.lf_input_by_multi_input_link.add(&link, &lf_socket);
    }
    for (const bNodeSocket *socket : bnode.input_sockets().drop_front(1)) {
      if (socket->is_available()) {
        const int index = mapping_->lf_index_by_bsocket[socket->index_in_tree()];
        this->add_to_socket_map(graph_params, *socket, lf_gizmo_node.input(index));
      }
    }
    for (const int i : bnode.output_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.output_socket(i), lf_gizmo_node.output(i));
    }

    this->build_gizmo_node_socket_usage(bnode, graph_params, lf_gizmo_node);

    mapping_->possible_side_effect_node_map.add(bnode.identifier, &lf_gizmo_node);
  }

  void build_gizmo_node_socket_usage(const bNode &bnode,
                                     BuildGraphParams &graph_params,
                                     const lf::FunctionNode &lf_gizmo_node)
  {
    const auto &usage_fn = scope_.construct<LazyFunctionForGizmoInputsUsage>(bnode, lf_gizmo_node);
    lf::FunctionNode &lf_usage_node = graph_params.lf_graph.add_function(usage_fn);
    for (const bNodeSocket *bsocket : bnode.input_sockets()) {
      if (bsocket->is_available()) {
        graph_params.usage_by_bsocket.add(bsocket, &lf_usage_node.output(0));
      }
    }
  }

  lf::FunctionNode *insert_simulation_input_node(const bNodeTree &node_tree,
                                                 const bNode &bnode,
                                                 BuildGraphParams &graph_params)
  {
    const NodeGeometrySimulationInput *storage = static_cast<const NodeGeometrySimulationInput *>(
        bnode.storage);
    if (node_tree.node_by_id(storage->output_node_id) == nullptr) {
      return nullptr;
    }

    std::unique_ptr<LazyFunction> lazy_function = get_simulation_input_lazy_function(
        node_tree, bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().index_range().drop_back(1)) {
      const bNodeSocket &bsocket = bnode.input_socket(i);
      this->add_to_socket_map(
          graph_params,
          bsocket,
          lf_node.input(mapping_->lf_index_by_bsocket[bsocket.index_in_tree()]));
    }
    for (const int i : bnode.output_sockets().index_range().drop_back(1)) {
      const bNodeSocket &bsocket = bnode.output_socket(i);
      this->add_to_socket_map(
          graph_params,
          bsocket,
          lf_node.output(mapping_->lf_index_by_bsocket[bsocket.index_in_tree()]));
    }
    return &lf_node;
  }

  lf::FunctionNode &insert_simulation_output_node(const bNode &bnode,
                                                  BuildGraphParams &graph_params)
  {
    std::unique_ptr<LazyFunction> lazy_function = get_simulation_output_lazy_function(
        bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().index_range().drop_back(1)) {
      const bNodeSocket &bsocket = bnode.input_socket(i);
      this->add_to_socket_map(
          graph_params,
          bsocket,
          lf_node.input(mapping_->lf_index_by_bsocket[bsocket.index_in_tree()]));
    }
    for (const int i : bnode.output_sockets().index_range().drop_back(1)) {
      const bNodeSocket &bsocket = bnode.output_socket(i);
      this->add_to_socket_map(
          graph_params,
          bsocket,
          lf_node.output(mapping_->lf_index_by_bsocket[bsocket.index_in_tree()]));
    }

    mapping_->possible_side_effect_node_map.add(bnode.identifier, &lf_node);

    return lf_node;
  }

  void build_bake_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    std::unique_ptr<LazyFunction> lazy_function = get_bake_lazy_function(bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().index_range().drop_back(1)) {
      const bNodeSocket &bsocket = bnode.input_socket(i);
      this->add_to_socket_map(
          graph_params,
          bsocket,
          lf_node.input(mapping_->lf_index_by_bsocket[bsocket.index_in_tree()]));
    }
    for (const int i : bnode.output_sockets().index_range().drop_back(1)) {
      const bNodeSocket &bsocket = bnode.output_socket(i);
      this->add_to_socket_map(
          graph_params,
          bsocket,
          lf_node.output(mapping_->lf_index_by_bsocket[bsocket.index_in_tree()]));
    }

    mapping_->possible_side_effect_node_map.add(bnode.identifier, &lf_node);

    this->build_bake_node_socket_usage(bnode, graph_params);
  }

  void build_bake_node_socket_usage(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const LazyFunction &usage_fn = scope_.construct<LazyFunctionForBakeInputsUsage>(bnode);
    lf::FunctionNode &lf_usage_node = graph_params.lf_graph.add_function(usage_fn);
    const int items_num = bnode.input_sockets().size() - 1;
    for (const int i : IndexRange(items_num)) {
      graph_params.usage_by_bsocket.add(&bnode.input_socket(i), &lf_usage_node.output(0));
    }
  }

  void build_switch_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    std::unique_ptr<LazyFunction> lazy_function = get_switch_node_lazy_function(bnode);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.input_socket(i), lf_node.input(i));
    }
    this->add_to_socket_map(graph_params, bnode.output_socket(0), lf_node.output(0));

    this->build_switch_node_socket_usage(bnode, graph_params);
  }

  void build_switch_node_socket_usage(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const bNodeSocket &switch_input_bsocket = bnode.input_socket(0);
    const bNodeSocket &false_input_bsocket = bnode.input_socket(1);
    const bNodeSocket &true_input_bsocket = bnode.input_socket(2);
    const bNodeSocket &output_bsocket = bnode.output_socket(0);
    lf::OutputSocket *output_is_used_socket = graph_params.usage_by_bsocket.lookup_default(
        &output_bsocket, nullptr);
    if (output_is_used_socket == nullptr) {
      return;
    }
    graph_params.usage_by_bsocket.add(&switch_input_bsocket, output_is_used_socket);
    if (switch_input_bsocket.is_directly_linked()) {
      /* The condition input is dynamic, so the usage of the other inputs is as well. */
      static const LazyFunctionForSwitchSocketUsage switch_socket_usage_fn;
      lf::Node &lf_node = graph_params.lf_graph.add_function(switch_socket_usage_fn);
      graph_params.lf_inputs_by_bsocket.add(&switch_input_bsocket, &lf_node.input(0));
      graph_params.usage_by_bsocket.add(&false_input_bsocket, &lf_node.output(0));
      graph_params.usage_by_bsocket.add(&true_input_bsocket, &lf_node.output(1));
    }
    else {
      if (switch_input_bsocket.default_value_typed<bNodeSocketValueBoolean>()->value) {
        graph_params.usage_by_bsocket.add(&true_input_bsocket, output_is_used_socket);
      }
      else {
        graph_params.usage_by_bsocket.add(&false_input_bsocket, output_is_used_socket);
      }
    }
  }

  void build_enable_output_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    std::unique_ptr<LazyFunction> lazy_function = get_enable_output_node_lazy_function(
        bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.input_socket(i), lf_node.input(i));
    }
    for (const int i : bnode.output_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.output_socket(i), lf_node.output(i));
    }

    this->build_enable_output_node_socket_usage(bnode, graph_params);
  }

  void build_enable_input_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    std::unique_ptr<LazyFunction> lazy_function = get_enable_input_node_lazy_function(
        bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.input_socket(i), lf_node.input(i));
    }
    for (const int i : bnode.output_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.output_socket(i), lf_node.output(i));
    }

    this->build_enable_output_node_socket_usage(bnode, graph_params);
  }

  void build_set_group_input_default_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    std::unique_ptr<LazyFunction> lazy_function = get_set_group_input_default_node_lazy_function(
        bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.input_socket(i), lf_node.input(i));
    }
    for (const int i : bnode.output_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.output_socket(i), lf_node.output(i));
    }

    this->build_set_group_input_default_socket_usage(bnode, graph_params);
  }

  void apply_set_group_input_defaults(BuildGraphParams &graph_params)
  {
    btree_.ensure_topology_cache();
    Map<int, const bNode *> default_by_input_index;
    for (const bNode *node : btree_.nodes_by_type("GeometryNodeSetGroupInputDefault"_ustr)) {
      if (node->is_muted()) {
        continue;
      }
      const bNodeSocket *source = find_set_group_input_default_source_socket(*node);
      if (!source) {
        continue;
      }
      const int index = btree_.interface_input_index_by_identifier(source->identifier);
      if (index < 0) {
        continue;
      }
      default_by_input_index.add_overwrite(index, node);
    }
    if (default_by_input_index.is_empty()) {
      return;
    }

    for (auto item : default_by_input_index.items()) {
      const int index = item.key;
      const bNode &default_node = *item.value;
      lf::OutputSocket *lf_resolved = graph_params.lf_output_by_bsocket.lookup_default(
          &default_node.output_socket(0), nullptr);
      if (!lf_resolved) {
        continue;
      }

      const bNodeSocket *value_bsocket = default_node.input_by_identifier("Value"_ustr);
      const bNodeSocket *default_bsocket = default_node.input_by_identifier("Default"_ustr);
      if (!value_bsocket || !default_bsocket) {
        continue;
      }

      /* Feed the interface group input directly so remapping GI outputs cannot cycle. */
      if (group_input_sockets_.index_range().contains(index)) {
        for (lf::InputSocket *lf_value_in : graph_params.lf_inputs_by_bsocket.lookup(value_bsocket))
        {
          if (lf_value_in && lf_value_in->origin() == nullptr) {
            graph_params.lf_graph.add_link(*group_input_sockets_[index], *lf_value_in);
          }
        }
      }
      graph_params.skip_insert_links_to_bsockets.add(value_bsocket);

      /* Every Group Input node of this identifier now originates from SetDefault. */
      for (const bNode *gi_node : btree_.group_input_nodes()) {
        if (!gi_node->output_sockets().index_range().contains(index)) {
          continue;
        }
        const bNodeSocket &gi_out = gi_node->output_socket(index);
        graph_params.lf_output_by_bsocket.add_overwrite(&gi_out, lf_resolved);
      }

      Vector<lf::OutputSocket *> usages;
      if (lf::OutputSocket *usage = graph_params.usage_by_bsocket.lookup_default(
              &default_node.output_socket(0), nullptr))
      {
        usages.append(usage);
      }
      for (const bNode *gi_node : btree_.group_input_nodes()) {
        if (!gi_node->output_sockets().index_range().contains(index)) {
          continue;
        }
        if (lf::OutputSocket *usage = graph_params.usage_by_bsocket.lookup_default(
                &gi_node->output_socket(index), nullptr))
        {
          usages.append_non_duplicates(usage);
        }
      }
      if (lf::OutputSocket *combined = this->or_socket_usages(usages, graph_params)) {
        graph_params.usage_by_bsocket.add_overwrite(&default_node.output_socket(0), combined);
        std::unique_ptr<LazyFunction> usage_fn =
            get_set_group_input_default_socket_usage_lazy_function(default_node);
        lf::Node &lf_usage_node = graph_params.lf_graph.add_function(*usage_fn);
        scope_.add(std::move(usage_fn));
        graph_params.lf_graph.add_link(*combined, lf_usage_node.input(0));
        graph_params.usage_by_bsocket.add_overwrite(value_bsocket, &lf_usage_node.output(0));
        graph_params.usage_by_bsocket.add_overwrite(default_bsocket, &lf_usage_node.output(1));
      }
    }
  }

  void build_set_group_input_default_socket_usage(const bNode &bnode,
                                                  BuildGraphParams &graph_params)
  {
    const bNodeSocket &value_bsocket = *bnode.input_by_identifier("Value"_ustr);
    const bNodeSocket &default_bsocket = *bnode.input_by_identifier("Default"_ustr);
    const bNodeSocket &output_bsocket = bnode.output_socket(0);
    lf::OutputSocket *output_is_used_socket = graph_params.usage_by_bsocket.lookup_default(
        &output_bsocket, nullptr);
    if (!output_is_used_socket) {
      return;
    }

    std::unique_ptr<LazyFunction> usage_fn =
        get_set_group_input_default_socket_usage_lazy_function(bnode);
    lf::Node &lf_usage_node = graph_params.lf_graph.add_function(*usage_fn);
    scope_.add(std::move(usage_fn));
    graph_params.lf_graph.add_link(*output_is_used_socket, lf_usage_node.input(0));
    graph_params.usage_by_bsocket.add(&value_bsocket, &lf_usage_node.output(0));
    graph_params.usage_by_bsocket.add(&default_bsocket, &lf_usage_node.output(1));
  }

  void build_enable_output_node_socket_usage(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const bNodeSocket &enable_bsocket = *bnode.input_by_identifier("Enable"_ustr);
    const bNodeSocket &value_input_bsocket = *bnode.input_by_identifier("Value"_ustr);
    const bNodeSocket &output_bsocket = bnode.output_socket(0);
    lf::OutputSocket *output_is_used_socket = graph_params.usage_by_bsocket.lookup_default(
        &output_bsocket, nullptr);
    if (!output_is_used_socket) {
      return;
    }
    static LazyFunctionForEnableOutputSocketUsage socket_usage_fn;
    lf::Node &lf_node = graph_params.lf_graph.add_function(socket_usage_fn);
    graph_params.lf_inputs_by_bsocket.add(&enable_bsocket, &lf_node.input(0));
    graph_params.usage_by_bsocket.add(&enable_bsocket, output_is_used_socket);
    graph_params.usage_by_bsocket.add(&value_input_bsocket, &lf_node.output(0));
  }

  void build_expression_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const NodeExpression &storage = *static_cast<const NodeExpression *>(bnode.storage);
    const Span<const bNodeSocket *> expr_input_bsockets = bnode.input_sockets().take_front(
        storage.expression_items.items_num);
    const Span<const bNodeSocket *> variable_input_bsockets =
        bnode.input_sockets().drop_front(storage.expression_items.items_num + 1).drop_back(1);
    const Span<const bNodeSocket *> expr_output_bsockets = bnode.output_sockets().drop_back(1);

    Vector<lf::FunctionNode *> lf_expr_nodes;

    for (const int expr_index : IndexRange(storage.expression_items.items_num)) {
      const bNodeSocket &expr_bsocket = *expr_input_bsockets[expr_index];
      const bNodeSocket &result_bsocket = *expr_output_bsockets[expr_index];

      auto &expr_fn = scope_.construct<LazyFunctionForExpressionNode>(bnode, expr_index);
      lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(expr_fn);
      lf_expr_nodes.append(&lf_node);
      lf::InputSocket &lf_expr_input = lf_node.input(expr_fn.expression_input_i_);
      lf::OutputSocket &lf_result_output = lf_node.output(expr_fn.result_output_i_);
      lf::InputSocket &lf_result_usage_input = lf_node.input(expr_fn.result_usage_input_i_);

      graph_params.lf_inputs_by_bsocket.add(&expr_bsocket, &lf_expr_input);
      graph_params.lf_output_by_bsocket.add(&result_bsocket, &lf_result_output);
      mapping_->bsockets_by_lf_socket_map.add(&lf_expr_input, &expr_bsocket);
      graph_params.socket_usage_inputs.add(&lf_node.input(expr_fn.result_usage_input_i_));
      graph_params.usage_by_bsocket.add(&expr_bsocket,
                                        &lf_node.output(expr_fn.expression_usage_output_i_));

      if (lf::OutputSocket *lf_result_is_used = graph_params.usage_by_bsocket.lookup_default(
              &result_bsocket, nullptr))
      {
        graph_params.lf_graph.add_link(*lf_result_is_used, lf_result_usage_input);
      }
      else {
        static const bool static_false = false;
        lf_result_usage_input.set_default_value(&static_false);
      }

      for (const int variable_i : IndexRange(storage.input_items.items_num)) {
        const bNodeSocket &variable_bsocket = *variable_input_bsockets[variable_i];
        lf::InputSocket &lf_variable_input = lf_node.input(expr_fn.variable_inputs_[variable_i]);
        graph_params.lf_inputs_by_bsocket.add(&variable_bsocket, &lf_variable_input);
        mapping_->bsockets_by_lf_socket_map.add(&lf_variable_input, &variable_bsocket);
      }
    }

    for (const int variable_i : IndexRange(storage.input_items.items_num)) {
      const bNodeSocket &variable_bsocket = *variable_input_bsockets[variable_i];
      Vector<lf::OutputSocket *> lf_variable_usages;
      for (lf::FunctionNode *lf_expr_node : lf_expr_nodes) {
        const auto &expr_fn = static_cast<const LazyFunctionForExpressionNode &>(
            lf_expr_node->function());
        lf_variable_usages.append(
            &lf_expr_node->output(expr_fn.variable_usage_outputs_[variable_i]));
      }
      lf::OutputSocket *lf_combined_usage = this->or_socket_usages(lf_variable_usages,
                                                                   graph_params);
      graph_params.usage_by_bsocket.add(&variable_bsocket, lf_combined_usage);
    }
  }

  /**
   * The Modal Timer and Modal Event nodes have the same side effect logic: a single "Enable" input
   * that has to be evaluated even when the single output is unused, because it controls whether
   * the node tool keeps running.
   */
  void build_modal_node_tool_node(const bNode &bnode,
                                  std::unique_ptr<LazyFunction> lazy_function,
                                  BuildGraphParams &graph_params)
  {
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    this->add_to_socket_map(graph_params, bnode.input_socket(0), lf_node.input(0));
    this->add_to_socket_map(graph_params, bnode.output_socket(0), lf_node.output(0));

    lf::OutputSocket *lf_usage = nullptr;
    if (tree_zones_->get_zone_by_node(bnode.identifier)) {
      /* In zones the node is not a side-effect node (see #build_root_graph), so it is only
       * evaluated when its output is used. */
      lf_usage = graph_params.usage_by_bsocket.lookup_default(&bnode.output_socket(0), nullptr);
    }
    else {
      /* The node is evaluated whenever the node group is evaluated, so the "Enable" input is used
       * whenever any group output is used. */
      lf_usage = this->or_socket_usages(group_output_used_sockets_, graph_params);
    }
    if (lf_usage) {
      graph_params.usage_by_bsocket.add(&bnode.input_socket(0), lf_usage);
    }
  }

  void build_index_switch_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    std::unique_ptr<LazyFunction> lazy_function = get_index_switch_node_lazy_function(
        bnode, *lf_graph_info_);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    scope_.add(std::move(lazy_function));

    for (const int i : bnode.input_sockets().drop_back(1).index_range()) {
      this->add_to_socket_map(graph_params, bnode.input_socket(i), lf_node.input(i));
    }
    this->add_to_socket_map(graph_params, bnode.output_socket(0), lf_node.output(0));

    this->build_index_switch_node_socket_usage(bnode, graph_params);
  }

  void build_index_switch_node_socket_usage(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const bNodeSocket &index_socket = bnode.input_socket(0);
    const int items_num = bnode.input_sockets().size() - 1;

    lf::OutputSocket *output_is_used = graph_params.usage_by_bsocket.lookup_default(
        &bnode.output_socket(0), nullptr);
    if (output_is_used == nullptr) {
      return;
    }
    graph_params.usage_by_bsocket.add(&index_socket, output_is_used);
    if (index_socket.is_directly_linked()) {
      /* The condition input is dynamic, so the usage of the other inputs is as well. */
      auto usage_fn = std::make_unique<LazyFunctionForIndexSwitchSocketUsage>(bnode);
      lf::Node &lf_node = graph_params.lf_graph.add_function(*usage_fn);
      scope_.add(std::move(usage_fn));

      graph_params.lf_inputs_by_bsocket.add(&index_socket, &lf_node.input(0));
      for (const int i : IndexRange(items_num)) {
        graph_params.usage_by_bsocket.add(&bnode.input_socket(i + 1), &lf_node.output(i));
      }
    }
    else {
      const int index = index_socket.default_value_typed<bNodeSocketValueInt>()->value;
      if (IndexRange(items_num).contains(index)) {
        graph_params.usage_by_bsocket.add(&bnode.input_socket(index + 1), output_is_used);
      }
    }
  }

  void build_warning_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto lazy_function_ptr = get_warning_node_lazy_function(bnode);
    LazyFunction &lazy_function = *lazy_function_ptr;
    scope_.add(std::move(lazy_function_ptr));

    lf::Node &lf_node = graph_params.lf_graph.add_function(lazy_function);

    for (const int i : bnode.input_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.input_socket(i), lf_node.input(i));
    }
    for (const int i : bnode.output_sockets().index_range()) {
      this->add_to_socket_map(graph_params, bnode.output_socket(i), lf_node.output(i));
    }

    const bNodeSocket &output_bsocket = bnode.output_socket(0);

    lf::OutputSocket *lf_usage = nullptr;
    if (output_bsocket.is_directly_linked()) {
      /* The warning node is only used if the output socket is used. */
      lf_usage = graph_params.usage_by_bsocket.lookup_default(&output_bsocket, nullptr);
    }
    else {
      /* The warning node is used if any of the output sockets is used. */
      lf_usage = this->or_socket_usages(group_output_used_sockets_, graph_params);
    }
    if (lf_usage) {
      for (const bNodeSocket *socket : bnode.input_sockets()) {
        graph_params.usage_by_bsocket.add(socket, lf_usage);
      }
    }
  }

  void build_menu_switch_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const NodeMenuSwitch &storage = *static_cast<NodeMenuSwitch *>(bnode.storage);

    /* The menu-switch node uses separate lazy-functions for the main output and all the boolean
     * outputs. This leads to better lazy evaluation in some cases because the boolean outputs more
     * obviously only depend on the menu input (and not on all the value inputs). */
    std::unique_ptr<LazyFunction> value_fn = get_menu_switch_node_lazy_function(bnode,
                                                                                *lf_graph_info_);
    std::unique_ptr<LazyFunction> bools_fn = get_menu_switch_node_boolean_outputs_lazy_function(
        bnode, *lf_graph_info_);

    lf::FunctionNode &lf_value_node = graph_params.lf_graph.add_function(*value_fn);
    lf::FunctionNode &lf_bools_node = graph_params.lf_graph.add_function(*bools_fn);
    scope_.add(std::move(value_fn));
    scope_.add(std::move(bools_fn));

    for (const int i : bnode.input_sockets().index_range().drop_back(1)) {
      const bNodeSocket &bsocket = bnode.input_socket(i);
      this->add_to_socket_map(graph_params, bsocket, lf_value_node.input(i));
    }
    this->add_to_socket_map(graph_params, bnode.input_socket(0), lf_bools_node.input(0));

    this->add_to_socket_map(graph_params, bnode.output_socket(0), lf_value_node.output(0));

    for (const int i : IndexRange(storage.enum_definition.items_num)) {
      const bNodeSocket &bsocket = bnode.output_socket(i + 1);
      this->add_to_socket_map(graph_params, bsocket, lf_bools_node.output(i));
    }

    this->build_menu_switch_node_socket_usage(bnode, graph_params);
  }

  void build_menu_switch_node_socket_usage(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const NodeMenuSwitch &storage = *static_cast<NodeMenuSwitch *>(bnode.storage);
    const NodeEnumDefinition &enum_def = storage.enum_definition;

    const bNodeSocket *switch_input_bsocket = bnode.input_sockets()[0];
    Vector<const bNodeSocket *> input_bsockets(enum_def.items_num);
    for (const int i : IndexRange(enum_def.items_num)) {
      input_bsockets[i] = bnode.input_sockets()[i + 1];
    }
    const bNodeSocket *output_bsocket = bnode.output_sockets()[0];

    /* The menu input is used when any of the outputs is used. The other value inputs are used only
     * if the value output is used (regardless of whether the boolean outputs are used). */
    Vector<lf::OutputSocket *> all_output_usages;
    for (const bNodeSocket *output_socket : bnode.output_sockets()) {
      if (lf::OutputSocket *lf_usage = graph_params.usage_by_bsocket.lookup_default(output_socket,
                                                                                    nullptr))
      {
        all_output_usages.append_non_duplicates(lf_usage);
      }
    }
    if (lf::OutputSocket *menu_is_used_socket = this->or_socket_usages(all_output_usages,
                                                                       graph_params))
    {
      graph_params.usage_by_bsocket.add(switch_input_bsocket, menu_is_used_socket);
    }

    lf::OutputSocket *output_is_used_socket = graph_params.usage_by_bsocket.lookup_default(
        output_bsocket, nullptr);
    if (output_is_used_socket == nullptr) {
      return;
    }
    if (switch_input_bsocket->is_directly_linked()) {
      /* The condition input is dynamic, so the usage of the other inputs is as well. */
      std::unique_ptr<LazyFunction> lazy_function =
          get_menu_switch_node_socket_usage_lazy_function(bnode);
      lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*lazy_function);
      scope_.add(std::move(lazy_function));

      graph_params.lf_inputs_by_bsocket.add(switch_input_bsocket, &lf_node.input(0));
      for (const int i : IndexRange(enum_def.items_num)) {
        graph_params.usage_by_bsocket.add(input_bsockets[i], &lf_node.output(i));
      }
    }
    else {
      const auto &menu_value_dna = *switch_input_bsocket->default_value_typed<bNodeSocketValueMenu>();
      /* DNA runtime_flag only — avoid dynamic_cast on declaration (RTTI can throw mid-update).
       * Do not treat a multi-bit identifier (3, 5, 6, ...) as a bit-field when multi is off. */
      const bool source_multi = (menu_value_dna.runtime_flag & bke::NODE_MENU_MULTI_SELECTION) != 0;
      const nodes::MenuValue condition = nodes::MenuValue(menu_value_dna.value, source_multi)
                                             .normalized(source_multi,
                                                         enum_def.items_num,
                                                         [&](const int i) {
                                                           return enum_def.items()[i].identifier;
                                                         });
      for (const int i : IndexRange(enum_def.items_num)) {
        const NodeEnumItem &enum_item = enum_def.items()[i];
        if (condition.item_is_selected(enum_item.identifier)) {
          graph_params.usage_by_bsocket.add(input_bsockets[i], output_is_used_socket);
          if (!condition.multi_selection) {
            break;
          }
        }
      }
    }
  }

  void build_evaluate_closure_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    const EvaluateClosureFunction function = build_evaluate_closure_node_lazy_function(scope_,
                                                                                       bnode);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(*function.lazy_function);
    const int inputs_num = bnode.input_sockets().size() - 1;
    const int outputs_num = bnode.output_sockets().size() - 1;
    BLI_assert(inputs_num == function.indices.inputs.main.size());
    BLI_assert(inputs_num == function.indices.outputs.input_usages.size());
    BLI_assert(outputs_num == function.indices.outputs.main.size());
    BLI_assert(outputs_num == function.indices.inputs.output_usages.size());

    mapping_->possible_side_effect_node_map.add(bnode.identifier, &lf_node);

    for (const int i : IndexRange(inputs_num)) {
      const bNodeSocket &bsocket = bnode.input_socket(i);
      lf::InputSocket &lf_socket = lf_node.input(function.indices.inputs.main[i]);
      this->add_to_socket_map(graph_params, bsocket, lf_socket);
      graph_params.usage_by_bsocket.add(&bsocket,
                                        &lf_node.output(function.indices.outputs.input_usages[i]));
    }
    for (const int i : IndexRange(outputs_num)) {
      const bNodeSocket &bsocket = bnode.output_socket(i);
      lf::OutputSocket &lf_socket = lf_node.output(function.indices.outputs.main[i]);
      this->add_to_socket_map(graph_params, bsocket, lf_socket);
      lf::InputSocket &lf_usage_socket = lf_node.input(function.indices.inputs.output_usages[i]);
      graph_params.socket_usage_inputs.add(&lf_usage_socket);
      if (lf::OutputSocket *output_is_used = graph_params.usage_by_bsocket.lookup(&bsocket)) {
        graph_params.lf_graph.add_link(*output_is_used, lf_usage_socket);
      }
      else {
        static const bool static_false = false;
        lf_usage_socket.set_default_value(&static_false);
      }
    }
    for (const auto item : function.indices.inputs.reference_set_by_output.items()) {
      const bNodeSocket &bsocket = bnode.output_socket(item.key);
      lf_graph_info_->mapping
          .lf_input_index_for_reference_set_for_output[bsocket.index_in_all_outputs()] =
          item.value;
      graph_params.lf_reference_set_input_by_output.add(&bsocket, &lf_node.input(item.value));
    }
  }

  void build_undefined_node(const bNode &bnode, BuildGraphParams &graph_params)
  {
    auto &lazy_function = scope_.construct<LazyFunctionForUndefinedNode>(
        bnode, mapping_->lf_index_by_bsocket);
    lf::FunctionNode &lf_node = graph_params.lf_graph.add_function(lazy_function);

    for (const bNodeSocket *bsocket : bnode.output_sockets()) {
      const int lf_index = mapping_->lf_index_by_bsocket[bsocket->index_in_tree()];
      if (lf_index == -1) {
        continue;
      }
      this->add_to_socket_map(graph_params, *bsocket, lf_node.output(lf_index));
    }
  }

  void add_to_socket_map(BuildGraphParams &graph_params,
                         const bNodeSocket &bsocket,
                         lf::InputSocket &lf_socket)
  {
    graph_params.lf_inputs_by_bsocket.add(&bsocket, &lf_socket);
    mapping_->bsockets_by_lf_socket_map.add(&lf_socket, &bsocket);
  }

  void add_to_socket_map(BuildGraphParams &graph_params,
                         const bNodeSocket &bsocket,
                         lf::OutputSocket &lf_socket)
  {
    graph_params.lf_output_by_bsocket.add(&bsocket, &lf_socket);
    mapping_->bsockets_by_lf_socket_map.add(&lf_socket, &bsocket);
  }

  struct TypeWithLinks {
    const bke::bNodeSocketType *typeinfo;
    Vector<const bNodeLink *> links;
  };

  void insert_links_from_socket(const bNodeSocket &from_bsocket,
                                lf::OutputSocket &from_lf_socket,
                                BuildGraphParams &graph_params)
  {
    if (from_bsocket.owner_node().is_dangling_reroute()) {
      return;
    }

    const bke::bNodeSocketType &from_typeinfo = *from_bsocket.typeinfo;

    /* Group available target sockets by type so that they can be handled together. */
    const Vector<TypeWithLinks> types_with_links = this->group_link_targets_by_type(from_bsocket);

    for (const TypeWithLinks &type_with_links : types_with_links) {
      if (!type_with_links.typeinfo) {
        continue;
      }
      if (!type_with_links.typeinfo->geometry_nodes_default_value) {
        continue;
      }
      const bke::bNodeSocketType &to_typeinfo = *type_with_links.typeinfo;
      const Span<const bNodeLink *> links = type_with_links.links;

      lf::OutputSocket *converted_from_lf_socket = this->insert_type_conversion_if_necessary(
          from_lf_socket, from_typeinfo, to_typeinfo, graph_params.lf_graph);

      for (const bNodeLink *link : links) {
        const Vector<lf::InputSocket *> lf_link_targets = this->find_link_targets(*link,
                                                                                  graph_params);
        if (converted_from_lf_socket == nullptr) {
          for (lf::InputSocket *to_lf_socket : lf_link_targets) {
            to_lf_socket->set_default_value(to_typeinfo.geometry_nodes_default_value);
          }
        }
        else {
          for (lf::InputSocket *to_lf_socket : lf_link_targets) {
            graph_params.lf_graph.add_link(*converted_from_lf_socket, *to_lf_socket);
          }
        }
      }
    }
  }

  Vector<TypeWithLinks> group_link_targets_by_type(const bNodeSocket &from_bsocket)
  {
    const Span<const bNodeLink *> links_from_bsocket = from_bsocket.directly_linked_links();
    Vector<TypeWithLinks> types_with_links;
    for (const bNodeLink *link : links_from_bsocket) {
      if (link->is_muted()) {
        continue;
      }
      if (!link->is_available()) {
        continue;
      }
      const bNodeSocket &to_bsocket = *link->tosock;
      bool inserted = false;
      for (TypeWithLinks &types_with_links : types_with_links) {
        if (types_with_links.typeinfo == to_bsocket.typeinfo) {
          types_with_links.links.append(link);
          inserted = true;
          break;
        }
      }
      if (inserted) {
        continue;
      }
      types_with_links.append({to_bsocket.typeinfo, {link}});
    }
    return types_with_links;
  }

  Vector<lf::InputSocket *> find_link_targets(const bNodeLink &link,
                                              const BuildGraphParams &graph_params)
  {
    if (lf::InputSocket *lf_input_socket = graph_params.lf_input_by_border_link.lookup_default(
            &link, nullptr))
    {
      return {lf_input_socket};
    }

    const bNodeSocket &to_bsocket = *link.tosock;
    if (graph_params.skip_insert_links_to_bsockets.contains(&to_bsocket)) {
      return {};
    }
    if (to_bsocket.is_multi_input()) {
      /* TODO: Cache this index on the link. */
      int link_index = 0;
      for (const bNodeLink *multi_input_link : to_bsocket.directly_linked_links()) {
        if (multi_input_link == &link) {
          break;
        }
        if (multi_input_link->is_muted() || !multi_input_link->fromsock->is_available() ||
            multi_input_link->fromnode->is_dangling_reroute())
        {
          continue;
        }
        link_index++;
      }
      if (to_bsocket.owner_node().is_muted()) {
        if (link_index == 0) {
          return Vector<lf::InputSocket *>(graph_params.lf_inputs_by_bsocket.lookup(&to_bsocket));
        }
      }
      else {
        lf::InputSocket *lf_multi_input_socket =
            graph_params.lf_input_by_multi_input_link.lookup_default(&link, nullptr);
        if (!lf_multi_input_socket) {
          return {};
        }
        return {lf_multi_input_socket};
      }
    }
    else {
      return Vector<lf::InputSocket *>(graph_params.lf_inputs_by_bsocket.lookup(&to_bsocket));
    }
    return {};
  }

  lf::OutputSocket *insert_type_conversion_if_necessary(lf::OutputSocket &from_socket,
                                                        const bke::bNodeSocketType &from_typeinfo,
                                                        const bke::bNodeSocketType &to_typeinfo,
                                                        lf::Graph &lf_graph)
  {
    if (from_typeinfo.type == to_typeinfo.type) {
      return &from_socket;
    }
    if (const LazyFunction *conversion_fn = build_implicit_conversion_lazy_function(
            from_typeinfo, to_typeinfo, scope_))
    {
      lf::Node &conversion_node = lf_graph.add_function(*conversion_fn);
      lf_graph.add_link(from_socket, conversion_node.input(0));
      return &conversion_node.output(0);
    }
    return nullptr;
  }

  void add_default_inputs(BuildGraphParams &graph_params)
  {
    for (auto item : graph_params.lf_inputs_by_bsocket.items()) {
      const bNodeSocket &bsocket = *item.key;
      const Span<lf::InputSocket *> lf_sockets = item.value;
      for (lf::InputSocket *lf_socket : lf_sockets) {
        if (lf_socket->origin() != nullptr) {
          /* Is linked already. */
          continue;
        }
        this->add_default_input(bsocket, *lf_socket, graph_params);
      }
    }
  }

  void add_default_input(const bNodeSocket &input_bsocket,
                         lf::InputSocket &input_lf_socket,
                         BuildGraphParams &graph_params)
  {
    if (this->try_add_implicit_input(input_bsocket, input_lf_socket, graph_params)) {
      return;
    }
    const bke::bNodeSocketType &stype = *input_bsocket.typeinfo;
    if (stype.get_geometry_nodes_cpp_value == nullptr) {
      input_lf_socket.set_default_value(&scope_.construct<SocketValueVariant>());
      return;
    }
    /* Hidden curve/ramp sockets keep their editor in node storage (RGB Curves, Color Ramp).
     * A null pointer tells the multi-function to use that storage. Visible sockets, including
     * constant nodes and Index Switch items, pass the socket value. */
    if (ELEM(input_bsocket.type, SOCK_CURVE, SOCK_COLOR_RAMP) &&
        (input_bsocket.flag & SOCK_HIDE_VALUE) && !input_bsocket.owner_node().is_group())
    {
      SocketValueVariant value = (input_bsocket.type == SOCK_CURVE) ?
                                     SocketValueVariant::from(static_cast<CurveMapping *>(nullptr)) :
                                     SocketValueVariant::from(static_cast<ColorBand *>(nullptr));
      input_lf_socket.set_default_value(&scope_.add_value(std::move(value)));
      return;
    }
    input_lf_socket.set_default_value(
        &scope_.add_value(stype.get_geometry_nodes_cpp_value(input_bsocket.default_value)));
  }

  bool try_add_implicit_input(const bNodeSocket &input_bsocket,
                              lf::InputSocket &input_lf_socket,
                              BuildGraphParams &graph_params)
  {
    const bNode &bnode = input_bsocket.owner_node();
    const SocketDeclaration *socket_decl = input_bsocket.runtime->declaration;
    if (socket_decl == nullptr) {
      return false;
    }
    if (socket_decl->default_input_type == NODE_DEFAULT_INPUT_VALUE) {
      return false;
    }
    lf::LazyFunction *lazy_function = nullptr;
    if (std::optional<ImplicitInputValueFn> implicit_input_fn = get_implicit_input_value_fn(
            socket_decl->default_input_type))
    {
      std::function<void(void *)> init_fn = [&bnode, implicit_input_fn](void *r_value) {
        (*implicit_input_fn)(bnode, r_value);
      };
      const CPPType &type = input_lf_socket.type();
      lazy_function = &scope_.construct<LazyFunctionForImplicitInput>(type, std::move(init_fn));
    }
    else if (socket_decl->default_input_type == NODE_DEFAULT_INPUT_SCENE_FRAME) {
      if (input_bsocket.type == SOCK_INT) {
        static LazyFunctionForImplicitSceneFrame<int> scene_frame_int;
        lazy_function = &scene_frame_int;
      }
      else if (input_bsocket.type == SOCK_FLOAT) {
        static LazyFunctionForImplicitSceneFrame<float> scene_frame_float;
        lazy_function = &scene_frame_float;
      }
    }
    else if (socket_decl->default_input_type == NODE_DEFAULT_INPUT_SELF_OBJECT) {
      if (input_bsocket.type == SOCK_OBJECT) {
        static LazyFunctionForImplicitSelfObject self_object;
        lazy_function = &self_object;
      }
    }
    if (!lazy_function) {
      return false;
    }
    lf::Node &lf_node = graph_params.lf_graph.add_function(*lazy_function);
    graph_params.lf_graph.add_link(lf_node.output(0), input_lf_socket);
    return true;
  }

  /**
   * Every output geometry socket that may propagate attributes has to know which attributes
   * should be propagated. Therefore, every one of these outputs gets a corresponding attribute
   * set input.
   */
  void build_root_reference_set_inputs(lf::Graph &lf_graph)
  {
    const rl::RelationsInNode &tree_relations = reference_lifetimes_.tree_relations;
    Vector<int> output_indices;
    for (const rl::DataPropagation &relation : tree_relations.data_propagations) {
      output_indices.append_non_duplicates(relation.to_output);
    }

    for (const int i : output_indices.index_range()) {
      const int output_index = output_indices[i];
      const StringRef name = btree_.interface_outputs()[output_index]->name();
      lf::GraphInputSocket &lf_socket = lf_graph.add_input(
          CPPType::get<GeometryNodesReferenceSet>(), "Propagate: " + name);
      reference_set_by_output_.add(output_index, &lf_socket);
    }
  }

  /**
   * Combine multiple socket usages with a logical or. Inserts a new node for that purpose if
   * necessary.
   */
  lf::OutputSocket *or_socket_usages(const Span<lf::OutputSocket *> usages,
                                     BuildGraphParams &graph_params)
  {
    if (usages.is_empty()) {
      return nullptr;
    }
    if (usages.size() == 1) {
      return usages[0];
    }

    /* Sort usages to produce a deterministic key for the same set of sockets. */
    Vector<lf::OutputSocket *> usages_sorted(usages);
    std::ranges::sort(usages_sorted);
    return graph_params.socket_usages_combination_cache.lookup_or_add_cb(
        std::move(usages_sorted), [&]() {
          auto &logical_or_fn = scope_.construct<LazyFunctionForLogicalOr>(usages.size());
          lf::Node &logical_or_node = graph_params.lf_graph.add_function(logical_or_fn);

          for (const int i : usages_sorted.index_range()) {
            graph_params.lf_graph.add_link(*usages_sorted[i], logical_or_node.input(i));
          }
          return &logical_or_node.output(0);
        });
  }

  void build_output_socket_usages(const bNode &bnode, BuildGraphParams &graph_params)
  {
    /* Output sockets are used when any of their linked inputs are used. */
    for (const bNodeSocket *socket : bnode.output_sockets()) {
      if (!socket->is_available()) {
        continue;
      }
      /* Determine when linked target sockets are used. */
      Vector<lf::OutputSocket *> target_usages;
      for (const bNodeLink *link : socket->directly_linked_links()) {
        if (!link->is_used()) {
          continue;
        }
        const bNodeSocket &target_socket = *link->tosock;
        if (lf::OutputSocket *is_used_socket = graph_params.usage_by_bsocket.lookup_default(
                &target_socket, nullptr))
        {
          target_usages.append_non_duplicates(is_used_socket);
        }
      }
      /* Combine target socket usages into the usage of the current socket. */
      graph_params.usage_by_bsocket.add(socket,
                                        this->or_socket_usages(target_usages, graph_params));
    }
  }

  void build_group_input_usages(BuildGraphParams &graph_params)
  {
    const Span<const bNode *> group_input_nodes = btree_.group_input_nodes();
    for (const int i : btree_.interface_inputs().index_range()) {
      Vector<lf::OutputSocket *> target_usages;
      for (const bNode *group_input_node : group_input_nodes) {
        if (lf::OutputSocket *lf_socket = graph_params.usage_by_bsocket.lookup_default(
                &group_input_node->output_socket(i), nullptr))
        {
          target_usages.append_non_duplicates(lf_socket);
        }
      }

      lf::OutputSocket *lf_socket = this->or_socket_usages(target_usages, graph_params);
      lf::InputSocket *lf_group_output = const_cast<lf::InputSocket *>(
          group_input_usage_sockets_[i]);
      InputUsageHint input_usage_hint;
      if (lf_socket == nullptr) {
        static const bool static_false = false;
        lf_group_output->set_default_value(&static_false);
        input_usage_hint.type = InputUsageHintType::Never;
      }
      else {
        graph_params.lf_graph.add_link(*lf_socket, *lf_group_output);
        if (lf_socket->node().is_interface()) {
          /* Can support slightly more complex cases where it depends on more than one output in
           * the future. */
          input_usage_hint.type = InputUsageHintType::DependsOnOutput;
          input_usage_hint.output_dependencies = {
              group_output_used_sockets_.first_index_of(lf_socket)};
        }
        else {
          input_usage_hint.type = InputUsageHintType::DynamicSocket;
        }
      }
      lf_graph_info_->mapping.group_input_usage_hints.append(std::move(input_usage_hint));
    }
  }

  /**
   * By depending on "the future" (whether a specific socket is used in the future), it is
   * possible to introduce cycles in the graph. This function finds those cycles and breaks them
   * by removing specific links.
   *
   * Example for a cycle: There is a `Distribute Points on Faces` node and its `Normal` output is
   * only used when the number of generated points is larger than 1000 because of some switch
   * node later in the tree. In this case, to know whether the `Normal` output is needed, one
   * first has to compute the points, but for that one has to know whether the normal information
   * has to be added to the points. The fix is to always add the normal information in this case.
   */
  void fix_link_cycles(lf::Graph &lf_graph, const Set<lf::InputSocket *> &socket_usage_inputs)
  {
    lf_graph.update_socket_indices();
    const int sockets_num = lf_graph.socket_num();

    struct SocketState {
      bool done = false;
      bool in_stack = false;
    };

    Array<SocketState> socket_states(sockets_num);

    Vector<lf::Socket *> lf_sockets_to_check;
    for (lf::Node *lf_node : lf_graph.nodes()) {
      if (lf_node->is_function()) {
        for (lf::OutputSocket *lf_socket : lf_node->outputs()) {
          if (lf_socket->targets().is_empty()) {
            lf_sockets_to_check.append(lf_socket);
          }
        }
      }
      if (lf_node->outputs().is_empty()) {
        for (lf::InputSocket *lf_socket : lf_node->inputs()) {
          lf_sockets_to_check.append(lf_socket);
        }
      }
    }
    Vector<lf::Socket *> lf_socket_stack;
    while (!lf_sockets_to_check.is_empty()) {
      lf::Socket *lf_inout_socket = lf_sockets_to_check.last();
      lf::Node &lf_node = lf_inout_socket->node();
      SocketState &state = socket_states[lf_inout_socket->index_in_graph()];

      if (!state.in_stack) {
        lf_socket_stack.append(lf_inout_socket);
        state.in_stack = true;
      }

      Vector<lf::Socket *, 16> lf_origin_sockets;
      if (lf_inout_socket->is_input()) {
        lf::InputSocket &lf_input_socket = lf_inout_socket->as_input();
        if (lf::OutputSocket *lf_origin_socket = lf_input_socket.origin()) {
          lf_origin_sockets.append(lf_origin_socket);
        }
      }
      else {
        lf::OutputSocket &lf_output_socket = lf_inout_socket->as_output();
        if (lf_node.is_function()) {
          lf::FunctionNode &lf_function_node = static_cast<lf::FunctionNode &>(lf_node);
          const lf::LazyFunction &fn = lf_function_node.function();
          fn.possible_output_dependencies(
              lf_output_socket.index(), [&](const Span<int> input_indices) {
                for (const int input_index : input_indices) {
                  lf_origin_sockets.append(&lf_node.input(input_index));
                }
              });
        }
      }

      bool pushed_socket = false;
      bool detected_cycle = false;
      for (lf::Socket *lf_origin_socket : lf_origin_sockets) {
        if (socket_states[lf_origin_socket->index_in_graph()].in_stack) {
          /* A cycle has been detected. The cycle is broken by removing a link and replacing it
           * with a constant "true" input. This can only affect inputs which determine whether a
           * specific value is used. Therefore, setting it to a constant true can result in more
           * computation later, but does not change correctness.
           *
           * After the cycle is broken, the cycle-detection is "rolled back" to the socket where
           * the first socket of the cycle was found. This is necessary in case another cycle
           * goes through this socket. */

          detected_cycle = true;
          const int index_in_socket_stack = lf_socket_stack.first_index_of(lf_origin_socket);
          const int index_in_sockets_to_check = lf_sockets_to_check.first_index_of(
              lf_origin_socket);
          const Span<lf::Socket *> cycle = lf_socket_stack.as_span().drop_front(
              index_in_socket_stack);

          bool broke_cycle = false;
          for (lf::Socket *lf_cycle_socket : cycle) {
            if (lf_cycle_socket->is_input() &&
                socket_usage_inputs.contains(&lf_cycle_socket->as_input()))
            {
              lf::InputSocket &lf_cycle_input_socket = lf_cycle_socket->as_input();
              lf_graph.clear_origin(lf_cycle_input_socket);
              static const bool static_true = true;
              lf_cycle_input_socket.set_default_value(&static_true);
              broke_cycle = true;
            }
            /* This is actually removed from the stack when it is resized below. */
            SocketState &lf_cycle_socket_state = socket_states[lf_cycle_socket->index_in_graph()];
            lf_cycle_socket_state.in_stack = false;
          }
          if (!broke_cycle) {
            BLI_assert_unreachable();
          }
          /* Roll back algorithm by removing the sockets that corresponded to the cycle from the
           * stacks. */
          lf_socket_stack.resize(index_in_socket_stack);
          /* The +1 is there so that the socket itself is not removed. */
          lf_sockets_to_check.resize(index_in_sockets_to_check + 1);
          break;
        }
        if (!socket_states[lf_origin_socket->index_in_graph()].done) {
          lf_sockets_to_check.append(lf_origin_socket);
          pushed_socket = true;
        }
      }
      if (detected_cycle) {
        continue;
      }
      if (pushed_socket) {
        continue;
      }

      state.done = true;
      state.in_stack = false;
      lf_sockets_to_check.pop_last();
      lf_socket_stack.pop_last();
    }
  }
};

GeometryNodesLazyFunctionGraphInfo::GeometryNodesLazyFunctionGraphInfo(const char *debug_name)
    : graph(debug_name)
{
}

static std::shared_ptr<GeometryNodesLazyFunctionGraphInfo>
ensure_geometry_nodes_lazy_function_graph_impl(const bNodeTree &btree)
{
  btree.ensure_topology_cache();
  btree.ensure_interface_cache();

  if (btree.has_available_link_cycle()) {
    return nullptr;
  }
  if (btree.type != NTREE_GEOMETRY) {
    /* It's possible to get into this situation when localizing a linked node group that is
     * missing (#133524). */
    return nullptr;
  }
  const bNodeTreeZones *tree_zones = btree.zones();
  if (tree_zones == nullptr) {
    return nullptr;
  }
  for (const bNodeTreeZone *zone : tree_zones->zones) {
    if (zone->input_node() == nullptr || zone->output_node() == nullptr) {
      /* Simulations and repeats need input and output nodes. */
      return nullptr;
    }
  }
  if (const ID *id_orig = DEG_get_original(&btree.id)) {
    if (id_orig->tag & ID_TAG_MISSING) {
      return nullptr;
    }
  }
  for (const bNodeTreeInterfaceSocket *interface_bsocket : btree.interface_inputs()) {
    const bke::bNodeSocketType &typeinfo = interface_bsocket->socket_typeinfo();
    /* Color Ramp and Curve have no geometry-field default. They stay on the socket
     * and must not drop the whole group graph. */
    if (&typeinfo == &bke::NodeSocketTypeUndefined ||
        (!typeinfo.geometry_nodes_default_value &&
         !ELEM(typeinfo.type, SOCK_COLOR_RAMP, SOCK_CURVE)))
    {
      return nullptr;
    }
  }
  for (const bNodeTreeInterfaceSocket *interface_bsocket : btree.interface_outputs()) {
    const bke::bNodeSocketType &typeinfo = interface_bsocket->socket_typeinfo();
    if (&typeinfo == &bke::NodeSocketTypeUndefined ||
        (!typeinfo.geometry_nodes_default_value &&
         !ELEM(typeinfo.type, SOCK_COLOR_RAMP, SOCK_CURVE)))
    {
      return nullptr;
    }
  }

  /* Make a copy of the node tree so that the execution graph can be independent of the original
   * tree. */
  std::shared_ptr<bNodeTree> btree_copy{
      bke::node_tree_copy_tree_ex(btree, nullptr, false),
      [](bNodeTree *btree) { BKE_id_free(nullptr, &btree->id); }};

  auto lf_graph_info = std::make_shared<GeometryNodesLazyFunctionGraphInfo>(
      BKE_id_name(btree_copy->id));
  lf_graph_info->tree = btree_copy;

  if (const bNodeTree *original_tree = DEG_get_original(&btree)) {
    lf_graph_info->original_tree_session_uid = original_tree->id.session_uid;
  }
  else {
    lf_graph_info->original_tree_session_uid = btree.id.session_uid;
  }

  btree_copy->ensure_topology_cache();
  BLI_assert(btree.all_sockets().size() == btree_copy->all_sockets().size());

  btree_copy->runtime->self_geometry_nodes_lazy_function_graph_info = lf_graph_info.get();

  /* ID copy remaps a group node that points at this tree onto the copy. The build
   * stack must include that copy, or the self node looks like a new tree and this
   * function copies it again until the stack overflows. */
  const GeometryNodesLazyFunctionBuildScope build_scope{btree, lf_graph_info};
  const GeometryNodesLazyFunctionBuildScope copy_scope{*btree_copy, lf_graph_info};
  GeometryNodesLazyFunctionBuilder builder{lf_graph_info};
  builder.build();
  return lf_graph_info;
}

const std::shared_ptr<const GeometryNodesLazyFunctionGraphInfo> &
ensure_geometry_nodes_lazy_function_graph(const bNodeTree &btree)
{
  btree.runtime->geometry_nodes_lazy_function_graph_info_mutex.ensure([&]() {
    btree.runtime->geometry_nodes_lazy_function_graph_info =
        ensure_geometry_nodes_lazy_function_graph_impl(btree);
  });
  return btree.runtime->geometry_nodes_lazy_function_graph_info;
}

destruct_ptr<fn::LocalUserData> GeoNodesUserData::get_local(LinearAllocator<> &allocator)
{
  return allocator.construct<GeoNodesLocalUserData>(*this);
}

void GeoNodesLocalUserData::ensure_tree_logger(const GeoNodesUserData &user_data) const
{
  if (eval_log::NodesEvalLog *log = user_data.call_data->eval_log) {
    tree_logger_.emplace(&log->get_local_tree_logger(*user_data.compute_context));
    return;
  }
  this->tree_logger_.emplace(nullptr);
}

std::optional<FoundNestedNodeID> find_nested_node_id(const GeoNodesUserData &user_data,
                                                     const int node_id)
{
  return ed::space_node::find_nested_node_id_in_root(
      *user_data.call_data->root_ntree, user_data.compute_context, node_id);
}

GeoNodesOperatorDepsgraphs::~GeoNodesOperatorDepsgraphs()
{
  if (Depsgraph *graph = this->extra) {
    DEG_graph_free(graph);
  }
}

static const ID *get_only_evaluated_id(const Depsgraph &depsgraph, const ID &id_orig)
{
  const ID *id = DEG_get_evaluated(&depsgraph, &id_orig);
  if (id == &id_orig) {
    return nullptr;
  }
  return id;
}

const ID *GeoNodesOperatorDepsgraphs::get_evaluated_id(const ID &id_orig) const
{
  if (!ID_TYPE_USE_COPY_ON_EVAL(GS(id_orig.name))) {
    return &id_orig;
  }
  if (const Depsgraph *graph = this->active) {
    if (const ID *id = get_only_evaluated_id(*graph, id_orig)) {
      return id;
    }
  }
  if (const Depsgraph *graph = this->extra) {
    if (const ID *id = get_only_evaluated_id(*graph, id_orig)) {
      return id;
    }
  }
  return nullptr;
}

const Object *GeoNodesCallData::self_object() const
{
  if (this->modifier_data) {
    return this->modifier_data->self_object;
  }
  if (this->operator_data) {
    return DEG_get_evaluated(this->operator_data->depsgraphs->active,
                             const_cast<Object *>(this->operator_data->self_object_orig));
  }
  return nullptr;
}

}  // namespace blender::nodes
