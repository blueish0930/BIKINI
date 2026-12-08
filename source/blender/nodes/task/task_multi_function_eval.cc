/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <sstream>
#include <string>

#include "BLI_color_types.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_memory_utils.hh"
#include "BLI_resource_scope.hh"
#include "BLI_serialize.hh"
#include "BLI_string_ref.hh"
#include "BLI_vector.hh"

#include "DNA_color_types.h"
#include "DNA_colorband_types.h"
#include "DNA_node_types.h"

#include "BKE_node.hh"
#include "BKE_node_enum.hh"
#include "BKE_node_runtime.hh"

#include "FN_multi_function.hh"
#include "FN_multi_function_context.hh"
#include "FN_multi_function_params.hh"

#include "NOD_menu_value.hh"
#include "NOD_multi_function.hh"
#include "NOD_shader_nodes_multi_function.hh"
#include "NOD_task.hh"

namespace blender {

namespace {

using namespace io::serialize;

double finite_double(const float v)
{
  return std::isfinite(v) ? double(v) : 0.0;
}

std::optional<double> value_to_double(const Value *v)
{
  if (!v) {
    return std::nullopt;
  }
  if (const DoubleValue *dv = v->as_double_value()) {
    return dv->value();
  }
  if (const IntValue *iv = v->as_int_value()) {
    return double(iv->value());
  }
  if (const BooleanValue *bv = v->as_boolean_value()) {
    return bv->value() ? 1.0 : 0.0;
  }
  return std::nullopt;
}

std::optional<int64_t> value_to_int(const Value *v)
{
  if (!v) {
    return std::nullopt;
  }
  if (const IntValue *iv = v->as_int_value()) {
    return iv->value();
  }
  if (const DoubleValue *dv = v->as_double_value()) {
    return int64_t(dv->value());
  }
  if (const BooleanValue *bv = v->as_boolean_value()) {
    return bv->value() ? 1 : 0;
  }
  return std::nullopt;
}

std::optional<bool> value_to_bool(const Value *v)
{
  if (!v) {
    return std::nullopt;
  }
  if (const BooleanValue *bv = v->as_boolean_value()) {
    return bv->value();
  }
  if (const IntValue *iv = v->as_int_value()) {
    return iv->value() != 0;
  }
  if (const DoubleValue *dv = v->as_double_value()) {
    return dv->value() != 0.0;
  }
  if (const StringValue *sv = v->as_string_value()) {
    return !sv->value().empty();
  }
  return std::nullopt;
}

float default_float_from_socket(const bNodeSocket *sock)
{
  if (!sock || !sock->default_value) {
    return 0.0f;
  }
  switch (sock->type) {
    case SOCK_FLOAT:
      return sock->default_value_typed<bNodeSocketValueFloat>()->value;
    case SOCK_INT:
      return float(sock->default_value_typed<bNodeSocketValueInt>()->value);
    case SOCK_BOOLEAN:
      return sock->default_value_typed<bNodeSocketValueBoolean>()->value ? 1.0f : 0.0f;
    default:
      return 0.0f;
  }
}

int default_int_from_socket(const bNodeSocket *sock)
{
  if (!sock || !sock->default_value) {
    return 0;
  }
  switch (sock->type) {
    case SOCK_INT:
      return sock->default_value_typed<bNodeSocketValueInt>()->value;
    case SOCK_FLOAT:
      return int(sock->default_value_typed<bNodeSocketValueFloat>()->value);
    case SOCK_BOOLEAN:
      return sock->default_value_typed<bNodeSocketValueBoolean>()->value ? 1 : 0;
    default:
      return 0;
  }
}

bool default_bool_from_socket(const bNodeSocket *sock)
{
  if (!sock || !sock->default_value) {
    return false;
  }
  switch (sock->type) {
    case SOCK_BOOLEAN:
      return sock->default_value_typed<bNodeSocketValueBoolean>()->value != 0;
    case SOCK_INT:
      return sock->default_value_typed<bNodeSocketValueInt>()->value != 0;
    case SOCK_FLOAT:
      return sock->default_value_typed<bNodeSocketValueFloat>()->value != 0.0f;
    default:
      return false;
  }
}

std::string default_string_from_socket(const bNodeSocket *sock)
{
  if (!sock || !sock->default_value) {
    return "";
  }
  if (sock->type == SOCK_STRING) {
    return sock->default_value_typed<bNodeSocketValueString>()->value;
  }
  return "";
}

float4 read_float_vec(const Value *v, const bNodeSocket *sock, const int dims, const float w_def)
{
  float4 out(0.0f, 0.0f, 0.0f, w_def);
  if (sock && sock->default_value) {
    if (sock->type == SOCK_VECTOR) {
      const float *dv = sock->default_value_typed<bNodeSocketValueVector>()->value;
      for (int i = 0; i < dims && i < 4; i++) {
        out[i] = dv[i];
      }
    }
    else if (sock->type == SOCK_RGBA) {
      const float *dv = sock->default_value_typed<bNodeSocketValueRGBA>()->value;
      for (int i = 0; i < dims && i < 4; i++) {
        out[i] = dv[i];
      }
    }
    else if (sock->type == SOCK_INT_VECTOR) {
      const int *dv = sock->default_value_typed<bNodeSocketValueIntVector>()->value;
      for (int i = 0; i < dims && i < 3; i++) {
        out[i] = float(dv[i]);
      }
    }
    else if (sock->type == SOCK_FLOAT) {
      const float fv = sock->default_value_typed<bNodeSocketValueFloat>()->value;
      for (int i = 0; i < dims && i < 4; i++) {
        out[i] = fv;
      }
    }
  }
  if (!v) {
    return out;
  }
  if (const ArrayValue *arr = v->as_array_value()) {
    const Span<std::shared_ptr<Value>> elems = arr->elements();
    for (int i = 0; i < dims && i < elems.size(); i++) {
      if (const auto d = value_to_double(elems[i].get())) {
        out[i] = float(*d);
      }
    }
    return out;
  }
  if (const auto d = value_to_double(v)) {
    for (int i = 0; i < dims && i < 4; i++) {
      out[i] = float(*d);
    }
  }
  return out;
}

int3 read_int_vec(const Value *v, const bNodeSocket *sock, const int dims)
{
  int3 out(0, 0, 0);
  if (sock && sock->default_value) {
    if (sock->type == SOCK_INT_VECTOR) {
      const int *dv = sock->default_value_typed<bNodeSocketValueIntVector>()->value;
      for (int i = 0; i < dims && i < 3; i++) {
        out[i] = dv[i];
      }
    }
    else if (sock->type == SOCK_VECTOR) {
      const float *dv = sock->default_value_typed<bNodeSocketValueVector>()->value;
      for (int i = 0; i < dims && i < 3; i++) {
        out[i] = int(dv[i]);
      }
    }
  }
  if (!v) {
    return out;
  }
  if (const ArrayValue *arr = v->as_array_value()) {
    const Span<std::shared_ptr<Value>> elems = arr->elements();
    for (int i = 0; i < dims && i < elems.size(); i++) {
      if (const auto iv = value_to_int(elems[i].get())) {
        out[i] = int(*iv);
      }
    }
    return out;
  }
  if (const auto iv = value_to_int(v)) {
    for (int i = 0; i < dims && i < 3; i++) {
      out[i] = int(*iv);
    }
  }
  return out;
}

math::Quaternion read_quaternion(const Value *v, const bNodeSocket *sock)
{
  if (v) {
    if (const DictionaryValue *dict = v->as_dictionary_value()) {
      if (const ArrayValue *qarr = dict->lookup_array("__quat__")) {
        const Span<std::shared_ptr<Value>> elems = qarr->elements();
        if (elems.size() >= 4) {
          const float w = float(value_to_double(elems[0].get()).value_or(1.0));
          const float x = float(value_to_double(elems[1].get()).value_or(0.0));
          const float y = float(value_to_double(elems[2].get()).value_or(0.0));
          const float z = float(value_to_double(elems[3].get()).value_or(0.0));
          return math::Quaternion(w, x, y, z);
        }
      }
    }
    if (const ArrayValue *arr = v->as_array_value()) {
      const Span<std::shared_ptr<Value>> elems = arr->elements();
      if (elems.size() == 4) {
        const float w = float(value_to_double(elems[0].get()).value_or(1.0));
        const float x = float(value_to_double(elems[1].get()).value_or(0.0));
        const float y = float(value_to_double(elems[2].get()).value_or(0.0));
        const float z = float(value_to_double(elems[3].get()).value_or(0.0));
        return math::Quaternion(w, x, y, z);
      }
      if (elems.size() == 3) {
        const float rx = float(value_to_double(elems[0].get()).value_or(0.0));
        const float ry = float(value_to_double(elems[1].get()).value_or(0.0));
        const float rz = float(value_to_double(elems[2].get()).value_or(0.0));
        return math::to_quaternion(math::EulerXYZ(float3(rx, ry, rz)));
      }
    }
  }
  if (sock && sock->default_value) {
    if (sock->type == SOCK_ROTATION) {
      const float *e = sock->default_value_typed<bNodeSocketValueRotation>()->value_euler;
      return math::to_quaternion(math::EulerXYZ(float3(e[0], e[1], e[2])));
    }
    if (sock->type == SOCK_VECTOR) {
      const float *e = sock->default_value_typed<bNodeSocketValueVector>()->value;
      return math::to_quaternion(math::EulerXYZ(float3(e[0], e[1], e[2])));
    }
  }
  return math::Quaternion::identity();
}

float4x4 read_matrix(const Value *v)
{
  float4x4 mat = float4x4::identity();
  if (v) {
    if (const ArrayValue *arr = v->as_array_value()) {
      const Span<std::shared_ptr<Value>> elems = arr->elements();
      if (elems.size() >= 16) {
        float *dst = mat.base_ptr();
        for (int i = 0; i < 16; i++) {
          dst[i] = float(value_to_double(elems[i].get()).value_or(0.0));
        }
      }
    }
  }
  return mat;
}

nodes::MenuValue read_menu_value(const Value *v, const bNodeSocket *sock)
{
  if (v) {
    if (const auto iv = value_to_int(v)) {
      return nodes::MenuValue(int32_t(*iv));
    }
    if (const StringValue *sv = v->as_string_value()) {
      if (sock && sock->type == SOCK_MENU && sock->default_value) {
        const auto *mv = sock->default_value_typed<bNodeSocketValueMenu>();
        if (mv->enum_items) {
          for (const bke::RuntimeNodeEnumItem &item : mv->enum_items->items) {
            if (item.name == sv->value()) {
              return nodes::MenuValue(item.identifier);
            }
          }
        }
      }
    }
  }
  if (sock && sock->type == SOCK_MENU && sock->default_value) {
    return nodes::MenuValue(sock->default_value_typed<bNodeSocketValueMenu>()->value);
  }
  return nodes::MenuValue(0);
}

struct OutputSlot {
  const bNodeSocket *socket = nullptr;
  const CPPType *type = nullptr;
  void *buffer = nullptr;
};

}  // namespace

bool evaluate_task_multi_function_node(bNodeTree &ntree,
                                       const StringRef node_name,
                                       const StringRef inputs_json)
{
  ntree.runtime->task_mf_result_json.clear();
  ntree.ensure_topology_cache();

  bNode *target_node = nullptr;
  for (bNode *node : ntree.all_nodes()) {
    if (node != nullptr && StringRef(node->name) == node_name) {
      target_node = node;
      break;
    }
  }
  if (target_node == nullptr) {
    ntree.runtime->task_mf_result_json = "Node not found in TaskNodeTree";
    return false;
  }
  if (target_node->typeinfo == nullptr || target_node->typeinfo->build_multi_function == nullptr) {
    ntree.runtime->task_mf_result_json = "Node does not support MultiFunction evaluation";
    return false;
  }

  bke::node_declaration_ensure(ntree, *target_node);

  nodes::NodeMultiFunctionBuilder builder{*target_node, ntree};
  target_node->typeinfo->build_multi_function(builder);
  if (!builder.has_function()) {
    ntree.runtime->task_mf_result_json = "Node failed to build MultiFunction";
    return false;
  }
  const mf::MultiFunction &fn = builder.function();

  JsonFormatter json_fmt;
  std::unique_ptr<Value> parsed_inputs;
  if (!inputs_json.is_empty()) {
    std::istringstream iss(std::string(inputs_json.data(), inputs_json.size()));
    parsed_inputs = json_fmt.deserialize(iss);
  }
  const DictionaryValue *inputs_dict = parsed_inputs ? parsed_inputs->as_dictionary_value() :
                                                       nullptr;

  Vector<const bNodeSocket *> avail_inputs;
  for (const bNodeSocket *sock : target_node->input_sockets()) {
    if (sock->is_available() && !STREQ(sock->idname, "NodeSocketVirtual")) {
      avail_inputs.append(sock);
    }
  }
  Vector<const bNodeSocket *> avail_outputs;
  for (const bNodeSocket *sock : target_node->output_sockets()) {
    if (sock->is_available() && !STREQ(sock->idname, "NodeSocketVirtual")) {
      avail_outputs.append(sock);
    }
  }

  ResourceScope scope;
  const IndexMask mask(1);
  mf::ParamsBuilder params(fn, &mask);

  int in_idx = 0;
  int out_idx = 0;
  Vector<OutputSlot> output_slots;

  for (const int param_i : fn.param_indices()) {
    const mf::ParamType param_type = fn.param_type(param_i);
    if (param_type.category() == mf::ParamCategory::SingleInput) {
      const bNodeSocket *in_sock = (in_idx < avail_inputs.size()) ? avail_inputs[in_idx++] :
                                                                    nullptr;
      const Value *json_val = nullptr;
      if (inputs_dict && in_sock) {
        if (const std::shared_ptr<Value> *found = inputs_dict->lookup(in_sock->identifier)) {
          json_val = found->get();
        }
      }

      const CPPType &type = param_type.data_type().single_type();
      if (type.is<float>()) {
        const float v = float(
            value_to_double(json_val).value_or(double(default_float_from_socket(in_sock))));
        params.add_readonly_single_input_value<float>(v);
      }
      else if (type.is<int>()) {
        const int v = int(value_to_int(json_val).value_or(default_int_from_socket(in_sock)));
        params.add_readonly_single_input_value<int>(v);
      }
      else if (type.is<bool>()) {
        const bool v = value_to_bool(json_val).value_or(default_bool_from_socket(in_sock));
        params.add_readonly_single_input_value<bool>(v);
      }
      else if (type.is<std::string>()) {
        std::string s;
        if (json_val) {
          if (const StringValue *sv = json_val->as_string_value()) {
            s = sv->value();
          }
          else if (const IntValue *iv = json_val->as_int_value()) {
            s = std::to_string(iv->value());
          }
          else if (const DoubleValue *dv = json_val->as_double_value()) {
            std::ostringstream oss;
            oss << dv->value();
            s = oss.str();
          }
          else if (const BooleanValue *bv = json_val->as_boolean_value()) {
            s = bv->value() ? "True" : "False";
          }
        }
        else {
          s = default_string_from_socket(in_sock);
        }
        const std::string &stored = scope.construct<std::string>(std::move(s));
        params.add_readonly_single_input<std::string>(&stored);
      }
      else if (type.is<nodes::MenuValue>()) {
        params.add_readonly_single_input_value<nodes::MenuValue>(
            read_menu_value(json_val, in_sock));
      }
      else if (type.is<float2>()) {
        const float4 v4 = read_float_vec(json_val, in_sock, 2, 0.0f);
        params.add_readonly_single_input_value<float2>(float2(v4.x, v4.y));
      }
      else if (type.is<float3>()) {
        const float4 v4 = read_float_vec(json_val, in_sock, 3, 0.0f);
        params.add_readonly_single_input_value<float3>(float3(v4.x, v4.y, v4.z));
      }
      else if (type.is<float4>()) {
        const float4 v4 = read_float_vec(json_val, in_sock, 4, 0.0f);
        params.add_readonly_single_input_value<float4>(v4);
      }
      else if (type.is<int2>()) {
        const int3 v3 = read_int_vec(json_val, in_sock, 2);
        params.add_readonly_single_input_value<int2>(int2(v3.x, v3.y));
      }
      else if (type.is<int3>()) {
        const int3 v3 = read_int_vec(json_val, in_sock, 3);
        params.add_readonly_single_input_value<int3>(v3);
      }
      else if (type.is<ColorGeometry4f>()) {
        const float4 v4 = read_float_vec(json_val, in_sock, 4, 1.0f);
        params.add_readonly_single_input_value<ColorGeometry4f>(
            ColorGeometry4f(v4.x, v4.y, v4.z, v4.w));
      }
      else if (type.is<math::Quaternion>()) {
        params.add_readonly_single_input_value<math::Quaternion>(
            read_quaternion(json_val, in_sock));
      }
      else if (type.is<float4x4>()) {
        const float4x4 &stored = scope.construct<float4x4>(read_matrix(json_val));
        params.add_readonly_single_input<float4x4>(&stored);
      }
      else if (type.is<ColorBand *>()) {
        ColorBand *band = in_sock ?
                              const_cast<ColorBand *>(
                                  bke::node_socket_color_band_resolved(*in_sock)) :
                              nullptr;
        params.add_readonly_single_input_value<ColorBand *>(band);
      }
      else if (type.is<CurveMapping *>()) {
        CurveMapping *curve = in_sock ? bke::node_socket_curve_resolved(*in_sock) : nullptr;
        params.add_readonly_single_input_value<CurveMapping *>(curve);
      }
      else {
        void *buf = scope.allocator().allocate(type.size, type.alignment);
        type.default_construct(buf);
        scope.add_destruct_call([&type, buf]() { type.destruct(buf); });
        params.add_readonly_single_input(GPointer(type, buf));
      }
    }
    else if (param_type.category() == mf::ParamCategory::SingleOutput) {
      const bNodeSocket *out_sock = (out_idx < avail_outputs.size()) ? avail_outputs[out_idx++] :
                                                                       nullptr;
      const CPPType &type = param_type.data_type().single_type();
      void *buf = scope.allocator().allocate(type.size, type.alignment);
      params.add_uninitialized_single_output(GMutableSpan(type, buf, 1));
      output_slots.append({out_sock, &type, buf});
    }
    else {
      ntree.runtime->task_mf_result_json = "Unsupported MultiFunction parameter category";
      return false;
    }
  }

  nodes::ShaderNodesMultiFunctionUserData mf_user_data;
  mf::ContextBuilder context_builder;
  context_builder.user_data(&mf_user_data);

  fn.call(mask, params, context_builder);

  BLI_SCOPED_DEFER([&]() {
    for (const OutputSlot &slot : output_slots) {
      slot.type->destruct(slot.buffer);
    }
  });

  for (const nodes::NodeWarning &warning : mf_user_data.warnings) {
    if (warning.type == nodes::NodeWarningType::Error) {
      ntree.runtime->task_mf_result_json = warning.message;
      return false;
    }
  }

  DictionaryValue result_dict;
  for (const OutputSlot &slot : output_slots) {
    if (!slot.socket) {
      continue;
    }
    const std::string key = slot.socket->identifier;
    const CPPType &type = *slot.type;
    if (type.is<float>()) {
      result_dict.append_double(key, finite_double(*static_cast<const float *>(slot.buffer)));
    }
    else if (type.is<int>()) {
      result_dict.append_int(key, *static_cast<const int *>(slot.buffer));
    }
    else if (type.is<bool>()) {
      result_dict.append_bool(key, *static_cast<const bool *>(slot.buffer));
    }
    else if (type.is<std::string>()) {
      result_dict.append_str(key, *static_cast<const std::string *>(slot.buffer));
    }
    else if (type.is<nodes::MenuValue>()) {
      result_dict.append_int(key, static_cast<const nodes::MenuValue *>(slot.buffer)->value);
    }
    else if (type.is<float2>()) {
      const float2 &v = *static_cast<const float2 *>(slot.buffer);
      auto arr = result_dict.append_array(key);
      arr->append_double(finite_double(v.x));
      arr->append_double(finite_double(v.y));
    }
    else if (type.is<float3>()) {
      const float3 &v = *static_cast<const float3 *>(slot.buffer);
      auto arr = result_dict.append_array(key);
      arr->append_double(finite_double(v.x));
      arr->append_double(finite_double(v.y));
      arr->append_double(finite_double(v.z));
    }
    else if (type.is<float4>()) {
      const float4 &v = *static_cast<const float4 *>(slot.buffer);
      auto arr = result_dict.append_array(key);
      arr->append_double(finite_double(v.x));
      arr->append_double(finite_double(v.y));
      arr->append_double(finite_double(v.z));
      arr->append_double(finite_double(v.w));
    }
    else if (type.is<int2>()) {
      const int2 &v = *static_cast<const int2 *>(slot.buffer);
      auto arr = result_dict.append_array(key);
      arr->append_int(v.x);
      arr->append_int(v.y);
    }
    else if (type.is<int3>()) {
      const int3 &v = *static_cast<const int3 *>(slot.buffer);
      auto arr = result_dict.append_array(key);
      arr->append_int(v.x);
      arr->append_int(v.y);
      arr->append_int(v.z);
    }
    else if (type.is<ColorGeometry4f>()) {
      const ColorGeometry4f &c = *static_cast<const ColorGeometry4f *>(slot.buffer);
      auto arr = result_dict.append_array(key);
      arr->append_double(finite_double(c.r));
      arr->append_double(finite_double(c.g));
      arr->append_double(finite_double(c.b));
      arr->append_double(finite_double(c.a));
    }
    else if (type.is<math::Quaternion>()) {
      const math::Quaternion &q = *static_cast<const math::Quaternion *>(slot.buffer);
      auto qdict = result_dict.append_dict(key);
      auto qarr = qdict->append_array("__quat__");
      qarr->append_double(finite_double(q.w));
      qarr->append_double(finite_double(q.x));
      qarr->append_double(finite_double(q.y));
      qarr->append_double(finite_double(q.z));
    }
    else if (type.is<float4x4>()) {
      const float4x4 &m = *static_cast<const float4x4 *>(slot.buffer);
      const float *src = m.base_ptr();
      auto arr = result_dict.append_array(key);
      for (int i = 0; i < 16; i++) {
        arr->append_double(finite_double(src[i]));
      }
    }
    else {
      result_dict.append(key, std::make_shared<NullValue>());
    }
  }

  std::ostringstream oss;
  json_fmt.serialize(oss, result_dict);
  ntree.runtime->task_mf_result_json = oss.str();
  return true;
}

}  // namespace blender
