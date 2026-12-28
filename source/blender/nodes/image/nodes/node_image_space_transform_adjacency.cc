/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Space Transform with Adjacency — rotates tangent-space vectors/directions across
 * UV seam tangent frames using an Adjacency Bundle. */

#include "BLI_math_vector_types.hh"

#include "COM_bundle_item.hh"
#include "COM_domain.hh"
#include "COM_input_descriptor.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "NOD_geometry_nodes_bundle.hh"
#include "NOD_socket_declarations.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_space_transform_adjacency_cc {

using namespace blender::compositor;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Vector>("Vector"_ustr)
      .dimensions(3)
      .default_value(float3(0.0f, 0.0f, 1.0f))
      .structure_type(StructureType::Dynamic)
      .description("Tangent-space vector or direction field to rotate across UV seam frames");
  b.add_output<decl::Vector>("Vector"_ustr)
      .dimensions(3)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Vector transformed into the neighbor UV island tangent frame");

  b.add_input<decl::Bundle>("Adjacency"_ustr)
      .structure_type(StructureType::Single)
      .description("Adjacency Bundle from Geometry to Adjacency");

  b.add_input<decl::Bool>("Invert"_ustr)
      .default_value(false)
      .structure_type(StructureType::Single)
      .description("Apply the inverse seam tangent-frame rotation");

  b.add_input<decl::Bool>("Normalize"_ustr)
      .default_value(false)
      .structure_type(StructureType::Single)
      .description("Normalize the transformed 3D vector");
}

static std::optional<Result> lookup_bundle_result(Context &ctx,
                                                  const Result &bundle_in,
                                                  const StringRef name)
{
  if (bundle_in.type() != ResultType::Bundle || !bundle_in.is_allocated()) {
    return std::nullopt;
  }
  const BundlePtr bundle = bundle_in.get_single_value<BundlePtr>();
  if (!bundle) {
    return std::nullopt;
  }
  const std::optional<BundleKey> key = BundleKey::from_str(name);
  if (!key) {
    return std::nullopt;
  }
  const BundleItemValue *item = bundle->lookup(*key);
  if (!item) {
    return std::nullopt;
  }
  Result r = BundleItem::get_result(ctx, *item);
  if (!r.is_allocated()) {
    r.reset();
    return std::nullopt;
  }
  return r;
}

class SpaceTransformAdjacencyOperation : public NodeOperation {
 public:
  SpaceTransformAdjacencyOperation(Context &context, const bNode &node)
      : NodeOperation(context, node)
  {
    InputDescriptor &adj_desc = this->get_input_descriptor("Adjacency"_ustr);
    adj_desc.skip_type_conversion = true;
    adj_desc.expects_single_value = true;
    adj_desc.realization_mode = InputRealizationMode::None;
  }

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    const Result &vector_in = this->get_input("Vector"_ustr);
    Result &output = this->get_result("Vector"_ustr);
    if (!this->is_result_needed("Vector"_ustr)) {
      return;
    }

    std::optional<Result> seam_res = lookup_bundle_result(
        this->context(), this->get_input("Adjacency"_ustr), "SeamMask");
    std::optional<Result> angle_res = lookup_bundle_result(
        this->context(), this->get_input("Adjacency"_ustr), "SeamAngle");
    auto release_bundle_res = [&]() {
      if (seam_res) {
        seam_res->reset();
      }
      if (angle_res) {
        angle_res->reset();
      }
    };
    if (!seam_res || !angle_res || !this->context().use_gpu()) {
      release_bundle_res();
      output.share_data(vector_in);
      return;
    }

    gpu::Shader *shader = this->context().get_shader("compositor_uv_adjacency_space_transform");
    if (!shader) {
      release_bundle_res();
      output.share_data(vector_in);
      return;
    }

    const Domain domain = this->context().get_compositing_domain();
    const bool invert = this->get_input("Invert"_ustr).get_single_value_default<bool>();
    const bool normalize = this->get_input("Normalize"_ustr).get_single_value_default<bool>();

    if (!vector_in.is_allocated()) {
      release_bundle_res();
      output.share_data(vector_in);
      return;
    }

    output.allocate_texture(domain);
    GPU_shader_bind(shader);
    GPU_shader_uniform_1i(shader, "u_invert", invert ? 1 : 0);
    GPU_shader_uniform_1i(shader, "u_normalize", normalize ? 1 : 0);

    gpu::Texture *vec_tmp = vector_in.bind_as_texture_or_single_value(shader, "vector_tx");
    gpu::Texture *sem_tmp = seam_res->bind_as_texture_or_single_value(shader, "seam_mask_tx");
    gpu::Texture *ang_tmp = angle_res->bind_as_texture_or_single_value(shader, "seam_angle_tx");
    output.bind_as_image(shader, "output_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    vector_in.unbind_as_texture_or_single_value(vec_tmp);
    seam_res->unbind_as_texture_or_single_value(sem_tmp);
    angle_res->unbind_as_texture_or_single_value(ang_tmp);
    output.unbind_as_image();
    GPU_shader_unbind();
    GPU_memory_barrier(GPUBarrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH));

    release_bundle_res();
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new SpaceTransformAdjacencyOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeSpaceTransformAdjacency"_ustr);
  ntype.ui_name = "Space Transform with Adjacency";
  ntype.ui_description =
      "Transform tangent-space vectors across UV seam tangent frames using an Adjacency Bundle";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_space_transform_adjacency_cc
