/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_euler.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_transform_3d_cc {

enum class ExtendMode : int {
  Zero = 0,
  Clamp = 1,
  Repeat = 2,
  Mirror = 3,
};

static const EnumPropertyItem extend_mode_items[] = {
    {int(ExtendMode::Zero), "ZERO", 0, N_("Zero"), N_("Transparent black outside bounds")},
    {int(ExtendMode::Clamp), "CLAMP", 0, N_("Clamp"), N_("Extend border pixels")},
    {int(ExtendMode::Repeat), "REPEAT", 0, N_("Repeat"), N_("Tile seamlessly")},
    {int(ExtendMode::Mirror), "MIRROR", 0, N_("Mirror"), N_("Mirror-tile outside bounds")},
};

static void node_declare(NodeDeclarationBuilder &b)
{

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image placed on the 3D plane");
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Perspective-projected output image");

  b.add_input<decl::Vector>("Translation"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .structure_type(StructureType::Single)
      .description("3D translation of the image plane (X, Y, Z)");
  b.add_input<decl::Vector>("Rotation"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .subtype(PROP_EULER)
      .structure_type(StructureType::Single)
      .description("3D Euler XYZ rotation of the image plane");
  b.add_input<decl::Vector>("Scale"_ustr)
      .default_value({1.0f, 1.0f, 1.0f})
      .structure_type(StructureType::Single)
      .description("3D scale of the image plane");
  b.add_input<decl::Float>("FOV"_ustr)
      .default_value(0.78539816f)
      .min(0.05f)
      .max(2.9670597f)
      .subtype(PROP_ANGLE)
      .structure_type(StructureType::Single)
      .description("Perspective camera field of view");
  b.add_input<decl::Menu>("Extend Mode"_ustr)
      .default_value(ExtendMode::Zero)
      .static_items(extend_mode_items)
      .structure_type(StructureType::Single)
      .description("Out-of-bounds sampling behavior");
}

using namespace blender::compositor;

static float4 fetch_extended_cpu(const Result &src, const int2 coord, const int2 size, const int mode)
{
  if (src.is_single_value()) {
    return float4(src.get_single_value<Color>());
  }
  if (mode == int(ExtendMode::Zero)) {
    if (coord.x < 0 || coord.y < 0 || coord.x >= size.x || coord.y >= size.y) {
      return float4(0.0f);
    }
    return float4(src.load_pixel<Color>(coord));
  }
  if (mode == int(ExtendMode::Clamp)) {
    return float4(src.load_pixel<Color>(math::clamp(coord, int2(0), size - int2(1))));
  }
  if (mode == int(ExtendMode::Repeat)) {
    const int2 w(((coord.x % size.x) + size.x) % size.x, ((coord.y % size.y) + size.y) % size.y);
    return float4(src.load_pixel<Color>(w));
  }
  const int2 period = 2 * size;
  int2 m(((coord.x % period.x) + period.x) % period.x,
         ((coord.y % period.y) + period.y) % period.y);
  m = math::min(m, period - int2(1) - m);
  return float4(src.load_pixel<Color>(math::clamp(m, int2(0), size - int2(1))));
}

static float4 bilinear_cpu(const Result &src, const float2 uv, const int2 size, const int mode)
{
  if (src.is_single_value()) {
    return float4(src.get_single_value<Color>());
  }
  const float2 pos = uv * float2(size) - float2(0.5f);
  const int2 p0(int(std::floor(pos.x)), int(std::floor(pos.y)));
  const float2 f = pos - float2(p0);
  const float4 c00 = fetch_extended_cpu(src, p0, size, mode);
  const float4 c10 = fetch_extended_cpu(src, p0 + int2(1, 0), size, mode);
  const float4 c01 = fetch_extended_cpu(src, p0 + int2(0, 1), size, mode);
  const float4 c11 = fetch_extended_cpu(src, p0 + int2(1, 1), size, mode);
  return math::interpolate(math::interpolate(c00, c10, f.x), math::interpolate(c01, c11, f.x), f.y);
}

class Transform3DOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &src = this->get_input("Image"_ustr);
    if (!src.is_single_value() && src.is_allocated()) {
      return src.domain();
    }
    return this->context().get_compositing_domain();
  }

  float4x4 compute_inverse_matrix() const
  {
    const float3 translation = this->get_input("Translation"_ustr).get_single_value_default<float3>();
    const float3 rot_euler = this->get_input("Rotation"_ustr).get_single_value_default<float3>();
    float3 scale = this->get_input("Scale"_ustr).get_single_value_default<float3>();
    if (std::abs(scale.x) < 1e-5f) {
      scale.x = 1e-5f;
    }
    if (std::abs(scale.y) < 1e-5f) {
      scale.y = 1e-5f;
    }
    if (std::abs(scale.z) < 1e-5f) {
      scale.z = 1e-5f;
    }
    const float4x4 model = math::from_loc_rot_scale<float4x4>(
        translation, math::EulerXYZ(rot_euler), scale);
    bool invertible = false;
    const float4x4 inv_mat = math::invert(model, invertible);
    return invertible ? inv_mat : float4x4::identity();
  }

  float compute_focal_length() const
  {
    const float fov = math::clamp(
        this->get_input("FOV"_ustr).get_single_value_default<float>(), 0.05f, 2.9670597f);
    return 1.0f / std::tan(fov * 0.5f);
  }

  void execute() override
  {
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }
    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void execute_gpu()
  {
    gpu::Shader *shader = this->context().get_shader("compositor_transform_3d");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const float4x4 inv_mat = this->compute_inverse_matrix();
    const float focal = this->compute_focal_length();
    const int extend_mode = this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    const Result &src = this->get_input("Image"_ustr);
    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_4fv(shader, "inv_col0", inv_mat[0]);
    GPU_shader_uniform_4fv(shader, "inv_col1", inv_mat[1]);
    GPU_shader_uniform_4fv(shader, "inv_col2", inv_mat[2]);
    GPU_shader_uniform_4fv(shader, "inv_col3", inv_mat[3]);
    GPU_shader_uniform_1f(shader, "focal_length", focal);
    GPU_shader_uniform_1i(shader, "extend_mode", extend_mode);
    GPU_shader_uniform_1i(shader, "input_is_single", src.is_single_value() ? 1 : 0);

    gpu::Texture *single_tx = src.bind_as_texture_or_single_value(shader, "source_tx");

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    output.bind_as_image(shader, "result_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    src.unbind_as_texture_or_single_value(single_tx);
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 out_size = domain.data_size;
    const Result &src = this->get_input("Image"_ustr);
    const int2 src_size = src.is_single_value() ? int2(1) : src.domain().data_size;

    const float4x4 inv_mat = this->compute_inverse_matrix();
    const float focal = this->compute_focal_length();
    const int extend_mode = this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);

    parallel_for(out_size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
      const float2 ndc = uv * 2.0f - float2(1.0f);
      const float3 ray_orig(0.0f, 0.0f, focal);
      const float3 ray_dir = math::normalize(float3(ndc.x, ndc.y, -focal));
      const float3 local_orig = (inv_mat * float4(ray_orig, 1.0f)).xyz();
      const float3 local_dir = (inv_mat * float4(ray_dir, 0.0f)).xyz();

      if (std::abs(local_dir.z) < 1e-6f) {
        output.store_pixel(texel, Color(0.0f, 0.0f, 0.0f, 0.0f));
        return;
      }
      const float t = -local_orig.z / local_dir.z;
      if (t <= 0.0f) {
        output.store_pixel(texel, Color(0.0f, 0.0f, 0.0f, 0.0f));
        return;
      }
      const float3 hit = local_orig + local_dir * t;
      const float2 src_uv = hit.xy() * 0.5f + float2(0.5f);
      output.store_pixel(texel, Color(bilinear_cpu(src, src_uv, src_size, extend_mode)));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new Transform3DOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeTransform3D"_ustr);
  ntype.ui_name = "Transform 3D";
  ntype.ui_description = "Transform a 2D image plane in 3D space with perspective projection";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_transform_3d_cc
