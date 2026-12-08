/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>

#include "BLI_math_vector.hh"
#include "COM_result.hh"
#include "FN_multi_function_builder.hh"
#include "GPU_material.hh"
#include "NOD_menu_value.hh"
#include "NOD_multi_function.hh"
#include "RNA_types.hh"

#include "BLT_translation.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_normal_blend_cc {

using compositor::Color;

enum class BlendMethod : int { Reoriented = 0, Whiteout, UDN };

static const EnumPropertyItem method_items[] = {
    {int(BlendMethod::Reoriented), "REORIENTED", 0, N_("Reoriented"), N_("Rotate the detail normal onto the base normal")},
    {int(BlendMethod::Whiteout), "WHITEOUT", 0, N_("Whiteout"), N_("Add the lateral components and multiply the Z components")},
    {int(BlendMethod::UDN), "UDN", 0, N_("UDN"), N_("Add the lateral components and retain the base Z component")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b) {
  b.is_function_node();
  const ColorGeometry4f flat_normal(0.5f, 0.5f, 1.0f, 1.0f);
  b.add_input<decl::Color>("Base"_ustr)
      .default_value(flat_normal)
      .hide_value()
      .description("Base tangent-space normal encoded in RGB");
  b.add_input<decl::Color>("Detail"_ustr)
      .default_value(flat_normal)
      .hide_value()
      .description("Detail normal in the same tangent space");
  b.add_input<decl::Float>("Factor"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description(
          "Strength of the detail normal, optionally driven by a mask");
  b.add_input<decl::Menu>("Method"_ustr)
      .default_value(BlendMethod::Reoriented)
      .static_items(method_items)
      .structure_type(StructureType::Single)
      .description("How the detail normal combines with the base");
  b.add_output<decl::Color>("Normal"_ustr)
      .description("Blended tangent-space normal encoded in RGB");
}

static float3 unit_normal(const float3 &normal) {
  const float length_squared = math::length_squared(normal);
  return length_squared > 1e-12f ? normal / std::sqrt(length_squared)
                                 : float3(0.0f, 0.0f, 1.0f);
}

static Color blend_normals(const Color &base_color, const Color &detail_color,
                           const float factor, const MenuValue method) {
  const float3 base = unit_normal(float4(base_color).xyz() * 2.0f - 1.0f);
  const float3 detail = unit_normal(float4(detail_color).xyz() * 2.0f - 1.0f);
  const float3 flat_normal(0.0f, 0.0f, 1.0f);
  const float3 weighted = unit_normal(
      math::interpolate(flat_normal, detail, math::clamp(factor, 0.0f, 1.0f)));
  const BlendMethod mode = BlendMethod(method.value);
  float3 normal;
  switch (mode) {
    case BlendMethod::Whiteout:
      normal = unit_normal(float3(base.xy() + weighted.xy(), base.z * weighted.z));
      break;
    case BlendMethod::UDN:
      normal = unit_normal(float3(base.xy() + weighted.xy(), base.z));
      break;
    case BlendMethod::Reoriented:
    default: {
      const float3 t = base + flat_normal;
      const float3 u(-weighted.x, -weighted.y, weighted.z);
      normal = t.z > 1e-6f ? unit_normal(t * math::dot(t, u) - u * t.z) :
                            float3(weighted.x, -weighted.y, -weighted.z);
      break;
    }
  }
  return Color(float4(normal * 0.5f + 0.5f, 1.0f));
}

static int node_gpu(GPUMaterial *material, bNode *node, bNodeExecData *,
                    GPUNodeStack *inputs, GPUNodeStack *outputs) {
  return GPU_stack_link(material, node, "node_image_normal_blend", inputs,
                        outputs);
}

static void node_build_multi_function(NodeMultiFunctionBuilder &builder) {
  static const auto fn = mf::build::SI4_SO<Color, Color, float, MenuValue, Color>(
      "Normal Blend", blend_normals,
      mf::build::exec_presets::SomeSpanOrSingle<0, 1, 2>());
  builder.set_matching_fn(fn);
}

static void node_register() {
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeNormalBlend"_ustr);
  ntype.ui_name = "Normal Blend";
  ntype.ui_description = "Blend two tangent-space normal maps";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.gpu_fn = node_gpu;
  ntype.build_multi_function = node_build_multi_function;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

} // namespace blender::nodes::node_image_normal_blend_cc
