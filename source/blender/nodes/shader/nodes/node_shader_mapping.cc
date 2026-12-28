/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup shdnodes
 */

#include "BLI_math_euler.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"

#include "FN_multi_function_builder.hh"
#include "NOD_multi_function.hh"

#include "node_shader_util.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

namespace blender {

namespace nodes::node_shader_mapping_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.is_function_node();
  b.add_input<decl::Vector>("Vector"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .min(-FLT_MAX)
      .max(FLT_MAX)
      .description("The vector to be transformed");
  b.add_input<decl::Vector>("Location"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .min(-FLT_MAX)
      .max(FLT_MAX)
      .subtype(PROP_TRANSLATION)
      .description("The amount of translation along each axis");
  b.add_input<decl::Vector>("Rotation"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .min(-FLT_MAX)
      .max(FLT_MAX)
      .subtype(PROP_EULER)
      .description("The amount of rotation along each axis, XYZ order");
  b.add_input<decl::Vector>("Scale"_ustr)
      .default_value({1.0f, 1.0f, 1.0f})
      .min(-FLT_MAX)
      .max(FLT_MAX)
      .subtype(PROP_XYZ)
      .description("The amount of scaling along each axis");
  b.add_output<decl::Vector>("Vector"_ustr);
}

static void node_shader_buts_mapping(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "vector_type", ui::ITEM_R_SPLIT_EMPTY_NAME, std::nullopt, ICON_NONE);
}

static const char *gpu_shader_get_name(int mode)
{
  switch (mode) {
    case NODE_MAPPING_TYPE_POINT:
      return "mapping_point";
    case NODE_MAPPING_TYPE_TEXTURE:
      return "mapping_texture";
    case NODE_MAPPING_TYPE_VECTOR:
      return "mapping_vector";
    case NODE_MAPPING_TYPE_NORMAL:
      return "mapping_normal";
  }
  return nullptr;
}

static int gpu_shader_mapping(GPUMaterial *mat,
                              bNode *node,
                              bNodeExecData * /*execdata*/,
                              GPUNodeStack *in,
                              GPUNodeStack *out)
{
  if (gpu_shader_get_name(node->custom1)) {
    return GPU_node_graph_stack_link(
        GPU_material_node_graph(*mat), node, gpu_shader_get_name(node->custom1), in, out);
  }

  return 0;
}

static void node_shader_update_mapping(bNodeTree *ntree, bNode *node)
{
  bNodeSocket *sock = bke::node_find_socket(*node, SOCK_IN, "Location"_ustr);
  bke::node_set_socket_availability(
      *ntree, *sock, ELEM(node->custom1, NODE_MAPPING_TYPE_POINT, NODE_MAPPING_TYPE_TEXTURE));
}

static void build_multi_function(NodeMultiFunctionBuilder &builder)
{
  const int mode = builder.node().custom1;
  switch (mode) {
    case NODE_MAPPING_TYPE_POINT: {
      static auto fn = mf::build::SI4_SO<float3, float3, float3, float3, float3>(
          "Mapping Point",
          [](const float3 &vector,
             const float3 &location,
             const float3 &rotation,
             const float3 &scale) {
            const float3x3 rot = math::from_rotation<float3x3>(
                math::EulerXYZ(rotation.x, rotation.y, rotation.z));
            return (rot * (vector * scale)) + location;
          });
      builder.set_matching_fn(fn);
      break;
    }
    case NODE_MAPPING_TYPE_TEXTURE: {
      static auto fn = mf::build::SI4_SO<float3, float3, float3, float3, float3>(
          "Mapping Texture",
          [](const float3 &vector,
             const float3 &location,
             const float3 &rotation,
             const float3 &scale) {
            const float3x3 rot = math::from_rotation<float3x3>(
                math::EulerXYZ(rotation.x, rotation.y, rotation.z));
            return math::safe_divide(math::transpose(rot) * (vector - location), scale);
          });
      builder.set_matching_fn(fn);
      break;
    }
    case NODE_MAPPING_TYPE_VECTOR: {
      /* Location socket is unavailable in VECTOR mode -> 3-input MF matches available sockets. */
      static auto fn = mf::build::SI3_SO<float3, float3, float3, float3>(
          "Mapping Vector",
          [](const float3 &vector, const float3 &rotation, const float3 &scale) {
            const float3x3 rot = math::from_rotation<float3x3>(
                math::EulerXYZ(rotation.x, rotation.y, rotation.z));
            return rot * (vector * scale);
          });
      builder.set_matching_fn(fn);
      break;
    }
    case NODE_MAPPING_TYPE_NORMAL: {
      /* Location socket is unavailable in NORMAL mode -> 3-input MF matches available sockets. */
      static auto fn = mf::build::SI3_SO<float3, float3, float3, float3>(
          "Mapping Normal",
          [](const float3 &vector, const float3 &rotation, const float3 &scale) {
            const float3x3 rot = math::from_rotation<float3x3>(
                math::EulerXYZ(rotation.x, rotation.y, rotation.z));
            return math::normalize(rot * math::safe_divide(vector, scale));
          });
      builder.set_matching_fn(fn);
      break;
    }
    default:
      BLI_assert_unreachable();
      break;
  }
}

NODE_SHADER_MATERIALX_BEGIN
#ifdef WITH_MATERIALX
{
  NodeItem vector = get_input_value("Vector", NodeItem::Type::Vector3);
  NodeItem scale = get_input_value("Scale", NodeItem::Type::Vector3);
  NodeItem rotation = get_input_value("Rotation", NodeItem::Type::Vector3) *
                      val(float(180.0f / M_PI));

  int type = node_->custom1;
  switch (type) {
    case NODE_MAPPING_TYPE_POINT: {
      NodeItem location = get_input_value("Location", NodeItem::Type::Vector3);
      return (vector * scale).rotate(rotation) + location;
    }
    case NODE_MAPPING_TYPE_TEXTURE: {
      NodeItem location = get_input_value("Location", NodeItem::Type::Vector3);
      return (vector - location).rotate(rotation, true) / scale;
    }
    case NODE_MAPPING_TYPE_VECTOR: {
      return (vector * scale).rotate(rotation * val(MaterialX::Vector3(1.0f, 1.0f, -1.0f)));
    }
    case NODE_MAPPING_TYPE_NORMAL: {
      return (vector / scale).rotate(rotation).normalize();
    }
    default:
      BLI_assert_unreachable();
  }
  return empty();
}
#endif
NODE_SHADER_MATERIALX_END

}  // namespace nodes::node_shader_mapping_cc

void register_node_type_sh_mapping()
{
  namespace file_ns = nodes::node_shader_mapping_cc;

  static bke::bNodeType ntype;

  common_node_type_base(&ntype, "ShaderNodeMapping"_ustr, SH_NODE_MAPPING);
  ntype.ui_name = "Mapping";
  ntype.ui_description = "Transform the input vector by applying translation, rotation, and scale";
  ntype.enum_name_legacy = "MAPPING";
  ntype.nclass = NODE_CLASS_OP_VECTOR;
  ntype.declare = file_ns::node_declare;
  ntype.draw_buttons = file_ns::node_shader_buts_mapping;
  ntype.gpu_fn = file_ns::gpu_shader_mapping;
  ntype.build_multi_function = file_ns::build_multi_function;
  ntype.updatefunc = file_ns::node_shader_update_mapping;
  ntype.materialx_fn = file_ns::node_shader_materialx;

  bke::node_register_type(ntype);
}

}  // namespace blender
