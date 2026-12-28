/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "NOD_image_pyro_volume3d.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_pyro_buoyancy_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle");
  b.add_output<decl::Bundle>("Volume"_ustr)
      .align_with_previous()
      .description("Output 3D Pyro Volume bundle with buoyancy velocity");
  b.add_input<decl::Float>("Buoyancy"_ustr)
      .default_value(0.38f)
      .min(-50.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Thermal upward acceleration per unit temperature above ambient");
  b.add_input<decl::Float>("Gravity"_ustr)
      .default_value(0.06f)
      .min(-50.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Downward gravity pull per unit smoke density");
  b.add_input<decl::Float>("Ambient Temp"_ustr)
      .default_value(0.0f)
      .min(-10.0f)
      .max(10.0f)
      .translation_context(BLT_I18NCONTEXT_UNIT)
      .structure_type(StructureType::Single)
      .description("Neutral ambient temperature baseline");
  b.add_input<decl::Vector>("Direction"_ustr)
      .default_value(float3(0.0f, 1.0f, 0.0f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("3D upward buoyancy direction (default +Y)");
  b.add_input<decl::Float>("Time Step"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Force integration time step in seconds");
}

using namespace blender::compositor;

class PyroBuoyancyOperation : public NodeOperation {
 public:
  PyroBuoyancyOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &desc = this->get_input_descriptor("Volume"_ustr);
    desc.skip_type_conversion = true;
    desc.expects_single_value = true;
    desc.realization_mode = InputRealizationMode::None;
  }

  void execute() override
  {
    Result &out_res = this->get_result("Volume"_ustr);
    if (!this->is_result_needed("Volume"_ustr)) {
      return;
    }

    pyro3d::PyroVolumeDataPtr in_vol = pyro3d::extract_volume(this->get_input("Volume"_ustr));
    if (!in_vol) {
      in_vol = pyro3d::create_volume(int3(96, 96, 96));
    }

    const float buoyancy = this->get_input("Buoyancy"_ustr).get_single_value_default<float>();
    const float gravity = this->get_input("Gravity"_ustr).get_single_value_default<float>();
    const float ambient_t = this->get_input("Ambient Temp"_ustr).get_single_value_default<float>();
    const float3 dir = this->get_input("Direction"_ustr).get_single_value_default<float3>();
    const float dt = math::max(this->get_input("Time Step"_ustr).get_single_value_default<float>(),
                               0.0f);

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::buoyancy_3d(
        this->context(), *in_vol, buoyancy, gravity, ambient_t, dir, dt);
    pyro3d::store_volume(this->context(), out_res, out_vol);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroBuoyancyOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroBuoyancy"_ustr);
  ntype.ui_name = "Pyro Buoyancy";
  ntype.ui_description = "Apply 3D thermal buoyancy and smoke gravity to a Pyro Volume velocity";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_buoyancy_cc
