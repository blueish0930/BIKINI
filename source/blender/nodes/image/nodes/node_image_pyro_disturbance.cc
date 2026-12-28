/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_base.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "NOD_image_pyro_volume3d.hh"
#include "NOD_menu_value.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_pyro_disturbance_cc {

static const EnumPropertyItem control_field_items[] = {
    {0, "NONE", 0, N_("None"), N_("Apply disturbance uniformly")},
    {1, "DENSITY", 0, N_("Density"), N_("Weight disturbance by 3D smoke Density")},
    {2, "TEMPERATURE", 0, N_("Temperature"), N_("Weight disturbance by 3D Temperature")},
    {3, "DENSITY_EDGE", 0, N_("Density Edge"),
     N_("GPU curl detail concentrated on smoke boundaries and internal rolling folds")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle");
  b.add_output<decl::Bundle>("Volume"_ustr)
      .align_with_previous()
      .description("Output 3D Pyro Volume bundle with velocity disturbance");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(0.45f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Houdini gasDisturb2 angular disturbance strength carving 3D cauliflower tufts");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(5.0f)
      .min(0.1f)
      .max(200.0f)
      .structure_type(StructureType::Single)
      .description("3D disturbance block spatial frequency across the domain");
  b.add_input<decl::Bool>("Rotate Only"_ustr)
      .default_value(true)
      .structure_type(StructureType::Single)
      .description(
          "Conserve velocity speed and rotate direction toward disturbance (Houdini rotateTo)");
  b.add_input<decl::Float>("Seed"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Single)
      .description("Random seed / time jitter");
  b.add_input<decl::Menu>("Control Field"_ustr)
      .default_value(MenuValue(2))
      .static_items(control_field_items)
      .structure_type(StructureType::Single)
      .description("3D field modulating where fine disturbance details form");
  b.add_input<decl::Float>("Time Step"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Disturbance integration time step in seconds");
}

using namespace blender::compositor;

class PyroDisturbanceOperation : public NodeOperation {
 public:
  PyroDisturbanceOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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

    const float strength = math::max(
        this->get_input("Strength"_ustr).get_single_value_default<float>(), 0.0f);
    const float scale = math::max(this->get_input("Scale"_ustr).get_single_value_default<float>(),
                                  0.1f);
    const bool rotate_only = this->get_input("Rotate Only"_ustr).get_single_value_default<bool>();
    const float seed = this->get_input("Seed"_ustr).get_single_value_default<float>() +
                       float(this->context().get_frame_number()) * 0.075f;
    const int ctrl = this->get_input("Control Field"_ustr).get_single_value_default<MenuValue>().value;
    const float dt = math::max(this->get_input("Time Step"_ustr).get_single_value_default<float>(),
                               0.0f);

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::disturbance_3d(
        this->context(), *in_vol, strength, scale, rotate_only, seed, ctrl, dt);
    pyro3d::store_volume(this->context(), out_res, out_vol);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroDisturbanceOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroDisturbance"_ustr);
  ntype.ui_name = "Pyro Disturbance";
  ntype.ui_description =
      "Rotate/perturb 3D velocity direction with Houdini-style block disturbance for cauliflower "
      "plumes";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_disturbance_cc
