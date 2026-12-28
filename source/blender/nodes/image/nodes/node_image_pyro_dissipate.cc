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

namespace blender::nodes::node_image_pyro_dissipate_cc {

static const EnumPropertyItem target_field_items[] = {
    {0, "DENSITY", 0, N_("Density"), N_("Dissipate 3D smoke Density")},
    {1, "TEMPERATURE", 0, N_("Temperature"), N_("Cool 3D Temperature")},
    {2, "FUEL", 0, N_("Fuel"), N_("Decay 3D Fuel")},
    {3, "FLAME", 0, N_("Flame"), N_("Fade 3D Flame")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem control_field_items[] = {
    {0, "NONE", 0, N_("None"), N_("Dissipate uniformly")},
    {1, "DENSITY", 0, N_("Density"), N_("Modulate dissipation by 3D Density")},
    {2, "TEMPERATURE", 0, N_("Temperature"), N_("Modulate dissipation by 3D Temperature")},
    {3, "FUEL", 0, N_("Fuel"), N_("Modulate dissipation by 3D Fuel")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle");
  b.add_output<decl::Bundle>("Volume"_ustr)
      .align_with_previous()
      .description("Output 3D Pyro Volume bundle after controlled dissipation");
  b.add_input<decl::Menu>("Target Field"_ustr)
      .default_value(MenuValue(0))
      .static_items(target_field_items)
      .structure_type(StructureType::Single)
      .description("3D scalar field to dissipate");
  b.add_input<decl::Float>("Rate"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(20.0f)
      .structure_type(StructureType::Single)
      .description("Dissipation rate per second (pow(1 - rate * ctrl, dt))");
  b.add_input<decl::Menu>("Control Field"_ustr)
      .default_value(MenuValue(1))
      .static_items(control_field_items)
      .structure_type(StructureType::Single)
      .description("3D control field modulating where dissipation occurs");
  b.add_input<decl::Float>("Control Min"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("Control value mapped to 0");
  b.add_input<decl::Float>("Control Max"_ustr)
      .default_value(1.5f)
      .min(0.01f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("Control value mapped to 1");
  b.add_input<decl::Bool>("Invert Control"_ustr)
      .default_value(true)
      .structure_type(StructureType::Single)
      .description("Invert control weight so thin outer smoke dissipates faster than dense core");
  b.add_input<decl::Float>("Min Value"_ustr)
      .default_value(0.0f)
      .min(-100.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Minimum value clamp after dissipation");
  b.add_input<decl::Float>("Time Step"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Dissipation time step in seconds");
}

using namespace blender::compositor;

class PyroDissipateOperation : public NodeOperation {
 public:
  PyroDissipateOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &desc = this->get_input_descriptor("Volume");
    desc.skip_type_conversion = true;
    desc.expects_single_value = true;
    desc.realization_mode = InputRealizationMode::None;
  }

  void execute() override
  {
    Result &out_res = this->get_result("Volume");
    if (!out_res.should_compute()) {
      return;
    }

    pyro3d::PyroVolumeDataPtr in_vol = pyro3d::extract_volume(this->get_input("Volume"));
    if (!in_vol) {
      in_vol = pyro3d::create_volume(int3(96, 96, 96));
    }

    const int target = this->get_input("Target Field").get_single_value_default<MenuValue>().value;
    const float rate = math::max(this->get_input("Rate").get_single_value_default<float>(), 0.0f);
    const int ctrl = this->get_input("Control Field").get_single_value_default<MenuValue>().value;
    const float cmin = this->get_input("Control Min").get_single_value_default<float>();
    const float cmax = this->get_input("Control Max").get_single_value_default<float>();
    const bool invert = this->get_input("Invert Control").get_single_value_default<bool>();
    const float min_val = this->get_input("Min Value").get_single_value_default<float>();
    const float dt = math::max(this->get_input("Time Step").get_single_value_default<float>(),
                               0.0f);

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::dissipate_3d(
        this->context(), *in_vol, target, rate, ctrl, cmin, cmax, invert, min_val, dt);
    pyro3d::store_volume(this->context(), out_res, out_vol);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroDissipateOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroDissipate"_ustr);
  ntype.ui_name = "Pyro Dissipate";
  ntype.ui_description =
      "Dissipate or cool a 3D Pyro Volume field using Houdini control-field pow(1 - rate, dt)";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_dissipate_cc
