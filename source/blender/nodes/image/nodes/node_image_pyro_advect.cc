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

namespace blender::nodes::node_image_pyro_advect_cc {

static const EnumPropertyItem target_field_items[] = {
    {0, "ALL", 0, N_("All Fields"), N_("Advect Velocity, Density, Temperature, Fuel, and Flame")},
    {1, "VELOCITY", 0, N_("Velocity"), N_("Self-advect 3D Velocity field")},
    {2, "DENSITY", 0, N_("Density"), N_("Advect 3D smoke Density")},
    {3, "TEMPERATURE", 0, N_("Temperature"), N_("Advect 3D Temperature")},
    {4, "FUEL", 0, N_("Fuel"), N_("Advect 3D Fuel")},
    {5, "FLAME", 0, N_("Flame"), N_("Advect 3D Flame")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem method_items[] = {
    {0, "MACCORMACK", 0, N_("MacCormack"), N_("2nd-order bounded MacCormack advection")},
    {1, "SEMI_LAGRANGIAN", 0, N_("Semi-Lagrangian"), N_("CFL-substepped RK2 semi-Lagrangian")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem boundary_items[] = {
    {0, "OPEN", 0, N_("Open"), N_("Open outflow domain border")},
    {1, "CLOSED", 0, N_("Closed"), N_("Closed clamping domain border")},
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
      .description("Output 3D Pyro Volume bundle with advected field(s)");
  b.add_input<decl::Menu>("Target Field"_ustr)
      .default_value(MenuValue(0))
      .static_items(target_field_items)
      .structure_type(StructureType::Single)
      .description("Which 3D field(s) to advect");
  b.add_input<decl::Menu>("Method"_ustr)
      .default_value(MenuValue(0))
      .static_items(method_items)
      .structure_type(StructureType::Single)
      .description("3D advection integration scheme");
  b.add_input<decl::Menu>("Boundary"_ustr)
      .default_value(MenuValue(0))
      .static_items(boundary_items)
      .structure_type(StructureType::Single)
      .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
      .description("Domain border condition");
  b.add_input<decl::Float>("Time Step"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Advection time step in seconds");
  b.add_input<decl::Float>("Dissipation"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Exponential damping rate applied during advection");
}

using namespace blender::compositor;

class PyroAdvectOperation : public NodeOperation {
 public:
  PyroAdvectOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
    const bool maccormack =
        (this->get_input("Method").get_single_value_default<MenuValue>().value == 0);
    const int boundary = this->get_input("Boundary").get_single_value_default<MenuValue>().value;
    const float dt = math::max(this->get_input("Time Step").get_single_value_default<float>(),
                               0.0f);
    const float diss = math::max(this->get_input("Dissipation").get_single_value_default<float>(),
                                 0.0f);

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::advect_3d(
        this->context(), *in_vol, target, maccormack, boundary, dt, diss);
    pyro3d::store_volume(this->context(), out_res, out_vol);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroAdvectOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroAdvect"_ustr);
  ntype.ui_name = "Pyro Advect";
  ntype.ui_description = "Advect 3D Pyro Volume fields using MacCormack or RK2 semi-Lagrangian";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_advect_cc
