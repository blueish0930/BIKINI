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

namespace blender::nodes::node_image_pyro_turbulence_cc {

static const EnumPropertyItem control_field_items[] = {
    {0, "NONE", 0, N_("None"), N_("Apply turbulence uniformly across the 3D domain")},
    {1, "DENSITY", 0, N_("Density"), N_("Weight turbulence by 3D smoke Density")},
    {2, "TEMPERATURE", 0, N_("Temperature"), N_("Weight turbulence by 3D Temperature")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle");
  b.add_output<decl::Bundle>("Volume"_ustr)
      .align_with_previous()
      .description("Output 3D Pyro Volume bundle with 3D curl turbulence");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(0.25f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("3D curl-noise turbulence force strength");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(3.5f)
      .min(0.05f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("3D curl noise frequency across the unit domain");
  b.add_input<decl::Int>("Octaves"_ustr)
      .default_value(3)
      .min(1)
      .max(6)
      .structure_type(StructureType::Single)
      .description("Number of fractal curl noise octaves");
  b.add_input<decl::Float>("Roughness"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Single)
      .description("Octave amplitude falloff");
  b.add_input<decl::Float>("Time"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Single)
      .description("Evolving noise phase offset");
  b.add_input<decl::Menu>("Control Field"_ustr)
      .default_value(MenuValue(1))
      .static_items(control_field_items)
      .structure_type(StructureType::Single)
      .description("3D field weighting where turbulence applies");
  b.add_input<decl::Float>("Time Step"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Force integration time step in seconds");
}

using namespace blender::compositor;

class PyroTurbulenceOperation : public NodeOperation {
 public:
  PyroTurbulenceOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
                                  0.05f);
    const int octaves = math::clamp(this->get_input("Octaves"_ustr).get_single_value_default<int>(),
                                    1,
                                    6);
    const float roughness = math::clamp(
        this->get_input("Roughness"_ustr).get_single_value_default<float>(), 0.0f, 1.0f);
    const float time = this->get_input("Time"_ustr).get_single_value_default<float>();
    const int ctrl = this->get_input("Control Field"_ustr).get_single_value_default<MenuValue>().value;
    const float dt = math::max(this->get_input("Time Step"_ustr).get_single_value_default<float>(),
                               0.0f);

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::turbulence_3d(
        this->context(), *in_vol, strength, scale, octaves, roughness, time, ctrl, dt);
    pyro3d::store_volume(this->context(), out_res, out_vol);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroTurbulenceOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroTurbulence"_ustr);
  ntype.ui_name = "Pyro Turbulence";
  ntype.ui_description = "Add divergence-free 3D curl-noise turbulence to a Pyro Volume velocity";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_turbulence_cc
