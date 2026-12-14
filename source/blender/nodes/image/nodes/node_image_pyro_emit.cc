/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "NOD_image_pyro_volume3d.hh"
#include "NOD_menu_value.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_pyro_emit_cc {

enum class PyroEmitShape : int {
  Sphere = 0,
  Hemisphere = 1,
  Box = 2,
  Cylinder = 3,
};

static const EnumPropertyItem shape_items[] = {
    {int(PyroEmitShape::Sphere), "SPHERE", 0, N_("Sphere"), N_("3D spherical emitter volume")},
    {int(PyroEmitShape::Hemisphere),
     "HEMISPHERE",
     0,
     N_("Hemisphere"),
     N_("Ground-cut hemispherical blast emitter")},
    {int(PyroEmitShape::Box), "BOX", 0, N_("Box"), N_("3D box emitter volume")},
    {int(PyroEmitShape::Cylinder), "CYLINDER", 0, N_("Cylinder"), N_("Vertical 3D cylinder")},
    {0, nullptr, 0, nullptr, nullptr},
};

enum class PyroEmitMode : int {
  Add = 0,
  Max = 1,
  Set = 2,
};

static const EnumPropertyItem mode_items[] = {
    {int(PyroEmitMode::Add), "ADD", 0, N_("Add"), N_("Add source emission into existing fields")},
    {int(PyroEmitMode::Max), "MAX", 0, N_("Max"), N_("Take the maximum of existing field and source")},
    {int(PyroEmitMode::Set), "SET", 0, N_("Set"), N_("Blend/overwrite existing field inside emitter")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle (creates a fresh volume if unlinked)");
  b.add_input<decl::Int>("Voxel Resolution"_ustr)
      .default_value(160)
      .min(16)
      .max(2048)
      .structure_type(StructureType::Single)
      .description("3D voxel resolution when Volume is unlinked");
  b.add_input<decl::Menu>("Shape"_ustr)
      .default_value(PyroEmitShape::Sphere)
      .static_items(shape_items)
      .structure_type(StructureType::Single)
      .description("3D procedural emitter geometry shape");
  b.add_input<decl::Vector>("Center"_ustr)
      .default_value(float3(0.5f, 0.14f, 0.5f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("Normalized 3D emitter center inside unit domain [0..1]^3");
  b.add_input<decl::Vector>("Radius"_ustr)
      .default_value(float3(0.11f, 0.10f, 0.11f))
      .dimensions(3)
      .min(0.005f)
      .max(1.0f)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("3D emitter radii along X, Y, Z");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(PyroEmitMode::Add)
      .static_items(mode_items)
      .structure_type(StructureType::Single)
      .description("How source emission combines with existing volume fields");
  b.add_input<decl::Float>("Amount"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Global emission multiplier (animate down to 0 after initial blast frames)");
  b.add_input<decl::Float>("Density Scale"_ustr)
      .default_value(10.0f)
      .min(0.0f)
      .max(200.0f)
      .structure_type(StructureType::Single)
      .description("Smoke density emission rate");
  b.add_input<decl::Float>("Temperature Scale"_ustr)
      .default_value(8.5f)
      .min(0.0f)
      .max(200.0f)
      .translation_context(BLT_I18NCONTEXT_UNIT)
      .structure_type(StructureType::Single)
      .description("Temperature emission strength");
  b.add_input<decl::Float>("Fuel Scale"_ustr)
      .default_value(2.5f)
      .min(0.0f)
      .max(200.0f)
      .structure_type(StructureType::Single)
      .description("Combustible fuel emission strength");
  b.add_input<decl::Float>("Divergence Scale"_ustr)
      .default_value(6.0f)
      .min(-100.0f)
      .max(200.0f)
      .structure_type(StructureType::Single)
      .description("Outward expansion divergence injected during emission");
  b.add_input<decl::Float>("Radial Burst"_ustr)
      .default_value(0.45f)
      .min(-20.0f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("Explosive outward 3D radial velocity pulse");
  b.add_input<decl::Vector>("Source Velocity"_ustr)
      .default_value(float3(0.0f, 0.15f, 0.0f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("Directional 3D velocity injected inside emitter");
  b.add_input<decl::Float>("Velocity Noise"_ustr)
      .default_value(0.75f)
      .min(0.0f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("3D velocity burst noise creating organic cauliflower lobes from frame 1");
  b.add_input<decl::Float>("Noise Scale"_ustr)
      .default_value(10.0f)
      .min(0.1f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("3D emitter surface and velocity noise frequency");
  b.add_input<decl::Float>("Noise Amplitude"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(5.0f)
      .structure_type(StructureType::Single)
      .description("3D emitter boundary erosion noise amplitude");
  b.add_input<decl::Float>("Noise Seed"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Single)
      .description("Noise seed / time offset");

  b.add_output<decl::Bundle>("Volume"_ustr)
      .description("Output 3D Pyro Volume bundle with emitted fields");
}

using namespace blender::compositor;

class PyroEmitOperation : public NodeOperation {
 public:
  PyroEmitOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
    int res_dim = 128;
    if (const bNodeSocket *rs = this->node().input_by_identifier("Voxel Resolution"_ustr)) {
      if (rs->is_available()) {
        res_dim = this->get_input("Voxel Resolution").get_single_value_default<int>();
      }
      else if (const bNodeSocketValueInt *iv = rs->default_value_typed<bNodeSocketValueInt>()) {
        res_dim = iv->value;
      }
    }
    const int shape = this->get_input("Shape").get_single_value_default<MenuValue>().value;
    const float3 center = this->get_input("Center").get_single_value_default<float3>();
    const float3 radius = this->get_input("Radius").get_single_value_default<float3>();
    const int mode = this->get_input("Mode").get_single_value_default<MenuValue>().value;
    const float amount = math::max(this->get_input("Amount").get_single_value_default<float>(),
                                   0.0f);
    const float d_scale = math::max(
        this->get_input("Density Scale").get_single_value_default<float>(), 0.0f);
    const float t_scale = math::max(
        this->get_input("Temperature Scale").get_single_value_default<float>(), 0.0f);
    const float f_scale = math::max(
        this->get_input("Fuel Scale").get_single_value_default<float>(), 0.0f);
    const float div_scale = this->get_input("Divergence Scale").get_single_value_default<float>();
    const float burst = this->get_input("Radial Burst").get_single_value_default<float>();
    const float3 svel = this->get_input("Source Velocity").get_single_value_default<float3>();
    const float vnoise = math::max(
        this->get_input("Velocity Noise").get_single_value_default<float>(), 0.0f);
    const float nscale = math::max(this->get_input("Noise Scale").get_single_value_default<float>(),
                                   0.1f);
    const float namp = math::max(
        this->get_input("Noise Amplitude").get_single_value_default<float>(), 0.0f);
    const float nseed = this->get_input("Noise Seed").get_single_value_default<float>();

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::emit_3d(this->context(),
                                                        in_vol.get(),
                                                        pyro3d::sanitize_voxel_res(res_dim),
                                                        shape,
                                                        center,
                                                        radius,
                                                        mode,
                                                        amount,
                                                        d_scale,
                                                        t_scale,
                                                        f_scale,
                                                        div_scale,
                                                        burst,
                                                        svel,
                                                        vnoise,
                                                        nscale,
                                                        namp,
                                                        nseed);
    pyro3d::store_volume(this->context(), out_res, out_vol);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroEmitOperation(context, node);
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (ntree == nullptr || node == nullptr) {
    return;
  }
  bNodeSocket *vol_sock = bke::node_find_socket(*node, SOCK_IN, "Volume"_ustr);
  bNodeSocket *res_sock = bke::node_find_socket(*node, SOCK_IN, "Voxel Resolution"_ustr);
  if (vol_sock != nullptr && res_sock != nullptr) {
    /* Inside a simulation zone, Pyro Simulation Output controls Voxel Resolution. */
    bke::node_set_socket_availability(*ntree, *res_sock, !vol_sock->is_directly_linked());
  }
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroEmit"_ustr);
  ntype.ui_name = "Pyro Emit";
  ntype.ui_description =
      "Emit 3D volumetric Density, Temperature, Fuel, Divergence, and burst Velocity into a Pyro "
      "Volume";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_emit_cc
