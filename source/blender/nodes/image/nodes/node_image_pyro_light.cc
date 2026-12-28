/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_base.hh"
#include "BLI_math_color.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "NOD_image_pyro_volume3d.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_pyro_light_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle");

  PanelDeclarationBuilder &lit =
      b.add_panel("Lighting & Volume"_ustr)
          .description("3D directional key light, Eddington fire scattering, AO, and soot shading");
  lit.add_input<decl::Vector>("Light Direction"_ustr)
      .default_value(float3(0.65f, 0.75f, 0.45f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("3D direction toward key light source");
  lit.add_input<decl::Color>("Light Color"_ustr)
      .default_value({1.0f, 0.96f, 0.90f, 1.0f})
      .structure_type(StructureType::Single)
      .description("Key light color");
  lit.add_input<decl::Float>("Light Intensity"_ustr)
      .default_value(2.0f)
      .min(0.0f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("Key directional light brightness");
  lit.add_input<decl::Color>("Ambient Color"_ustr)
      .default_value({0.42f, 0.48f, 0.56f, 1.0f})
      .structure_type(StructureType::Single)
      .description("Sky / ambient fill color");
  lit.add_input<decl::Float>("Ambient Intensity"_ustr)
      .default_value(0.50f)
      .min(0.0f)
      .max(20.0f)
      .structure_type(StructureType::Single)
      .description("Ambient fill intensity");
  lit.add_input<decl::Color>("Smoke Color"_ustr)
      .default_value({0.075f, 0.068f, 0.062f, 1.0f})
      .structure_type(StructureType::Single)
      .description("Charcoal soot scattering albedo");
  lit.add_input<decl::Float>("Density Scale"_ustr)
      .default_value(26.0f)
      .min(0.0f)
      .max(500.0f)
      .structure_type(StructureType::Single)
      .description("Primary camera ray optical density");
  lit.add_input<decl::Float>("Shadow Density"_ustr)
      .default_value(42.0f)
      .min(0.0f)
      .max(500.0f)
      .structure_type(StructureType::Single)
      .description("Self-shadow optical density along light rays");
  lit.add_input<decl::Float>("Flame Intensity"_ustr)
      .default_value(22.0f)
      .min(0.0f)
      .max(500.0f)
      .structure_type(StructureType::Single)
      .description("Blackbody incandescent flame emission brightness");
  lit.add_input<decl::Float>("Temperature Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(20.0f)
      .translation_context(BLT_I18NCONTEXT_UNIT)
      .structure_type(StructureType::Single)
      .description("Temperature multiplier for blackbody color ramp");
  lit.add_input<decl::Float>("Scatter Glow"_ustr)
      .default_value(1.5f)
      .min(0.0f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("3D Eddington multi-scattered firelight inside dark smoke billows");
  lit.add_input<decl::Float>("Scatter Radius"_ustr)
      .default_value(0.085f)
      .min(0.01f)
      .max(0.5f)
      .structure_type(StructureType::Single)
      .description("Normalized diffusion distance of fire glow inside smoke");
  lit.add_input<decl::Float>("Ambient Occlusion"_ustr)
      .default_value(0.75f)
      .min(0.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("3D volumetric crevice ambient occlusion strength");
  lit.add_input<decl::Bool>("Legacy Light-Coupled Emission"_ustr)
      .default_value(false)
      .structure_type(StructureType::Single)
      .description(
          "Stylized legacy mode where AO and key sunlight dim outer thermal emission; disabled "
          "keeps self-emission strictly invariant to lighting");

  PanelDeclarationBuilder &cam =
      b.add_panel("Camera"_ustr)
          .description("3D perspective raymarch camera framing the unit simulation box");
  cam.add_input<decl::Float>("Camera Yaw"_ustr)
      .default_value(24.0f)
      .min(-360.0f)
      .max(360.0f)
      .structure_type(StructureType::Single)
      .description("Horizontal camera orbit angle around the volume in degrees");
  cam.add_input<decl::Float>("Camera Pitch"_ustr)
      .default_value(8.0f)
      .min(-89.0f)
      .max(89.0f)
      .structure_type(StructureType::Single)
      .description("Vertical camera elevation angle in degrees");
  cam.add_input<decl::Float>("Camera Distance"_ustr)
      .default_value(1.75f)
      .min(0.5f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Camera distance from volume center");
  cam.add_input<decl::Float>("Camera FOV"_ustr)
      .default_value(36.0f)
      .min(5.0f)
      .max(120.0f)
      .structure_type(StructureType::Single)
      .description("Vertical field of view in degrees");
  cam.add_input<decl::Vector>("Target Offset"_ustr)
      .default_value(float3(0.0f, -0.02f, 0.0f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("Camera look-at offset relative to domain center");
  cam.add_input<decl::Int>("Steps"_ustr)
      .default_value(80)
      .min(16)
      .max(256)
      .structure_type(StructureType::Single)
      .description("Number of perspective raymarching samples across the volume");

  b.add_output<decl::Color>("Color"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("3D volumetric shaded smoke and flame RGBA (premultiplied)");
  b.add_output<decl::Float>("Alpha"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Combined 3D smoke and flame opacity");
  b.add_output<decl::Color>("Emission"_ustr)
      .structure_type(StructureType::Dynamic)
      .description(
          "Independent linear self-emission RGBA mapped strictly from reaction rate and "
          "temperature (invariant to AO and directional lights)");
}

using namespace blender::compositor;

class PyroLightOperation : public NodeOperation {
 public:
  PyroLightOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &desc = this->get_input_descriptor("Volume"_ustr);
    desc.skip_type_conversion = true;
    desc.expects_single_value = true;
    desc.realization_mode = InputRealizationMode::None;
  }

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &out_col = this->get_result("Color"_ustr);
    Result &out_a = this->get_result("Alpha"_ustr);
    Result *out_emiss = (this->has_result("Emission") && this->is_result_needed("Emission"_ustr)) ?
                            &this->get_result("Emission"_ustr) :
                            nullptr;
    if (!this->is_result_needed("Color"_ustr) && !this->is_result_needed("Alpha"_ustr) &&
        out_emiss == nullptr)
    {
      return;
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      if (this->is_result_needed("Color"_ustr)) {
        out_col.allocate_invalid();
      }
      if (this->is_result_needed("Alpha"_ustr)) {
        out_a.allocate_invalid();
      }
      if (out_emiss != nullptr) {
        out_emiss->allocate_invalid();
      }
      return;
    }

    pyro3d::PyroVolumeDataPtr in_vol = pyro3d::extract_volume(this->get_input("Volume"_ustr));
    if (!in_vol) {
      in_vol = pyro3d::create_volume(int3(64, 64, 64));
    }

    const float3 ldir = this->get_input("Light Direction"_ustr).get_single_value_default<float3>();
    const Color lcol = this->get_input("Light Color"_ustr).get_single_value_default<Color>();
    const float lint = math::max(
        this->get_input("Light Intensity"_ustr).get_single_value_default<float>(), 0.0f);
    const Color acol = this->get_input("Ambient Color"_ustr).get_single_value_default<Color>();
    const float aint = math::max(
        this->get_input("Ambient Intensity"_ustr).get_single_value_default<float>(), 0.0f);
    const Color scol = this->get_input("Smoke Color"_ustr).get_single_value_default<Color>();
    const float dens_scale = math::max(
        this->get_input("Density Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float shad_dens = math::max(
        this->get_input("Shadow Density"_ustr).get_single_value_default<float>(), 0.0f);
    const float flm_int = math::max(
        this->get_input("Flame Intensity"_ustr).get_single_value_default<float>(), 0.0f);
    const float temp_scale = math::max(
        this->get_input("Temperature Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float scat_glow = math::max(
        this->get_input("Scatter Glow"_ustr).get_single_value_default<float>(), 0.0f);
    const float scat_rad = math::max(
        this->get_input("Scatter Radius"_ustr).get_single_value_default<float>(), 0.01f);
    const float ao_str = math::max(
        this->get_input("Ambient Occlusion"_ustr).get_single_value_default<float>(), 0.0f);
    const bool legacy_emiss =
        this->has_input("Legacy Light-Coupled Emission") ?
            this->get_input("Legacy Light-Coupled Emission"_ustr).get_single_value_default<bool>() :
            false;

    const float cam_yaw = this->get_input("Camera Yaw"_ustr).get_single_value_default<float>();
    const float cam_pitch = this->get_input("Camera Pitch"_ustr).get_single_value_default<float>();
    const float cam_dist = this->get_input("Camera Distance"_ustr).get_single_value_default<float>();
    const float cam_fov = this->get_input("Camera FOV"_ustr).get_single_value_default<float>();
    const float3 target_off = this->get_input("Target Offset"_ustr).get_single_value_default<float3>();
    const int steps = math::clamp(this->get_input("Steps"_ustr).get_single_value_default<int>(),
                                  16,
                                  256);

    const float jitter_seed = float(this->context().get_frame_number() % 1024);

    pyro3d::render_light_3d(this->context(),
                            domain,
                            *in_vol,
                            ldir,
                            lcol,
                            lint,
                            acol,
                            aint,
                            scol,
                            shad_dens,
                            dens_scale,
                            flm_int,
                            temp_scale,
                            scat_glow,
                            scat_rad,
                            ao_str,
                            cam_yaw,
                            cam_pitch,
                            cam_dist,
                            cam_fov,
                            target_off,
                            steps,
                            jitter_seed,
                            this->is_result_needed("Color"_ustr) ? &out_col : nullptr,
                            this->is_result_needed("Alpha"_ustr) ? &out_a : nullptr,
                            legacy_emiss,
                            out_emiss);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroLightOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroLight"_ustr);
  ntype.ui_name = "Pyro Light";
  ntype.ui_description =
      "Render 3D Pyro Volume with Eddington light scattering, directional shadows, 3D AO, and "
      "perspective raymarching";
  ntype.nclass = NODE_CLASS_OP_COLOR;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_light_cc
