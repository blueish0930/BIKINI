/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geo_mpm_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_mpm_material_cc {

static const EnumPropertyItem material_preset_items[] = {
    {int(geometry::MpmMaterialPreset::Liquid),
     "LIQUID",
     0,
     N_("Liquid"),
     N_("Water, honey, or lava: flows and splashes freely with configurable incompressibility "
        "and viscosity (fastest, no solid shear resistance)")},
    {int(geometry::MpmMaterialPreset::GranularSand),
     "GRANULAR_SAND",
     0,
     N_("Granular Sand"),
     N_("Dry sand, wet sand, soil, or dry mud blocks: piles up by friction angle, clumps with "
        "cohesion, and shatters into chunks when Breakable Cohesion is enabled")},
    {int(geometry::MpmMaterialPreset::Snow),
     "SNOW",
     0,
     N_("Snow"),
     N_("Fluffy or packed snow: compacts and hardens into solid snow chunks on impact, and "
        "tears cleanly along cracks when stretched")},
    {int(geometry::MpmMaterialPreset::Hyperelastic),
     "HYPERELASTIC",
     0,
     N_("Hyperelastic"),
     N_("Jelly, rubber, or soft flesh: stretches and squashes elastically and bounces back to its "
        "original shape without permanent deformation")},
    {int(geometry::MpmMaterialPreset::Elastoplastic),
     "ELASTOPLASTIC",
     0,
     N_("Elastoplastic"),
     N_("Clay, putty, or soft metal: behaves elastically under light loads, then permanently "
        "bends or dents once stress exceeds Yield Stress")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem elasticity_model_items[] = {
    {int(geometry::MpmElasticityModel::NeoHookean),
     "NEO_HOOKEAN",
     0,
     N_("Neo-Hookean"),
     N_("Smooth, bouncy volume-preserving elasticity ideal for jelly, rubber, and soft tissue")},
    {int(geometry::MpmElasticityModel::Corotated),
     "COROTATED",
     0,
     N_("Corotated"),
     N_("Linearized corotated elasticity that stays softer under extreme compression")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Bundle>("Material"_ustr)
      .bundle_type(mpm_bundles::mpm_material_bundle_type())
      .description("MPM Material bundle to plug into MPM Source (each source can have its own material)");

  b.add_input<decl::Menu>("Preset"_ustr)
      .static_items(material_preset_items)
      .default_value(MenuValue(geometry::MpmMaterialPreset::GranularSand))
      .optional_label()
      .description(
          "Selects the underlying physical solver model (each preset uses a different equation "
          "and shows only the parameters that affect it)");
  b.add_input<decl::Float>("Density"_ustr)
      .default_value(1600.0f)
      .min(1.0f)
      .max(50000.0f)
      .description(
          "Material weight in kg/m^3 (Snow ~400, Water ~1000, Sand ~1600, Mud ~1800). Heavier "
          "materials push lighter ones aside during multi-material collisions");
  b.add_input<decl::String>("Material Tag"_ustr)
      .default_value("")
      .description(
          "Optional label (e.g. 'sand') so an MPM Force with the same tag only affects this material");

  {
    auto &elastic = b.add_panel("Elasticity"_ustr)
                        .default_closed(true)
                        .description("How stiff and bouncy the material feels before yielding");
    elastic.add_input<decl::Menu>("Elasticity Model"_ustr)
        .static_items(elasticity_model_items)
        .default_value(MenuValue(geometry::MpmElasticityModel::NeoHookean))
        .optional_label()
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Hyperelastic))
        .description("Elastic law for Hyperelastic preset (Neo-Hookean is firmer and bouncier)");
    elastic.add_input<decl::Float>("Young's Modulus"_ustr)
        .default_value(200000.0f)
        .min(10.0f)
        .usage_by_menu("Preset"_ustr,
                       {int(geometry::MpmMaterialPreset::GranularSand),
                        int(geometry::MpmMaterialPreset::Snow),
                        int(geometry::MpmMaterialPreset::Hyperelastic),
                        int(geometry::MpmMaterialPreset::Elastoplastic)})
        .description(
            "Overall stiffness in Pa. Higher = harder and keeps shape better (needs more substeps); "
            "lower = softer and squishier (Jelly ~5e4-1.5e5, Snow ~1.4e5, Sand/Mud ~2e5-3e5)");
    elastic.add_input<decl::Float>("Poisson's Ratio"_ustr)
        .default_value(0.2f)
        .min(0.0f)
        .max(0.495f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Preset"_ustr,
                       {int(geometry::MpmMaterialPreset::GranularSand),
                        int(geometry::MpmMaterialPreset::Snow),
                        int(geometry::MpmMaterialPreset::Hyperelastic),
                        int(geometry::MpmMaterialPreset::Elastoplastic)})
        .description(
            "Sideways bulge when squashed (0 = compresses like foam; 0.2-0.25 = sand/snow; "
            "0.35-0.45 = rubbery/jelly volume preservation)");
  }

  {
    auto &plast = b.add_panel("Plasticity & Yield"_ustr)
                      .default_closed(true)
                      .description("Controls sliding, clumping, hardening, cracking, and permanent dents");
    plast.add_input<decl::Float>("Friction Angle"_ustr)
        .default_value(30.0f)
        .min(0.0f)
        .max(85.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::GranularSand))
        .description(
            "Steepness of sand piles in degrees. Higher (35-45) = tall steep mounds; lower "
            "(10-20) = slippery sand that spreads out flat");
    plast.add_input<decl::Float>("Cohesion"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::GranularSand))
        .description(
            "Stickiness holding sand or mud together (0 = dry loose sand; 0.01-0.03 = wet sand; "
            "0.04-0.08 = firm mud/soil chunks)");
    plast.add_input<decl::Bool>("Breakable Cohesion"_ustr)
        .default_value(false)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::GranularSand))
        .description(
            "When enabled, cohesive blocks snap permanently along crack seams instead of re-sticking "
            "like wet sand (ideal for dry mud clods or frozen soil)");
    plast.add_input<decl::Float>("Cohesion Break Strain"_ustr)
        .default_value(0.05f)
        .min(0.0f)
        .max(2.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::GranularSand))
        .usage_by_bool("Breakable Cohesion"_ustr, true)
        .description(
            "How easily mud blocks shatter when Breakable Cohesion is on. Lower (0.01-0.03) = "
            "brittle, breaks into many small crumbs; higher (0.05-0.12) = breaks into fewer large blocks");
    plast.add_input<decl::Float>("Volume Correction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::GranularSand))
        .description(
            "Preserves bulk sand pile volume during avalanches (0 = lets pile settle slightly; "
            "0.3-0.7 = keeps deep fluffy pile volume)");
    plast.add_input<decl::Float>("Critical Compression"_ustr)
        .default_value(0.025f)
        .min(0.0005f)
        .max(0.5f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Snow))
        .description(
            "How easily snow crushes on impact (default 0.025). Lower = crushes and packs down "
            "immediately like powdery snow; higher = bounces more before packing");
    plast.add_input<decl::Float>("Critical Stretch"_ustr)
        .default_value(0.0075f)
        .min(0.0005f)
        .max(0.5f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Snow))
        .description(
            "How easily snow tears apart into chunks (default 0.0075). Lower (0.003-0.005) = "
            "crumbly dry snow; higher (0.008-0.012) = heavy wet snow that breaks into big solid chunks");
    plast.add_input<decl::Float>("Hardening"_ustr)
        .default_value(10.0f)
        .min(0.0f)
        .max(50.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Snow))
        .description(
            "How much harder snow gets when packed down (default 10). Higher = packed snow becomes "
            "icy and rigid on impact; lower = stays soft and slushy");
    plast.add_input<decl::Float>("Yield Stress"_ustr)
        .default_value(50000.0f)
        .min(1.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Elastoplastic))
        .description(
            "Force threshold in Pa before clay or metal permanently bends/dents. Lower = soft "
            "modeling clay; higher = stiff metal that resists denting");
  }

  {
    auto &fluid = b.add_panel("Fluid & Viscosity"_ustr)
                      .default_closed(true)
                      .description("Incompressibility, thickness, and splash separation for Liquid");
    fluid.add_input<decl::Float>("Bulk Modulus"_ustr)
        .default_value(250000.0f)
        .min(100.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Liquid))
        .description(
            "Resistance to liquid compression in Pa. Higher = holds water volume tightly with crisp "
            "waves (needs more substeps); lower = slightly squishy, faster simulation");
    fluid.add_input<decl::Float>("Dynamic Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Liquid))
        .description(
            "Liquid thickness (0 = splashy water; 0.5-5 = syrup/oil; 20-200 = thick honey or lava)");
    fluid.add_input<decl::Float>("Tensile Clamp"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_menu("Preset"_ustr, int(geometry::MpmMaterialPreset::Liquid))
        .description(
            "Surface stickiness when stretching (0 = clean water splashes; > 0 = stringy/sticky "
            "liquid that resists breaking apart)");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Material"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  geometry::MpmMaterialDesc m;
  m.preset = geometry::MpmMaterialPreset(params.extract_input<MenuValue>("Preset"_ustr).value);
  m.elasticity_model = geometry::MpmElasticityModel(
      params.extract_input<MenuValue>("Elasticity Model"_ustr).value);
  m.density = std::max(params.extract_input<float>("Density"_ustr), 1.0f);
  m.tag = params.extract_input<std::string>("Material Tag"_ustr);

  m.youngs_modulus = std::max(params.extract_input<float>("Young's Modulus"_ustr), 10.0f);
  m.poissons_ratio = std::clamp(params.extract_input<float>("Poisson's Ratio"_ustr), 0.0f, 0.495f);

  m.friction_angle_deg = std::clamp(params.extract_input<float>("Friction Angle"_ustr), 0.0f, 85.0f);
  m.cohesion = std::max(params.extract_input<float>("Cohesion"_ustr), 0.0f);
  m.breakable_cohesion = params.extract_input<bool>("Breakable Cohesion"_ustr);
  m.cohesion_break_strain = std::max(params.extract_input<float>("Cohesion Break Strain"_ustr), 0.0f);
  m.volume_correction = std::clamp(params.extract_input<float>("Volume Correction"_ustr), 0.0f, 1.0f);

  m.critical_compression = std::clamp(
      params.extract_input<float>("Critical Compression"_ustr), 1e-4f, 0.9f);
  m.critical_stretch = std::clamp(params.extract_input<float>("Critical Stretch"_ustr), 1e-4f, 1.0f);
  m.hardening = std::max(params.extract_input<float>("Hardening"_ustr), 0.0f);
  m.yield_stress = std::max(params.extract_input<float>("Yield Stress"_ustr), 1.0f);

  m.bulk_modulus = std::max(params.extract_input<float>("Bulk Modulus"_ustr), 100.0f);
  m.dynamic_viscosity = std::max(params.extract_input<float>("Dynamic Viscosity"_ustr), 0.0f);
  m.tensile_clamp = std::max(params.extract_input<float>("Tensile Clamp"_ustr), 0.0f);

  m.enable_sleeping = false;
  m.sleep_velocity = 0.02f;
  m.sleep_frames = 12;

  const std::string key = mpm_world::make_unique_mpm_key(mpm_world::prefix_material, params);
  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  mpm_world::write_mpm_material_to_bundle(inner, key, m);
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  mpm_world::bundle_set_nested(outer, key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Material"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMpmMaterial"_ustr);
  ntype.ui_name = "MPM Material";
  ntype.ui_description =
      "Define physical material behavior (Liquid, Granular Sand, Snow, Hyperelastic, or "
      "Elastoplastic) for an MPM Source";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mpm_material_cc
