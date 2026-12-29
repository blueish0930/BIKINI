/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geo_pyro_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_burst_source_cc {

static const EnumPropertyItem burst_preset_items[] = {
    {4, "GROUND_EXPLOSION", 0, N_("Ground Explosion"),
     N_("Single-center hemispherical burst without secondary centers or debris trails")},
    {0,
     "GROUND_BLAST",
     0,
     N_("Ground Blast"),
     N_("Explosive ground detonation with billowing fireball and debris trails")},
    {1, "COLUMN", 0, N_("Column"), N_("Tall rising blast column")},
    {2, "GROUND_BURST", 0, N_("Ground Burst"), N_("Wide lateral ground shockwave burst")},
    {3, "AIRBURST", 0, N_("Airburst"), N_("Spherical mid-air detonation")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();

  b.add_output<decl::Bundle>("Source"_ustr)
      .description("Explosive burst emitter bundle to join into the Pyro World");

  b.add_input<decl::Menu>("Preset"_ustr)
      .static_items(burst_preset_items)
      .default_value(MenuValue(4))
      .optional_label()
      .description("Explosion burst geometry and jet distribution preset");
  b.add_input<decl::Vector>("Origin"_ustr)
      .default_value(float3(0.0f, 0.0f, 0.3f))
      .subtype(PROP_XYZ)
      .description("World-space detonation center of the burst emitter");
  b.add_input<decl::Int>("Start Frame"_ustr)
      .default_value(1)
      .min(1)
      .max(100000)
      .description("Simulation frame on which the detonation begins");
  b.add_input<decl::Int>("Duration"_ustr)
      .default_value(6)
      .min(1)
      .max(120)
      .description("Number of frames over which primary explosive jets emit");
  b.add_input<decl::Float>("Scale"_ustr)
      .default_value(0.78f)
      .min(0.05f)
      .max(5.0f)
      .description("Overall spatial scale of the explosion burst relative to the domain");

  {
    auto &p = b.add_panel("Intensity"_ustr)
                  .default_closed(true)
                  .description("Blast velocity impulse, smoke/fire emission, breakup, and random seed");
    p.add_input<decl::Float>("Impulse"_ustr)
        .default_value(0.88f)
        .min(0.0f)
        .max(10.0f)
        .description("Initial outward blast velocity multiplier for jets and debris trails");
    p.add_input<decl::Float>("Smoke"_ustr)
        .default_value(1.07f)
        .min(0.0f)
        .max(10.0f)
        .description("Amount of dense soot and smoke emitted by the blast");
    p.add_input<decl::Float>("Fire"_ustr)
        .default_value(0.70f)
        .min(0.0f)
        .max(10.0f)
        .description("Initial fireball heat and flame intensity emitted by the blast");
    p.add_input<decl::Float>("Breakup"_ustr)
        .default_value(1.32f)
        .min(0.0f)
        .max(3.0f)
        .description("Turbulent clumping and velocity jitter across emitted jets");
    p.add_input<decl::Float>("Afterburn"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(3.0f)
        .description("Sustained glowing combustion near the blast base after initial impact");
    p.add_input<decl::Int>("Seed"_ustr)
        .default_value(23)
        .min(0)
        .max(65535)
        .description("Random seed controlling jet directions, centers, and debris trajectories");
  }

  {
    auto &p = b.add_panel("Jets & Centers"_ustr)
                  .default_closed(true)
                  .description("Multi-center detonation stagger, fragment jets, tilt, and cone spread");
    p.add_input<decl::Int>("Centers"_ustr)
        .default_value(3)
        .min(1)
        .max(12)
        .description("Number of staggered detonation sub-centers");
    p.add_input<decl::Int>("Stagger"_ustr)
        .default_value(2)
        .min(0)
        .max(24)
        .description("Frame delay between successive detonation sub-centers");
    p.add_input<decl::Float>("Center Spread"_ustr)
        .default_value(0.04f)
        .min(0.0f)
        .max(1.0f)
        .description("Spatial offset spread between detonation sub-centers");
    p.add_input<decl::Int>("Fragments"_ustr)
        .default_value(12)
        .min(0)
        .max(32)
        .description("Number of secondary radial fragment jets per center");
    p.add_input<decl::Float>("Tilt"_ustr)
        .default_value(14.0f)
        .min(-90.0f)
        .max(90.0f)
        .description("Tilt angle in degrees leaning the primary blast axis");
    p.add_input<decl::Float>("Spread"_ustr)
        .default_value(0.81f)
        .min(0.0f)
        .max(3.0f)
        .description("Angular spread of the explosive jet cone");
  }

  {
    auto &p = b.add_panel("Debris Trails"_ustr)
                  .default_closed(true)
                  .description("Ballistic ejecta smoke trails launched outward from the blast");
    p.add_input<decl::Int>("Trail Count"_ustr)
        .default_value(11)
        .min(0)
        .max(48)
        .description("Number of ballistic debris smoke trails ejected per center");
    p.add_input<decl::Int>("Trail Life"_ustr)
        .default_value(9)
        .min(1)
        .max(120)
        .description("Lifetime in frames for ballistic debris smoke trails");
    p.add_input<decl::Float>("Trail Smoke"_ustr)
        .default_value(0.42f)
        .min(0.0f)
        .max(5.0f)
        .description("Smoke density emitted along ballistic debris trajectories");
  }

  {
    auto &p = b.add_panel("Combustion & Detail"_ustr)
                  .default_closed(true)
                  .description("Flame duration, thermal expansion, shredding, and micro-detail strength");
    p.add_input<decl::Float>("Flame Life"_ustr)
        .default_value(1.78f)
        .min(0.05f)
        .max(10.0f)
        .description("Characteristic combustion duration of emitted flame in seconds");
    p.add_input<decl::Float>("Burn Expansion"_ustr)
        .default_value(0.70f)
        .min(0.0f)
        .max(5.0f)
        .description("Thermal divergence expansion driven by active flame combustion");
    p.add_input<decl::Float>("Shredding"_ustr)
        .default_value(5.0f)
        .min(0.0f)
        .max(25.0f)
        .description("Flame-driven tangential tearing that carves crisp billowing ridges");
    p.add_input<decl::Float>("Micro Detail"_ustr)
        .default_value(1.14f)
        .min(0.0f)
        .max(4.0f)
        .description("Sub-voxel procedural detail strength for fine turbulent curls");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Source"_ustr)) {
    return;
  }
  const std::string src_key = pyro_world::make_unique_pyro_key(pyro_world::prefix_source, params);

  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_type(inner, "PyroSource");
  pyro_world::bundle_set_val<std::string>(inner, "Source Key", SOCK_STRING, src_key);
  pyro_world::bundle_set_val<bool>(inner, "Enable", SOCK_BOOLEAN, true);
  pyro_world::bundle_set_val<int>(inner, "Shape", SOCK_INT, 3); /* Burst */
  pyro_world::bundle_set_val<int>(
      inner, "Burst Preset", SOCK_INT, params.extract_input<MenuValue>("Preset"_ustr).value);
  pyro_world::bundle_set_val<float3>(
      inner, "Burst Origin", SOCK_VECTOR, params.extract_input<float3>("Origin"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Start Frame", SOCK_INT, params.extract_input<int>("Start Frame"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Duration", SOCK_INT, params.extract_input<int>("Duration"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Scale", SOCK_FLOAT, params.extract_input<float>("Scale"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Impulse", SOCK_FLOAT, params.extract_input<float>("Impulse"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Smoke", SOCK_FLOAT, params.extract_input<float>("Smoke"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Fire", SOCK_FLOAT, params.extract_input<float>("Fire"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Breakup", SOCK_FLOAT, params.extract_input<float>("Breakup"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Afterburn", SOCK_FLOAT, params.extract_input<float>("Afterburn"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Seed", SOCK_INT, params.extract_input<int>("Seed"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Centers", SOCK_INT, params.extract_input<int>("Centers"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Stagger", SOCK_INT, params.extract_input<int>("Stagger"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Center Spread", SOCK_FLOAT, params.extract_input<float>("Center Spread"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Fragments", SOCK_INT, params.extract_input<int>("Fragments"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Tilt", SOCK_FLOAT, params.extract_input<float>("Tilt"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Spread", SOCK_FLOAT, params.extract_input<float>("Spread"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Trail Count", SOCK_INT, params.extract_input<int>("Trail Count"_ustr));
  pyro_world::bundle_set_val<int>(
      inner, "Burst Trail Life", SOCK_INT, params.extract_input<int>("Trail Life"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Trail Smoke", SOCK_FLOAT, params.extract_input<float>("Trail Smoke"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Flame Life", SOCK_FLOAT, params.extract_input<float>("Flame Life"_ustr));
  pyro_world::bundle_set_val<float>(inner,
                                    "Burst Burn Expansion",
                                    SOCK_FLOAT,
                                    params.extract_input<float>("Burn Expansion"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Shredding", SOCK_FLOAT, params.extract_input<float>("Shredding"_ustr));
  pyro_world::bundle_set_val<float>(
      inner, "Burst Micro Detail", SOCK_FLOAT, params.extract_input<float>("Micro Detail"_ustr));
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  pyro_world::bundle_set_nested(outer, src_key, std::move(inner_ptr));
  outer.ensure_owns_direct_data();
  params.set_output("Source"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodePyroBurstSource"_ustr, GEO_NODE_PYRO_BURST_SOURCE);
  ntype.ui_name = "Pyro Burst Source";
  ntype.ui_description =
      "Houdini-style explosive multi-jet fireball and ballistic debris trail emitter for Pyro";
  ntype.enum_name_legacy = "PYRO_BURST_SOURCE";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_burst_source_cc
