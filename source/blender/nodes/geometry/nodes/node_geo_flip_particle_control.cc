/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "node_geometry_util.hh"
#include "node_geo_flip_world.hh"

namespace blender::nodes::node_geo_flip_particle_control_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Bool>("Enable Reseeding"_ustr).default_value(true);
  b.add_input<decl::Int>("Min Particles / Cell"_ustr)
      .default_value(4)
      .min(1)
      .max(64)
      .usage_by_bool("Enable Reseeding"_ustr, true);
  b.add_input<decl::Int>("Target Particles / Cell"_ustr)
      .default_value(8)
      .min(1)
      .max(128)
      .usage_by_bool("Enable Reseeding"_ustr, true);
  b.add_input<decl::Int>("Max Particles / Cell"_ustr)
      .default_value(16)
      .min(1)
      .max(256)
      .usage_by_bool("Enable Reseeding"_ustr, true);
  b.add_input<decl::Bool>("Enable Separation"_ustr).default_value(false);
  b.add_input<decl::Float>("Separation Strength"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(2.0f)
      .usage_by_bool("Enable Separation"_ustr, true);
  b.add_input<decl::Bool>("Detect Droplets"_ustr).default_value(false);

  {
    auto &panel = b.add_panel("Advanced"_ustr).default_closed(true);
    panel.add_input<decl::Bool>("Enable Narrow Band"_ustr).default_value(false);
    panel.add_input<decl::Float>("Narrow Band Width"_ustr)
        .default_value(3.0f)
        .min(0.5f)
        .max(16.0f)
        .usage_by_bool("Enable Narrow Band"_ustr, true);
  }

  b.add_output<decl::Bundle>("Particles"_ustr);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  if (!params.output_is_required("Particles"_ustr)) {
    params.set_default_remaining_outputs();
    return;
  }

  const bool enable_reseed = params.extract_input<bool>("Enable Reseeding"_ustr);
  const int min_p = std::max(params.extract_input<int>("Min Particles / Cell"_ustr), 1);
  const int target_p = std::max(params.extract_input<int>("Target Particles / Cell"_ustr), min_p);
  const int max_p = std::max(params.extract_input<int>("Max Particles / Cell"_ustr), target_p);
  const bool enable_sep = params.extract_input<bool>("Enable Separation"_ustr);
  const float sep_strength = std::max(params.extract_input<float>("Separation Strength"_ustr), 0.0f);
  const bool detect_droplets = params.extract_input<bool>("Detect Droplets"_ustr);
  const bool enable_nb = params.extract_input<bool>("Enable Narrow Band"_ustr);
  const float nb_width = std::max(params.extract_input<float>("Narrow Band Width"_ustr), 0.5f);

  BundlePtr inner_ptr = Bundle::create();
  Bundle &inner = inner_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_type(inner, "FlipParticleControl");
  flip_world::bundle_set_val<bool>(inner, "Enable Reseeding", SOCK_BOOLEAN, enable_reseed);
  flip_world::bundle_set_val<int>(inner, "Min Particles Per Cell", SOCK_INT, min_p);
  flip_world::bundle_set_val<int>(inner, "Target Particles Per Cell", SOCK_INT, target_p);
  flip_world::bundle_set_val<int>(inner, "Max Particles Per Cell", SOCK_INT, max_p);
  flip_world::bundle_set_val<bool>(inner, "Enable Separation", SOCK_BOOLEAN, enable_sep);
  flip_world::bundle_set_val<float>(inner, "Separation Strength", SOCK_FLOAT, sep_strength);
  flip_world::bundle_set_val<bool>(inner, "Detect Droplets", SOCK_BOOLEAN, detect_droplets);
  flip_world::bundle_set_val<bool>(inner, "Enable Narrow Band", SOCK_BOOLEAN, enable_nb);
  flip_world::bundle_set_val<float>(inner, "Narrow Band Width", SOCK_FLOAT, nb_width);
  inner.ensure_owns_direct_data();

  BundlePtr outer_ptr = Bundle::create();
  Bundle &outer = outer_ptr.ensure_mutable_inplace();
  flip_world::bundle_set_nested(outer, flip_world::key_particle_control, std::move(inner_ptr));
  outer.ensure_owns_direct_data();

  params.set_output("Particles"_ustr, std::move(outer_ptr));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeFlipParticleControl"_ustr, GEO_NODE_FLIP_PARTICLE_CONTROL);
  ntype.ui_name = "FLIP Particle Control";
  ntype.ui_description =
      "Configure reseeding, particle separation, droplet detection, and optional narrow-band culling";
  ntype.enum_name_legacy = "FLIP_PARTICLE_CONTROL";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_particle_control_cc
