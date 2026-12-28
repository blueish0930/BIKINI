/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <fmt/format.h>

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "FN_field_evaluation.hh"

#include "NOD_socket_usage_inference.hh"

#include "RNA_enum_types.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geo_solver_stepping.hh"
#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_solver_cc {

static const EnumPropertyItem engine_items[] = {
    {int(geometry::DeformableEngineMode::VBD_XPBD),
     "AVBD",
     0,
     N_("AVBD (Real-Time GPU)"),
     N_("Real-time Vertex-Block Descent (3x3 local Newton-Hessian FEM) on CUDA GPU with compact "
        "PT+EE self-collision and Layer Shock (60-200+ FPS)")},
    {int(geometry::DeformableEngineMode::XPBD_VELLUM),
     "XPBD",
     0,
     N_("XPBD (Houdini Vellum)"),
     N_("Houdini 22-faithful GPU CUDA Graph XPBD solver (BDF2 + colored GS + Jacobi smoothing + "
        "compact PT+EE self-collision)")},
    {int(geometry::DeformableEngineMode::NEDO),
     "NEDO",
     0,
     N_("NeDO (Neural GPU)"),
     N_("Neural Deformable Optimizer (pretrained GNN + analytical Neo-Hookean FEM + "
        "Divide-and-Truncate collision) on CUDA GPU or CPU")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem integration_items[] = {
    {1,
     "BDF2",
     0,
     N_("Second Order (BDF2)"),
     N_("Houdini Vellum 2nd-order BDF2 integration with automatic 1st-order collision fallback")},
    {0,
     "BDF1",
     0,
     N_("First Order (BDF1)"),
     N_("Classic 1st-order Symplectic/BDF1 integration")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(vellum_bundles::vellum_world_bundle_type())
      .description(
          "Vellum World bundle carrying configured bodies, constraints, colliders, forces, and "
          "persistent simulation state");
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(vellum_bundles::vellum_world_bundle_type())
      .pass_through_input_index(0)
      .align_with_previous()
      .description("Updated Vellum World bundle containing advanced simulation state");

  b.add_input<decl::Bundle>("Effectors"_ustr)
      .multi_input()
      .description(
          "Optional per-frame effectors evaluated inside the Simulation Zone (Physics Force, "
          "Physics Collider, Physics Property, Physics Custom Effector, animated Vellum "
          "Constraints, or live VellumBody spawners)");

  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description("Simulation time step duration, typically connected from Simulation Input");

  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Multiplier applied to Delta Time to speed up or slow down simulation");

  {
    auto &solver = b.add_panel("Solver"_ustr)
                       .default_closed(true)
                       .description(
                           "Solver algorithm (Real-Time GPU AVBD, Houdini XPBD, or Neural NeDO), "
                           "substeps, iterations, and damping");
    solver.add_input<decl::Menu>("Engine"_ustr)
        .static_items(engine_items)
        .default_value(MenuValue(geometry::DeformableEngineMode::XPBD_VELLUM))
        .optional_label()
        .description("Solver engine: Real-Time AVBD, Houdini 22-faithful XPBD, or Neural NeDO");
    solver.add_input<decl::Int>("Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(64)
        .description(
            "Number of physics substeps per frame (default: 1 for 60-200 FPS real-time GPU; raise "
            "to 2-4 for extreme high-speed collisions)");
    solver.add_input<decl::Int>("Constraint Iterations"_ustr)
        .default_value(60)
        .min(1)
        .max(500)
        .usage_by_menu("Engine"_ustr,
                       Array<int>{int(geometry::DeformableEngineMode::XPBD_VELLUM),
                                  int(geometry::DeformableEngineMode::VBD_XPBD)})
        .description(
            "Solver iterations per substep (60 default for real-time CUDA Graph XPBD; 12-20 "
            "recommended for AVBD)");
    solver.add_input<decl::Int>("NeDO Iterations"_ustr)
        .default_value(8)
        .min(1)
        .max(64)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description(
            "Neural optimizer iterations per substep in NeDO mode (5-15 recommended for real-time "
            "to high accuracy)");
    solver.add_input<decl::Bool>("Divide & Truncate (DAT)"_ustr)
        .default_value(true)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description(
            "Enable NeDO Divide-and-Truncate separating-plane step truncation to prevent "
            "self-intersection");
    solver.add_input<decl::Float>("DAT Query Radius"_ustr)
        .default_value(0.02f)
        .min(0.004f)
        .max(0.2f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description(
            "Broadphase spatial query radius and trust-region bound for NeDO self-collision and "
            "DAT truncation");
    solver.add_input<decl::String>("Weights Path"_ustr)
        .default_value("")
        .subtype(PROP_FILEPATH)
        .path_filter("*.bin")
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description(
            "Path to NeDO binary GNN weights file (nedo_weights.bin); leave empty to automatically "
            "load bundled official weights");
    solver.add_input<decl::Int>("Smoothing Iterations"_ustr)
        .default_value(6)
        .min(0)
        .max(200)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM))
        .description(
            "Post-constraint Jacobi averaging iterations removing stretch artifacts in XPBD mode");
    solver.add_input<decl::Menu>("Integration"_ustr)
        .static_items(integration_items)
        .default_value(MenuValue(1))
        .optional_label()
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM))
        .description(
            "Time integration order for XPBD (2nd-order BDF2 with automatic 1st-order collision "
            "fallback)");
    solver.add_input<decl::Float>("Warm Start"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::VBD_XPBD))
        .description("AVBD inertial acceleration warm-start factor for faster Newton convergence");
    solver.add_input<decl::Float>("Velocity Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Global velocity damping applied every substep");
    solver.add_input<decl::Float>("Air Resistance"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .description(
            "Ambient quadratic air resistance applied to particle velocities (Houdini default: 0.1)");
    solver.add_input<decl::Float>("Max Acceleration"_ustr)
        .default_value(30.0f)
        .min(0.1f)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM))
        .description(
            "Acceleration threshold triggering 1st-order fallback during collisions/grains");
    solver.add_input<decl::Float>("Max Velocity"_ustr)
        .default_value(100.0f)
        .min(0.1f)
        .description("Safety clamp on maximum particle speed in m/s");
  }

  {
    auto &col = b.add_panel("Collision"_ustr)
                    .default_closed(true)
                    .description(
                        "Compact GPU Point-Triangle & Edge-Edge self-collision, Layer Shock "
                        "stacking, Coulomb friction, and contact margin");
    const Array<int> xpbd_avbd_engines = {
        int(geometry::DeformableEngineMode::XPBD_VELLUM),
        int(geometry::DeformableEngineMode::VBD_XPBD),
    };
    auto xpbd_self_col_usage =
        [](const socket_usage_inference::SocketUsageParams &params) -> std::optional<bool> {
      if (const std::optional<bool> any_out = params.any_output_is_used()) {
        if (!*any_out) {
          return false;
        }
      }
      else {
        return std::nullopt;
      }
      const bool eng_ok = params.menu_input_may_be(
                              "Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM)) ||
                          params.menu_input_may_be(
                              "Engine"_ustr, int(geometry::DeformableEngineMode::VBD_XPBD));
      return eng_ok && params.bool_input_may_be("Self Collision"_ustr, true);
    };
    col.add_input<decl::Bool>("Self Collision"_ustr)
        .default_value(true)
        .panel_toggle()
        .description(
            "Enable GPU Point-Triangle and Edge-Edge self-collision and cross-body coupling");
    col.add_input<decl::Int>("Collision Passes"_ustr)
        .default_value(4)
        .min(0)
        .max(100)
        .usage_by_panel_toggle()
        .usage_inference(xpbd_self_col_usage)
        .description("Self-collision passes interleaved inside the solver loop");
    col.add_input<decl::Int>("Post Collision Passes"_ustr)
        .default_value(2)
        .min(0)
        .max(50)
        .usage_by_panel_toggle()
        .usage_inference(xpbd_self_col_usage)
        .description("Post-solve self-collision polish passes preventing residual clipping");
    col.add_input<decl::Float>("Layer Shock"_ustr)
        .default_value(4.0f)
        .min(0.0f)
        .max(20.0f)
        .usage_by_panel_toggle()
        .usage_inference(xpbd_self_col_usage)
        .description(
            "Supported vertical mass shock propagation factor for multi-layer cloth stacking "
            "(Houdini layershock default: 4.0)");
    col.add_input<decl::Float>("Static Threshold"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(5.0f)
        .usage_by_menu("Engine"_ustr, xpbd_avbd_engines)
        .description("Global static Coulomb friction threshold (Houdini Vellum default: 0.5)");
    col.add_input<decl::Float>("Dynamic Scale"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .max(5.0f)
        .usage_by_menu("Engine"_ustr, xpbd_avbd_engines)
        .description("Global dynamic sliding friction scale (Houdini Vellum default: 0.1)");
    col.add_input<decl::Float>("Collision Margin"_ustr)
        .default_value(0.001f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Extra separation margin added to all contact pairs");
  }

  {
    auto &gnd = b.add_panel("Ground Plane"_ustr)
                    .default_closed(true)
                    .description("Infinite horizontal floor collision plane");
    gnd.add_input<decl::Bool>("Ground Plane"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable an infinite horizontal ground collision plane");
    gnd.add_input<decl::Float>("Ground Height"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_panel_toggle()
        .description("World Z elevation of the ground plane");
    gnd.add_input<decl::Float>("Ground Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(5.0f)
        .usage_by_panel_toggle()
        .description("Static friction coefficient of the ground plane");
  }
}

static vellum_world::VellumDomainStepResult step_vellum_domain_impl(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    Span<BundlePtr> effector_bundles,
    const vellum_world::VellumDomainStepOptions &opts,
    const Span<SharedColliderProxy> extra_colliders,
    const geometry::DeformableCouplingInputs *coupling_in,
    geometry::DeformableCouplingOutputs *coupling_out)
{
  float dt = std::max(opts.dt, 0.0f);
  geometry::DeformableSolverSettings settings = opts.settings;

  vellum_world::VellumWorldExtracted ext = vellum_world::extract_vellum_world(world_in.get());

  /* Consume one-shot Post-Solve Custom Effector edits carried from the previous step. */
  if (world_in) {
    const bke::GeometrySet post_geo = vellum_world::bundle_get_val<GeometrySet>(
        *world_in, "__post_custom_geo", GeometrySet());
    const bke::GeometrySet post_cons = vellum_world::bundle_get_val<GeometrySet>(
        *world_in, "__post_custom_cons", GeometrySet());
    if (!post_geo.is_empty() || !post_cons.is_empty()) {
      geometry::DeformablePropertyOverrideDesc po;
      po.enable = true;
      po.attr_geometry = post_geo;
      po.has_constraints_override = !post_cons.is_empty();
      po.constraints_geometry = post_cons;
      ext.property_overrides.append(std::move(po));
    }
  }

  /* Collect unified effectors from Effectors multi-input (including domain passthrough
   * spawners) and universal effectors embedded in world_in (excluding world_in's initial
   * VellumBody passthroughs so Frame-1 setup bundles never re-spawn). */
  multi_physics_world::UnifiedEffectors ueff;
  multi_physics_world::collect_unified_effectors(
      effector_bundles, multi_physics_world::MULTI_DOMAIN_VELLUM, ueff);
  if (world_in) {
    multi_physics_world::UnifiedEffectors ueff_world;
    multi_physics_world::collect_unified_effectors(
        Span<BundlePtr>(&world_in, 1), multi_physics_world::MULTI_DOMAIN_VELLUM, ueff_world);
    ueff.colliders.extend(ueff_world.colliders);
    ueff.forces.extend(ueff_world.forces);
    ueff.properties.extend(ueff_world.properties);
    ueff.custom_effectors.extend(ueff_world.custom_effectors);
  }

  /* Merge per-frame Simulation Zone Effectors (Forces, Animated Colliders, Constraints, Property
   * Overrides, Live Body Spawners, and passthrough Vellum bundles) into the extracted world. */
  Vector<geometry::DeformableBodyDesc> spawn_bodies;
  for (geometry::DeformableBodyDesc &sb : ext.live_bodies) {
    if (!sb.geometry.is_empty()) {
      spawn_bodies.append(std::move(sb));
    }
  }
  auto merge_vellum_bundle = [&](const Bundle *b) {
    if (b == nullptr) {
      return;
    }
    vellum_world::VellumWorldExtracted eff = vellum_world::extract_vellum_world(b);
    for (geometry::DeformableBodyDesc &sb : eff.bodies) {
      if (!sb.geometry.is_empty()) {
        spawn_bodies.append(std::move(sb));
      }
    }
    for (geometry::DeformableColliderDesc &col : eff.colliders) {
      if (col.previous_geometry.is_empty()) {
        if (const bke::GeometrySet *prev = ext.prev_colliders.lookup_ptr(col.collider_key)) {
          col.previous_geometry = *prev;
        }
      }
      bool replaced = false;
      for (geometry::DeformableColliderDesc &dst : ext.colliders) {
        if (!col.collider_key.empty() && dst.collider_key == col.collider_key) {
          dst = col;
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        ext.colliders.append(std::move(col));
      }
    }
    for (geometry::DeformableConstraintDesc &cd : eff.constraints) {
      bool replaced = false;
      for (geometry::DeformableConstraintDesc &dst : ext.constraints) {
        if (!cd.constraint_key.empty() && dst.constraint_key == cd.constraint_key) {
          dst = cd;
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        ext.constraints.append(std::move(cd));
      }
    }
    for (geometry::DeformableForceDesc &fd : eff.forces) {
      ext.forces.append(std::move(fd));
    }
    for (geometry::DeformablePropertyOverrideDesc &pd : eff.property_overrides) {
      ext.property_overrides.append(std::move(pd));
    }
  };
  for (const BundlePtr &eb : effector_bundles) {
    merge_vellum_bundle(eb.get());
  }
  for (const BundlePtr &pt : ueff.domain_passthrough_bundles) {
    merge_vellum_bundle(pt.get());
  }
  for (const multi_physics_world::PhysicsColliderData &pc : ueff.colliders) {
    if (!pc.enable || pc.geometry.is_empty()) {
      continue;
    }
    geometry::DeformableColliderDesc col;
    col.collider_key = pc.collider_key;
    col.enable = true;
    col.geometry = pc.geometry;
    if (const bke::GeometrySet *prev = ext.prev_colliders.lookup_ptr(col.collider_key)) {
      col.previous_geometry = *prev;
    }
    col.motion_mode = pc.motion_mode;
    col.friction_static = pc.friction;
    col.friction_dynamic = pc.friction * 0.5f;
    col.thickness = std::max(pc.thickness, 0.0f);
    col.double_sided = pc.double_sided;
    ext.colliders.append(std::move(col));
  }
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (!pf.enable || pf.mode >= 6) {
      continue;
    }
    geometry::DeformableForceDesc fd;
    fd.enable = true;
    fd.body_tag = pf.filter;
    if (pf.mode == 0) {
      fd.kind = geometry::DeformableForceKind::GravityWind;
      fd.gravity = pf.vector * pf.strength;
      fd.air_drag = 0.0f;
      fd.air_lift = 0.0f;
    }
    else if (pf.mode == 1) {
      fd.kind = geometry::DeformableForceKind::GravityWind;
      fd.gravity = float3(0.0f);
      fd.wind_velocity = pf.vector * pf.strength;
    }
    else if (pf.mode == 2) {
      fd.kind = geometry::DeformableForceKind::GravityWind;
      fd.gravity = float3(0.0f);
      fd.air_drag = pf.strength;
    }
    else if (pf.mode == 3) {
      fd.kind = geometry::DeformableForceKind::Turbulence;
      fd.turbulence_strength = pf.strength;
      fd.turbulence_scale = pf.frequency;
    }
    else if (pf.mode == 4) {
      fd.kind = geometry::DeformableForceKind::Vortex;
      fd.center = pf.position;
      fd.axis = math::length_squared(pf.vector) > 1.0e-8f ? math::normalize(pf.vector) :
                                                            float3(0.0f, 0.0f, 1.0f);
      fd.strength = pf.strength;
      fd.falloff_radius = pf.radius;
    }
    else {
      fd.kind = geometry::DeformableForceKind::Radial;
      fd.center = pf.position;
      fd.strength = pf.strength;
      fd.falloff_radius = pf.radius;
    }
    ext.forces.append(std::move(fd));
  }
  for (const multi_physics_world::PhysicsPropertyData &prop : ueff.properties) {
    if (!prop.enable) {
      continue;
    }
    if (prop.set_velocity_damping) {
      settings.global_damping = std::clamp(prop.velocity_damping, 0.0f, 1.0f);
    }
    if (prop.set_freeze && prop.freeze) {
      dt = 0.0f;
    }
    if (prop.set_gravity_scale) {
      for (geometry::DeformableForceDesc &fd : ext.forces) {
        if (fd.kind == geometry::DeformableForceKind::GravityWind) {
          fd.gravity *= prop.gravity_scale;
        }
      }
    }
    geometry::DeformablePropertyOverrideDesc po;
    po.enable = true;
    po.body_tag = prop.filter;
    po.set_friction = prop.set_friction;
    po.friction_static = prop.friction;
    po.friction_dynamic = prop.friction * 0.5f;
    po.set_rest_length_scale = prop.set_rest_length_scale;
    po.rest_length_scale = prop.rest_length_scale;
    po.set_stretch_stiffness = prop.set_stretch_stiffness;
    po.stretch_stiffness = prop.stretch_stiffness;
    po.set_bend_stiffness = prop.set_bend_stiffness;
    po.bend_stiffness = prop.bend_stiffness;
    po.set_overpressure = prop.set_overpressure;
    po.overpressure = prop.overpressure;
    po.set_damping = prop.set_vellum_damping;
    po.damping = prop.vellum_damping;
    po.set_tear_threshold = prop.set_tear_threshold;
    po.tear_threshold = prop.tear_threshold;
    if (po.set_friction || po.set_rest_length_scale || po.set_stretch_stiffness ||
        po.set_bend_stiffness || po.set_overpressure || po.set_damping || po.set_tear_threshold)
    {
      ext.property_overrides.append(std::move(po));
    }
  }

  /* Ingest coupled extra_colliders (e.g., RBD SharedColliderProxy) and build merged
   * collider_rbd_ids / collider_coms mapping for 2-way GPU/CPU wrench reduction. */
  const int base_collider_count = int(ext.colliders.size());
  Vector<int32_t> merged_col_rbd_ids;
  Vector<geometry::coupling::CouplingVec3> merged_col_coms;
  geometry::DeformableCouplingInputs merged_coupling_in;
  const geometry::DeformableCouplingInputs *effective_coupling_in = coupling_in;
  if (!extra_colliders.is_empty()) {
    if (coupling_in != nullptr) {
      merged_coupling_in = *coupling_in;
    }
    merged_col_rbd_ids.resize(base_collider_count, -1);
    merged_col_coms.resize(base_collider_count, geometry::coupling::CouplingVec3{});
    if (coupling_in != nullptr) {
      const int copy_n = std::min(base_collider_count, int(coupling_in->num_colliders));
      if (coupling_in->collider_rbd_ids != nullptr) {
        for (int i = 0; i < copy_n; ++i) {
          merged_col_rbd_ids[i] = coupling_in->collider_rbd_ids[i];
        }
      }
      if (coupling_in->collider_coms != nullptr) {
        for (int i = 0; i < copy_n; ++i) {
          merged_col_coms[i] = coupling_in->collider_coms[i];
        }
      }
    }
    for (const SharedColliderProxy &proxy : extra_colliders) {
      if (proxy.curr_geo.is_empty()) {
        continue;
      }
      geometry::DeformableColliderDesc col;
      col.collider_key = "coupled_rbd_" + proxy.key;
      col.enable = true;
      col.geometry = proxy.curr_geo;
      col.previous_geometry = proxy.prev_geo.is_empty() ? proxy.curr_geo : proxy.prev_geo;
      col.motion_mode = proxy.prev_geo.is_empty() ? 1 : 2;
      col.thickness = 0.004f;
      col.friction_static = 0.5f;
      col.friction_dynamic = 0.35f;
      col.double_sided = true;
      ext.colliders.append(std::move(col));
      merged_col_rbd_ids.append(proxy.rbd_body_id);
      merged_col_coms.append(
          geometry::coupling::CouplingVec3{proxy.com.x, proxy.com.y, proxy.com.z});
    }
    merged_coupling_in.collider_rbd_ids = merged_col_rbd_ids.data();
    merged_coupling_in.collider_coms = merged_col_coms.data();
    merged_coupling_in.num_colliders = int32_t(merged_col_rbd_ids.size());
    effective_coupling_in = &merged_coupling_in;
  }

  /* Default gravity if no Gravity & Wind force node is connected (Houdini default: -9.80665). */
  bool has_gravity_node = false;
  for (const geometry::DeformableForceDesc &fd : ext.forces) {
    if (fd.enable && fd.kind == geometry::DeformableForceKind::GravityWind &&
        fd.body_tag.empty() &&
        (math::length_squared(fd.wind_velocity) < 1.0e-8f ||
         math::length_squared(fd.gravity) > 1.0e-8f))
    {
      has_gravity_node = true;
      break;
    }
  }
  if (!has_gravity_node) {
    geometry::DeformableForceDesc default_g;
    default_g.enable = true;
    default_g.kind = geometry::DeformableForceKind::GravityWind;
    default_g.gravity = float3(0.0f, 0.0f, -9.80665f);
    default_g.air_drag = 0.0f;
    default_g.air_lift = 0.0f;
    ext.forces.append(default_g);
  }

  std::string world_token = ext.state.world_token;
  if (world_token.empty()) {
    const std::string obj_prefix = (params.self_object() != nullptr) ?
                                       std::string(params.self_object()->id.name) + "_" :
                                       std::string();
    world_token = obj_prefix + vellum_world::make_unique_vellum_key("vellum_world_", params);
  }

  const bool reset = opts.reset || !ext.state.present;
  const int next_step = reset ? 0 : (ext.state.step_index + 1);
  const float prev_time = reset ? 0.0f : ext.state.sim_time;

  bool has_pre_custom = false;
  bool has_post_custom = false;
  for (const multi_physics_world::PhysicsCustomEffectorData &ce : ueff.custom_effectors) {
    if (ce.enable && ce.type == 0 && ce.closure) {
      if (ce.stage == 0) {
        has_pre_custom = true;
      }
      else if (ce.stage == 1) {
        has_post_custom = true;
      }
    }
  }
  bool has_custom_field_force = false;
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (pf.enable && pf.mode == 6 && (pf.custom_field.is_field() || pf.custom_field.is_single())) {
      has_custom_field_force = true;
      break;
    }
  }

  if ((has_pre_custom || has_custom_field_force) && !reset && !ext.combined_geo.is_empty()) {
    bke::GeometrySet pre_geo = ext.combined_geo;
    bke::GeometrySet pre_cons = ext.constraints_geo;
    if (pre_cons.is_empty()) {
      pre_cons = geometry::build_deformable_constraints_geometry_for_world(world_token, false);
    }

    if (has_pre_custom) {
      multi_physics_world::evaluate_physics_custom_effectors(
          params, ueff.custom_effectors.as_span(), 0, pre_geo, &pre_cons, prev_time, dt);
    }

    if (has_custom_field_force) {
      auto apply_field_on_component = [&](GeometryComponent &comp, const int n) {
        if (n <= 0) {
          return;
        }
        const bke::GeometryFieldContext ctx{comp, bke::AttrDomain::Point};
        std::optional<bke::MutableAttributeAccessor> attrs_opt = comp.attributes_for_write();
        if (!attrs_opt.has_value()) {
          return;
        }
        bke::MutableAttributeAccessor attrs = *attrs_opt;
        bke::SpanAttributeWriter<float3> vel_w = attrs.lookup_or_add_for_write_span<float3>(
            "velocity", bke::AttrDomain::Point);
        const VArray<float> mass_va = *attrs.lookup_or_default<float>(
            "mass", bke::AttrDomain::Point, 1.0f);
        if (!vel_w) {
          return;
        }
        for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
          if (!pf.enable || pf.mode != 6 ||
              (!pf.custom_field.is_field() && !pf.custom_field.is_single()))
          {
            continue;
          }
          bke::SocketValueVariant fc = pf.custom_field;
          const fn::Field<float3> vec_field = fc.ensure_type<fn::Field<float3>>();
          Array<float3> vecs(n, float3(0.0f));
          Array<bool> sel(n, true);
          fn::FieldEvaluator eval{ctx, n};
          eval.add_with_destination(vec_field, vecs.as_mutable_span());
          if (pf.selection_field.is_field() || pf.selection_field.is_single()) {
            bke::SocketValueVariant sc = pf.selection_field;
            const fn::Field<bool> sel_field = sc.ensure_type<fn::Field<bool>>();
            eval.add_with_destination(sel_field, sel.as_mutable_span());
          }
          eval.evaluate();
          for (int i = 0; i < n; ++i) {
            if (!sel[i]) {
              continue;
            }
            const float3 fval = vecs[i] * pf.strength;
            if (pf.apply_mode == 0) {
              vel_w.span[i] += fval * dt;
            }
            else if (pf.apply_mode == 1) {
              const float m = std::max(mass_va[i], 1.0e-6f);
              vel_w.span[i] += (fval / m) * dt;
            }
            else if (pf.apply_mode == 2) {
              vel_w.span[i] = fval;
            }
            else {
              vel_w.span[i] = math::interpolate(
                  vel_w.span[i], fval, std::clamp(pf.blend_factor, 0.0f, 1.0f));
            }
          }
        }
        vel_w.finish();
      };
      if (pre_geo.has_mesh()) {
        if (const Mesh *m = pre_geo.get_mesh()) {
          const int n = m->verts_num;
          apply_field_on_component(pre_geo.get_component_for_write<bke::MeshComponent>(), n);
        }
      }
      if (pre_geo.has_curves()) {
        if (const Curves *c = pre_geo.get_curves()) {
          const int n = c->geometry.wrap().points_num();
          apply_field_on_component(pre_geo.get_component_for_write<bke::CurveComponent>(), n);
        }
      }
      if (pre_geo.has_pointcloud()) {
        if (const PointCloud *pc = pre_geo.get_pointcloud()) {
          const int n = pc->totpoint;
          apply_field_on_component(pre_geo.get_component_for_write<bke::PointCloudComponent>(), n);
        }
      }
    }

    geometry::DeformablePropertyOverrideDesc po;
    po.enable = true;
    po.attr_geometry = std::move(pre_geo);
    po.has_constraints_override = !pre_cons.is_empty();
    po.constraints_geometry = std::move(pre_cons);
    ext.property_overrides.append(std::move(po));
  }

  geometry::DeformableSimResult sim = geometry::step_deformable_world(
      world_token,
      next_step,
      prev_time,
      dt,
      reset,
      settings,
      ext.bodies,
      ext.constraints,
      ext.colliders,
      ext.forces,
      ext.property_overrides,
      spawn_bodies,
      effective_coupling_in,
      coupling_out);

  if (!sim.status_message.empty()) {
    params.error_message_add(NodeWarningType::Info, sim.status_message);
  }

  bool post_custom_applied = false;
  if (has_post_custom) {
    if (sim.constraints_geometry.is_empty()) {
      sim.constraints_geometry = geometry::build_deformable_constraints_geometry_for_world(
          world_token, false);
    }
    multi_physics_world::evaluate_physics_custom_effectors(params,
                                                           ueff.custom_effectors.as_span(),
                                                           1,
                                                           sim.combined_geometry,
                                                           &sim.constraints_geometry,
                                                           prev_time + dt,
                                                           dt);
    post_custom_applied = true;
  }

  /* Store only persistent simulation state at the top level of World output so live per-frame
   * nodes (Colliders, Forces, Properties, Constraints, Sources) joined inside a Simulation Zone
   * via Join Bundle never emit Duplicate keys warnings or get shadowed by stale Frame-1 keys.
   * Carry forward initial setup config under `vellum_carried_world` as fallback. */
  BundlePtr carried_ptr = Bundle::create();
  Bundle &carried = carried_ptr.ensure_mutable_inplace();
  if (world_in) {
    if (const std::optional<BundleKey> kcw = BundleKey::from_str(vellum_world::key_carried_world))
    {
      if (const std::optional<BundlePtr> prev_carried = world_in->lookup<BundlePtr>(*kcw)) {
        if (*prev_carried) {
          for (const auto &item : (*prev_carried)->items()) {
            carried.add_override(item.key, item.value);
          }
        }
      }
    }
    for (const auto &item : world_in->items()) {
      const StringRef k = item.key.ustr().ref();
      if (k == vellum_world::key_combined || k == vellum_world::key_cloth ||
          k == vellum_world::key_softbody || k == vellum_world::key_hair ||
          k == vellum_world::key_grains || k == vellum_world::key_constraints_geo ||
          k == vellum_world::key_state || k == vellum_world::key_prev_colliders ||
          k == vellum_world::key_carried_world)
      {
        continue;
      }
      /* On Frame 2+, top-level VellumBody entries were consumed as one-shot spawns; do not copy
       * them into vellum_carried_world where they would alter initial topology or re-spawn. */
      if (ext.state.present) {
        if (const std::optional<BundlePtr> nested = item.value.as<BundlePtr>()) {
          if (*nested && (*nested)->type() == std::optional<StringRef>("VellumBody")) {
            continue;
          }
        }
      }
      carried.add_override(item.key, item.value);
    }
  }
  carried.ensure_owns_direct_data();

  BundlePtr out_ptr = Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_combined, SOCK_GEOMETRY, sim.combined_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_cloth, SOCK_GEOMETRY, sim.cloth_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_softbody, SOCK_GEOMETRY, sim.softbody_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_hair, SOCK_GEOMETRY, sim.hair_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_grains, SOCK_GEOMETRY, sim.grains_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_constraints_geo, SOCK_GEOMETRY, sim.constraints_geometry);

  /* Store updated VellumState diagnostics inside World bundle. */
  BundlePtr state_ptr = Bundle::create();
  Bundle &st = state_ptr.ensure_mutable_inplace();
  vellum_world::bundle_set_type(st, "VellumState");
  vellum_world::bundle_set_val<int>(st, "Step Index", SOCK_INT, next_step);
  vellum_world::bundle_set_val<float>(st, "Sim Time", SOCK_FLOAT, prev_time + dt);
  vellum_world::bundle_set_val<std::string>(st, "World Token", SOCK_STRING, world_token);
  vellum_world::bundle_set_val<int>(st, "Total Particles", SOCK_INT, sim.stats.total_particles);
  vellum_world::bundle_set_val<int>(st, "Active Contacts", SOCK_INT, sim.stats.active_contacts);
  vellum_world::bundle_set_val<int>(st, "Torn Elements", SOCK_INT, sim.stats.torn_elements);
  vellum_world::bundle_set_val<float>(st, "Step MS", SOCK_FLOAT, sim.stats.step_ms);
  vellum_world::bundle_set_val<bool>(st, "Used CUDA", SOCK_BOOLEAN, sim.stats.used_cuda);
  vellum_world::bundle_set_val<bool>(st, "Used IPC", SOCK_BOOLEAN, false);
  st.ensure_owns_direct_data();
  vellum_world::bundle_set_nested(out, vellum_world::key_state, std::move(state_ptr));

  /* Save current native collider geometries as history for next frame (skip transient RBD proxies). */
  BundlePtr prev_col_ptr = Bundle::create();
  Bundle &prev_col = prev_col_ptr.ensure_mutable_inplace();
  for (int ci = 0; ci < base_collider_count; ++ci) {
    const geometry::DeformableColliderDesc &col = ext.colliders[ci];
    if (!col.collider_key.empty() && !col.geometry.is_empty()) {
      vellum_world::bundle_set_val<GeometrySet>(
          prev_col, col.collider_key, SOCK_GEOMETRY, col.geometry);
    }
  }
  prev_col.ensure_owns_direct_data();
  vellum_world::bundle_set_nested(out, vellum_world::key_prev_colliders, std::move(prev_col_ptr));
  vellum_world::bundle_set_nested(out, vellum_world::key_carried_world, std::move(carried_ptr));
  if (post_custom_applied) {
    vellum_world::bundle_set_val<GeometrySet>(
        out, "__post_custom_geo", SOCK_GEOMETRY, sim.combined_geometry);
    vellum_world::bundle_set_val<GeometrySet>(
        out, "__post_custom_cons", SOCK_GEOMETRY, sim.constraints_geometry);
  }

  out.ensure_owns_direct_data();

  vellum_world::VellumDomainStepResult result;
  result.world_out = std::move(out_ptr);
  result.combined_geo = sim.combined_geometry;
  result.step_ms = sim.stats.step_ms;
  return result;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);
  List<BundlePtr> eff_list = params.extract_input<List<BundlePtr>>("Effectors"_ustr);
  Vector<BundlePtr> effector_bundles;
  if (!eff_list.is_empty()) {
    for (const BundlePtr &eb : eff_list.ensure_span_for_write()) {
      if (eb) {
        effector_bundles.append(eb);
      }
    }
  }
  const float raw_dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  const float time_scale = std::max(params.extract_input<float>("Time Scale"_ustr), 0.0f);

  vellum_world::VellumDomainStepOptions opts;
  opts.dt = raw_dt * time_scale;
  opts.reset = false;
  geometry::DeformableSolverSettings &settings = opts.settings;
  settings.engine = geometry::DeformableEngineMode(
      params.extract_input<MenuValue>("Engine"_ustr).value);
  settings.device = geometry::DeformableDeviceMode::Auto;
  settings.substeps = std::max(params.extract_input<int>("Substeps"_ustr), 1);
  settings.iterations = std::max(params.extract_input<int>("Constraint Iterations"_ustr), 1);
  settings.nedo_iterations = std::clamp(params.extract_input<int>("NeDO Iterations"_ustr), 1, 64);
  settings.nedo_enable_dat = params.extract_input<bool>("Divide & Truncate (DAT)"_ustr);
  settings.nedo_query_radius = std::clamp(
      params.extract_input<float>("DAT Query Radius"_ustr), 0.004f, 0.2f);
  settings.nedo_weights_path = params.extract_input<std::string>("Weights Path"_ustr);
  settings.smoothing_iterations = std::max(
      params.extract_input<int>("Smoothing Iterations"_ustr), 0);
  settings.collision_passes = std::max(params.extract_input<int>("Collision Passes"_ustr), 0);
  settings.post_collision_passes = std::max(
      params.extract_input<int>("Post Collision Passes"_ustr), 0);
  settings.second_order_integration =
      (params.extract_input<MenuValue>("Integration"_ustr).value != 0);
  settings.warm_start_factor = std::clamp(
      params.extract_input<float>("Warm Start"_ustr), 0.0f, 1.0f);
  settings.global_damping = std::clamp(
      params.extract_input<float>("Velocity Damping"_ustr), 0.0f, 1.0f);
  settings.air_resistance = std::max(params.extract_input<float>("Air Resistance"_ustr), 0.0f);
  settings.max_acceleration = std::max(
      params.extract_input<float>("Max Acceleration"_ustr), 0.1f);
  settings.max_velocity = std::max(params.extract_input<float>("Max Velocity"_ustr), 0.1f);
  settings.enable_self_collision = params.extract_input<bool>("Self Collision"_ustr);
  settings.layer_shock = std::max(params.extract_input<float>("Layer Shock"_ustr), 0.0f);
  settings.static_threshold = std::max(params.extract_input<float>("Static Threshold"_ustr), 0.0f);
  settings.dynamic_scale = std::max(params.extract_input<float>("Dynamic Scale"_ustr), 0.0f);
  settings.collision_margin = std::max(
      params.extract_input<float>("Collision Margin"_ustr), 0.0f);
  settings.ground_plane = params.extract_input<bool>("Ground Plane"_ustr);
  settings.ground_height = params.extract_input<float>("Ground Height"_ustr);
  settings.ground_friction = std::max(params.extract_input<float>("Ground Friction"_ustr), 0.0f);

  if (multi_physics_world::is_world_output_deferred_to_multi_solver(params.node())) {
    if (world_in &&
        (world_in->type() == std::optional<StringRef>(multi_physics_world::world_bundle_type_name) ||
         multi_physics_world::has_canonical_multi_world_keys(*world_in)))
    {
      if (const std::optional<BundlePtr> sub = world_in->lookup_path<BundlePtr>(
              multi_physics_world::key_vellum))
      {
        world_in = *sub;
      }
      else {
        world_in = {};
      }
    }
    BundlePtr deferred = multi_physics_world::make_deferred_vellum_world(
        std::move(world_in),
        effector_bundles.is_empty() ? BundlePtr{} : effector_bundles[0],
        opts);
    if (!effector_bundles.is_empty()) {
      BundlePtr editable = deferred ? deferred->copy() : Bundle::create();
      for (const int ei : effector_bundles.index_range()) {
        if (effector_bundles[ei]) {
          multi_physics_world::bundle_set_nested(
              editable.ensure_mutable_inplace(),
              fmt::format("__deferred_effector_{}", ei),
              effector_bundles[ei]);
        }
      }
      deferred = std::move(editable);
    }
    params.set_output("World"_ustr, std::move(deferred));
    return;
  }

  vellum_world::VellumDomainStepResult res = step_vellum_domain_impl(
      params, std::move(world_in), effector_bundles.as_span(), opts, {}, nullptr, nullptr);
  params.set_output("World"_ustr, std::move(res.world_out));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeVellumSolver"_ustr);
  ntype.ui_name = "Vellum Solver";
  ntype.ui_description =
      "Real-time GPU/CPU Vellum solver (XPBD, AVBD, and Neural NeDO) for cloth, balloons, "
      "tetrahedral softbodies, hair, and granular grains with Simulation Zone Effectors";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_solver_cc

namespace blender::nodes::vellum_world {

VellumDomainStepResult step_vellum_domain(GeoNodeExecParams &params,
                                          BundlePtr world_in,
                                          BundlePtr effectors_in,
                                          const VellumDomainStepOptions &opts,
                                          const Span<SharedColliderProxy> extra_colliders,
                                          const geometry::DeformableCouplingInputs *coupling_in,
                                          geometry::DeformableCouplingOutputs *coupling_out)
{
  return node_geo_vellum_solver_cc::step_vellum_domain_impl(
      params,
      std::move(world_in),
      Span<BundlePtr>(&effectors_in, effectors_in ? 1 : 0),
      opts,
      extra_colliders,
      coupling_in,
      coupling_out);
}

}  // namespace blender::nodes::vellum_world
