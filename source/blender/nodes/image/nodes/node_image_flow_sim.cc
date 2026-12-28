/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process Flow Simulation Zone (Input + Output).
 *
 * Carries 2D Velocity and Dye across frames (with live Obstacle Mask & Obstacle Velocity) so
 * FlowBlock and NonDivergent compose cleanly inside the zone, with optional built-in GPU
 * semi-Lagrangian advection on the Output node.
 */

#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"

#include "DNA_node_types.h"

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "RNA_types.hh"
#include "NOD_menu_value.hh"

#include "BLT_translation.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "NOD_image_sim_zone.hh"
#include "NOD_socket_search_link.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_flow_sim_cc {

using namespace blender::compositor;
namespace sim_zone = blender::nodes::image_sim_zone;

enum class FlowAdvectMethod : int {
  MacCormack = 0,
  SemiLagrangian = 1,
  AdvectionReflection = 2,
};

static const EnumPropertyItem advect_method_items[] = {
    {int(FlowAdvectMethod::MacCormack),
     "MACCORMACK",
     0,
     N_("MacCormack"),
     N_("Second-order bicubic MacCormack advection for sharp vortices and volume preservation")},
    {int(FlowAdvectMethod::AdvectionReflection),
     "ADVECTION_REFLECTION",
     0,
     N_("Advection-Reflection"),
     N_("Second-order energy-preserving Advection-Reflection with bicubic interpolation for "
        "near-zero vorticity dissipation and crisp shear sheets")},
    {int(FlowAdvectMethod::SemiLagrangian),
     "SEMI_LAGRANGIAN",
     0,
     N_("Semi-Lagrangian"),
     N_("Unconditionally stable CFL-substepped RK2 bicubic semi-Lagrangian advection")},
    {0, nullptr, 0, nullptr, nullptr},
};

enum class FlowBoundaryMode : int {
  Open = 0,
  Closed = 1,
  Channel = 2,
};

static const EnumPropertyItem boundary_items[] = {
    {int(FlowBoundaryMode::Open),
     "OPEN",
     0,
     N_("Open"),
     N_("Open domain borders with zero pressure (Dirichlet p=0) allowing outflow")},
    {int(FlowBoundaryMode::Closed),
     "CLOSED",
     0,
     N_("Closed"),
     N_("Closed domain walls with zero normal velocity and Neumann pressure BC")},
    {int(FlowBoundaryMode::Channel),
     "CHANNEL",
     0,
     N_("Channel (Open X)"),
     N_("Wind-tunnel channel: open left/right inflow-outflow, closed top/bottom walls")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void declare_flow_zone_sockets(NodeDeclarationBuilder &b, const bool is_input_node)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  if (is_input_node) {
    b.add_output<decl::Float>("Delta Time"_ustr)
        .description("Time in seconds since the previous flow simulation frame");
  }

  PanelDeclarationBuilder &flow =
      b.add_panel("Flow"_ustr)
          .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
          .description("Advected color dye and 2D velocity fields carried between frames");

  flow.add_input<decl::Color>("Dye"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description(is_input_node ?
                       "Initial color / dye field on the start frame" :
                       "Updated color / dye field from inside the flow zone");
  flow.add_output<decl::Color>("Dye"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description(is_input_node ?
                       "Carried color / dye field entering the flow zone" :
                       "Advected color / dye field after this frame");

  flow.add_input<decl::Vector>("Velocity"_ustr)
      .default_value(float2(0.0f, 0.0f))
      .dimensions(2)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Dynamic)
      .description(is_input_node ?
                       "Initial 2D flow velocity field on the start frame" :
                       "Updated 2D flow velocity field from inside the flow zone");
  flow.add_output<decl::Vector>("Velocity"_ustr)
      .dimensions(2)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description(is_input_node ?
                       "Carried 2D flow velocity field entering the flow zone" :
                       "Projected and advected 2D flow velocity field after this frame");

  PanelDeclarationBuilder &obs = b.add_panel("Obstacles"_ustr)
                                     .description(
                                         "Solid obstacle masks and moving obstacle velocities "
                                         "evaluated live each frame");

  obs.add_input<decl::Float>("Obstacle Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic)
      .description("Solid obstacle mask (>0.5 blocks flow); evaluated live every frame");
  obs.add_output<decl::Float>("Obstacle Mask"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Solid obstacle mask pass-through");

  obs.add_input<decl::Vector>("Obstacle Velocity"_ustr)
      .default_value(float2(0.0f, 0.0f))
      .dimensions(2)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Dynamic)
      .description("Velocity of moving obstacles; evaluated live every frame");
  obs.add_output<decl::Vector>("Obstacle Velocity"_ustr)
      .dimensions(2)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Obstacle velocity pass-through");

  if (!is_input_node) {
    PanelDeclarationBuilder &adv = b.add_panel("Advection"_ustr)
                                       .description(
                                           "Semi-Lagrangian / MacCormack advection, substepping, "
                                           "and dissipation settings");
    adv.add_input<decl::Bool>("Advect"_ustr)
        .default_value(true)
        .structure_type(StructureType::Single)
        .description("Automatically advect Velocity and Dye each frame");
    adv.add_input<decl::Float>("Time Step"_ustr)
        .default_value(1.0f / 24.0f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Advection time step per frame");
    adv.add_input<decl::Int>("Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(8)
        .structure_type(StructureType::Single)
        .description("Number of simulation substeps per frame");
    adv.add_input<decl::Menu>("Method"_ustr)
        .default_value(FlowAdvectMethod::MacCormack)
        .static_items(advect_method_items)
        .structure_type(StructureType::Single)
        .description("Advection integration scheme");
    adv.add_input<decl::Float>("Velocity Dissipation"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Exponential velocity damping rate during advection");
    adv.add_input<decl::Float>("Dye Dissipation"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Exponential dye fade rate during advection");
    adv.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Kinematic momentum viscosity diffusing velocity shear layers (0 = inviscid)");

    PanelDeclarationBuilder &proj = b.add_panel("Projection"_ustr)
                                        .description(
                                            "Vorticity confinement and GPU Multigrid "
                                            "divergence-free pressure projection settings");
    proj.add_input<decl::Float>("Sim Scale"_ustr)
        .default_value(0.5f)
        .min(0.25f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .structure_type(StructureType::Single)
        .description("Velocity and pressure solver resolution scale relative to Dye (lower is "
                     "faster and produces silky vortex swirls while preserving full-resolution Dye)");
    proj.add_input<decl::Bool>("Project"_ustr)
        .default_value(true)
        .structure_type(StructureType::Single)
        .description("Enforce incompressible divergence-free velocity via GPU Multigrid");
    proj.add_input<decl::Float>("Vorticity"_ustr)
        .default_value(1.2f)
        .min(0.0f)
        .max(25.0f)
        .structure_type(StructureType::Single)
        .description("Vorticity confinement strength amplifying crisp swirling curl eddies "
                     "before divergence-free projection");
    proj.add_input<decl::Int>("Iterations"_ustr)
        .default_value(4)
        .min(1)
        .max(64)
        .structure_type(StructureType::Single)
        .description("Number of Multigrid-PCG iterations per projection step");
    proj.add_input<decl::Menu>("Boundary"_ustr)
        .default_value(FlowBoundaryMode::Open)
        .static_items(boundary_items)
        .structure_type(StructureType::Single)
        .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
        .description("Domain border boundary condition");
  }
}

class FlowSimInputOperation : public NodeOperation {
 public:
  FlowSimInputOperation(Context &context, const bNode &node) : NodeOperation(context, node) {}

  void execute() override
  {
    const int frame = this->context().get_frame_number();
    const uint session_uid = sim_zone::node_tree_session_uid(this->node());
    int32_t output_id = 0;
    if (this->node().storage != nullptr) {
      output_id = static_cast<const NodeImageSimZoneInput *>(this->node().storage)->output_node_id;
    }

    const bool at_start = sim_zone::begin_input_frame(*this, session_uid, output_id, frame);
    sim_zone::emit_stateful_input_socket(*this, session_uid, output_id, frame, at_start, "Dye");
    sim_zone::emit_stateful_input_socket(
        *this, session_uid, output_id, frame, at_start, "Velocity");

    /* Obstacles always read live external inputs each frame. */
    sim_zone::emit_external_input_socket(*this, "Obstacle Mask");
    sim_zone::emit_external_input_socket(*this, "Obstacle Velocity");
  }
};

class FlowSimOutputOperation : public NodeOperation {
 public:
  FlowSimOutputOperation(Context &context, const bNode &node) : NodeOperation(context, node) {}

  Domain compute_domain() override
  {
    const char *candidates[] = {"Dye", "Velocity", "Obstacle Mask", "Obstacle Velocity"};
    for (const char *name : candidates) {
      if (this->has_input(name)) {
        const Result &r = this->get_input(name);
        if (r.is_allocated() && !r.is_single_value()) {
          return r.domain();
        }
      }
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    const int frame = this->context().get_frame_number();
    const uint session_uid = sim_zone::node_tree_session_uid(this->node());
    const int32_t output_id = this->node().identifier;

    if (sim_zone::should_hold_solved_frame(session_uid,
                                           output_id,
                                           frame,
                                           this->context().get_scene(),
                                           this->context().get_compositing_domain().data_size))
    {
      if (!sim_zone::emit_cached_feedback_socket(*this, session_uid, output_id, "Dye") &&
          this->has_result("Dye") && this->get_result("Dye").should_compute())
      {
        sim_zone::allocate_zero_output(this->get_result("Dye"));
      }
      if (!sim_zone::emit_cached_feedback_socket(*this, session_uid, output_id, "Velocity") &&
          this->has_result("Velocity") && this->get_result("Velocity").should_compute())
      {
        sim_zone::allocate_zero_output(this->get_result("Velocity"));
      }
      sim_zone::emit_external_input_socket(*this, "Obstacle Mask");
      sim_zone::emit_external_input_socket(*this, "Obstacle Velocity");
      sim_zone::finish_output_frame(session_uid, output_id);
      return;
    }

    Result &in_dye = this->get_input("Dye");
    Result &in_vel = this->get_input("Velocity");
    Result &in_obs_mask = this->get_input("Obstacle Mask");
    Result &in_obs_vel = this->get_input("Obstacle Velocity");
    const bool do_advect = this->get_input("Advect").get_single_value_default<bool>();
    const float dt = math::max(this->get_input("Time Step").get_single_value_default<float>(),
                               0.0f);
    const int substeps =
        this->has_input("Substeps") ?
            math::clamp(this->get_input("Substeps").get_single_value_default<int>(), 1, 8) :
            1;
    const FlowAdvectMethod advect_method =
        this->has_input("Method") ?
            FlowAdvectMethod(
                this->get_input("Method").get_single_value_default<MenuValue>().value) :
            FlowAdvectMethod::MacCormack;
    const bool use_reflection = (advect_method == FlowAdvectMethod::AdvectionReflection);
    const bool use_maccormack = (advect_method == FlowAdvectMethod::MacCormack || use_reflection);
    const float vel_diss = math::max(
        this->get_input("Velocity Dissipation").get_single_value_default<float>(), 0.0f);
    const float dye_diss = math::max(
        this->get_input("Dye Dissipation").get_single_value_default<float>(), 0.0f);
    const float viscosity =
        this->has_input("Viscosity") ?
            math::max(this->get_input("Viscosity").get_single_value_default<float>(), 0.0f) :
            0.0f;
    const float sim_scale =
        this->has_input("Sim Scale") ?
            math::clamp(this->get_input("Sim Scale").get_single_value_default<float>(), 0.25f, 1.0f) :
            0.5f;
    const bool do_project = this->has_input("Project") ?
                                this->get_input("Project").get_single_value_default<bool>() :
                                true;
    const float vorticity =
        this->has_input("Vorticity") ?
            math::max(this->get_input("Vorticity").get_single_value_default<float>(), 0.0f) :
            1.2f;
    const int proj_iters =
        this->has_input("Iterations") ?
            math::clamp(this->get_input("Iterations").get_single_value_default<int>(), 1, 64) :
            4;
    const int boundary_mode =
        this->has_input("Boundary") ?
            this->get_input("Boundary").get_single_value_default<MenuValue>().value :
            int(FlowBoundaryMode::Open);

    const Domain domain = this->compute_domain();
    int2 sim_size(domain.data_size);
    if (domain.data_size.x >= 1 && domain.data_size.y >= 1 && sim_scale < 0.995f) {
      sim_size = int2(
          math::min(domain.data_size.x,
                    math::max(16, int(std::lround(float(domain.data_size.x) * sim_scale)))),
          math::min(domain.data_size.y,
                    math::max(16, int(std::lround(float(domain.data_size.y) * sim_scale)))));
    }
    const bool use_scaled_sim = (sim_size != domain.data_size);
    const Domain sim_domain(sim_size);
    const uint64_t mg_key = sim_zone::zone_mg_cache_key(session_uid, output_id);

    Result vel_ping = this->context().create_result(ResultType::Float2);
    Result vel_pong = this->context().create_result(ResultType::Float2);
    Result dye_ping = this->context().create_result(ResultType::Color);
    Result dye_pong = this->context().create_result(ResultType::Color);
    Result u_ping = this->context().create_result(ResultType::Float);
    Result u_pong = this->context().create_result(ResultType::Float);
    Result v_ping = this->context().create_result(ResultType::Float);
    Result v_pong = this->context().create_result(ResultType::Float);
    Result ar_half_u = this->context().create_result(ResultType::Float);
    Result ar_half_v = this->context().create_result(ResultType::Float);
    Result ar_mid_u = this->context().create_result(ResultType::Float);
    Result ar_mid_v = this->context().create_result(ResultType::Float);
    Result ar_refl_u = this->context().create_result(ResultType::Float);
    Result ar_refl_v = this->context().create_result(ResultType::Float);
    Result p_ping = this->context().create_result(ResultType::Float);
    Result p_pong = this->context().create_result(ResultType::Float);
    Result prev_u = this->context().create_result(ResultType::Float);
    Result prev_v = this->context().create_result(ResultType::Float);
    Result prev_vref = this->context().create_result(ResultType::Float2);
    Result prev_p = this->context().create_result(ResultType::Float);
    Result sim_vel_buf = this->context().create_result(ResultType::Float2);
    Result sim_obs_buf = this->context().create_result(ResultType::Float);
    Result sim_ovel_buf = this->context().create_result(ResultType::Float2);
    Result gpu_in_dye = this->context().create_result(ResultType::Color);
    Result gpu_in_vel = this->context().create_result(ResultType::Float2);
    Result gpu_in_obs = this->context().create_result(ResultType::Float);
    Result gpu_in_ovel = this->context().create_result(ResultType::Float2);
    Result sim_vcolloc = this->context().create_result(ResultType::Float2);
    Result vref_next = this->context().create_result(ResultType::Float2);

    vel_ping.set_reference_count(1);
    vel_pong.set_reference_count(1);
    dye_ping.set_reference_count(1);
    dye_pong.set_reference_count(1);
    u_ping.set_reference_count(1);
    u_pong.set_reference_count(1);
    v_ping.set_reference_count(1);
    v_pong.set_reference_count(1);
    ar_half_u.set_reference_count(1);
    ar_half_v.set_reference_count(1);
    ar_mid_u.set_reference_count(1);
    ar_mid_v.set_reference_count(1);
    ar_refl_u.set_reference_count(1);
    ar_refl_v.set_reference_count(1);
    p_ping.set_reference_count(1);
    p_pong.set_reference_count(1);
    prev_u.set_reference_count(1);
    prev_v.set_reference_count(1);
    prev_vref.set_reference_count(1);
    prev_p.set_reference_count(1);
    sim_vel_buf.set_reference_count(1);
    sim_obs_buf.set_reference_count(1);
    sim_ovel_buf.set_reference_count(1);
    gpu_in_dye.set_reference_count(1);
    gpu_in_vel.set_reference_count(1);
    gpu_in_obs.set_reference_count(1);
    gpu_in_ovel.set_reference_count(1);
    sim_vcolloc.set_reference_count(1);
    vref_next.set_reference_count(1);

    Result *final_vel = &in_vel;
    Result *final_dye = &in_dye;
    Result *final_u = nullptr;
    Result *final_v = nullptr;
    Result *final_p = nullptr;
    Result *final_vref = nullptr;

    auto next_slot = [](Result *cur, Result &ping, Result &pong) -> Result & {
      return (cur == &ping) ? pong : ping;
    };
    auto commit_slot = [](Result *&cur, Result &ping, Result &pong, Result &fresh) {
      if (cur == &ping || cur == &pong) {
        cur->release();
      }
      cur = &fresh;
    };

    const bool has_vel_motion = !in_vel.is_single_value() ||
                                math::length_squared(
                                    in_vel.get_single_value_default<float2>()) > 0.0f;
    const bool has_obstacle = !in_obs_mask.is_single_value() ||
                              in_obs_mask.get_single_value_default<float>() > 0.5f;
    const bool need_project = do_project && (has_vel_motion || has_obstacle);

    const int start_frame = sim_zone::scene_sim_start_frame(this->context().get_scene());
    const bool at_start = (frame <= start_frame);
    bool has_prev_mac = false;
    if (!at_start && output_id != 0 && sim_size.x >= 1 && sim_size.y >= 1) {
      if (const sim_zone::SimZoneCache *cache = sim_zone::lookup_cache_ptr(session_uid, output_id))
      {
        const sim_zone::SimFieldPayload *pu = cache->feedback.lookup_ptr("_mac_u");
        const sim_zone::SimFieldPayload *pv = cache->feedback.lookup_ptr("_mac_v");
        const sim_zone::SimFieldPayload *pr = cache->feedback.lookup_ptr("_mac_vref");
        const sim_zone::SimFieldPayload *pp = cache->feedback.lookup_ptr("_mac_p");
        const int2 sim_u_sz(sim_size.x + 1, sim_size.y);
        const int2 sim_v_sz(sim_size.x, sim_size.y + 1);
        if (pu && pv && pr && !pu->empty() && !pv->empty() && !pr->empty() &&
            sim_zone::load_payload(this->context(), *pu, prev_u) &&
            sim_zone::load_payload(this->context(), *pv, prev_v) &&
            sim_zone::load_payload(this->context(), *pr, prev_vref) &&
            prev_u.domain().data_size == sim_u_sz && prev_v.domain().data_size == sim_v_sz &&
            (prev_vref.is_single_value() || prev_vref.domain().data_size == sim_size))
        {
          has_prev_mac = true;
          if (do_project && pp && !pp->empty() &&
              sim_zone::load_payload(this->context(), *pp, prev_p) &&
              prev_p.domain().data_size == sim_size)
          {
            final_p = &prev_p;
          }
          else if (prev_p.is_allocated()) {
            prev_p.release();
          }
        }
        else {
          if (prev_u.is_allocated()) { prev_u.release(); }
          if (prev_v.is_allocated()) { prev_v.release(); }
          if (prev_vref.is_allocated()) { prev_vref.release(); }
          if (prev_p.is_allocated()) { prev_p.release(); }
        }
      }
    }

    bool mac_valid = false;
    bool gpu_done = false;

    if (domain.data_size.x >= 1 && domain.data_size.y >= 1 && this->context().use_gpu()) {
      auto ensure_gpu_input = [&](Result &src, Result &tmp) -> Result * {
        if (!src.is_allocated() || src.is_single_value() || src.is_stored_on_gpu()) {
          return &src;
        }
        if (src.cpu_data().data() != nullptr) {
          tmp = src.upload_to_gpu(true);
          if (tmp.is_allocated() && tmp.is_stored_on_gpu()) {
            return &tmp;
          }
        }
        return nullptr;
      };

      Result *gpu_dye_src = ensure_gpu_input(in_dye, gpu_in_dye);
      Result *gpu_vel_src = ensure_gpu_input(in_vel, gpu_in_vel);
      Result *gpu_obs_src = ensure_gpu_input(in_obs_mask, gpu_in_obs);
      Result *gpu_ovel_src = ensure_gpu_input(in_obs_vel, gpu_in_ovel);
      bool prep_ok = (gpu_dye_src != nullptr && gpu_vel_src != nullptr &&
                      gpu_obs_src != nullptr && gpu_ovel_src != nullptr);
      const Result *sim_vel_in = gpu_vel_src;
      const Result *sim_obs_in = gpu_obs_src;
      const Result *sim_ovel_in = gpu_ovel_src;
      if (prep_ok) {
        final_dye = gpu_dye_src;
        final_vel = gpu_vel_src;
      }
      if (prep_ok && use_scaled_sim) {
        if (!sim_zone::resample_field_gpu(
                this->context(), sim_domain, *gpu_vel_src, sim_vel_buf) ||
            !sim_zone::resample_field_gpu(
                this->context(), sim_domain, *gpu_obs_src, sim_obs_buf) ||
            !sim_zone::resample_field_gpu(
                this->context(), sim_domain, *gpu_ovel_src, sim_ovel_buf))
        {
          prep_ok = false;
        }
        else {
          sim_vel_in = &sim_vel_buf;
          sim_obs_in = &sim_obs_buf;
          sim_ovel_in = &sim_ovel_buf;
        }
      }

      if (prep_ok && do_advect && dt > 0.0f) {
        if (sim_zone::mac_from_collocated_gpu(this->context(),
                                              sim_domain,
                                              *sim_vel_in,
                                              has_prev_mac ? &prev_u : nullptr,
                                              has_prev_mac ? &prev_v : nullptr,
                                              has_prev_mac ? &prev_vref : nullptr,
                                              boundary_mode,
                                              u_ping,
                                              v_ping))
        {
          final_u = &u_ping;
          final_v = &v_ping;
          const float sub_dt = dt / float(substeps);
          bool all_ok = true;
          for (int s = 0; s < substeps; s++) {
            if (use_reflection && need_project) {
              /* 2nd-order Energy-Preserving Advection-Reflection (Zehnder et al., SIGGRAPH 2018):
               * 1. Half-step advect u_half = Advect(u^n, dt/2) (+ optional half-step vort/visc).
               * 2. Midpoint project u_mid = Project(u_half).
               * 3. Reflect u_refl = 2 * u_mid - u_half.
               * 4. Second half-step advect u* = Advect(u_refl, vel=u_mid, dt/2) (+ vort/visc).
               * 5. Final project u^{n+1} = Project(u*).
               * 6. Midpoint 2nd-order Dye advection with strictly divergence-free u_mid. */
              const float half_dt = 0.5f * sub_dt;
              if (ar_half_u.is_allocated()) { ar_half_u.release(); }
              if (ar_half_v.is_allocated()) { ar_half_v.release(); }
              if (ar_mid_u.is_allocated()) { ar_mid_u.release(); }
              if (ar_mid_v.is_allocated()) { ar_mid_v.release(); }
              if (ar_refl_u.is_allocated()) { ar_refl_u.release(); }
              if (ar_refl_v.is_allocated()) { ar_refl_v.release(); }

              if (!sim_zone::advect_velocity_mac_gpu(this->context(),
                                                     sim_domain,
                                                     *final_u,
                                                     *final_v,
                                                     half_dt,
                                                     vel_diss,
                                                     true,
                                                     boundary_mode,
                                                     ar_half_u,
                                                     ar_half_v,
                                                     sim_obs_in,
                                                     sim_ovel_in))
              {
                all_ok = false;
                break;
              }

              Result *half_u_cur = &ar_half_u;
              Result *half_v_cur = &ar_half_v;
              if (vorticity > 1e-5f) {
                Result &tmp_u = (half_u_cur == &ar_half_u) ? ar_refl_u : ar_half_u;
                Result &tmp_v = (half_v_cur == &ar_half_v) ? ar_refl_v : ar_half_v;
                if (tmp_u.is_allocated()) { tmp_u.release(); }
                if (tmp_v.is_allocated()) { tmp_v.release(); }
                if (sim_zone::apply_vorticity_mac_gpu(this->context(),
                                                      sim_domain,
                                                      *half_u_cur,
                                                      *half_v_cur,
                                                      vorticity,
                                                      half_dt,
                                                      boundary_mode,
                                                      sim_obs_in,
                                                      tmp_u,
                                                      tmp_v))
                {
                  half_u_cur->release();
                  half_v_cur->release();
                  half_u_cur = &tmp_u;
                  half_v_cur = &tmp_v;
                }
              }
              if (viscosity > 1e-6f) {
                Result &tmp_u = (half_u_cur == &ar_half_u) ? ar_refl_u : ar_half_u;
                Result &tmp_v = (half_v_cur == &ar_half_v) ? ar_refl_v : ar_half_v;
                if (tmp_u.is_allocated()) { tmp_u.release(); }
                if (tmp_v.is_allocated()) { tmp_v.release(); }
                if (sim_zone::apply_viscosity_mac_gpu(this->context(),
                                                      sim_domain,
                                                      *half_u_cur,
                                                      *half_v_cur,
                                                      viscosity,
                                                      half_dt,
                                                      boundary_mode,
                                                      sim_obs_in,
                                                      sim_ovel_in,
                                                      tmp_u,
                                                      tmp_v))
                {
                  half_u_cur->release();
                  half_v_cur->release();
                  half_u_cur = &tmp_u;
                  half_v_cur = &tmp_v;
                }
              }

              {
                Result &dst_p = next_slot(final_p, p_ping, p_pong);
                if (!sim_zone::project_velocity_mac_gpu(this->context(),
                                                        sim_domain,
                                                        *half_u_cur,
                                                        *half_v_cur,
                                                        nullptr,
                                                        sim_obs_in,
                                                        sim_ovel_in,
                                                        proj_iters,
                                                        boundary_mode,
                                                        ar_mid_u,
                                                        ar_mid_v,
                                                        0.0f,
                                                        0.5f,
                                                        final_p,
                                                        &dst_p,
                                                        mg_key,
                                                        s > 0))
                {
                  all_ok = false;
                  break;
                }
                if (dst_p.is_allocated()) {
                  commit_slot(final_p, p_ping, p_pong, dst_p);
                }
              }

              Result &refl_dst_u = (half_u_cur == &ar_half_u) ? ar_refl_u : ar_half_u;
              Result &refl_dst_v = (half_v_cur == &ar_half_v) ? ar_refl_v : ar_half_v;
              if (refl_dst_u.is_allocated()) { refl_dst_u.release(); }
              if (refl_dst_v.is_allocated()) { refl_dst_v.release(); }
              if (!sim_zone::reflect_velocity_mac_gpu(this->context(),
                                                      sim_domain,
                                                      ar_mid_u,
                                                      ar_mid_v,
                                                      *half_u_cur,
                                                      *half_v_cur,
                                                      boundary_mode,
                                                      sim_obs_in,
                                                      refl_dst_u,
                                                      refl_dst_v))
              {
                all_ok = false;
                break;
              }
              half_u_cur->release();
              half_v_cur->release();

              {
                Result &dst_u = next_slot(final_u, u_ping, u_pong);
                Result &dst_v = next_slot(final_v, v_ping, v_pong);
                if (!sim_zone::advect_velocity_mac_gpu(this->context(),
                                                       sim_domain,
                                                       refl_dst_u,
                                                       refl_dst_v,
                                                       half_dt,
                                                       vel_diss,
                                                       true,
                                                       boundary_mode,
                                                       dst_u,
                                                       dst_v,
                                                       sim_obs_in,
                                                       sim_ovel_in,
                                                       &ar_mid_u,
                                                       &ar_mid_v))
                {
                  all_ok = false;
                  break;
                }
                commit_slot(final_u, u_ping, u_pong, dst_u);
                commit_slot(final_v, v_ping, v_pong, dst_v);
              }
              refl_dst_u.release();
              refl_dst_v.release();

              if (vorticity > 1e-5f) {
                Result &dst_u = next_slot(final_u, u_ping, u_pong);
                Result &dst_v = next_slot(final_v, v_ping, v_pong);
                if (sim_zone::apply_vorticity_mac_gpu(this->context(),
                                                      sim_domain,
                                                      *final_u,
                                                      *final_v,
                                                      vorticity,
                                                      half_dt,
                                                      boundary_mode,
                                                      sim_obs_in,
                                                      dst_u,
                                                      dst_v))
                {
                  commit_slot(final_u, u_ping, u_pong, dst_u);
                  commit_slot(final_v, v_ping, v_pong, dst_v);
                }
              }
              if (viscosity > 1e-6f) {
                Result &dst_u = next_slot(final_u, u_ping, u_pong);
                Result &dst_v = next_slot(final_v, v_ping, v_pong);
                if (sim_zone::apply_viscosity_mac_gpu(this->context(),
                                                      sim_domain,
                                                      *final_u,
                                                      *final_v,
                                                      viscosity,
                                                      half_dt,
                                                      boundary_mode,
                                                      sim_obs_in,
                                                      sim_ovel_in,
                                                      dst_u,
                                                      dst_v))
                {
                  commit_slot(final_u, u_ping, u_pong, dst_u);
                  commit_slot(final_v, v_ping, v_pong, dst_v);
                }
              }

              {
                Result &dst_u = next_slot(final_u, u_ping, u_pong);
                Result &dst_v = next_slot(final_v, v_ping, v_pong);
                Result &dst_p = next_slot(final_p, p_ping, p_pong);
                if (!sim_zone::project_velocity_mac_gpu(this->context(),
                                                        sim_domain,
                                                        *final_u,
                                                        *final_v,
                                                        nullptr,
                                                        sim_obs_in,
                                                        sim_ovel_in,
                                                        proj_iters,
                                                        boundary_mode,
                                                        dst_u,
                                                        dst_v,
                                                        0.0f,
                                                        0.5f,
                                                        final_p,
                                                        &dst_p,
                                                        mg_key,
                                                        true))
                {
                  all_ok = false;
                  break;
                }
                commit_slot(final_u, u_ping, u_pong, dst_u);
                commit_slot(final_v, v_ping, v_pong, dst_v);
                if (dst_p.is_allocated()) {
                  commit_slot(final_p, p_ping, p_pong, dst_p);
                }
              }

              {
                Result &dst_d = next_slot(final_dye, dye_ping, dye_pong);
                if (!sim_zone::advect_field_mac_gpu(this->context(),
                                                    domain,
                                                    *final_dye,
                                                    ar_mid_u,
                                                    ar_mid_v,
                                                    sub_dt,
                                                    dye_diss,
                                                    true,
                                                    dst_d,
                                                    boundary_mode,
                                                    gpu_obs_src))
                {
                  all_ok = false;
                  break;
                }
                commit_slot(final_dye, dye_ping, dye_pong, dst_d);
              }
              ar_mid_u.release();
              ar_mid_v.release();
              continue;
            }

            /* Exact Divergence-Free Helmholtz-Hodge step order (1 MG-PCG projection per substep):
             * 1. Self-advect staggered MAC velocity (TVD MacCormack / RK2). */
            {
              Result &dst_u = next_slot(final_u, u_ping, u_pong);
              Result &dst_v = next_slot(final_v, v_ping, v_pong);
              if (!sim_zone::advect_velocity_mac_gpu(this->context(),
                                                     sim_domain,
                                                     *final_u,
                                                     *final_v,
                                                     sub_dt,
                                                     vel_diss,
                                                     use_maccormack,
                                                     boundary_mode,
                                                     dst_u,
                                                     dst_v,
                                                     sim_obs_in,
                                                     sim_ovel_in))
              {
                all_ok = false;
                break;
              }
              commit_slot(final_u, u_ping, u_pong, dst_u);
              commit_slot(final_v, v_ping, v_pong, dst_v);
            }

            /* 2. Vorticity confinement. */
            if (vorticity > 1e-5f) {
              Result &dst_u = next_slot(final_u, u_ping, u_pong);
              Result &dst_v = next_slot(final_v, v_ping, v_pong);
              if (sim_zone::apply_vorticity_mac_gpu(this->context(),
                                                    sim_domain,
                                                    *final_u,
                                                    *final_v,
                                                    vorticity,
                                                    sub_dt,
                                                    boundary_mode,
                                                    sim_obs_in,
                                                    dst_u,
                                                    dst_v))
              {
                commit_slot(final_u, u_ping, u_pong, dst_u);
                commit_slot(final_v, v_ping, v_pong, dst_v);
              }
            }

            /* 3. Viscous momentum diffusion when Viscosity > 0. */
            if (viscosity > 1e-6f) {
              Result &dst_u = next_slot(final_u, u_ping, u_pong);
              Result &dst_v = next_slot(final_v, v_ping, v_pong);
              if (sim_zone::apply_viscosity_mac_gpu(this->context(),
                                                    sim_domain,
                                                    *final_u,
                                                    *final_v,
                                                    viscosity,
                                                    sub_dt,
                                                    boundary_mode,
                                                    sim_obs_in,
                                                    sim_ovel_in,
                                                    dst_u,
                                                    dst_v))
              {
                commit_slot(final_u, u_ping, u_pong, dst_u);
                commit_slot(final_v, v_ping, v_pong, dst_v);
              }
            }

            /* 4. Single warm-started FP32 SPD MG-PCG projection: leaves BOTH the velocity
             *    advecting Dye AND the output Velocity strictly divergence-free! */
            if (need_project) {
              Result &dst_u = next_slot(final_u, u_ping, u_pong);
              Result &dst_v = next_slot(final_v, v_ping, v_pong);
              Result &dst_p = next_slot(final_p, p_ping, p_pong);
              if (!sim_zone::project_velocity_mac_gpu(this->context(),
                                                      sim_domain,
                                                      *final_u,
                                                      *final_v,
                                                      nullptr,
                                                      sim_obs_in,
                                                      sim_ovel_in,
                                                      proj_iters,
                                                      boundary_mode,
                                                      dst_u,
                                                      dst_v,
                                                      0.0f,
                                                      0.5f,
                                                      final_p,
                                                      &dst_p,
                                                      mg_key,
                                                      s > 0))
              {
                all_ok = false;
                break;
              }
              commit_slot(final_u, u_ping, u_pong, dst_u);
              commit_slot(final_v, v_ping, v_pong, dst_v);
              if (dst_p.is_allocated()) {
                commit_slot(final_p, p_ping, p_pong, dst_p);
              }
            }

            /* 5. Advect full-resolution Dye with the strictly divergence-free projected velocity. */
            {
              Result &dst_d = next_slot(final_dye, dye_ping, dye_pong);
              if (!sim_zone::advect_field_mac_gpu(this->context(),
                                                  domain,
                                                  *final_dye,
                                                  *final_u,
                                                  *final_v,
                                                  sub_dt,
                                                  dye_diss,
                                                  use_maccormack,
                                                  dst_d,
                                                  boundary_mode,
                                                  gpu_obs_src))
              {
                all_ok = false;
                break;
              }
              commit_slot(final_dye, dye_ping, dye_pong, dst_d);
            }
          }

          if (all_ok) {
            if (use_scaled_sim) {
              if (sim_zone::mac_to_collocated_gpu(
                      this->context(), sim_domain, *final_u, *final_v, sim_vcolloc))
              {
                Result &dst_cv = next_slot(final_vel, vel_ping, vel_pong);
                if (sim_zone::resample_field_gpu(this->context(), domain, sim_vcolloc, dst_cv)) {
                  commit_slot(final_vel, vel_ping, vel_pong, dst_cv);
                  if (sim_zone::resample_field_gpu(
                          this->context(), sim_domain, *final_vel, vref_next))
                  {
                    final_vref = &vref_next;
                  }
                  else {
                    final_vref = &sim_vcolloc;
                  }
                  gpu_done = true;
                  mac_valid = true;
                }
              }
            }
            else {
              Result &dst_cv = next_slot(final_vel, vel_ping, vel_pong);
              if (sim_zone::mac_to_collocated_gpu(
                      this->context(), domain, *final_u, *final_v, dst_cv))
              {
                commit_slot(final_vel, vel_ping, vel_pong, dst_cv);
                final_vref = final_vel;
                gpu_done = true;
                mac_valid = true;
              }
            }
          }
        }
      }
      else if (prep_ok && need_project) {
        if (use_scaled_sim) {
          if (sim_zone::project_velocity_multigrid_gpu(this->context(),
                                                       sim_domain,
                                                       *sim_vel_in,
                                                       nullptr,
                                                       sim_obs_in,
                                                       sim_ovel_in,
                                                       proj_iters,
                                                       boundary_mode,
                                                       sim_vcolloc,
                                                       nullptr,
                                                       nullptr,
                                                       0.0f,
                                                       0.5f,
                                                       mg_key))
          {
            Result &dst_v = next_slot(final_vel, vel_ping, vel_pong);
            if (sim_zone::resample_field_gpu(this->context(), domain, sim_vcolloc, dst_v)) {
              commit_slot(final_vel, vel_ping, vel_pong, dst_v);
              gpu_done = true;
            }
          }
        }
        else {
          Result &dst_v = next_slot(final_vel, vel_ping, vel_pong);
          if (sim_zone::project_velocity_multigrid_gpu(this->context(),
                                                       domain,
                                                       *final_vel,
                                                       nullptr,
                                                       gpu_obs_src,
                                                       gpu_ovel_src,
                                                       proj_iters,
                                                       boundary_mode,
                                                       dst_v,
                                                       nullptr,
                                                       nullptr,
                                                       0.0f,
                                                       0.5f,
                                                       mg_key))
          {
            commit_slot(final_vel, vel_ping, vel_pong, dst_v);
            gpu_done = true;
          }
        }
      }
      else if (prep_ok) {
        gpu_done = true;
      }
    }

    if (!gpu_done && domain.data_size.x >= 1 && domain.data_size.y >= 1) {
      if (vel_ping.is_allocated()) { vel_ping.release(); }
      if (vel_pong.is_allocated()) { vel_pong.release(); }
      if (dye_ping.is_allocated()) { dye_ping.release(); }
      if (dye_pong.is_allocated()) { dye_pong.release(); }
      if (u_ping.is_allocated()) { u_ping.release(); }
      if (u_pong.is_allocated()) { u_pong.release(); }
      if (v_ping.is_allocated()) { v_ping.release(); }
      if (v_pong.is_allocated()) { v_pong.release(); }
      if (p_ping.is_allocated()) { p_ping.release(); }
      if (p_pong.is_allocated()) { p_pong.release(); }
      if (sim_vel_buf.is_allocated()) { sim_vel_buf.release(); }
      if (sim_obs_buf.is_allocated()) { sim_obs_buf.release(); }
      if (sim_ovel_buf.is_allocated()) { sim_ovel_buf.release(); }
      if (gpu_in_dye.is_allocated()) { gpu_in_dye.release(); }
      if (gpu_in_vel.is_allocated()) { gpu_in_vel.release(); }
      if (gpu_in_obs.is_allocated()) { gpu_in_obs.release(); }
      if (gpu_in_ovel.is_allocated()) { gpu_in_ovel.release(); }
      if (sim_vcolloc.is_allocated()) { sim_vcolloc.release(); }
      if (vref_next.is_allocated()) { vref_next.release(); }
      final_vel = &in_vel;
      final_dye = &in_dye;
      final_u = nullptr;
      final_v = nullptr;
      final_p = prev_p.is_allocated() ? &prev_p : nullptr;
      final_vref = nullptr;

      const Result *sim_vel_in = &in_vel;
      const Result *sim_obs_in = &in_obs_mask;
      const Result *sim_ovel_in = &in_obs_vel;
      if (use_scaled_sim) {
        sim_zone::resample_field_cpu(this->context(), sim_domain, in_vel, sim_vel_buf);
        sim_zone::resample_field_cpu(this->context(), sim_domain, in_obs_mask, sim_obs_buf);
        sim_zone::resample_field_cpu(this->context(), sim_domain, in_obs_vel, sim_ovel_buf);
        sim_vel_in = &sim_vel_buf;
        sim_obs_in = &sim_obs_buf;
        sim_ovel_in = &sim_ovel_buf;
      }

      if (do_advect && dt > 0.0f) {
        sim_zone::mac_from_collocated_cpu(this->context(),
                                          sim_domain,
                                          *sim_vel_in,
                                          has_prev_mac ? &prev_u : nullptr,
                                          has_prev_mac ? &prev_v : nullptr,
                                          has_prev_mac ? &prev_vref : nullptr,
                                          boundary_mode,
                                          u_ping,
                                          v_ping);
        final_u = &u_ping;
        final_v = &v_ping;
        const float sub_dt = dt / float(substeps);
        for (int s = 0; s < substeps; s++) {
          {
            Result &dst_u = next_slot(final_u, u_ping, u_pong);
            Result &dst_v = next_slot(final_v, v_ping, v_pong);
            sim_zone::advect_velocity_mac_cpu(this->context(),
                                              sim_domain,
                                              *final_u,
                                              *final_v,
                                              sub_dt,
                                              vel_diss,
                                              use_maccormack,
                                              boundary_mode,
                                              dst_u,
                                              dst_v);
            commit_slot(final_u, u_ping, u_pong, dst_u);
            commit_slot(final_v, v_ping, v_pong, dst_v);
          }

          if (vorticity > 1e-5f) {
            Result &dst_u = next_slot(final_u, u_ping, u_pong);
            Result &dst_v = next_slot(final_v, v_ping, v_pong);
            sim_zone::apply_vorticity_mac_cpu(this->context(),
                                              sim_domain,
                                              *final_u,
                                              *final_v,
                                              vorticity,
                                              sub_dt,
                                              boundary_mode,
                                              sim_obs_in,
                                              dst_u,
                                              dst_v);
            commit_slot(final_u, u_ping, u_pong, dst_u);
            commit_slot(final_v, v_ping, v_pong, dst_v);
          }

          if (viscosity > 1e-6f) {
            Result &dst_u = next_slot(final_u, u_ping, u_pong);
            Result &dst_v = next_slot(final_v, v_ping, v_pong);
            sim_zone::apply_viscosity_mac_cpu(this->context(),
                                              sim_domain,
                                              *final_u,
                                              *final_v,
                                              viscosity,
                                              sub_dt,
                                              boundary_mode,
                                              sim_obs_in,
                                              sim_ovel_in,
                                              dst_u,
                                              dst_v);
            commit_slot(final_u, u_ping, u_pong, dst_u);
            commit_slot(final_v, v_ping, v_pong, dst_v);
          }

          if (need_project) {
            Result &dst_u = next_slot(final_u, u_ping, u_pong);
            Result &dst_v = next_slot(final_v, v_ping, v_pong);
            Result &dst_p = next_slot(final_p, p_ping, p_pong);
            sim_zone::project_velocity_mac_cpu(this->context(),
                                               sim_domain,
                                               *final_u,
                                               *final_v,
                                               nullptr,
                                               sim_obs_in,
                                               sim_ovel_in,
                                               proj_iters,
                                               boundary_mode,
                                               dst_u,
                                               dst_v,
                                               0.0f,
                                               0.5f,
                                               final_p,
                                               &dst_p);
            commit_slot(final_u, u_ping, u_pong, dst_u);
            commit_slot(final_v, v_ping, v_pong, dst_v);
            if (dst_p.is_allocated()) {
              commit_slot(final_p, p_ping, p_pong, dst_p);
            }
          }

          {
            Result &dst_d = next_slot(final_dye, dye_ping, dye_pong);
            sim_zone::advect_field_mac_cpu(this->context(),
                                           domain,
                                           *final_dye,
                                           *final_u,
                                           *final_v,
                                           sub_dt,
                                           dye_diss,
                                           use_maccormack,
                                           dst_d,
                                           boundary_mode);
            commit_slot(final_dye, dye_ping, dye_pong, dst_d);
          }
        }

        if (use_scaled_sim) {
          sim_zone::mac_to_collocated_cpu(
              this->context(), sim_domain, *final_u, *final_v, sim_vcolloc);
          Result &dst_cv = next_slot(final_vel, vel_ping, vel_pong);
          sim_zone::resample_field_cpu(this->context(), domain, sim_vcolloc, dst_cv);
          commit_slot(final_vel, vel_ping, vel_pong, dst_cv);
          sim_zone::resample_field_cpu(this->context(), sim_domain, *final_vel, vref_next);
          final_vref = &vref_next;
        }
        else {
          Result &dst_cv = next_slot(final_vel, vel_ping, vel_pong);
          sim_zone::mac_to_collocated_cpu(this->context(), domain, *final_u, *final_v, dst_cv);
          commit_slot(final_vel, vel_ping, vel_pong, dst_cv);
          final_vref = final_vel;
        }
        mac_valid = true;
      }
      else if (need_project) {
        if (use_scaled_sim) {
          sim_zone::project_velocity_multigrid_cpu(this->context(),
                                                   sim_domain,
                                                   *sim_vel_in,
                                                   nullptr,
                                                   sim_obs_in,
                                                   sim_ovel_in,
                                                   proj_iters,
                                                   boundary_mode,
                                                   sim_vcolloc);
          Result &dst_v = next_slot(final_vel, vel_ping, vel_pong);
          sim_zone::resample_field_cpu(this->context(), domain, sim_vcolloc, dst_v);
          commit_slot(final_vel, vel_ping, vel_pong, dst_v);
        }
        else {
          Result &dst_v = next_slot(final_vel, vel_ping, vel_pong);
          sim_zone::project_velocity_multigrid_cpu(this->context(),
                                                   domain,
                                                   *final_vel,
                                                   nullptr,
                                                   &in_obs_mask,
                                                   &in_obs_vel,
                                                   proj_iters,
                                                   boundary_mode,
                                                   dst_v);
          commit_slot(final_vel, vel_ping, vel_pong, dst_v);
        }
      }
    }

    sim_zone::store_feedback_field(
        this->context(), session_uid, output_id, frame, "Dye", *final_dye);
    sim_zone::store_feedback_field(
        this->context(), session_uid, output_id, frame, "Velocity", *final_vel);
    if (mac_valid && final_u != nullptr && final_v != nullptr && final_vref != nullptr) {
      sim_zone::store_feedback_field(
          this->context(), session_uid, output_id, frame, "_mac_u", *final_u);
      sim_zone::store_feedback_field(
          this->context(), session_uid, output_id, frame, "_mac_v", *final_v);
      sim_zone::store_feedback_field(
          this->context(), session_uid, output_id, frame, "_mac_vref", *final_vref);
      if (final_p != nullptr && final_p->is_allocated()) {
        sim_zone::store_feedback_field(
            this->context(), session_uid, output_id, frame, "_mac_p", *final_p);
      }
      else if (output_id != 0) {
        if (sim_zone::SimZoneCache *cache = sim_zone::lookup_cache_ptr(session_uid, output_id)) {
          cache->feedback.remove("_mac_p");
        }
      }
    }
    else if (output_id != 0) {
      if (sim_zone::SimZoneCache *cache = sim_zone::lookup_cache_ptr(session_uid, output_id)) {
        cache->feedback.remove("_mac_u");
        cache->feedback.remove("_mac_v");
        cache->feedback.remove("_mac_vref");
        cache->feedback.remove("_mac_p");
      }
    }

    auto share_output = [&](Result &dst, const Result &src) {
      if (src.is_allocated() && !src.is_single_value() && !src.is_stored_on_gpu() &&
          this->context().use_gpu())
      {
        Result up = src.upload_to_gpu(false);
        dst.share_data(up);
        up.release();
      }
      else {
        dst.share_data(src);
      }
    };

    if (this->has_result("Dye")) {
      Result &out_dye = this->get_result("Dye");
      if (out_dye.should_compute()) {
        if (final_dye->is_allocated() || final_dye->is_single_value()) {
          share_output(out_dye, *final_dye);
        }
        else {
          sim_zone::allocate_zero_output(out_dye);
        }
      }
    }
    if (this->has_result("Velocity")) {
      Result &out_vel = this->get_result("Velocity");
      if (out_vel.should_compute()) {
        if (final_vel->is_allocated() || final_vel->is_single_value()) {
          share_output(out_vel, *final_vel);
        }
        else {
          sim_zone::allocate_zero_output(out_vel);
        }
      }
    }

    sim_zone::emit_external_input_socket(*this, "Obstacle Mask");
    sim_zone::emit_external_input_socket(*this, "Obstacle Velocity");

    if (vel_ping.is_allocated()) { vel_ping.release(); }
    if (vel_pong.is_allocated()) { vel_pong.release(); }
    if (dye_ping.is_allocated()) { dye_ping.release(); }
    if (dye_pong.is_allocated()) { dye_pong.release(); }
    if (u_ping.is_allocated()) { u_ping.release(); }
    if (u_pong.is_allocated()) { u_pong.release(); }
    if (v_ping.is_allocated()) { v_ping.release(); }
    if (v_pong.is_allocated()) { v_pong.release(); }
    if (ar_half_u.is_allocated()) { ar_half_u.release(); }
    if (ar_half_v.is_allocated()) { ar_half_v.release(); }
    if (ar_mid_u.is_allocated()) { ar_mid_u.release(); }
    if (ar_mid_v.is_allocated()) { ar_mid_v.release(); }
    if (ar_refl_u.is_allocated()) { ar_refl_u.release(); }
    if (ar_refl_v.is_allocated()) { ar_refl_v.release(); }
    if (p_ping.is_allocated()) { p_ping.release(); }
    if (p_pong.is_allocated()) { p_pong.release(); }
    if (prev_u.is_allocated()) { prev_u.release(); }
    if (prev_v.is_allocated()) { prev_v.release(); }
    if (prev_vref.is_allocated()) { prev_vref.release(); }
    if (prev_p.is_allocated()) { prev_p.release(); }
    if (sim_vel_buf.is_allocated()) { sim_vel_buf.release(); }
    if (sim_obs_buf.is_allocated()) { sim_obs_buf.release(); }
    if (sim_ovel_buf.is_allocated()) { sim_ovel_buf.release(); }
    if (gpu_in_dye.is_allocated()) { gpu_in_dye.release(); }
    if (gpu_in_vel.is_allocated()) { gpu_in_vel.release(); }
    if (gpu_in_obs.is_allocated()) { gpu_in_obs.release(); }
    if (gpu_in_ovel.is_allocated()) { gpu_in_ovel.release(); }
    if (sim_vcolloc.is_allocated()) { sim_vcolloc.release(); }
    if (vref_next.is_allocated()) { vref_next.release(); }

    sim_zone::finish_output_frame(session_uid, output_id);
  }
};

static void node_label(const bNodeTree * /*ntree*/, const bNode * /*node*/, MutableCStr label)
{
  STRNCPY_UTF8(label, CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Flow"));
}

static void draw_flow_buttons_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA * /*ptr*/)
{
  layout.op("node.flow_sim_reset", IFACE_("Reset Simulation"), ICON_FILE_REFRESH);
}

static bool flow_sim_reset_poll(bContext *C)
{
  return sim_zone::reset_active_zone_poll(
      C, "ImageNodeFlowSimInput"_ustr, "ImageNodeFlowSimOutput"_ustr);
}

static wmOperatorStatus flow_sim_reset_exec(bContext *C, wmOperator *op)
{
  return sim_zone::reset_active_zone_exec(C,
                                          op,
                                          "ImageNodeFlowSimInput"_ustr,
                                          "ImageNodeFlowSimOutput"_ustr,
                                          CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Flow"));
}

static void NODE_OT_flow_sim_reset(wmOperatorType *ot)
{
  ot->name = "Reset Flow Simulation";
  ot->idname = "NODE_OT_flow_sim_reset";
  ot->description =
      "Clear cached GPU state for the active Flow Simulation zone and re-evaluate from cold start";
  ot->exec = flow_sim_reset_exec;
  ot->poll = flow_sim_reset_poll;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static void node_gather_link_searches(GatherLinkSearchOpParams &params)
{
  const bNodeSocket &other_socket = params.other_socket();
  if (!ELEM(other_socket.type, SOCK_RGBA, SOCK_VECTOR)) {
    return;
  }
  const bool is_input = other_socket.in_out == SOCK_IN;
  const UString target_name = (other_socket.type == SOCK_VECTOR) ? "Velocity"_ustr : "Dye"_ustr;
  params.add_item_full_name(IFACE_("Flow Simulation"), [target_name, is_input](LinkSearchOpParams &params) {
    bNode &input_node = params.add_node("ImageNodeFlowSimInput"_ustr);
    bNode &output_node = params.add_node("ImageNodeFlowSimOutput"_ustr);
    output_node.location[0] = 400;
    static_cast<NodeImageSimZoneInput *>(input_node.storage)->output_node_id =
        output_node.identifier;
    update_node_declaration_and_sockets(params.node_tree, input_node);
    update_node_declaration_and_sockets(params.node_tree, output_node);
    if (is_input) {
      params.connect_available_socket(output_node, target_name);
    }
    else {
      params.connect_available_socket(input_node, target_name);
    }
  });
}

namespace flow_input_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_flow_zone_sockets(b, true);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeImageSimZoneInput *data = MEM_new<NodeImageSimZoneInput>(__func__);
  data->output_node_id = 0;
  node->storage = data;
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FlowSimInputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeFlowSimInput"_ustr, IMG_NODE_FLOW_SIM_INPUT);
  ntype.ui_name = "Flow Simulation Input";
  ntype.ui_description =
      "Input of a 2D Flow Simulation zone carrying Dye and Velocity across frames with live "
      "Obstacle Mask and Obstacle Velocity for Flow Block and Non-Divergent";
  ntype.enum_name_legacy = "FLOW_SIM_INPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.initfunc = node_init;
  ntype.declare = node_declare;
  ntype.labelfunc = node_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_flow_buttons_ex;
  ntype.gather_link_search_ops = node_gather_link_searches;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_type_storage(ntype,
                         "NodeImageSimZoneInput",
                         node_free_standard_storage<NodeImageSimZoneInput>,
                         node_copy_standard_storage<NodeImageSimZoneInput>);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace flow_input_node

namespace flow_output_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_flow_zone_sockets(b, false);
}

static void node_operators()
{
  WM_operatortype_append(NODE_OT_flow_sim_reset);
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new FlowSimOutputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeFlowSimOutput"_ustr, IMG_NODE_FLOW_SIM_OUTPUT);
  ntype.ui_name = "Flow Simulation Output";
  ntype.ui_description =
      "Output of a 2D Flow Simulation zone performing optional GPU semi-Lagrangian advection and "
      "storing Dye and Velocity for the next frame";
  ntype.enum_name_legacy = "FLOW_SIM_OUTPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.declare = node_declare;
  ntype.labelfunc = node_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_flow_buttons_ex;
  ntype.gather_link_search_ops = node_gather_link_searches;
  ntype.register_operators = node_operators;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace flow_output_node

}  // namespace blender::nodes::node_image_flow_sim_cc
