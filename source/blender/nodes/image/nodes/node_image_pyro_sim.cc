/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process 3D Pyro Simulation Zone (Input + Output).
 *
 * Carries a persistent GPU-resident 3D Volume Bundle (Density, Temperature, Fuel, Flame, Velocity,
 * Divergence) across frames via zero-allocation pooled 3D GPU textures, matching Houdini 22 COP
 * Pyro (3D Red-Black Gauss-Seidel Multigrid, MacCormack advection, Vorticity Confinement,
 * Thermal Cooling, Ground Collision).
 */

#include <algorithm>
#include <chrono>
#include <cmath>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_utf8.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "DNA_node_types.h"

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "NOD_menu_value.hh"
#include "NOD_socket_search_link.hh"

#include "GEO_pyro_solver.hh"

#include "BLT_translation.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "GPU_context.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "NOD_image_pyro_volume3d.hh"
#include "NOD_image_sim_zone.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_pyro_sim_cc {

using namespace blender::compositor;
namespace sim_zone = blender::nodes::image_sim_zone;

enum class PyroSimAdvectMethod : int {
  MacCormack = 0,
  SemiLagrangian = 1,
};

static const EnumPropertyItem advect_method_items[] = {
    {int(PyroSimAdvectMethod::MacCormack),
     "MACCORMACK",
     0,
     N_("MacCormack"),
     N_("Second-order limited 3D MacCormack advection preserving crisp billowing smoke")},
    {int(PyroSimAdvectMethod::SemiLagrangian),
     "SEMI_LAGRANGIAN",
     0,
     N_("Semi-Lagrangian"),
     N_("Unconditionally stable CFL-substepped RK2 3D semi-Lagrangian advection")},
};

enum class PyroSimBoundaryMode : int {
  Open = 0,
  Closed = 1,
};

static const EnumPropertyItem boundary_items[] = {
    {int(PyroSimBoundaryMode::Open),
     "OPEN",
     0,
     N_("Open"),
     N_("Open domain borders with zero pressure (Dirichlet p=0) allowing 3D outflow")},
    {int(PyroSimBoundaryMode::Closed),
     "CLOSED",
     0,
     N_("Closed"),
     N_("Closed domain walls with zero normal velocity and Neumann pressure BC")},
};

static void declare_pyro_zone_sockets(NodeDeclarationBuilder &b, const bool is_input_node)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  if (is_input_node) {
    b.add_output<decl::Float>("Delta Time"_ustr)
        .description("Time in seconds since the previous pyro simulation frame");
  }

  PanelDeclarationBuilder &vol_panel =
      b.add_panel("Volume"_ustr)
          .description("3D Pyro volume state carried between simulation frames");

  vol_panel.add_input<decl::Bundle>("Volume"_ustr)
      .description(is_input_node ?
                       "Optional initial 3D Pyro Volume bundle on the start frame" :
                       "Updated 3D Pyro Volume bundle from inside the pyro zone");
  vol_panel.add_output<decl::Bundle>("Volume"_ustr)
      .align_with_previous()
      .description(is_input_node ?
                       "Carried 3D Pyro Volume bundle entering the pyro zone" :
                       "Simulated 3D Pyro Volume bundle after this frame");

  if (!is_input_node) {
    PanelDeclarationBuilder &grid =
        b.add_panel("Grid & Ground"_ustr)
            .description("3D voxel grid resolution, domain boundaries, and solid ground collision");
    grid.add_input<decl::Int>("Voxel Resolution"_ustr)
        .default_value(160)
        .min(16)
        .max(2048)
        .structure_type(StructureType::Single)
        .description("3D cubic voxel grid resolution (width = height = depth)");
    grid.add_input<decl::Menu>("Boundary"_ustr)
        .default_value(PyroSimBoundaryMode::Open)
        .static_items(boundary_items)
        .structure_type(StructureType::Single)
        .translation_context(BLT_I18NCONTEXT_ID_NODETREE)
        .description("3D domain outer border boundary condition");
    grid.add_input<decl::Bool>("Ground Collision"_ustr)
        .default_value(true)
        .structure_type(StructureType::Single)
        .description("Enable solid floor plane at the bottom of the 3D domain for blast skirt");
    grid.add_input<decl::Float>("Ground Height"_ustr)
        .default_value(0.05f)
        .min(0.0f)
        .max(0.45f)
        .structure_type(StructureType::Single)
        .description("Normalized vertical position [0..0.45] of the solid ground floor");

    PanelDeclarationBuilder &adv =
        b.add_panel("Advection"_ustr)
            .description("3D MacCormack advection, dissipation, and thermal cooling settings");
    adv.add_input<decl::Bool>("Advect"_ustr)
        .default_value(true)
        .structure_type(StructureType::Single)
        .description("Advect Velocity, Density, Temperature, Fuel, and Flame through 3D space");
    adv.add_input<decl::Float>("Time Step"_ustr)
        .default_value(1.0f / 24.0f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Simulation time step per frame in seconds");
    adv.add_input<decl::Int>("Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(8)
        .structure_type(StructureType::Single)
        .description("Number of solver substeps per frame");
    adv.add_input<decl::Menu>("Method"_ustr)
        .default_value(PyroSimAdvectMethod::MacCormack)
        .static_items(advect_method_items)
        .structure_type(StructureType::Single)
        .description("3D advection integration scheme");
    adv.add_input<decl::Float>("Velocity Dissipation"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Exponential 3D velocity damping rate during advection");
    adv.add_input<decl::Float>("Field Dissipation"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Exponential fade rate applied to Density and Fuel");
    adv.add_input<decl::Float>("Temperature Cooling"_ustr)
        .default_value(0.45f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description(
            "Thermal cooling rate so outer smoke cools into dark billows while the core stays hot");

    PanelDeclarationBuilder &proj =
        b.add_panel("Projection"_ustr)
            .description("3D Vorticity Confinement and Red-Black Multigrid projection settings");
    proj.add_input<decl::Bool>("Project"_ustr)
        .default_value(true)
        .structure_type(StructureType::Single)
        .description("Enforce incompressible divergence-free 3D velocity via GPU Multigrid");
    proj.add_input<decl::Float>("Vorticity"_ustr)
        .default_value(0.35f)
        .min(0.0f)
        .max(25.0f)
        .structure_type(StructureType::Single)
        .description("3D vorticity confinement creating billowing cauliflower smoke curls");
    proj.add_input<decl::Bool>("Fast Multigrid"_ustr)
        .default_value(false)
        .structure_type(StructureType::Single)
        .description("Use half precision velocity, tiled noise and direct multigrid on open GPU domains. "
                     "Increase Iterations for stronger pressure correction");
    proj.add_input<decl::Int>("Iterations"_ustr)
        .default_value(2)
        .min(1)
        .max(8)
        .structure_type(StructureType::Single)
        .description("Number of 3D Multigrid V-cycles per projection step");

    PanelDeclarationBuilder &preview =
        b.add_panel("Preview Slices"_ustr)
            .description("Optional 2D preview projections (only evaluated when linked)");
    preview.default_closed(true);
    preview.add_input<decl::Float>("Preview Slice"_ustr)
        .default_value(-1.0f)
        .min(-1.0f)
        .max(1.0f)
        .structure_type(StructureType::Single)
        .description("Z depth [0..1] for 2D slice preview, or < 0 for max depth projection");
    preview.add_output<decl::Float>("Density"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Optional 2D preview projection of 3D Density");
    preview.add_output<decl::Float>("Temperature"_ustr)
        .structure_type(StructureType::Dynamic)
        .translation_context(BLT_I18NCONTEXT_UNIT)
        .description("Optional 2D preview projection of 3D Temperature");
    preview.add_output<decl::Float>("Flame"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Optional 2D preview projection of 3D Flame");
  }
}

static void init_output_node_defaults(const bNode &output_node,
                                      int3 &r_res,
                                      bool &r_ground,
                                      float &r_ground_h,
                                      int &r_boundary)
{
  r_res = int3(96, 96, 96);
  r_ground = true;
  r_ground_h = 0.05f;
  r_boundary = int(PyroSimBoundaryMode::Open);

  if (const bNodeSocket *s = output_node.input_by_identifier("Voxel Resolution"_ustr)) {
    if (const bNodeSocketValueInt *iv = s->default_value_typed<bNodeSocketValueInt>()) {
      r_res = pyro3d::sanitize_voxel_res(iv->value);
    }
  }
  if (const bNodeSocket *s = output_node.input_by_identifier("Ground Collision"_ustr)) {
    if (const bNodeSocketValueBoolean *bv = s->default_value_typed<bNodeSocketValueBoolean>()) {
      r_ground = (bv->value != 0);
    }
  }
  if (const bNodeSocket *s = output_node.input_by_identifier("Ground Height"_ustr)) {
    if (const bNodeSocketValueFloat *fv = s->default_value_typed<bNodeSocketValueFloat>()) {
      r_ground_h = math::clamp(fv->value, 0.0f, 0.45f);
    }
  }
  if (const bNodeSocket *s = output_node.input_by_identifier("Boundary"_ustr)) {
    if (const bNodeSocketValueMenu *mv = s->default_value_typed<bNodeSocketValueMenu>()) {
      r_boundary = mv->value;
    }
  }
}

class PyroSimInputOperation : public NodeOperation {
 public:
  PyroSimInputOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    if (this->has_input("Volume")) {
      InputDescriptor &desc = this->get_input_descriptor("Volume"_ustr);
      desc.skip_type_conversion = true;
      desc.expects_single_value = true;
      desc.realization_mode = InputRealizationMode::None;
    }
  }

  void execute() override
  {
    const Scene &scene = this->context().get_scene();
    const int frame = this->context().get_frame_number();
    const int start_frame = sim_zone::scene_sim_start_frame(scene);
    const float fps = sim_zone::scene_fps(scene);
    const uint session_uid = sim_zone::node_tree_session_uid(this->node());

    int32_t output_id = 0;
    if (this->node().storage != nullptr) {
      output_id = static_cast<const NodeImageSimZoneInput *>(this->node().storage)->output_node_id;
    }

    int3 res(96, 96, 96);
    bool ground = true;
    float ground_h = 0.05f;
    int boundary = 0;
    bool fast_mg = false;
    if (output_id != 0) {
      if (const bNode *out_node = this->node().owner_tree().node_by_id(output_id)) {
        init_output_node_defaults(*out_node, res, ground, ground_h, boundary);
        if (const bNodeSocket *s = out_node->input_by_identifier("Fast Multigrid"_ustr)) {
          if (const auto *v = s->default_value_typed<bNodeSocketValueBoolean>()) {
            fast_mg = !s->is_directly_linked() && v->value;
          }
        }
      }
    }

    if (this->has_result("Delta Time")) {
      Result &dt_res = this->get_result("Delta Time"_ustr);
      if (this->is_result_needed("Delta Time"_ustr)) {
        dt_res.allocate_single_value();
        dt_res.set_single_value(1.0f / fps);
      }
    }

    if (!this->has_result("Volume") || !this->is_result_needed("Volume"_ustr)) {
      return;
    }

    const uint64_t gte_cuda_key =
        (output_id != 0) ?
            (0x8000000000000000ULL | (uint64_t(session_uid) << 32) | uint32_t(output_id)) :
            0ULL;
    pyro3d::Pyro3DSimSession &session = pyro3d::lookup_or_add_session(session_uid, output_id);
    const bool at_start = (frame <= start_frame);

    const int committed_vres = session.committed ?
                                   std::max(session.committed->sim_virtual_res,
                                            session.committed->virtual_res) :
                                   0;
    const int snap_vres = session.input_snapshot ?
                              std::max(session.input_snapshot->sim_virtual_res,
                                       session.input_snapshot->virtual_res) :
                              0;
    const bool res_mismatch = (session.committed && committed_vres != res.x) ||
                              (session.input_snapshot && snap_vres != res.x);
    if (at_start || frame < session.last_solved || session.last_solved == INT_MIN || res_mismatch)
    {
      if (gte_cuda_key != 0ULL) {
        geometry::pyro_solver_reset_cache_key(gte_cuda_key);
      }
      if (at_start || frame < session.last_solved || res_mismatch) {
        session.last_solved = INT_MIN;
        session.solved_frames.clear();
        session.committed.reset();
        session.input_snapshot.reset();
        session.input_frame = INT_MIN;
      }
    }

    auto attach_sparse_session = [&](const pyro3d::PyroVolumeDataPtr &src) -> pyro3d::PyroVolumeDataPtr {
      if (!src || gte_cuda_key == 0ULL) {
        return src;
      }
      auto mvol = pyro3d::clone_volume_mutable(*src);
      auto *mv = const_cast<pyro3d::PyroVolumeData *>(mvol.get());
      mv->sparse_session_key = gte_cuda_key;
      mv->sparse_read_only = false;
      mv->sim_virtual_res = res.x;
      mv->ground_collision = ground;
      mv->ground_height = ground_h;
      mv->boundary_mode = boundary;
      mv->in_sim_zone = true;
      mv->half_velocity = fast_mg;
      mv->pending_combustion = {};
      pyro3d::PyroVolumeDataPtr out_ref = mvol;
      return out_ref;
    };

    pyro3d::PyroVolumeDataPtr emit_vol;
    if (!at_start && pyro3d::should_hold_solved_frame(session_uid, output_id, frame, scene) &&
        session.committed && session.committed->virtual_res == res.x)
    {
      /* Fast hold-passthrough: PyroSimOutput will immediately return session.committed, so
       * upstream micro-solvers inside the SimZone can short-circuit in 0.00 ms. */
      auto hv = pyro3d::clone_volume_mutable(*pyro3d::create_volume(res, ground, ground_h, boundary));
      auto *mv = const_cast<pyro3d::PyroVolumeData *>(hv.get());
      mv->is_hold_passthrough = true;
      mv->in_sim_zone = true;
      emit_vol = hv;
      pyro3d::store_volume(this->context(), this->get_result("Volume"_ustr), emit_vol);
      return;
    }
    if (at_start) {
      if (this->has_input("Volume")) {
        emit_vol = pyro3d::extract_volume(this->get_input("Volume"_ustr));
      }
      if (!emit_vol) {
        emit_vol = pyro3d::create_volume(res, ground, ground_h, boundary);
      }
      emit_vol = attach_sparse_session(emit_vol);
      session.input_frame = frame;
      session.input_snapshot = emit_vol;
    }
    else if (session.input_frame == frame && session.input_snapshot) {
      emit_vol = attach_sparse_session(session.input_snapshot);
    }
    else {
      if (session.committed) {
        emit_vol = attach_sparse_session(session.committed);
      }
      else if (this->has_input("Volume")) {
        emit_vol = attach_sparse_session(pyro3d::extract_volume(this->get_input("Volume"_ustr)));
      }
      if (!emit_vol) {
        emit_vol = attach_sparse_session(pyro3d::create_volume(res, ground, ground_h, boundary));
      }
      session.input_frame = frame;
      session.input_snapshot = emit_vol;
    }

    pyro3d::store_volume(this->context(), this->get_result("Volume"_ustr), emit_vol);
  }
};

class PyroSimOutputOperation : public NodeOperation {
 public:
  PyroSimOutputOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    if (this->has_input("Volume")) {
      InputDescriptor &desc = this->get_input_descriptor("Volume"_ustr);
      desc.skip_type_conversion = true;
      desc.expects_single_value = true;
      desc.realization_mode = InputRealizationMode::None;
    }
  }

  Domain compute_domain() override
  {
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    const Scene &scene = this->context().get_scene();
    const int frame = this->context().get_frame_number();
    const uint session_uid = sim_zone::node_tree_session_uid(this->node());
    const int32_t output_id = this->node().identifier;

    const int res_dim =
        this->has_input("Voxel Resolution") ?
            this->get_input("Voxel Resolution"_ustr).get_single_value_default<int>() :
            96;
    const int3 res = pyro3d::sanitize_voxel_res(res_dim);
    const int boundary_mode =
        this->has_input("Boundary") ?
            this->get_input("Boundary"_ustr).get_single_value_default<MenuValue>().value :
            int(PyroSimBoundaryMode::Open);
    const bool ground_collision =
        this->has_input("Ground Collision") ?
            this->get_input("Ground Collision"_ustr).get_single_value_default<bool>() :
            true;
    const float ground_height =
        this->has_input("Ground Height") ?
            math::clamp(this->get_input("Ground Height"_ustr).get_single_value_default<float>(),
                        0.0f,
                        0.45f) :
            0.05f;
    const float slice_z =
        this->has_input("Preview Slice") ?
            this->get_input("Preview Slice"_ustr).get_single_value_default<float>() :
            -1.0f;

    auto emit_outputs = [&](const pyro3d::PyroVolumeDataPtr &vol) {
      if (vol) {
        const_cast<pyro3d::PyroVolumeData *>(vol.get())->sparse_read_only = true;
      }
      if (this->has_result("Volume")) {
        pyro3d::store_volume(this->context(), this->get_result("Volume"_ustr), vol);
      }
      Result *out_d = (this->has_result("Density") && this->is_result_needed("Density"_ustr)) ?
                          &this->get_result("Density"_ustr) :
                          nullptr;
      Result *out_t = (this->has_result("Temperature") &&
                       this->is_result_needed("Temperature"_ustr)) ?
                          &this->get_result("Temperature"_ustr) :
                          nullptr;
      Result *out_fl = (this->has_result("Flame") && this->is_result_needed("Flame"_ustr)) ?
                           &this->get_result("Flame"_ustr) :
                           nullptr;
      if (vol && (out_d != nullptr || out_t != nullptr || out_fl != nullptr))
      {
        pyro3d::render_preview_slice_3d(
            this->context(), this->compute_domain(), *vol, slice_z, out_d, out_t, out_fl);
      }
    };

    if (pyro3d::Pyro3DSimSession *s = pyro3d::lookup_session_ptr(session_uid, output_id)) {
      if (s->committed &&
          std::max(s->committed->sim_virtual_res, s->committed->virtual_res) != res.x)
      {
        pyro3d::reset_zone(session_uid, output_id);
      }
    }

    if (pyro3d::should_hold_solved_frame(session_uid, output_id, frame, scene)) {
      if (const pyro3d::Pyro3DSimSession *s = pyro3d::lookup_session_ptr(session_uid, output_id)) {
        emit_outputs(s->committed);
        return;
      }
    }

    pyro3d::PyroVolumeDataPtr in_vol;
    if (this->has_input("Volume")) {
      in_vol = pyro3d::extract_volume(this->get_input("Volume"_ustr));
    }
    if (!in_vol) {
      in_vol = pyro3d::create_volume(res, ground_collision, ground_height, boundary_mode);
    }

    const bool do_advect =
        this->has_input("Advect") ? this->get_input("Advect"_ustr).get_single_value_default<bool>() : true;
    const float dt =
        this->has_input("Time Step") ?
            math::max(this->get_input("Time Step"_ustr).get_single_value_default<float>(), 0.0f) :
            (1.0f / 24.0f);
    const int substeps =
        this->has_input("Substeps") ?
            math::clamp(this->get_input("Substeps"_ustr).get_single_value_default<int>(), 1, 8) :
            1;
    const bool use_maccormack =
        this->has_input("Method") ?
            (this->get_input("Method"_ustr).get_single_value_default<MenuValue>().value ==
             int(PyroSimAdvectMethod::MacCormack)) :
            true;
    const float vel_diss =
        this->has_input("Velocity Dissipation") ?
            math::max(this->get_input("Velocity Dissipation"_ustr).get_single_value_default<float>(),
                      0.0f) :
            0.0f;
    const float field_diss =
        this->has_input("Field Dissipation") ?
            math::max(this->get_input("Field Dissipation"_ustr).get_single_value_default<float>(),
                      0.0f) :
            0.0f;
    const float temp_cool =
        this->has_input("Temperature Cooling") ?
            math::max(this->get_input("Temperature Cooling"_ustr).get_single_value_default<float>(),
                      0.0f) :
            0.45f;
    const bool do_project =
        this->has_input("Project") ? this->get_input("Project"_ustr).get_single_value_default<bool>() :
                                     true;
    const float vorticity =
        this->has_input("Vorticity") ?
            math::max(this->get_input("Vorticity"_ustr).get_single_value_default<float>(), 0.0f) :
            0.35f;
    const bool fast_mg = this->has_input("Fast Multigrid") &&
                         this->get_input("Fast Multigrid"_ustr).get_single_value_default<bool>();
    const int proj_iters =
        this->has_input("Iterations") ?
            math::clamp(this->get_input("Iterations"_ustr).get_single_value_default<int>(), 1, 8) :
            2;

    if (output_id != 0 && in_vol &&
        int64_t(in_vol->res.x) * in_vol->res.y * in_vol->res.z >= 18000000LL)
    {
      if (pyro3d::Pyro3DSimSession *session = pyro3d::lookup_session_ptr(session_uid, output_id)) {
        session->committed.reset();
        session->input_snapshot.reset();
      }
    }

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::step_solver_3d(this->context(),
                                                               *in_vol,
                                                               do_advect,
                                                               do_project,
                                                               ground_collision,
                                                               ground_height,
                                                               boundary_mode,
                                                               substeps,
                                                               dt,
                                                               use_maccormack,
                                                               vorticity,
                                                               fast_mg ? -proj_iters : proj_iters,
                                                               vel_diss,
                                                               field_diss,
                                                               temp_cool);

    if (output_id != 0) {
      pyro3d::Pyro3DSimSession &session = pyro3d::lookup_or_add_session(session_uid, output_id);
      session.committed = out_vol;
      session.last_solved = frame;
      session.solved_frames.add(frame);
      session.input_snapshot.reset();
    }

    if (this->context().use_gpu()) {
      const bool perf = pyro3d::perf_log_enabled();
      const auto sync_t0 = perf ? std::chrono::steady_clock::now() :
                                  std::chrono::steady_clock::time_point{};
      const int64_t total_vox =
          out_vol ? (int64_t(out_vol->res.x) * out_vol->res.y * out_vol->res.z) : 0LL;
      pyro3d::prune_caches(out_vol ? out_vol->res : int3(0));
      /* Flush 3D Pyro submissions without stalling the CPU-GPU pipeline via GPU_finish(). */
      GPU_texture_unbind_all();
      GPU_texture_image_unbind_all();
      if (total_vox >= 18000000LL) {
        GPU_render_step(true);
      }
      GPU_flush();
      if (perf) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - sync_t0)
                              .count();
        pyro3d::perf_record_frame_sync(ms);
      }
    }

    emit_outputs(out_vol);
  }
};

static void node_label(const bNodeTree * /*ntree*/, const bNode * /*node*/, MutableCStr label)
{
  STRNCPY_UTF8(label, CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Pyro"));
}

static void draw_pyro_buttons_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA * /*ptr*/)
{
  layout.op("node.pyro_sim_reset", IFACE_("Reset Simulation"), ICON_FILE_REFRESH);
}

static bool pyro_sim_reset_poll(bContext *C)
{
  return sim_zone::reset_active_zone_poll(
      C, "ImageNodePyroSimInput"_ustr, "ImageNodePyroSimOutput"_ustr);
}

static wmOperatorStatus pyro_sim_reset_exec(bContext *C, wmOperator *op)
{
  return sim_zone::reset_active_zone_exec(C,
                                          op,
                                          "ImageNodePyroSimInput"_ustr,
                                          "ImageNodePyroSimOutput"_ustr,
                                          CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Pyro"));
}

static void NODE_OT_pyro_sim_reset(wmOperatorType *ot)
{
  ot->name = "Reset Pyro Simulation";
  ot->idname = "NODE_OT_pyro_sim_reset";
  ot->description =
      "Clear cached GPU state for the active 3D Pyro Simulation zone and re-evaluate from cold "
      "start";
  ot->exec = pyro_sim_reset_exec;
  ot->poll = pyro_sim_reset_poll;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static void node_gather_link_searches(GatherLinkSearchOpParams &params)
{
  const bNodeSocket &other_socket = params.other_socket();
  if (other_socket.type != SOCK_BUNDLE) {
    return;
  }
  const bool is_input = other_socket.in_out == SOCK_IN;
  params.add_item_full_name(IFACE_("Pyro Simulation"), [is_input](LinkSearchOpParams &params) {
    bNode &input_node = params.add_node("ImageNodePyroSimInput"_ustr);
    bNode &output_node = params.add_node("ImageNodePyroSimOutput"_ustr);
    output_node.location[0] = 400;
    static_cast<NodeImageSimZoneInput *>(input_node.storage)->output_node_id =
        output_node.identifier;
    update_node_declaration_and_sockets(params.node_tree, input_node);
    update_node_declaration_and_sockets(params.node_tree, output_node);
    if (is_input) {
      params.connect_available_socket(output_node, "Volume"_ustr);
    }
    else {
      params.connect_available_socket(input_node, "Volume"_ustr);
    }
  });
}

namespace pyro_input_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_pyro_zone_sockets(b, true);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeImageSimZoneInput *data = MEM_new<NodeImageSimZoneInput>(__func__);
  data->output_node_id = 0;
  node->storage = data;
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroSimInputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodePyroSimInput"_ustr, IMG_NODE_PYRO_SIM_INPUT);
  ntype.ui_name = "Pyro Simulation Input";
  ntype.ui_description =
      "Input of a 3D volumetric Pyro Simulation zone carrying a Volume Bundle across frames";
  ntype.enum_name_legacy = "PYRO_SIM_INPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.initfunc = node_init;
  ntype.declare = node_declare;
  ntype.labelfunc = node_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_pyro_buttons_ex;
  ntype.gather_link_search_ops = node_gather_link_searches;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_type_storage(ntype,
                         "NodeImageSimZoneInput",
                         node_free_standard_storage<NodeImageSimZoneInput>,
                         node_copy_standard_storage<NodeImageSimZoneInput>);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace pyro_input_node

namespace pyro_output_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_pyro_zone_sockets(b, false);
}

static void node_operators()
{
  WM_operatortype_append(NODE_OT_pyro_sim_reset);
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroSimOutputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodePyroSimOutput"_ustr, IMG_NODE_PYRO_SIM_OUTPUT);
  ntype.ui_name = "Pyro Simulation Output";
  ntype.ui_description =
      "Output of a 3D volumetric Pyro Simulation zone solving vorticity, Multigrid projection, "
      "and 3D advection";
  ntype.enum_name_legacy = "PYRO_SIM_OUTPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.declare = node_declare;
  ntype.labelfunc = node_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_pyro_buttons_ex;
  ntype.gather_link_search_ops = node_gather_link_searches;
  ntype.register_operators = node_operators;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace pyro_output_node

}  // namespace blender::nodes::node_image_pyro_sim_cc
