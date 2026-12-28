/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process Reaction-Diffusion (Gray-Scott) Simulation Zone (Input + Output)
 * plus legacy single-step node (ImageNodeReactionDiffusion) for file compatibility.
 */

#include <algorithm>
#include <vector>

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_utf8.hh"
#include "BLI_task.hh"

#include "DNA_node_types.h"

#include "BKE_node.hh"
#include "BKE_node_legacy_types.hh"
#include "BKE_node_runtime.hh"

#include "BLT_translation.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "NOD_image_sim_zone.hh"
#include "NOD_socket_search_link.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_reaction_diffusion_cc {

using namespace blender::compositor;
namespace sim_zone = blender::nodes::image_sim_zone;

/* -------------------------------------------------------------------- */
/** \name Shared Gray-Scott GPU/CPU solver
 * \{ */

static void solve_reaction_diffusion_gpu(Context &context,
                                         gpu::Shader *step_sh,
                                         gpu::Shader *split_sh,
                                         const Domain &domain,
                                         const Result &in_state,
                                         const Result &in_feed,
                                         const Result &in_kill,
                                         const sim_zone::AdjacencyMaps *adj,
                                         const float da,
                                         const float db,
                                         const float dt,
                                         const int substeps,
                                         Result &state_storage,
                                         Result *out_state,
                                         Result *out_a,
                                         Result *out_b)
{
  const bool use_adj = (adj != nullptr && adj->valid);
  Result zero_f = context.create_result(ResultType::Float);
  zero_f.allocate_single_value();
  zero_f.set_single_value(0.0f);
  Result zero_f3 = context.create_result(ResultType::Float3);
  zero_f3.allocate_single_value();
  zero_f3.set_single_value(float3(0.0f));

  const Result &adj_res = use_adj ? adj->adj_uv : zero_f3;
  const Result &msk_res = use_adj ? adj->mask : zero_f;
  const Result &sm_res = use_adj ? adj->seam_mask : zero_f;

  Result buf_a = context.create_result(ResultType::Color);
  Result buf_b = context.create_result(ResultType::Color);
  buf_a.allocate_texture(domain, false);
  buf_b.allocate_texture(domain, false);

  const Result *src = &in_state;
  Result *dst = &buf_a;
  Result *alt = &buf_b;

  auto run_dispatch = [&](const int extrapolate_only) {
    GPU_shader_bind(step_sh);
    GPU_shader_uniform_1f(step_sh, "diffusion_a", da);
    GPU_shader_uniform_1f(step_sh, "diffusion_b", db);
    GPU_shader_uniform_1f(step_sh, "timestep", dt);
    GPU_shader_uniform_1i(step_sh, "use_adjacency", use_adj ? 1 : 0);
    GPU_shader_uniform_1i(step_sh, "extrapolate_only", extrapolate_only);
    gpu::Texture *s_st = src->bind_as_texture_or_single_value(step_sh, "state_tx");
    gpu::Texture *s_fd = in_feed.bind_as_texture_or_single_value(step_sh, "feed_tx");
    gpu::Texture *s_kl = in_kill.bind_as_texture_or_single_value(step_sh, "kill_tx");
    gpu::Texture *s_ad = adj_res.bind_as_texture_or_single_value(step_sh, "adjacency_tx");
    gpu::Texture *s_mk = msk_res.bind_as_texture_or_single_value(step_sh, "mask_tx");
    gpu::Texture *s_sm = sm_res.bind_as_texture_or_single_value(step_sh, "seam_mask_tx");
    dst->bind_as_image(step_sh, "state_img");
    compute_dispatch_threads_at_least(step_sh, domain.data_size);
    dst->unbind_as_image();
    src->unbind_as_texture_or_single_value(s_st);
    in_feed.unbind_as_texture_or_single_value(s_fd);
    in_kill.unbind_as_texture_or_single_value(s_kl);
    adj_res.unbind_as_texture_or_single_value(s_ad);
    msk_res.unbind_as_texture_or_single_value(s_mk);
    sm_res.unbind_as_texture_or_single_value(s_sm);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

    src = dst;
    std::swap(dst, alt);
  };

  for (int s = 0; s < substeps; s++) {
    run_dispatch(0);
  }
  if (use_adj) {
    run_dispatch(1);
  }

  zero_f.reset();
  zero_f3.reset();

  state_storage.share_data(*src);

  if (out_state != nullptr) {
    out_state->share_data(*src);
  }

  const bool want_a = out_a != nullptr;
  const bool want_b = out_b != nullptr;
  if (want_a || want_b) {
    Result dummy_a = context.create_result(ResultType::Float);
    Result dummy_b = context.create_result(ResultType::Float);
    Result &dst_a = want_a ? (out_a->allocate_texture(domain), *out_a) :
                             (dummy_a.allocate_texture(Domain(int2(1)), false), dummy_a);
    Result &dst_b = want_b ? (out_b->allocate_texture(domain), *out_b) :
                             (dummy_b.allocate_texture(Domain(int2(1)), false), dummy_b);
    GPU_shader_bind(split_sh);
    src->bind_as_texture(split_sh, "state_tx");
    dst_a.bind_as_image(split_sh, "a_img");
    dst_b.bind_as_image(split_sh, "b_img");
    compute_dispatch_threads_at_least(split_sh, domain.data_size);
    dst_a.unbind_as_image();
    dst_b.unbind_as_image();
    src->unbind_as_texture();
    GPU_shader_unbind();

    if (dummy_a.is_allocated()) {
      dummy_a.reset();
    }
    if (dummy_b.is_allocated()) {
      dummy_b.reset();
    }
  }

  buf_a.reset();
  buf_b.reset();
}

static void solve_reaction_diffusion_cpu(Context &context,
                                         const Domain &domain,
                                         const Result &in_state,
                                         const Result &in_feed,
                                         const Result &in_kill,
                                         const sim_zone::AdjacencyMaps *adj,
                                         const float da,
                                         const float db,
                                         const float dt,
                                         const int substeps,
                                         Result &state_storage,
                                         Result *out_state,
                                         Result *out_a,
                                         Result *out_b)
{
  const int2 size = domain.data_size;
  const size_t n = size_t(size.x) * size_t(size.y);
  std::vector<float2> cur(n);
  std::vector<float2> nxt(n);

  auto idx = [&](int x, int y) {
    const int wx = (x + size.x) % size.x;
    const int wy = (y + size.y) % size.y;
    return size_t(wy) * size_t(size.x) + size_t(wx);
  };
  auto idx_raw = [&](int x, int y) { return size_t(y) * size_t(size.x) + size_t(x); };

  sim_zone::CPUResultView v_state(context, in_state);
  sim_zone::CPUResultView v_feed(context, in_feed);
  sim_zone::CPUResultView v_kill(context, in_kill);

  parallel_for(size, [&](const int2 texel) {
    const Color c = v_state.get().load_pixel_extended<Color, true>(texel);
    cur[idx_raw(texel.x, texel.y)] = float2(c.r, c.g);
  });

  const bool use_adj = (adj != nullptr && adj->valid);
  if (use_adj) {
    const int2 msz = adj->mask.domain().data_size;
    auto fetch_f = [&](const Result &r, const float2 uv) -> float {
      const int2 rsz = r.domain().data_size;
      const int2 q(math::clamp(int(std::floor(math::clamp(uv.x, 0.0f, 1.0f) * float(rsz.x))),
                               0,
                               rsz.x - 1),
                   math::clamp(int(std::floor(math::clamp(uv.y, 0.0f, 1.0f) * float(rsz.y))),
                               0,
                               rsz.y - 1));
      return r.load_pixel_extended<float, true>(q);
    };
    auto fetch_uv = [&](const float2 uv) -> float2 {
      const int2 rsz = adj->adj_uv.domain().data_size;
      const int2 q(math::clamp(int(std::floor(math::clamp(uv.x, 0.0f, 1.0f) * float(rsz.x))),
                               0,
                               rsz.x - 1),
                   math::clamp(int(std::floor(math::clamp(uv.y, 0.0f, 1.0f) * float(rsz.y))),
                               0,
                               rsz.y - 1));
      const float3 p3 = adj->adj_uv.load_pixel_extended<float3, true>(q);
      return math::clamp(float2(p3.x, p3.y), float2(0.0f), float2(1.0f));
    };
    auto sample_masked_ab = [&](const std::vector<float2> &buf,
                                const float2 uv,
                                const float2 fallback_c) -> float2 {
      const float px = math::clamp(uv.x * float(size.x) - 0.5f, 0.0f, float(size.x - 1));
      const float py = math::clamp(uv.y * float(size.y) - 0.5f, 0.0f, float(size.y - 1));
      const int x0 = int(std::floor(px));
      const int y0 = int(std::floor(py));
      const int x1 = math::min(x0 + 1, size.x - 1);
      const int y1 = math::min(y0 + 1, size.y - 1);
      const float fx = px - float(x0);
      const float fy = py - float(y0);
      const int2 taps[4] = {int2(x0, y0), int2(x1, y0), int2(x0, y1), int2(x1, y1)};
      const float wts[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
      float2 sum_ab(0.0f);
      float sum_w = 0.0f;
      for (int k = 0; k < 4; k++) {
        const int2 t = taps[k];
        const int2 mt(
            math::clamp(int(std::floor((float(t.x) + 0.5f) / float(size.x) * float(msz.x))),
                        0,
                        msz.x - 1),
            math::clamp(int(std::floor((float(t.y) + 0.5f) / float(size.y) * float(msz.y))),
                        0,
                        msz.y - 1));
        if (adj->mask.load_pixel_extended<float, true>(mt) > 0.5f) {
          sum_ab += buf[idx_raw(t.x, t.y)] * wts[k];
          sum_w += wts[k];
        }
      }
      return (sum_w > 1e-5f) ? (sum_ab / sum_w) : fallback_c;
    };

    for (int s = 0; s < substeps; s++) {
      parallel_for(size, [&](const int2 texel) {
        const size_t ci = idx_raw(texel.x, texel.y);
        const float2 uv((float(texel.x) + 0.5f) / float(size.x),
                        (float(texel.y) + 0.5f) / float(size.y));
        const float2 c = cur[ci];
        if (fetch_f(adj->mask, uv) <= 0.5f) {
          nxt[ci] = c;
          return;
        }
        auto tap = [&](const int dx, const int dy) -> float2 {
          const int nx = texel.x + dx;
          const int ny = texel.y + dy;
          if (nx < 0 || nx >= size.x || ny < 0 || ny >= size.y) {
            return c;
          }
          const float2 nuv((float(nx) + 0.5f) / float(size.x), (float(ny) + 0.5f) / float(size.y));
          if (fetch_f(adj->mask, nuv) > 0.5f) {
            return cur[idx_raw(nx, ny)];
          }
          if (fetch_f(adj->seam_mask, nuv) > 0.75f) {
            return sample_masked_ab(cur, fetch_uv(nuv), c);
          }
          return c;
        };
        float2 lap = -c;
        lap += 0.2f * tap(-1, 0);
        lap += 0.2f * tap(1, 0);
        lap += 0.2f * tap(0, -1);
        lap += 0.2f * tap(0, 1);
        lap += 0.05f * tap(-1, -1);
        lap += 0.05f * tap(1, -1);
        lap += 0.05f * tap(-1, 1);
        lap += 0.05f * tap(1, 1);

        const float f = v_feed.get().load_pixel_extended<float, true>(texel);
        const float k = v_kill.get().load_pixel_extended<float, true>(texel);
        const float abb = c.x * c.y * c.y;
        const float na = math::clamp(c.x + (da * lap.x - abb + f * (1.0f - c.x)) * dt, 0.0f, 1.0f);
        const float nb = math::clamp(c.y + (db * lap.y + abb - (k + f) * c.y) * dt, 0.0f, 1.0f);
        nxt[ci] = float2(na, nb);
      });
      std::swap(cur, nxt);
    }
    /* Extrapolate seam gutters on output. */
    parallel_for(size, [&](const int2 texel) {
      const size_t ci = idx_raw(texel.x, texel.y);
      const float2 uv((float(texel.x) + 0.5f) / float(size.x),
                      (float(texel.y) + 0.5f) / float(size.y));
      if (fetch_f(adj->mask, uv) <= 0.5f && fetch_f(adj->seam_mask, uv) > 0.25f) {
        nxt[ci] = sample_masked_ab(cur, fetch_uv(uv), cur[ci]);
      }
      else {
        nxt[ci] = cur[ci];
      }
    });
    std::swap(cur, nxt);
  }
  else {
    for (int s = 0; s < substeps; s++) {
      parallel_for(size, [&](const int2 texel) {
        const float2 c = cur[idx(texel.x, texel.y)];
        float2 lap = -c;
        lap += 0.2f * cur[idx(texel.x - 1, texel.y)];
        lap += 0.2f * cur[idx(texel.x + 1, texel.y)];
        lap += 0.2f * cur[idx(texel.x, texel.y - 1)];
        lap += 0.2f * cur[idx(texel.x, texel.y + 1)];
        lap += 0.05f * cur[idx(texel.x - 1, texel.y - 1)];
        lap += 0.05f * cur[idx(texel.x + 1, texel.y - 1)];
        lap += 0.05f * cur[idx(texel.x - 1, texel.y + 1)];
        lap += 0.05f * cur[idx(texel.x + 1, texel.y + 1)];

        const float f = v_feed.get().load_pixel_extended<float, true>(texel);
        const float k = v_kill.get().load_pixel_extended<float, true>(texel);
        const float abb = c.x * c.y * c.y;
        const float na = math::clamp(c.x + (da * lap.x - abb + f * (1.0f - c.x)) * dt, 0.0f, 1.0f);
        const float nb = math::clamp(c.y + (db * lap.y + abb - (k + f) * c.y) * dt, 0.0f, 1.0f);
        nxt[idx(texel.x, texel.y)] = float2(na, nb);
      });
      std::swap(cur, nxt);
    }
  }

  state_storage.allocate_texture(domain, false);
  const bool want_a = out_a != nullptr;
  const bool want_b = out_b != nullptr;
  if (want_a) {
    out_a->allocate_texture(domain);
  }
  if (want_b) {
    out_b->allocate_texture(domain);
  }

  parallel_for(size, [&](const int2 texel) {
    const float2 ab = cur[idx(texel.x, texel.y)];
    state_storage.store_pixel(texel, Color(ab.x, ab.y, 0.0f, 1.0f));
    if (want_a) {
      out_a->store_pixel(texel, ab.x);
    }
    if (want_b) {
      out_b->store_pixel(texel, ab.y);
    }
  });

  if (out_state != nullptr) {
    out_state->share_data(state_storage);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Reaction-Diffusion Simulation Zone (Input + Output)
 * \{ */

static void declare_rd_zone_sockets(NodeDeclarationBuilder &b, const bool is_input_node)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  if (is_input_node) {
    b.add_output<decl::Float>("Delta Time"_ustr)
        .description("Time in seconds since the previous reaction-diffusion frame");
  }

  PanelDeclarationBuilder &chem = b.add_panel("Chemicals"_ustr).description(
      "Gray-Scott chemical concentration states, initial seed mask, and reaction rates");

  chem.add_input<decl::Color>("State"_ustr)
      .default_value({1.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description(is_input_node ?
                       "Initial Gray-Scott chemical concentrations (R = A, G = B) on start frame" :
                       "Incoming chemical state (R = A, G = B) from inside the zone");
  chem.add_output<decl::Color>("State"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description(is_input_node ?
                       "Carried chemical concentrations (R = A, G = B) entering the zone" :
                       "Updated chemical concentrations (R = A, G = B) after Gray-Scott step");

  if (is_input_node) {
    chem.add_input<decl::Float>("Seed"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .structure_type(StructureType::Dynamic)
        .description(
            "Initial seed mask on the start frame (white = chemical B seed, black = pure A). "
            "Used automatically when State is unlinked");
  }

  chem.add_input<decl::Float>("Feed Rate"_ustr)
      .default_value(0.055f)
      .min(0.0f)
      .max(0.2f)
      .structure_type(StructureType::Dynamic)
      .description("Chemical A feed rate f (evaluated live every frame)");
  if (is_input_node) {
    chem.add_output<decl::Float>("Feed Rate"_ustr)
        .structure_type(StructureType::Dynamic)
        .align_with_previous()
        .description("Chemical A feed rate f pass-through");
  }

  chem.add_input<decl::Float>("Kill Rate"_ustr)
      .default_value(0.062f)
      .min(0.0f)
      .max(0.2f)
      .structure_type(StructureType::Dynamic)
      .description("Chemical B kill rate k (evaluated live every frame)");
  if (is_input_node) {
    chem.add_output<decl::Float>("Kill Rate"_ustr)
        .structure_type(StructureType::Dynamic)
        .align_with_previous()
        .description("Chemical B kill rate k pass-through");
  }

  chem.add_input<decl::Bundle>("Adjacency"_ustr)
      .description(
          "Optional Adjacency Bundle from Geometry to Adjacency for seamless UV-space simulation");
  if (is_input_node) {
    chem.add_output<decl::Bundle>("Adjacency"_ustr)
        .align_with_previous()
        .description("Adjacency Bundle pass-through");
  }

  if (!is_input_node) {
    chem.add_output<decl::Float>("A"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Concentration of chemical A after this frame");
    chem.add_output<decl::Float>("B"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Concentration of chemical B after this frame");

    PanelDeclarationBuilder &solver = b.add_panel("Solver"_ustr).description(
        "Chemical diffusion rates and numerical integration solver parameters");
    solver.add_input<decl::Float>("Diffusion A"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(2.0f)
        .structure_type(StructureType::Single)
        .description("Diffusion rate for chemical A");
    solver.add_input<decl::Float>("Diffusion B"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(2.0f)
        .structure_type(StructureType::Single)
        .description("Diffusion rate for chemical B");
    solver.add_input<decl::Float>("Time Step"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(2.0f)
        .structure_type(StructureType::Single)
        .description("Integration step size per substep");
    solver.add_input<decl::Int>("Substeps"_ustr)
        .default_value(24)
        .min(1)
        .max(512)
        .structure_type(StructureType::Single)
        .description("Number of Gray-Scott iterations per frame");
  }
}

class ReactionDiffusionZoneInputOperation : public NodeOperation {
 public:
  ReactionDiffusionZoneInputOperation(Context &context, const bNode &node)
      : NodeOperation(context, node)
  {
    if (this->has_input("Adjacency")) {
      InputDescriptor &adj_desc = this->get_input_descriptor("Adjacency"_ustr);
      adj_desc.skip_type_conversion = true;
      adj_desc.expects_single_value = true;
      adj_desc.realization_mode = InputRealizationMode::None;
    }
  }

  void execute() override
  {
    const int frame = this->context().get_frame_number();
    const uint session_uid = sim_zone::node_tree_session_uid(this->node());
    int32_t output_id = 0;
    if (this->node().storage != nullptr) {
      output_id = static_cast<const NodeImageSimZoneInput *>(this->node().storage)->output_node_id;
    }

    const bool at_start = sim_zone::begin_input_frame(*this, session_uid, output_id, frame);
    /* If at start frame (or cold start) and State is a single value while Seed is a raster mask,
     * synthesize standard Gray-Scott initial concentrations (A = 1 - 0.5*seed, B = 0.5*seed). */
    bool emitted_seeded_state = false;
    const bool has_feedback = [&]() {
      if (at_start || output_id == 0) {
        return false;
      }
      const sim_zone::SimZoneCache *c = sim_zone::lookup_cache_ptr(session_uid, output_id);
      if (!c) {
        return false;
      }
      const sim_zone::SimFieldPayload *fb = c->feedback.lookup_ptr("State");
      return fb != nullptr && !fb->empty();
    }();
    if (!has_feedback && this->has_result("State") && this->is_result_needed("State"_ustr) &&
        this->has_input("Seed"))
    {
      const Result &in_state = this->get_input("State"_ustr);
      const Result &in_seed = this->get_input("Seed"_ustr);
      if (in_state.is_single_value() && in_seed.is_allocated() && !in_seed.is_single_value()) {
        const Domain dom = in_seed.domain();
        const int2 sz = dom.data_size;
        Result cpu_seed = in_seed.is_stored_on_gpu() ?
                              in_seed.download_to_cpu() :
                              Result(this->context(), ResultType::Float, ResultPrecision::Full);
        const Result &seed_ref = in_seed.is_stored_on_gpu() ? cpu_seed : in_seed;
        Result cpu_init(this->context(), ResultType::Color, ResultPrecision::Full);
        cpu_init.allocate_texture(dom, false, ResultStorageType::CPUImage);
        parallel_for(sz, [&](const int2 texel) {
          const float s = math::clamp(seed_ref.load_pixel_extended<float, true>(texel), 0.0f, 1.0f);
          const float a = math::clamp(1.0f - 0.5f * s, 0.0f, 1.0f);
          const float b = math::clamp(0.5f * s, 0.0f, 1.0f);
          cpu_init.store_pixel(texel, Color(a, b, 0.0f, 1.0f));
        });
        if (in_seed.is_stored_on_gpu()) {
          cpu_seed.reset();
        }
        Result &out_state = this->get_result("State"_ustr);
        if (this->context().use_gpu()) {
          Result gpu_init = cpu_init.upload_to_gpu(false);
          out_state.share_data(gpu_init);
          gpu_init.reset();
        }
        else {
          out_state.share_data(cpu_init);
        }
        cpu_init.reset();
        if (output_id != 0) {
          sim_zone::SimZoneCache &cache = sim_zone::lookup_or_add_cache(session_uid, output_id);
          sim_zone::SimFieldPayload &snap = cache.input_snapshot.lookup_or_add_default("State");
          if (sim_zone::capture_result(this->context(), out_state, snap)) {
            cache.input_frame = frame;
          }
        }
        emitted_seeded_state = true;
      }
    }
    if (!emitted_seeded_state) {
      sim_zone::emit_stateful_input_socket(
          *this, session_uid, output_id, frame, at_start, "State");
    }
    sim_zone::emit_external_input_socket(*this, "Feed Rate");
    sim_zone::emit_external_input_socket(*this, "Kill Rate");
    sim_zone::emit_external_input_socket(*this, "Adjacency");
  }
};

class ReactionDiffusionZoneOutputOperation : public NodeOperation {
 public:
  ReactionDiffusionZoneOutputOperation(Context &context, const bNode &node)
      : NodeOperation(context, node)
  {
    if (this->has_input("Adjacency")) {
      InputDescriptor &adj_desc = this->get_input_descriptor("Adjacency"_ustr);
      adj_desc.skip_type_conversion = true;
      adj_desc.expects_single_value = true;
      adj_desc.realization_mode = InputRealizationMode::None;
    }
  }

  Domain compute_domain() override
  {
    const char *candidates[] = {"State", "Feed Rate", "Kill Rate"};
    for (const char *name : candidates) {
      const Result &r = this->get_input(UString(name));
      if (r.is_allocated() && !r.is_single_value()) {
        return r.domain();
      }
    }
    if (this->has_input("Adjacency")) {
      sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
          this->context(), &this->get_input("Adjacency"_ustr), false);
      if (adj.valid) {
        const Domain d = adj.mask.domain();
        adj.release();
        return d;
      }
      adj.release();
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    const int frame = this->context().get_frame_number();
    const uint session_uid = sim_zone::node_tree_session_uid(this->node());
    const int32_t output_id = this->node().identifier;

    Result &out_state = this->get_result("State"_ustr);
    Result &out_a = this->get_result("A"_ustr);
    Result &out_b = this->get_result("B"_ustr);

    if (sim_zone::should_hold_solved_frame(session_uid,
                                           output_id,
                                           frame,
                                           this->context().get_scene(),
                                           this->context().get_compositing_domain().data_size))
    {
      const sim_zone::SimZoneCache *c = sim_zone::lookup_cache_ptr(session_uid, output_id);
      auto has_fb = [&](const char *id) {
        if (!c) {
          return false;
        }
        const sim_zone::SimFieldPayload *p = c->feedback.lookup_ptr(std::string(id));
        return p != nullptr && !p->empty();
      };
      const bool ok_state = !this->is_result_needed("State"_ustr) || has_fb("State");
      const bool ok_a = !this->is_result_needed("A"_ustr) || has_fb("A");
      const bool ok_b = !this->is_result_needed("B"_ustr) || has_fb("B");
      if (ok_state && ok_a && ok_b) {
        sim_zone::emit_cached_feedback_socket(*this, session_uid, output_id, "State");
        sim_zone::emit_cached_feedback_socket(*this, session_uid, output_id, "A");
        sim_zone::emit_cached_feedback_socket(*this, session_uid, output_id, "B");
        sim_zone::finish_output_frame(session_uid, output_id);
        return;
      }
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      if (this->is_result_needed("State"_ustr)) {
        out_state.allocate_invalid();
      }
      if (this->is_result_needed("A"_ustr)) {
        out_a.allocate_invalid();
      }
      if (this->is_result_needed("B"_ustr)) {
        out_b.allocate_invalid();
      }
      sim_zone::finish_output_frame(session_uid, output_id);
      return;
    }

    const Result &in_state = this->get_input("State"_ustr);
    const Result &in_feed = this->get_input("Feed Rate"_ustr);
    const Result &in_kill = this->get_input("Kill Rate"_ustr);
    const float da = this->get_input("Diffusion A"_ustr).get_single_value_default<float>();
    const float db = this->get_input("Diffusion B"_ustr).get_single_value_default<float>();
    const float dt = this->get_input("Time Step"_ustr).get_single_value_default<float>();
    const int substeps = math::clamp(
        this->get_input("Substeps"_ustr).get_single_value_default<int>(), 1, 512);

    Result solved_state = this->context().create_result(ResultType::Color);

    bool ran_gpu = false;
    const Result *adj_in = this->has_input("Adjacency") ? &this->get_input("Adjacency"_ustr) : nullptr;
    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_reaction_diffusion") != nullptr &&
        GPU_shader_create_info_get("compositor_reaction_diffusion_split") != nullptr)
    {
      gpu::Shader *step_sh = this->context().get_shader("compositor_reaction_diffusion");
      gpu::Shader *split_sh = this->context().get_shader("compositor_reaction_diffusion_split");
      if (step_sh && split_sh) {
        sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
            this->context(), adj_in, true);
        solve_reaction_diffusion_gpu(this->context(),
                                     step_sh,
                                     split_sh,
                                     domain,
                                     in_state,
                                     in_feed,
                                     in_kill,
                                     adj.valid ? &adj : nullptr,
                                     da,
                                     db,
                                     dt,
                                     substeps,
                                     solved_state,
                                     this->is_result_needed("State"_ustr) ? &out_state : nullptr,
                                     this->is_result_needed("A"_ustr) ? &out_a : nullptr,
                                     this->is_result_needed("B"_ustr) ? &out_b : nullptr);
        adj.release();
        ran_gpu = true;
      }
    }
    if (!ran_gpu) {
      sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
          this->context(), adj_in, false);
      solve_reaction_diffusion_cpu(this->context(),
                                   domain,
                                   in_state,
                                   in_feed,
                                   in_kill,
                                   adj.valid ? &adj : nullptr,
                                   da,
                                   db,
                                   dt,
                                   substeps,
                                   solved_state,
                                   this->is_result_needed("State"_ustr) ? &out_state : nullptr,
                                   this->is_result_needed("A"_ustr) ? &out_a : nullptr,
                                   this->is_result_needed("B"_ustr) ? &out_b : nullptr);
      adj.release();
    }

    sim_zone::store_feedback_field(
        this->context(), session_uid, output_id, frame, "State", solved_state);
    if (out_a.is_allocated()) {
      sim_zone::store_feedback_field(this->context(), session_uid, output_id, frame, "A", out_a);
    }
    if (out_b.is_allocated()) {
      sim_zone::store_feedback_field(this->context(), session_uid, output_id, frame, "B", out_b);
    }
    if (solved_state.is_allocated()) {
      solved_state.reset();
    }
    sim_zone::finish_output_frame(session_uid, output_id);
  }
};

static void rd_zone_label(const bNodeTree * /*ntree*/, const bNode * /*node*/, MutableCStr label)
{
  STRNCPY_UTF8(label, CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Reaction-Diffusion"));
}

static void draw_rd_buttons_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA * /*ptr*/)
{
  layout.op("node.reaction_diffusion_sim_reset", IFACE_("Reset Simulation"), ICON_FILE_REFRESH);
}

static bool rd_sim_reset_poll(bContext *C)
{
  return sim_zone::reset_active_zone_poll(
      C, "ImageNodeReactionDiffusionInput"_ustr, "ImageNodeReactionDiffusionOutput"_ustr);
}

static wmOperatorStatus rd_sim_reset_exec(bContext *C, wmOperator *op)
{
  return sim_zone::reset_active_zone_exec(
      C,
      op,
      "ImageNodeReactionDiffusionInput"_ustr,
      "ImageNodeReactionDiffusionOutput"_ustr,
      CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Reaction-Diffusion"));
}

static void NODE_OT_reaction_diffusion_sim_reset(wmOperatorType *ot)
{
  ot->name = "Reset Reaction-Diffusion Simulation";
  ot->idname = "NODE_OT_reaction_diffusion_sim_reset";
  ot->description =
      "Clear cached GPU state for the active Reaction-Diffusion zone and re-evaluate from cold "
      "start";
  ot->exec = rd_sim_reset_exec;
  ot->poll = rd_sim_reset_poll;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static void rd_zone_gather_link_searches(GatherLinkSearchOpParams &params)
{
  const bNodeSocket &other_socket = params.other_socket();
  if (!ELEM(other_socket.type, SOCK_RGBA, SOCK_FLOAT)) {
    return;
  }
  const bool is_input = other_socket.in_out == SOCK_IN;
  const UString target_name = (other_socket.type == SOCK_RGBA) ? "State"_ustr : "B"_ustr;
  params.add_item_full_name(
      IFACE_("Reaction Diffusion Simulation"), [target_name, is_input](LinkSearchOpParams &params) {
        bNode &input_node = params.add_node("ImageNodeReactionDiffusionInput"_ustr);
        bNode &output_node = params.add_node("ImageNodeReactionDiffusionOutput"_ustr);
        output_node.location[0] = 400;
        static_cast<NodeImageSimZoneInput *>(input_node.storage)->output_node_id =
            output_node.identifier;
        update_node_declaration_and_sockets(params.node_tree, input_node);
        update_node_declaration_and_sockets(params.node_tree, output_node);
        if (is_input) {
          params.connect_available_socket(output_node, target_name);
        }
        else {
          params.connect_available_socket(input_node, "State"_ustr);
        }
      });
}

namespace rd_zone_input_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_rd_zone_sockets(b, true);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeImageSimZoneInput *data = MEM_new<NodeImageSimZoneInput>(__func__);
  data->output_node_id = 0;
  node->storage = data;
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ReactionDiffusionZoneInputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(
      &ntype, "ImageNodeReactionDiffusionInput"_ustr, IMG_NODE_REACTION_DIFFUSION_INPUT);
  ntype.ui_name = "Reaction-Diffusion Input";
  ntype.ui_description =
      "Input of a Gray-Scott Reaction-Diffusion simulation zone carrying chemical A/B state "
      "across frames";
  ntype.enum_name_legacy = "REACTION_DIFFUSION_INPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.initfunc = node_init;
  ntype.declare = node_declare;
  ntype.labelfunc = rd_zone_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_rd_buttons_ex;
  ntype.gather_link_search_ops = rd_zone_gather_link_searches;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_type_storage(ntype,
                         "NodeImageSimZoneInput",
                         node_free_standard_storage<NodeImageSimZoneInput>,
                         node_copy_standard_storage<NodeImageSimZoneInput>);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace rd_zone_input_node

namespace rd_zone_output_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_rd_zone_sockets(b, false);
}

static void node_operators()
{
  WM_operatortype_append(NODE_OT_reaction_diffusion_sim_reset);
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ReactionDiffusionZoneOutputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(
      &ntype, "ImageNodeReactionDiffusionOutput"_ustr, IMG_NODE_REACTION_DIFFUSION_OUTPUT);
  ntype.ui_name = "Reaction-Diffusion Output";
  ntype.ui_description =
      "Output of a Gray-Scott Reaction-Diffusion simulation zone advancing chemical A/B state "
      "with Feed/Kill/Diffusion/Substeps and caching it for the next frame";
  ntype.enum_name_legacy = "REACTION_DIFFUSION_OUTPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.declare = node_declare;
  ntype.labelfunc = rd_zone_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_rd_buttons_ex;
  ntype.gather_link_search_ops = rd_zone_gather_link_searches;
  ntype.register_operators = node_operators;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace rd_zone_output_node

/** \} */

/* -------------------------------------------------------------------- */
/** \name Legacy stateless Reaction-Diffusion node (file compatibility)
 * \{ */

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("State"_ustr)
      .default_value({1.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Gray-Scott chemical concentrations packed in RG (R = A, G = B)");
  b.add_input<decl::Float>("Feed Rate"_ustr)
      .default_value(0.055f)
      .min(0.0f)
      .max(0.2f)
      .structure_type(StructureType::Dynamic)
      .description("Chemical A feed rate f");
  b.add_input<decl::Float>("Kill Rate"_ustr)
      .default_value(0.062f)
      .min(0.0f)
      .max(0.2f)
      .structure_type(StructureType::Dynamic)
      .description("Chemical B kill rate k");
  b.add_input<decl::Float>("Diffusion A"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Diffusion rate for chemical A");
  b.add_input<decl::Float>("Diffusion B"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Diffusion rate for chemical B");
  b.add_input<decl::Float>("Time Step"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Integration step size per substep");
  b.add_input<decl::Int>("Substeps"_ustr)
      .default_value(8)
      .min(1)
      .max(256)
      .structure_type(StructureType::Single)
      .description("Number of Gray-Scott iterations per evaluation");
  b.add_input<decl::Bundle>("Adjacency"_ustr)
      .description(
          "Optional Adjacency Bundle from Geometry to Adjacency for seamless UV-space simulation");

  b.add_output<decl::Color>("State"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Updated chemical concentrations (R = A, G = B)");
  b.add_output<decl::Float>("A"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Concentration of chemical A");
  b.add_output<decl::Float>("B"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Concentration of chemical B");
}

class ReactionDiffusionOperation : public NodeOperation {
 public:
  ReactionDiffusionOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    if (this->has_input("Adjacency")) {
      InputDescriptor &adj_desc = this->get_input_descriptor("Adjacency"_ustr);
      adj_desc.skip_type_conversion = true;
      adj_desc.expects_single_value = true;
      adj_desc.realization_mode = InputRealizationMode::None;
    }
  }

  Domain compute_domain() override
  {
    const char *candidates[] = {"State", "Feed Rate", "Kill Rate"};
    for (const char *name : candidates) {
      const Result &r = this->get_input(UString(name));
      if (r.is_allocated() && !r.is_single_value()) {
        return r.domain();
      }
    }
    return this->context().get_compositing_domain();
  }

  void execute() override
  {
    Result &out_state = this->get_result("State"_ustr);
    Result &out_a = this->get_result("A"_ustr);
    Result &out_b = this->get_result("B"_ustr);
    if (!this->is_result_needed("State"_ustr) && !this->is_result_needed("A"_ustr) && !this->is_result_needed("B"_ustr)) {
      return;
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      if (this->is_result_needed("State"_ustr)) {
        out_state.allocate_invalid();
      }
      if (this->is_result_needed("A"_ustr)) {
        out_a.allocate_invalid();
      }
      if (this->is_result_needed("B"_ustr)) {
        out_b.allocate_invalid();
      }
      return;
    }

    const Result &in_state = this->get_input("State"_ustr);
    const Result &in_feed = this->get_input("Feed Rate"_ustr);
    const Result &in_kill = this->get_input("Kill Rate"_ustr);
    const float da = this->get_input("Diffusion A"_ustr).get_single_value_default<float>();
    const float db = this->get_input("Diffusion B"_ustr).get_single_value_default<float>();
    const float dt = this->get_input("Time Step"_ustr).get_single_value_default<float>();
    const int substeps = math::clamp(
        this->get_input("Substeps"_ustr).get_single_value_default<int>(), 1, 512);

    Result tmp_state = this->context().create_result(ResultType::Color);

    const Result *adj_in = this->has_input("Adjacency") ? &this->get_input("Adjacency"_ustr) : nullptr;
    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_reaction_diffusion") != nullptr &&
        GPU_shader_create_info_get("compositor_reaction_diffusion_split") != nullptr)
    {
      gpu::Shader *step_sh = this->context().get_shader("compositor_reaction_diffusion");
      gpu::Shader *split_sh = this->context().get_shader("compositor_reaction_diffusion_split");
      if (step_sh && split_sh) {
        sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
            this->context(), adj_in, true);
        solve_reaction_diffusion_gpu(this->context(),
                                     step_sh,
                                     split_sh,
                                     domain,
                                     in_state,
                                     in_feed,
                                     in_kill,
                                     adj.valid ? &adj : nullptr,
                                     da,
                                     db,
                                     dt,
                                     substeps,
                                     tmp_state,
                                     this->is_result_needed("State"_ustr) ? &out_state : nullptr,
                                     this->is_result_needed("A"_ustr) ? &out_a : nullptr,
                                     this->is_result_needed("B"_ustr) ? &out_b : nullptr);
        adj.release();
        if (tmp_state.is_allocated()) {
          tmp_state.reset();
        }
        return;
      }
    }

    {
      sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
          this->context(), adj_in, false);
      solve_reaction_diffusion_cpu(this->context(),
                                   domain,
                                   in_state,
                                   in_feed,
                                   in_kill,
                                   adj.valid ? &adj : nullptr,
                                   da,
                                   db,
                                   dt,
                                   substeps,
                                   tmp_state,
                                   this->is_result_needed("State"_ustr) ? &out_state : nullptr,
                                   this->is_result_needed("A"_ustr) ? &out_a : nullptr,
                                   this->is_result_needed("B"_ustr) ? &out_b : nullptr);
      adj.release();
    }
    if (tmp_state.is_allocated()) {
      tmp_state.reset();
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new ReactionDiffusionOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeReactionDiffusion"_ustr);
  ntype.ui_name = "Reaction Diffusion (Step)";
  ntype.ui_description = "Stateless GPU Gray-Scott reaction-diffusion step solver";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

/** \} */

}  // namespace blender::nodes::node_image_reaction_diffusion_cc
