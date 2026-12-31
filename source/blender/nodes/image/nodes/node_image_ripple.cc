/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Image Process Ripple (2D Wave Equation) Simulation Zone (Input + Output)
 * plus legacy single-step node (ImageNodeRipple) for file compatibility.
 */

#include <algorithm>
#include <cmath>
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

namespace blender::nodes::node_image_ripple_cc {

using namespace blender::compositor;
namespace sim_zone = blender::nodes::image_sim_zone;

/* -------------------------------------------------------------------- */
/** \name Shared 2D Wave Equation GPU/CPU solver
 * \{ */

static void solve_ripple_gpu(Context &context,
                             gpu::Shader *shader,
                             const Domain &domain,
                             const Result &in_h,
                             const Result &in_v,
                             const Result &in_src,
                             const Result &in_obs,
                             const sim_zone::AdjacencyMaps *adj,
                             const float wave_speed,
                             const float damping,
                             const float dt,
                             const int substeps,
                             Result &solved_h,
                             Result &solved_v,
                             Result *out_h,
                             Result *out_v)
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

  Result h_a = context.create_result(ResultType::Float);
  Result h_b = context.create_result(ResultType::Float);
  Result v_a = context.create_result(ResultType::Float);
  Result v_b = context.create_result(ResultType::Float);
  h_a.allocate_texture(domain, false);
  h_b.allocate_texture(domain, false);
  v_a.allocate_texture(domain, false);
  v_b.allocate_texture(domain, false);

  const Result *src_h = &in_h;
  const Result *src_v = &in_v;
  Result *dst_h = &h_a;
  Result *alt_h = &h_b;
  Result *dst_v = &v_a;
  Result *alt_v = &v_b;

  const float src_w = 1.0f / float(substeps);
  auto run_dispatch = [&](const int extrapolate_only) {
    GPU_shader_bind(shader);
    GPU_shader_uniform_1f(shader, "wave_speed", wave_speed);
    GPU_shader_uniform_1f(shader, "damping", damping);
    GPU_shader_uniform_1f(shader, "timestep", dt);
    GPU_shader_uniform_1f(shader, "source_weight", src_w);
    GPU_shader_uniform_1i(shader, "use_adjacency", use_adj ? 1 : 0);
    GPU_shader_uniform_1i(shader, "extrapolate_only", extrapolate_only);

    gpu::Texture *s_h = src_h->bind_as_texture_or_single_value(shader, "height_tx");
    gpu::Texture *s_v = src_v->bind_as_texture_or_single_value(shader, "velocity_tx");
    gpu::Texture *s_src = in_src.bind_as_texture_or_single_value(shader, "source_tx");
    gpu::Texture *s_obs = in_obs.bind_as_texture_or_single_value(shader, "obstacle_tx");
    gpu::Texture *s_ad = adj_res.bind_as_texture_or_single_value(shader, "adjacency_tx");
    gpu::Texture *s_mk = msk_res.bind_as_texture_or_single_value(shader, "mask_tx");
    gpu::Texture *s_sm = sm_res.bind_as_texture_or_single_value(shader, "seam_mask_tx");

    dst_h->bind_as_image(shader, "height_img");
    dst_v->bind_as_image(shader, "velocity_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    dst_h->unbind_as_image();
    dst_v->unbind_as_image();
    src_h->unbind_as_texture_or_single_value(s_h);
    src_v->unbind_as_texture_or_single_value(s_v);
    in_src.unbind_as_texture_or_single_value(s_src);
    in_obs.unbind_as_texture_or_single_value(s_obs);
    adj_res.unbind_as_texture_or_single_value(s_ad);
    msk_res.unbind_as_texture_or_single_value(s_mk);
    sm_res.unbind_as_texture_or_single_value(s_sm);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);

    src_h = dst_h;
    src_v = dst_v;
    std::swap(dst_h, alt_h);
    std::swap(dst_v, alt_v);
  };

  for (int s = 0; s < substeps; s++) {
    run_dispatch(0);
  }
  if (use_adj) {
    run_dispatch(1);
  }

  zero_f.reset();
  zero_f3.reset();

  solved_h.share_data(*src_h);
  solved_v.share_data(*src_v);

  if (out_h != nullptr) {
    out_h->share_data(*src_h);
  }
  if (out_v != nullptr) {
    out_v->share_data(*src_v);
  }

  h_a.reset();
  h_b.reset();
  v_a.reset();
  v_b.reset();
}

/* Each complete 2x2 square contributes a mixed difference. In the interior this gives
 * (4 * axial + diagonal - 20 * center) / 6, whose leading error is rotationally
 * invariant. Omit the entire correction for incomplete squares so flux stays symmetric
 * at obstacles and only the original edge samples cross UV seams. Keep in sync with
 * compositor_ripple.glsl. */
template<typename Sample>
static float ripple_laplacian(const float center, const Sample &sample)
{
  bool left, right, bottom, top;
  const float l = sample(-1, 0, left) - center;
  const float r = sample(1, 0, right) - center;
  const float b = sample(0, -1, bottom) - center;
  const float t = sample(0, 1, top) - center;
  auto corner = [&](const int dx, const int dy, const float edges) {
    bool local;
    const float diagonal = sample(dx, dy, local);
    return local ? (diagonal - center) - edges : 0.0f;
  };
  const float correction = (left && bottom ? corner(-1, -1, l + b) : 0.0f) +
                           (right && bottom ? corner(1, -1, r + b) : 0.0f) +
                           (left && top ? corner(-1, 1, l + t) : 0.0f) +
                           (right && top ? corner(1, 1, r + t) : 0.0f);
  return (l + r) + (b + t) + correction * (1.0f / 6.0f);
}

static void solve_ripple_cpu(Context &context,
                             const Domain &domain,
                             const Result &in_h,
                             const Result &in_v,
                             const Result &in_src,
                             const Result &in_obs,
                             const sim_zone::AdjacencyMaps *adj,
                             const float wave_speed,
                             const float damping,
                             const float dt,
                             const int substeps,
                             Result &solved_h,
                             Result &solved_v,
                             Result *out_h,
                             Result *out_v)
{
  const int2 size = domain.data_size;
  const size_t n = size_t(size.x) * size_t(size.y);
  std::vector<float> h_cur(n), h_nxt(n), v_cur(n), v_nxt(n);
  auto idx = [&](int x, int y) { return size_t(y) * size_t(size.x) + size_t(x); };

  sim_zone::CPUResultView vh(context, in_h);
  sim_zone::CPUResultView vv(context, in_v);
  sim_zone::CPUResultView vsrc(context, in_src);
  sim_zone::CPUResultView vobs(context, in_obs);

  parallel_for(size, [&](const int2 texel) {
    const size_t i = idx(texel.x, texel.y);
    h_cur[i] = vh.get().load_pixel_extended<float, true>(texel);
    v_cur[i] = vv.get().load_pixel_extended<float, true>(texel);
  });

  const float max_c2 = (dt > 1e-5f) ? (0.45f / (dt * dt)) : (wave_speed * wave_speed);
  const float c2 = math::min(wave_speed * wave_speed, max_c2);
  const float damp = std::exp(-damping * dt);
  const float src_w = 1.0f / float(substeps);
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
    auto sample_masked_arr = [&](const std::vector<float> &buf,
                                 const float2 uv,
                                 const float fallback_v) -> float {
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
      float sum_v = 0.0f, sum_w = 0.0f;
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
          sum_v += buf[idx(t.x, t.y)] * wts[k];
          sum_w += wts[k];
        }
      }
      return (sum_w > 1e-5f) ? (sum_v / sum_w) : fallback_v;
    };
    auto sample_masked_obs = [&](const float2 uv) -> float {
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
      float sum_v = 0.0f, sum_w = 0.0f;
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
          sum_v += vobs.get().load_pixel_extended<float, true>(t) * wts[k];
          sum_w += wts[k];
        }
      }
      return (sum_w > 1e-5f) ? (sum_v / sum_w) : 0.0f;
    };

    for (int s = 0; s < substeps; s++) {
      parallel_for(size, [&](const int2 texel) {
        const size_t i = idx(texel.x, texel.y);
        const float2 uv((float(texel.x) + 0.5f) / float(size.x),
                        (float(texel.y) + 0.5f) / float(size.y));
        if (fetch_f(adj->mask, uv) <= 0.5f || vobs.get().load_pixel_extended<float, true>(texel) > 0.5f) {
          h_nxt[i] = 0.0f;
          v_nxt[i] = 0.0f;
          return;
        }
        const float hC = h_cur[i];
        auto tap = [&](const int dx, const int dy, bool &local) -> float {
          local = false;
          const int nx = texel.x + dx;
          const int ny = texel.y + dy;
          if (nx < 0 || nx >= size.x || ny < 0 || ny >= size.y) {
            return hC;
          }
          const float2 nuv((float(nx) + 0.5f) / float(size.x), (float(ny) + 0.5f) / float(size.y));
          if (fetch_f(adj->mask, nuv) > 0.5f) {
            local = vobs.get().load_pixel_extended<float, true>(int2(nx, ny)) <= 0.5f;
            return local ? h_cur[idx(nx, ny)] : hC;
          }
          if ((dx == 0 || dy == 0) && fetch_f(adj->seam_mask, nuv) > 0.75f) {
            const float2 p_uv = fetch_uv(nuv);
            if (sample_masked_obs(p_uv) > 0.5f) {
              return hC;
            }
            return sample_masked_arr(h_cur, p_uv, hC);
          }
          return hC;
        };
        const float lap = ripple_laplacian(hC, tap);
        const float src = vsrc.get().load_pixel_extended<float, true>(texel) * src_w;
        const float vn = (v_cur[i] + (c2 * lap + src) * dt) * damp;
        v_nxt[i] = vn;
        h_nxt[i] = hC + vn * dt;
      });
      std::swap(h_cur, h_nxt);
      std::swap(v_cur, v_nxt);
    }
    parallel_for(size, [&](const int2 texel) {
      const size_t i = idx(texel.x, texel.y);
      const float2 uv((float(texel.x) + 0.5f) / float(size.x),
                      (float(texel.y) + 0.5f) / float(size.y));
      if (fetch_f(adj->mask, uv) <= 0.5f && fetch_f(adj->seam_mask, uv) > 0.25f) {
        const float2 p_uv = fetch_uv(uv);
        h_nxt[i] = sample_masked_arr(h_cur, p_uv, 0.0f);
        v_nxt[i] = sample_masked_arr(v_cur, p_uv, 0.0f);
      }
      else {
        h_nxt[i] = h_cur[i];
        v_nxt[i] = v_cur[i];
      }
    });
    std::swap(h_cur, h_nxt);
    std::swap(v_cur, v_nxt);
  }
  else {
    for (int s = 0; s < substeps; s++) {
      parallel_for(size, [&](const int2 texel) {
        const size_t i = idx(texel.x, texel.y);
        if (vobs.get().load_pixel_extended<float, true>(texel) > 0.5f) {
          h_nxt[i] = 0.0f;
          v_nxt[i] = 0.0f;
          return;
        }
        const float hC = h_cur[i];
        auto tap = [&](const int dx, const int dy, bool &local) {
          const int2 p = texel + int2(dx, dy);
          local = p.x >= 0 && p.x < size.x && p.y >= 0 && p.y < size.y &&
                  vobs.get().load_pixel_extended<float, true>(p) <= 0.5f;
          return local ? h_cur[idx(p.x, p.y)] : hC;
        };
        const float lap = ripple_laplacian(hC, tap);
        const float src = vsrc.get().load_pixel_extended<float, true>(texel) * src_w;
        const float vn = (v_cur[i] + (c2 * lap + src) * dt) * damp;
        v_nxt[i] = vn;
        h_nxt[i] = hC + vn * dt;
      });
      std::swap(h_cur, h_nxt);
      std::swap(v_cur, v_nxt);
    }
  }

  solved_h.allocate_texture(domain, false);
  solved_v.allocate_texture(domain, false);
  parallel_for(size, [&](const int2 texel) {
    const size_t i = idx(texel.x, texel.y);
    solved_h.store_pixel(texel, h_cur[i]);
    solved_v.store_pixel(texel, v_cur[i]);
  });

  if (out_h != nullptr) {
    out_h->share_data(solved_h);
  }
  if (out_v != nullptr) {
    out_v->share_data(solved_v);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Ripple Simulation Zone (Input + Output)
 * \{ */

static void declare_ripple_zone_sockets(NodeDeclarationBuilder &b, const bool is_input_node)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  if (is_input_node) {
    b.add_output<decl::Float>("Delta Time"_ustr)
        .description("Time in seconds since the previous ripple simulation frame");
    b.add_output<decl::Float>("Height"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Carried wave height field entering the ripple zone");
    b.add_output<decl::Float>("Velocity"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Carried vertical wave velocity field entering the ripple zone");
    b.add_output<decl::Float>("Source"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Wave impulse / excitation source pass-through");
    b.add_output<decl::Float>("Obstacle Mask"_ustr)
        .structure_type(StructureType::Dynamic)
        .description("Reflective obstacle mask pass-through");
    b.add_output<decl::Bundle>("Adjacency"_ustr)
        .description("Adjacency Bundle pass-through");
  }

  PanelDeclarationBuilder &wave = b.add_panel("Wave"_ustr).description(
      "Wave height and vertical velocity state fields carried between frames");

  wave.add_input<decl::Float>("Height"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Dynamic)
      .description(is_input_node ?
                       "Initial wave height field on the start frame" :
                       "Incoming wave height field from inside the ripple zone");
  if (!is_input_node) {
    wave.add_output<decl::Float>("Height"_ustr)
        .structure_type(StructureType::Dynamic)
        .align_with_previous()
        .description("Updated wave height field after this frame");
  }

  wave.add_input<decl::Float>("Velocity"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Dynamic)
      .description(is_input_node ?
                       "Initial vertical wave velocity field on the start frame" :
                       "Incoming vertical wave velocity field from inside the ripple zone");
  if (!is_input_node) {
    wave.add_output<decl::Float>("Velocity"_ustr)
        .structure_type(StructureType::Dynamic)
        .align_with_previous()
        .description("Updated vertical wave velocity field after this frame");
  }

  PanelDeclarationBuilder &forces = b.add_panel("Forces"_ustr).description(
      "External wave excitation sources and reflective obstacle masks");

  forces.add_input<decl::Float>("Source"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Dynamic)
      .description("Wave impulse / excitation source (evaluated live every frame)");

  forces.add_input<decl::Float>("Obstacle Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic)
      .description("Reflective obstacle mask (>0.5 reflects waves; evaluated live every frame)");

  forces.add_input<decl::Bundle>("Adjacency"_ustr)
      .description(
          "Optional Adjacency Bundle from Geometry to Adjacency for seamless UV-space wave "
          "propagation");

  if (!is_input_node) {
    PanelDeclarationBuilder &solver = b.add_panel("Solver"_ustr).description(
        "Wave propagation speed, damping, and integration step parameters");
    solver.add_input<decl::Float>("Wave Speed"_ustr)
        .default_value(0.65f)
        .min(0.0f)
        .max(2.0f)
        .structure_type(StructureType::Single)
        .description(
            "Wave speed in texels per simulation time unit, limited for stability at large "
            "time steps");
    solver.add_input<decl::Float>("Damping"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .max(10.0f)
        .structure_type(StructureType::Single)
        .description("Rate of exponential velocity decay. Higher values make ripples fade faster");
    solver.add_input<decl::Float>("Time Step"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(2.0f)
        .structure_type(StructureType::Single)
        .description("Simulation time advanced per substep. Zero pauses propagation");
    solver.add_input<decl::Int>("Substeps"_ustr)
        .default_value(8)
        .min(1)
        .max(128)
        .structure_type(StructureType::Single)
        .description("Steps per frame. More steps advance the waves farther at the same time step");
  }
}

class RippleZoneInputOperation : public NodeOperation {
 public:
  RippleZoneInputOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
    sim_zone::emit_stateful_input_socket(
        *this, session_uid, output_id, frame, at_start, "Height");
    sim_zone::emit_stateful_input_socket(
        *this, session_uid, output_id, frame, at_start, "Velocity");
    sim_zone::emit_external_input_socket(*this, "Source");
    sim_zone::emit_external_input_socket(*this, "Obstacle Mask");
    sim_zone::emit_external_input_socket(*this, "Adjacency");
  }
};

class RippleZoneOutputOperation : public NodeOperation {
 public:
  RippleZoneOutputOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
    const char *candidates[] = {"Height", "Velocity", "Source", "Obstacle Mask"};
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

    Result &out_h = this->get_result("Height"_ustr);
    Result &out_v = this->get_result("Velocity"_ustr);

    if (sim_zone::should_hold_solved_frame(session_uid,
                                           output_id,
                                           frame,
                                           this->context().get_scene(),
                                           this->context().get_compositing_domain().data_size))
    {
      sim_zone::emit_cached_feedback_socket(*this, session_uid, output_id, "Height");
      sim_zone::emit_cached_feedback_socket(*this, session_uid, output_id, "Velocity");
      sim_zone::finish_output_frame(session_uid, output_id);
      return;
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      if (this->is_result_needed("Height"_ustr)) {
        out_h.allocate_invalid();
      }
      if (this->is_result_needed("Velocity"_ustr)) {
        out_v.allocate_invalid();
      }
      sim_zone::finish_output_frame(session_uid, output_id);
      return;
    }

    const Result &in_h = this->get_input("Height"_ustr);
    const Result &in_v = this->get_input("Velocity"_ustr);
    const Result &in_src = this->get_input("Source"_ustr);
    const Result &in_obs = this->get_input("Obstacle Mask"_ustr);

    const float wave_speed = this->get_input("Wave Speed"_ustr).get_single_value_default<float>();
    const float damping = math::max(
        this->get_input("Damping"_ustr).get_single_value_default<float>(), 0.0f);
    const float dt = math::max(
        this->get_input("Time Step"_ustr).get_single_value_default<float>(), 0.0f);
    const int substeps = math::clamp(
        this->get_input("Substeps"_ustr).get_single_value_default<int>(), 1, 128);

    Result solved_h = this->context().create_result(ResultType::Float);
    Result solved_v = this->context().create_result(ResultType::Float);

    bool ran_gpu = false;
    const Result *adj_in = this->has_input("Adjacency") ? &this->get_input("Adjacency"_ustr) : nullptr;
    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_ripple") != nullptr)
    {
      if (gpu::Shader *shader = this->context().get_shader("compositor_ripple")) {
        sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
            this->context(), adj_in, true);
        solve_ripple_gpu(this->context(),
                         shader,
                         domain,
                         in_h,
                         in_v,
                         in_src,
                         in_obs,
                         adj.valid ? &adj : nullptr,
                         wave_speed,
                         damping,
                         dt,
                         substeps,
                         solved_h,
                         solved_v,
                         this->is_result_needed("Height"_ustr) ? &out_h : nullptr,
                         this->is_result_needed("Velocity"_ustr) ? &out_v : nullptr);
        adj.release();
        ran_gpu = true;
      }
    }
    if (!ran_gpu) {
      sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
          this->context(), adj_in, false);
      solve_ripple_cpu(this->context(),
                       domain,
                       in_h,
                       in_v,
                       in_src,
                       in_obs,
                       adj.valid ? &adj : nullptr,
                       wave_speed,
                       damping,
                       dt,
                       substeps,
                       solved_h,
                       solved_v,
                       this->is_result_needed("Height"_ustr) ? &out_h : nullptr,
                       this->is_result_needed("Velocity"_ustr) ? &out_v : nullptr);
      adj.release();
    }

    sim_zone::store_feedback_field(
        this->context(), session_uid, output_id, frame, "Height", solved_h);
    sim_zone::store_feedback_field(
        this->context(), session_uid, output_id, frame, "Velocity", solved_v);

    if (solved_h.is_allocated()) {
      solved_h.reset();
    }
    if (solved_v.is_allocated()) {
      solved_v.reset();
    }
    sim_zone::finish_output_frame(session_uid, output_id);
  }
};

static void ripple_zone_label(const bNodeTree * /*ntree*/,
                              const bNode * /*node*/,
                              MutableCStr label)
{
  STRNCPY_UTF8(label, CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Ripple"));
}

static void draw_ripple_buttons_ex(ui::Layout &layout, bContext * /*C*/, PointerRNA * /*ptr*/)
{
  layout.op("node.ripple_sim_reset", IFACE_("Reset Simulation"), ICON_FILE_REFRESH);
}

static bool ripple_sim_reset_poll(bContext *C)
{
  return sim_zone::reset_active_zone_poll(
      C, "ImageNodeRippleInput"_ustr, "ImageNodeRippleOutput"_ustr);
}

static wmOperatorStatus ripple_sim_reset_exec(bContext *C, wmOperator *op)
{
  return sim_zone::reset_active_zone_exec(C,
                                          op,
                                          "ImageNodeRippleInput"_ustr,
                                          "ImageNodeRippleOutput"_ustr,
                                          CTX_IFACE_(BLT_I18NCONTEXT_ID_NODETREE, "Ripple"));
}

static void NODE_OT_ripple_sim_reset(wmOperatorType *ot)
{
  ot->name = "Reset Ripple Simulation";
  ot->idname = "NODE_OT_ripple_sim_reset";
  ot->description =
      "Clear cached GPU state for the active Ripple Simulation zone and re-evaluate from cold "
      "start";
  ot->exec = ripple_sim_reset_exec;
  ot->poll = ripple_sim_reset_poll;
  ot->flag = OPTYPE_REGISTER | OPTYPE_UNDO;
}

static void ripple_zone_gather_link_searches(GatherLinkSearchOpParams &params)
{
  const bNodeSocket &other_socket = params.other_socket();
  if (other_socket.type != SOCK_FLOAT) {
    return;
  }
  const bool is_input = other_socket.in_out == SOCK_IN;
  params.add_item_full_name(IFACE_("Ripple Simulation"), [is_input](LinkSearchOpParams &params) {
    bNode &input_node = params.add_node("ImageNodeRippleInput"_ustr);
    bNode &output_node = params.add_node("ImageNodeRippleOutput"_ustr);
    output_node.location[0] = 400;
    static_cast<NodeImageSimZoneInput *>(input_node.storage)->output_node_id =
        output_node.identifier;
    update_node_declaration_and_sockets(params.node_tree, input_node);
    update_node_declaration_and_sockets(params.node_tree, output_node);
    if (is_input) {
      params.connect_available_socket(output_node, "Height"_ustr);
    }
    else {
      params.connect_available_socket(input_node, "Source"_ustr);
    }
  });
}

namespace ripple_zone_input_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_ripple_zone_sockets(b, true);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  NodeImageSimZoneInput *data = MEM_new<NodeImageSimZoneInput>(__func__);
  data->output_node_id = 0;
  node->storage = data;
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new RippleZoneInputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeRippleInput"_ustr, IMG_NODE_RIPPLE_INPUT);
  ntype.ui_name = "Ripple Simulation Input";
  ntype.ui_description =
      "Input of a 2D Ripple wave simulation zone carrying Height and Velocity across frames with "
      "live Source and Obstacle Mask";
  ntype.enum_name_legacy = "RIPPLE_INPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.initfunc = node_init;
  ntype.declare = node_declare;
  ntype.labelfunc = ripple_zone_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_ripple_buttons_ex;
  ntype.gather_link_search_ops = ripple_zone_gather_link_searches;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_type_storage(ntype,
                         "NodeImageSimZoneInput",
                         node_free_standard_storage<NodeImageSimZoneInput>,
                         node_copy_standard_storage<NodeImageSimZoneInput>);
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace ripple_zone_input_node

namespace ripple_zone_output_node {

static void node_declare(NodeDeclarationBuilder &b)
{
  declare_ripple_zone_sockets(b, false);
}

static void node_operators()
{
  WM_operatortype_append(NODE_OT_ripple_sim_reset);
}

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new RippleZoneOutputOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeRippleOutput"_ustr, IMG_NODE_RIPPLE_OUTPUT);
  ntype.ui_name = "Ripple Simulation Output";
  ntype.ui_description =
      "Propagate ripples with a nine-point stencil to reduce directional bias and cache wave height "
      "and vertical velocity for the next frame";
  ntype.enum_name_legacy = "RIPPLE_OUTPUT";
  ntype.nclass = NODE_CLASS_INTERFACE;
  ntype.declare = node_declare;
  ntype.labelfunc = ripple_zone_label;
  ntype.no_muting = true;
  ntype.draw_buttons_ex = draw_ripple_buttons_ex;
  ntype.gather_link_search_ops = ripple_zone_gather_link_searches;
  ntype.register_operators = node_operators;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace ripple_zone_output_node

/** \} */

/* -------------------------------------------------------------------- */
/** \name Legacy stateless Ripple node (file compatibility)
 * \{ */

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Float>("Height"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Dynamic)
      .description("Current wave height field");
  b.add_output<decl::Float>("Height"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Updated wave height field");
  b.add_input<decl::Float>("Velocity"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Dynamic)
      .description("Current vertical wave velocity field");
  b.add_output<decl::Float>("Velocity"_ustr)
      .structure_type(StructureType::Dynamic)
      .align_with_previous()
      .description("Updated vertical wave velocity field");
  b.add_input<decl::Float>("Source"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Dynamic)
      .description("Wave impulse / excitation source");
  b.add_input<decl::Float>("Obstacle Mask"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .structure_type(StructureType::Dynamic)
      .description("Reflective obstacle mask (>0.5 reflects waves)");
  b.add_input<decl::Float>("Wave Speed"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description(
          "Wave speed in texels per simulation time unit, limited for stability at large "
          "time steps");
  b.add_input<decl::Float>("Damping"_ustr)
      .default_value(0.02f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Rate of exponential velocity decay. Higher values make ripples fade faster");
  b.add_input<decl::Float>("Time Step"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Simulation time advanced per substep. Zero pauses propagation");
  b.add_input<decl::Int>("Substeps"_ustr)
      .default_value(4)
      .min(1)
      .max(128)
      .structure_type(StructureType::Single)
      .description(
          "Steps per evaluation. More steps advance the waves farther at the same time step");
  b.add_input<decl::Bundle>("Adjacency"_ustr)
      .description(
          "Optional Adjacency Bundle from Geometry to Adjacency for seamless UV-space wave "
          "propagation");
}

class RippleOperation : public NodeOperation {
 public:
  RippleOperation(Context &context, const bNode &node) : NodeOperation(context, node)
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
    const char *candidates[] = {"Height", "Velocity", "Source", "Obstacle Mask"};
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
    Result &out_h = this->get_result("Height"_ustr);
    Result &out_v = this->get_result("Velocity"_ustr);
    if (!this->is_result_needed("Height"_ustr) && !this->is_result_needed("Velocity"_ustr)) {
      return;
    }

    const Domain domain = this->compute_domain();
    if (domain.data_size.x < 1 || domain.data_size.y < 1) {
      if (this->is_result_needed("Height"_ustr)) {
        out_h.allocate_invalid();
      }
      if (this->is_result_needed("Velocity"_ustr)) {
        out_v.allocate_invalid();
      }
      return;
    }

    const Result &in_h = this->get_input("Height"_ustr);
    const Result &in_v = this->get_input("Velocity"_ustr);
    const Result &in_src = this->get_input("Source"_ustr);
    const Result &in_obs = this->get_input("Obstacle Mask"_ustr);
    const float wave_speed = this->get_input("Wave Speed"_ustr).get_single_value_default<float>();
    const float damping = math::max(
        this->get_input("Damping"_ustr).get_single_value_default<float>(), 0.0f);
    const float dt = math::max(
        this->get_input("Time Step"_ustr).get_single_value_default<float>(), 0.0f);
    const int substeps = math::clamp(
        this->get_input("Substeps"_ustr).get_single_value_default<int>(), 1, 128);

    Result tmp_h = this->context().create_result(ResultType::Float);
    Result tmp_v = this->context().create_result(ResultType::Float);

    const Result *adj_in = this->has_input("Adjacency") ? &this->get_input("Adjacency"_ustr) : nullptr;
    if (this->context().use_gpu() &&
        GPU_shader_create_info_get("compositor_ripple") != nullptr)
    {
      if (gpu::Shader *shader = this->context().get_shader("compositor_ripple")) {
        sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
            this->context(), adj_in, true);
        solve_ripple_gpu(this->context(),
                         shader,
                         domain,
                         in_h,
                         in_v,
                         in_src,
                         in_obs,
                         adj.valid ? &adj : nullptr,
                         wave_speed,
                         damping,
                         dt,
                         substeps,
                         tmp_h,
                         tmp_v,
                         this->is_result_needed("Height"_ustr) ? &out_h : nullptr,
                         this->is_result_needed("Velocity"_ustr) ? &out_v : nullptr);
        adj.release();
        if (tmp_h.is_allocated()) {
          tmp_h.reset();
        }
        if (tmp_v.is_allocated()) {
          tmp_v.reset();
        }
        return;
      }
    }

    {
      sim_zone::AdjacencyMaps adj = sim_zone::extract_adjacency_maps(
          this->context(), adj_in, false);
      solve_ripple_cpu(this->context(),
                       domain,
                       in_h,
                       in_v,
                       in_src,
                       in_obs,
                       adj.valid ? &adj : nullptr,
                       wave_speed,
                       damping,
                       dt,
                       substeps,
                       tmp_h,
                       tmp_v,
                       this->is_result_needed("Height"_ustr) ? &out_h : nullptr,
                       this->is_result_needed("Velocity"_ustr) ? &out_v : nullptr);
      adj.release();
    }
    if (tmp_h.is_allocated()) {
      tmp_h.reset();
    }
    if (tmp_v.is_allocated()) {
      tmp_v.reset();
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new RippleOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeRipple"_ustr);
  ntype.ui_name = "Ripple Solver (Step)";
  ntype.ui_description =
      "Advance wave height and vertical velocity with a nine-point stencil and reflective obstacles";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

/** \} */

}  // namespace blender::nodes::node_image_ripple_cc
