/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <array>
#include <cmath>

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "GPU_shader.hh"

#include "COM_node_operation.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_lattice_deform_cc {

enum class LatticeMode : int {
  Bilinear2x2 = 0,
  Bezier3x3 = 1,
};

enum class ExtendMode : int {
  Zero = 0,
  Clamp = 1,
  Repeat = 2,
  Mirror = 3,
};

static const EnumPropertyItem lattice_mode_items[] = {
    {int(LatticeMode::Bilinear2x2),
     "BILINEAR_2X2",
     0,
     N_("2x2 Corners"),
     N_("Bilinear 4-corner warp")},
    {int(LatticeMode::Bezier3x3),
     "BEZIER_3X3",
     0,
     N_("3x3 Lattice"),
     N_("Smooth quadratic Bezier 3x3 lattice warp")},
};

static const EnumPropertyItem extend_mode_items[] = {
    {int(ExtendMode::Zero), "ZERO", 0, N_("Zero"), N_("Transparent black outside bounds")},
    {int(ExtendMode::Clamp), "CLAMP", 0, N_("Clamp"), N_("Extend border pixels")},
    {int(ExtendMode::Repeat), "REPEAT", 0, N_("Repeat"), N_("Tile seamlessly")},
    {int(ExtendMode::Mirror), "MIRROR", 0, N_("Mirror"), N_("Mirror-tile outside bounds")},
};

static bool lattice_show_3x3(const bNode *node)
{
  if (!node) {
    return false;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Mode") {
      if (s.link != nullptr || !s.default_value) {
        return true;
      }
      return s.default_value_typed<bNodeSocketValueMenu>()->value == int(LatticeMode::Bezier3x3);
    }
  }
  return false;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  const bool show_3x3 = lattice_show_3x3(b.node_or_null());

  b.add_input<decl::Color>("Image"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Input image to deform");
  b.add_output<decl::Color>("Result"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Lattice-warped output image");

  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(LatticeMode::Bilinear2x2)
      .static_items(lattice_mode_items)
      .structure_type(StructureType::Single)
      .description("2x2 corner warp or 3x3 Bezier lattice");
  b.add_input<decl::Menu>("Extend Mode"_ustr)
      .default_value(ExtendMode::Zero)
      .static_items(extend_mode_items)
      .structure_type(StructureType::Single)
      .description("Out-of-bounds sampling behavior");

  b.add_input<decl::Vector>("Bottom Left"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .structure_type(StructureType::Single)
      .description("UV offset of bottom-left control point");
  b.add_input<decl::Vector>("Bottom Right"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .structure_type(StructureType::Single)
      .description("UV offset of bottom-right control point");
  b.add_input<decl::Vector>("Top Left"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .structure_type(StructureType::Single)
      .description("UV offset of top-left control point");
  b.add_input<decl::Vector>("Top Right"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .structure_type(StructureType::Single)
      .description("UV offset of top-right control point");

  b.add_input<decl::Vector>("Bottom"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .available(show_3x3)
      .structure_type(StructureType::Single)
      .description("UV offset of bottom-middle control point (3x3 mode)");
  b.add_input<decl::Vector>("Top"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .available(show_3x3)
      .structure_type(StructureType::Single)
      .description("UV offset of top-middle control point (3x3 mode)");
  b.add_input<decl::Vector>("Left"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .available(show_3x3)
      .structure_type(StructureType::Single)
      .description("UV offset of middle-left control point (3x3 mode)");
  b.add_input<decl::Vector>("Right"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .available(show_3x3)
      .structure_type(StructureType::Single)
      .description("UV offset of middle-right control point (3x3 mode)");
  b.add_input<decl::Vector>("Center"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .available(show_3x3)
      .structure_type(StructureType::Single)
      .description("UV offset of center control point (3x3 mode)");
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node) {
    return;
  }
  const bool show_3x3 = lattice_show_3x3(node);
  for (bNodeSocket &sock : node->inputs) {
    const StringRef id(sock.identifier);
    if (id == "Bottom" || id == "Top" || id == "Left" || id == "Right" || id == "Center") {
      bke::node_set_socket_availability(*ntree, sock, show_3x3);
    }
  }
}

using namespace blender::compositor;

static float4 fetch_extended_cpu(const Result &src, const int2 coord, const int2 size, const int mode)
{
  if (src.is_single_value()) {
    return float4(src.get_single_value<Color>());
  }
  if (mode == int(ExtendMode::Zero)) {
    if (coord.x < 0 || coord.y < 0 || coord.x >= size.x || coord.y >= size.y) {
      return float4(0.0f);
    }
    return float4(src.load_pixel<Color>(coord));
  }
  if (mode == int(ExtendMode::Clamp)) {
    return float4(src.load_pixel<Color>(math::clamp(coord, int2(0), size - int2(1))));
  }
  if (mode == int(ExtendMode::Repeat)) {
    const int2 w(((coord.x % size.x) + size.x) % size.x, ((coord.y % size.y) + size.y) % size.y);
    return float4(src.load_pixel<Color>(w));
  }
  const int2 period = 2 * size;
  int2 m(((coord.x % period.x) + period.x) % period.x,
         ((coord.y % period.y) + period.y) % period.y);
  m = math::min(m, period - int2(1) - m);
  return float4(src.load_pixel<Color>(math::clamp(m, int2(0), size - int2(1))));
}

static float4 bilinear_cpu(const Result &src, const float2 uv, const int2 size, const int mode)
{
  if (src.is_single_value()) {
    return float4(src.get_single_value<Color>());
  }
  const float2 pos = uv * float2(size) - float2(0.5f);
  const int2 p0(int(std::floor(pos.x)), int(std::floor(pos.y)));
  const float2 f = pos - float2(p0);
  const float4 c00 = fetch_extended_cpu(src, p0, size, mode);
  const float4 c10 = fetch_extended_cpu(src, p0 + int2(1, 0), size, mode);
  const float4 c01 = fetch_extended_cpu(src, p0 + int2(0, 1), size, mode);
  const float4 c11 = fetch_extended_cpu(src, p0 + int2(1, 1), size, mode);
  return math::interpolate(math::interpolate(c00, c10, f.x), math::interpolate(c01, c11, f.x), f.y);
}

static float cross2_cpu(const float2 a, const float2 b)
{
  return a.x * b.y - a.y * b.x;
}

static float solve_s_from_t_cpu(const float2 E,
                                const float2 F,
                                const float2 G,
                                const float2 H,
                                const float t,
                                bool &ok)
{
  const float2 D = E + t * G;
  const float2 R = H - t * F;
  const float den = math::dot(D, D);
  if (den > 1e-10f) {
    ok = true;
    return math::dot(R, D) / den;
  }
  ok = false;
  return 0.0f;
}

static bool solve_bilinear_2x2_cpu(const float2 uv,
                                   const float2 p00,
                                   const float2 p10,
                                   const float2 p01,
                                   const float2 p11,
                                   float2 &out_st)
{
  const float2 E = p10 - p00;
  const float2 F = p01 - p00;
  const float2 G = p11 - p10 - p01 + p00;
  const float2 H = uv - p00;

  const float det_c = cross2_cpu(E + 0.5f * G, F + 0.5f * G);
  const float k2 = cross2_cpu(G, F);
  const float k1 = cross2_cpu(E, F) + cross2_cpu(H, G);
  const float k0 = cross2_cpu(H, E);

  if (std::abs(k2) < 1e-6f) {
    if (std::abs(k1) < 1e-8f) {
      out_st = uv;
      return false;
    }
    const float t = -k0 / k1;
    bool ok = false;
    const float s = solve_s_from_t_cpu(E, F, G, H, t, ok);
    out_st = ok ? float2(s, t) : uv;
    return ok;
  }

  const float disc = k1 * k1 - 4.0f * k0 * k2;
  if (disc < 0.0f) {
    const float t_fold = -k1 / (2.0f * k2);
    bool ok_fold = false;
    const float s_fold = solve_s_from_t_cpu(E, F, G, H, t_fold, ok_fold);
    out_st = ok_fold ? float2(s_fold, t_fold) : uv;
    return false;
  }

  const float sq = std::sqrt(disc);
  const float sgn_k1 = (k1 >= 0.0f) ? 1.0f : -1.0f;
  const float q = -0.5f * (k1 + sgn_k1 * sq);
  const float t_a = (std::abs(q) > 1e-10f) ? (k0 / q) : ((-k1 + sq) / (2.0f * k2));
  const float t_b = q / k2;

  bool ok_a = false;
  bool ok_b = false;
  const float s_a = solve_s_from_t_cpu(E, F, G, H, t_a, ok_a);
  const float s_b = solve_s_from_t_cpu(E, F, G, H, t_b, ok_b);

  if (!ok_a && !ok_b) {
    out_st = uv;
    return false;
  }

  const bool in_a = ok_a && (s_a >= -1e-4f && s_a <= 1.0001f && t_a >= -1e-4f && t_a <= 1.0001f);
  const bool in_b = ok_b && (s_b >= -1e-4f && s_b <= 1.0001f && t_b >= -1e-4f && t_b <= 1.0001f);

  bool pick_a = false;
  if (in_a != in_b) {
    pick_a = in_a;
  }
  else if (!ok_b) {
    pick_a = true;
  }
  else if (!ok_a) {
    pick_a = false;
  }
  else if (std::abs(det_c) > 1e-6f) {
    const float det_a = cross2_cpu(E + t_a * G, F + s_a * G);
    const float det_b = cross2_cpu(E + t_b * G, F + s_b * G);
    const bool ori_a = (det_a * det_c) >= 0.0f;
    const bool ori_b = (det_b * det_c) >= 0.0f;
    if (ori_a != ori_b) {
      pick_a = ori_a;
    }
    else {
      const float2 da = float2(s_a, t_a) - float2(0.5f);
      const float2 db = float2(s_b, t_b) - float2(0.5f);
      pick_a = math::dot(da, da) <= math::dot(db, db);
    }
  }
  else {
    const float2 da = float2(s_a, t_a) - float2(0.5f);
    const float2 db = float2(s_b, t_b) - float2(0.5f);
    pick_a = math::dot(da, da) <= math::dot(db, db);
  }

  out_st = pick_a ? float2(s_a, t_a) : float2(s_b, t_b);
  return true;
}

static float3 bernstein2_cpu(const float t)
{
  const float omt = 1.0f - t;
  return float3(omt * omt, 2.0f * omt * t, t * t);
}

static float3 dbernstein2_cpu(const float t)
{
  return float3(-2.0f * (1.0f - t), 2.0f * (1.0f - 2.0f * t), 2.0f * t);
}

static float2 eval_bezier_3x3_cpu(const float2 st,
                                  const float2 off_bl,
                                  const float2 off_b,
                                  const float2 off_br,
                                  const float2 off_l,
                                  const float2 off_c,
                                  const float2 off_r,
                                  const float2 off_tl,
                                  const float2 off_t,
                                  const float2 off_tr)
{
  const float3 bx = bernstein2_cpu(st.x);
  const float3 by = bernstein2_cpu(st.y);
  const float2 row0 = off_bl * bx.x + off_b * bx.y + off_br * bx.z;
  const float2 row1 = off_l * bx.x + off_c * bx.y + off_r * bx.z;
  const float2 row2 = off_tl * bx.x + off_t * bx.y + off_tr * bx.z;
  return st + row0 * by.x + row1 * by.y + row2 * by.z;
}

static void eval_bezier_3x3_jac_cpu(const float2 st,
                                    const float2 off_bl,
                                    const float2 off_b,
                                    const float2 off_br,
                                    const float2 off_l,
                                    const float2 off_c,
                                    const float2 off_r,
                                    const float2 off_tl,
                                    const float2 off_t,
                                    const float2 off_tr,
                                    float2 &out_f,
                                    float2 &out_dfds,
                                    float2 &out_dfdt)
{
  const float3 bx = bernstein2_cpu(st.x);
  const float3 by = bernstein2_cpu(st.y);
  const float3 dbx = dbernstein2_cpu(st.x);
  const float3 dby = dbernstein2_cpu(st.y);

  const float2 row0 = off_bl * bx.x + off_b * bx.y + off_br * bx.z;
  const float2 row1 = off_l * bx.x + off_c * bx.y + off_r * bx.z;
  const float2 row2 = off_tl * bx.x + off_t * bx.y + off_tr * bx.z;
  out_f = st + row0 * by.x + row1 * by.y + row2 * by.z;

  const float2 drow0 = off_bl * dbx.x + off_b * dbx.y + off_br * dbx.z;
  const float2 drow1 = off_l * dbx.x + off_c * dbx.y + off_r * dbx.z;
  const float2 drow2 = off_tl * dbx.x + off_t * dbx.y + off_tr * dbx.z;
  out_dfds = float2(1.0f, 0.0f) + drow0 * by.x + drow1 * by.y + drow2 * by.z;
  out_dfdt = float2(0.0f, 1.0f) + row0 * dby.x + row1 * dby.y + row2 * dby.z;
}

static bool solve_bezier_3x3_cpu(const float2 uv,
                                 const float2 off_bl,
                                 const float2 off_b,
                                 const float2 off_br,
                                 const float2 off_l,
                                 const float2 off_c,
                                 const float2 off_r,
                                 const float2 off_tl,
                                 const float2 off_t,
                                 const float2 off_tr,
                                 float2 &out_st)
{
  auto eval_pt = [&](const float2 pt) {
    return eval_bezier_3x3_cpu(
        pt, off_bl, off_b, off_br, off_l, off_c, off_r, off_tl, off_t, off_tr);
  };

  float2 f_c, dfds_c, dfdt_c;
  eval_bezier_3x3_jac_cpu(float2(0.5f, 0.5f),
                          off_bl,
                          off_b,
                          off_br,
                          off_l,
                          off_c,
                          off_r,
                          off_tl,
                          off_t,
                          off_tr,
                          f_c,
                          dfds_c,
                          dfdt_c);
  const float det_c = cross2_cpu(dfds_c, dfdt_c);

  std::array<float2, 27> cands{};
  std::array<float, 27> cand_errs{};
  int cand_count = 0;

  cands[cand_count] = uv;
  const float2 d_uv = uv - eval_pt(uv);
  cand_errs[cand_count] = math::dot(d_uv, d_uv);
  cand_count++;

  float2 bil_st = uv;
  if (solve_bilinear_2x2_cpu(uv,
                             float2(0.0f, 0.0f) + off_bl,
                             float2(1.0f, 0.0f) + off_br,
                             float2(0.0f, 1.0f) + off_tl,
                             float2(1.0f, 1.0f) + off_tr,
                             bil_st))
  {
    cands[cand_count] = bil_st;
    const float2 d_bil = uv - eval_pt(bil_st);
    cand_errs[cand_count] = math::dot(d_bil, d_bil);
    cand_count++;
  }

  for (int j = 0; j < 5; j++) {
    const float tj = 0.05f + 0.9f * (float(j) / 4.0f);
    for (int i = 0; i < 5; i++) {
      const float si = 0.05f + 0.9f * (float(i) / 4.0f);
      const float2 pt(si, tj);
      const float2 d_pt = uv - eval_pt(pt);
      cands[cand_count] = pt;
      cand_errs[cand_count] = math::dot(d_pt, d_pt);
      cand_count++;
    }
  }

  std::array<float2, 4> seeds{};
  int num_seeds = 0;
  for (int pass = 0; pass < 4; pass++) {
    int best_idx = -1;
    float best_e = 1e30f;
    for (int idx = 0; idx < cand_count; idx++) {
      bool too_close = false;
      for (int s = 0; s < num_seeds; s++) {
        const float2 diff = cands[idx] - seeds[s];
        if (math::dot(diff, diff) < 0.04f) {
          too_close = true;
          break;
        }
      }
      if (!too_close && cand_errs[idx] < best_e) {
        best_e = cand_errs[idx];
        best_idx = idx;
      }
    }
    if (best_idx < 0) {
      break;
    }
    seeds[num_seeds] = cands[best_idx];
    num_seeds++;
  }

  int best_tier = -1;
  float best_score = 1e30f;
  float2 best_solution = seeds[0];
  bool any_converged = false;

  for (int s = 0; s < num_seeds; s++) {
    float2 st = seeds[s];
    for (int iter = 0; iter < 16; iter++) {
      float2 F, dFds, dFdt;
      eval_bezier_3x3_jac_cpu(
          st, off_bl, off_b, off_br, off_l, off_c, off_r, off_tl, off_t, off_tr, F, dFds, dFdt);
      const float2 res = uv - F;
      if (math::dot(res, res) < 1e-12f) {
        break;
      }
      const float det = cross2_cpu(dFds, dFdt);
      if (std::abs(det) < 1e-7f) {
        break;
      }
      const float2 delta = float2(cross2_cpu(res, dFdt), cross2_cpu(dFds, res)) / det;
      const float step_len = math::length(delta);
      const float scale = math::min(1.0f, 0.35f / math::max(step_len, 1e-6f));
      st += delta * scale;
    }

    float2 final_f, final_dfds, final_dfdt;
    eval_bezier_3x3_jac_cpu(st,
                            off_bl,
                            off_b,
                            off_br,
                            off_l,
                            off_c,
                            off_r,
                            off_tl,
                            off_t,
                            off_tr,
                            final_f,
                            final_dfds,
                            final_dfdt);
    const float2 final_res = uv - final_f;
    const float err_sq = math::dot(final_res, final_res);
    const bool converged = err_sq < 4e-6f;
    const bool in_bounds = (st.x >= -1e-4f && st.x <= 1.0001f && st.y >= -1e-4f &&
                            st.y <= 1.0001f);
    const float final_det = cross2_cpu(final_dfds, final_dfdt);
    const bool ori_ok = (std::abs(det_c) <= 1e-6f) || ((final_det * det_c) >= 0.0f);

    int tier = 0;
    if (converged && in_bounds && ori_ok) {
      tier = 3;
    }
    else if (converged && in_bounds) {
      tier = 2;
    }
    else if (converged) {
      tier = 1;
    }

    const float2 d_center = st - float2(0.5f);
    const float score = (tier >= 1) ? math::dot(d_center, d_center) : err_sq;
    if (tier > best_tier || (tier == best_tier && score < best_score)) {
      best_tier = tier;
      best_score = score;
      best_solution = st;
      any_converged = converged;
    }
    if (tier == 3) {
      break;
    }
  }

  out_st = best_solution;
  return any_converged;
}

class LatticeDeformOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &src = this->get_input("Image"_ustr);
    if (!src.is_single_value() && src.is_allocated()) {
      return src.domain();
    }
    return this->context().get_compositing_domain();
  }

  float2 read_xy(const char *name) const
  {
    if (!this->has_input(name)) {
      return float2(0.0f);
    }
    const float3 v = this->get_input(UString(name)).get_single_value_default<float3>();
    return float2(v.x, v.y);
  }

  void execute() override
  {
    Result &output = this->get_result("Result"_ustr);
    if (!this->is_result_needed("Result"_ustr)) {
      return;
    }

    if (this->context().use_gpu()) {
      this->execute_gpu();
    }
    else {
      this->execute_cpu();
    }
  }

  void execute_gpu()
  {
    gpu::Shader *shader = this->context().get_shader("compositor_lattice_deform");
    GPU_shader_bind(shader);

    const Domain domain = this->compute_domain();
    const int mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;
    const int extend_mode = this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    const float2 off_bl = this->read_xy("Bottom Left");
    const float2 off_br = this->read_xy("Bottom Right");
    const float2 off_tl = this->read_xy("Top Left");
    const float2 off_tr = this->read_xy("Top Right");
    const float2 off_b = this->read_xy("Bottom");
    const float2 off_t = this->read_xy("Top");
    const float2 off_l = this->read_xy("Left");
    const float2 off_r = this->read_xy("Right");
    const float2 off_c = this->read_xy("Center");

    const Result &src = this->get_input("Image"_ustr);

    GPU_shader_uniform_2iv(shader, "output_size", domain.data_size);
    GPU_shader_uniform_2fv(shader, "off_bl", off_bl);
    GPU_shader_uniform_2fv(shader, "off_br", off_br);
    GPU_shader_uniform_2fv(shader, "off_tl", off_tl);
    GPU_shader_uniform_2fv(shader, "off_tr", off_tr);
    GPU_shader_uniform_2fv(shader, "off_b", off_b);
    GPU_shader_uniform_2fv(shader, "off_t", off_t);
    GPU_shader_uniform_2fv(shader, "off_l", off_l);
    GPU_shader_uniform_2fv(shader, "off_r", off_r);
    GPU_shader_uniform_2fv(shader, "off_c", off_c);
    GPU_shader_uniform_1i(shader, "mode_3x3", mode == int(LatticeMode::Bezier3x3) ? 1 : 0);
    GPU_shader_uniform_1i(shader, "extend_mode", extend_mode);
    GPU_shader_uniform_1i(shader, "input_is_single", src.is_single_value() ? 1 : 0);

    gpu::Texture *single_tx = src.bind_as_texture_or_single_value(shader, "source_tx");

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);
    output.bind_as_image(shader, "result_img");

    compute_dispatch_threads_at_least(shader, domain.data_size);

    src.unbind_as_texture_or_single_value(single_tx);
    output.unbind_as_image();
    GPU_shader_unbind();
  }

  void execute_cpu()
  {
    const Domain domain = this->compute_domain();
    const int2 out_size = domain.data_size;
    const Result &src = this->get_input("Image"_ustr);
    const int2 src_size = src.is_single_value() ? int2(1) : src.domain().data_size;

    const bool is_3x3 = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value ==
                        int(LatticeMode::Bezier3x3);
    const int extend_mode = this->get_input("Extend Mode"_ustr).get_single_value_default<MenuValue>().value;

    const float2 off_bl = this->read_xy("Bottom Left");
    const float2 off_br = this->read_xy("Bottom Right");
    const float2 off_tl = this->read_xy("Top Left");
    const float2 off_tr = this->read_xy("Top Right");
    const float2 off_b = this->read_xy("Bottom");
    const float2 off_t = this->read_xy("Top");
    const float2 off_l = this->read_xy("Left");
    const float2 off_r = this->read_xy("Right");
    const float2 off_c = this->read_xy("Center");

    Result &output = this->get_result("Result"_ustr);
    output.allocate_texture(domain);

    parallel_for(out_size, [&](const int2 texel) {
      const float2 uv = (float2(texel) + float2(0.5f)) / float2(out_size);
      float2 src_uv = uv;
      bool valid = true;
      if (!is_3x3) {
        valid = solve_bilinear_2x2_cpu(uv,
                                       float2(0.0f, 0.0f) + off_bl,
                                       float2(1.0f, 0.0f) + off_br,
                                       float2(0.0f, 1.0f) + off_tl,
                                       float2(1.0f, 1.0f) + off_tr,
                                       src_uv);
      }
      else {
        valid = solve_bezier_3x3_cpu(
            uv, off_bl, off_b, off_br, off_l, off_c, off_r, off_tl, off_t, off_tr, src_uv);
      }
      if (extend_mode == int(ExtendMode::Zero) &&
          (!valid || (src.is_single_value() &&
                      (src_uv.x < 0.0f || src_uv.x > 1.0f || src_uv.y < 0.0f || src_uv.y > 1.0f))))
      {
        output.store_pixel(texel, Color(0.0f, 0.0f, 0.0f, 0.0f));
        return;
      }
      output.store_pixel(texel, Color(bilinear_cpu(src, src_uv, src_size, extend_mode)));
    });
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new LatticeDeformOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeLatticeDeform"_ustr);
  ntype.ui_name = "Lattice Deform";
  ntype.ui_description = "Deform a 2D image with a 2x2 corner or 3x3 Bezier lattice";
  ntype.nclass = NODE_CLASS_DISTORT;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_lattice_deform_cc
