/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Each same-color 4-connected component is one island. That island's OBB is
 * mapped to UV by the Origin / Scale menus. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"

#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "BLT_translation.hh"

#include "GPU_compute.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "NOD_menu_value.hh"

#include "gpu_shader_create_info.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_island_uv_cc {

enum class IslandUVOrigin : int {
  Center = 0,
  BottomLeft = 1,
};

enum class IslandUVScale : int {
  Fit01 = 0,
  RealSize = 1,
};

static const EnumPropertyItem origin_items[] = {
    {int(IslandUVOrigin::Center),
     "CENTER",
     0,
     N_("Center"),
     N_("UV (0,0) is this island's OBB center (Fit 0-1 → [-0.5, 0.5])")},
    {int(IslandUVOrigin::BottomLeft),
     "BOTTOM_LEFT",
     0,
     N_("Bottom Left"),
     N_("UV (0,0) is this island's OBB bottom-left (Fit 0-1 → [0, 1])")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem scale_items[] = {
    {int(IslandUVScale::Fit01),
     "FIT_0_1",
     0,
     N_("Fit 0-1"),
     N_("Stretch this island's OBB to a unit range (Center: [-0.5, 0.5], Bottom Left: [0, 1])")},
    {int(IslandUVScale::RealSize),
     "REAL_SIZE",
     0,
     N_("Real Size"),
     N_("Keep this island's real size in the texture's 0-1 UV (a quarter-wide island spans 0.25)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Color>("ID"_ustr)
      .default_value({0.0f, 0.0f, 0.0f, 1.0f})
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_domain_priority(1)
      .description(
          "Color or ID image. Each 4-connected block of the same color is one island. "
          "Near-black / ID 0 is background");
  b.add_output<decl::Vector>("UV"_ustr)
      .structure_type(StructureType::Dynamic)
      .description(
          "Per-island UV. Each connected same-color blob has its own OBB mapping");

  b.add_input<decl::Int>("Integer ID"_ustr)
      .default_value(-1)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .compositor_domain_priority(0)
      .description("Optional integer region labels, with negative IDs treated as background");

  b.add_input<decl::Menu>("Origin"_ustr)
      .default_value(IslandUVOrigin::Center)
      .static_items(origin_items)
      .optional_label()
      .description("Where UV (0,0) sits on this island's OBB");
  b.add_input<decl::Menu>("Scale"_ustr)
      .default_value(IslandUVScale::Fit01)
      .static_items(scale_items)
      .optional_label()
      .description(
          "Fit: normalize this island. Real Size: use texture 0-1 units, no per-island stretch");
}

using namespace blender::compositor;

struct IslandFrame {
  float2 center = float2(0.0f);
  float2 axis_u = float2(1.0f, 0.0f);
  float2 axis_v = float2(0.0f, 1.0f);
  float u_min = 0.0f;
  float u_max = 0.0f;
  float v_min = 0.0f;
  float v_max = 0.0f;
  int count = 0;
  bool valid = false;
};

static const Result &cpu_view(const Result &src, Result &storage)
{
  if (!src.is_single_value() && src.is_stored_on_gpu()) {
    storage = src.download_to_cpu();
    return storage;
  }
  return src;
}

static uint32_t pack_rgb8(const float r, const float g, const float b)
{
  auto q = [](const float v) -> uint32_t {
    if (!std::isfinite(v)) {
      return 0;
    }
    return uint32_t(std::clamp(int(math::round(v * 255.0f)), 0, 255));
  };
  return (q(r) << 16) | (q(g) << 8) | q(b);
}

/* 0 = background. Same color → same key. */
static uint32_t pixel_key(const Result &input, const int2 texel)
{
  switch (input.type()) {
    case ResultType::Color: {
      const Color c = input.load_pixel<Color>(texel);
      const float a = std::isfinite(c.a) ? c.a : 1.0f;
      const float peak = math::max(c.r, math::max(c.g, c.b)) * a;
      if (!std::isfinite(peak) || peak <= 0.001f) {
        return 0;
      }
      return pack_rgb8(c.r, c.g, c.b);
    }
    case ResultType::Float: {
      const float v = input.load_pixel<float>(texel);
      if (!std::isfinite(v) || v <= 0.0f) {
        return 0;
      }
      return uint32_t(math::max(int(math::round(v)), 0));
    }
    case ResultType::Int: {
      const int v = input.load_pixel<int>(texel);
      return v > 0 ? uint32_t(v) : 0;
    }
    case ResultType::Float3: {
      const float3 v = input.load_pixel<float3>(texel);
      const float peak = math::max(v.x, math::max(v.y, v.z));
      if (!std::isfinite(peak) || peak <= 0.001f) {
        return 0;
      }
      return pack_rgb8(v.x, v.y, v.z);
    }
    case ResultType::Float2: {
      const float2 v = input.load_pixel<float2>(texel);
      if (!std::isfinite(v.x) || v.x <= 0.0f) {
        return 0;
      }
      return uint32_t(math::max(int(math::round(v.x)), 0));
    }
    default:
      return 0;
  }
}

static Vector<float2> convex_hull_2d(Span<float2> pts)
{
  if (pts.size() <= 2) {
    Vector<float2> h;
    h.extend(pts);
    return h;
  }
  Vector<float2> p;
  p.extend(pts);
  std::sort(p.begin(), p.end(), [](const float2 &a, const float2 &b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
  });
  /* Dedup. */
  int w = 1;
  for (int i = 1; i < p.size(); i++) {
    if (math::distance_squared(p[i], p[w - 1]) > 1.0e-8f) {
      p[w++] = p[i];
    }
  }
  p.resize(w);
  if (p.size() <= 2) {
    return p;
  }

  auto cross = [](const float2 &o, const float2 &a, const float2 &b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  };
  Vector<float2> hull;
  hull.reserve(p.size() + 1);
  for (const float2 &pt : p) {
    while (hull.size() >= 2 &&
           cross(hull[hull.size() - 2], hull.last(), pt) <= 0.0f)
    {
      hull.pop_last();
    }
    hull.append(pt);
  }
  const int lower = hull.size() + 1;
  for (int i = p.size() - 2; i >= 0; i--) {
    const float2 &pt = p[i];
    while (hull.size() >= lower &&
           cross(hull[hull.size() - 2], hull.last(), pt) <= 0.0f)
    {
      hull.pop_last();
    }
    hull.append(pt);
  }
  if (!hull.is_empty()) {
    hull.pop_last();
  }
  return hull;
}

static bool min_area_obb(const Span<float2> pts, IslandFrame &frame)
{
  frame.count = pts.size();
  if (pts.is_empty()) {
    return false;
  }
  if (pts.size() == 1) {
    frame.center = pts[0];
    frame.axis_u = float2(1.0f, 0.0f);
    frame.axis_v = float2(0.0f, 1.0f);
    frame.u_min = 0.0f;
    frame.u_max = 0.0f;
    frame.v_min = 0.0f;
    frame.v_max = 0.0f;
    frame.valid = true;
    return true;
  }

  const Vector<float2> hull = convex_hull_2d(pts);
  const Span<float2> src = hull.size() >= 2 ? hull.as_span() : pts;

  float best_area = std::numeric_limits<float>::max();
  float2 best_u(1.0f, 0.0f);
  float2 best_v(0.0f, 1.0f);
  float best_umin = 0.0f, best_umax = 0.0f, best_vmin = 0.0f, best_vmax = 0.0f;

  const int nedge = src.size();
  const int trials = math::max(nedge, 1);
  for (int e = 0; e < trials; e++) {
    float2 axis_u;
    if (nedge >= 2) {
      axis_u = src[(e + 1) % nedge] - src[e];
      if (math::length_squared(axis_u) < 1.0e-12f) {
        continue;
      }
      axis_u = math::normalize(axis_u);
    }
    else {
      axis_u = float2(1.0f, 0.0f);
    }
    if (axis_u.x < 0.0f) {
      axis_u = -axis_u;
    }
    float2 axis_v(-axis_u.y, axis_u.x);
    if (axis_v.y < 0.0f) {
      axis_v = -axis_v;
    }

    float umin = std::numeric_limits<float>::max();
    float umax = -std::numeric_limits<float>::max();
    float vmin = umin;
    float vmax = umax;
    for (const float2 &pt : src) {
      const float du = math::dot(pt, axis_u);
      const float dv = math::dot(pt, axis_v);
      umin = math::min(umin, du);
      umax = math::max(umax, du);
      vmin = math::min(vmin, dv);
      vmax = math::max(vmax, dv);
    }
    const float area = math::max(umax - umin, 0.0f) * math::max(vmax - vmin, 0.0f);
    if (area < best_area) {
      best_area = area;
      best_u = axis_u;
      best_v = axis_v;
      best_umin = umin;
      best_umax = umax;
      best_vmin = vmin;
      best_vmax = vmax;
    }
  }

  frame.axis_u = best_u;
  frame.axis_v = best_v;
  /* Project every pixel (not just hull) so the OBB covers the whole island. */
  frame.u_min = std::numeric_limits<float>::max();
  frame.u_max = -std::numeric_limits<float>::max();
  frame.v_min = frame.u_min;
  frame.v_max = frame.u_max;
  double cx = 0.0, cy = 0.0;
  for (const float2 &pt : pts) {
    cx += double(pt.x);
    cy += double(pt.y);
    const float du = math::dot(pt, frame.axis_u);
    const float dv = math::dot(pt, frame.axis_v);
    frame.u_min = math::min(frame.u_min, du);
    frame.u_max = math::max(frame.u_max, du);
    frame.v_min = math::min(frame.v_min, dv);
    frame.v_max = math::max(frame.v_max, dv);
  }
  frame.center = float2(float(cx / double(pts.size())), float(cy / double(pts.size())));
  frame.valid = true;
  return true;
}

class IslandUVOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  bool execute_gpu(const Result &input_in,
                   Result &image_out,
                   const bool use_integer,
                   const IslandUVOrigin origin,
                   const IslandUVScale scale)
  {
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    if (size.x <= 0 || size.y <= 0) {
      return false;
    }

    image_out.allocate_texture(domain);
    const gpu::TextureFormat out_fmt = Result::gpu_texture_format(image_out.type(),
                                                                  image_out.precision());

    /* key_mode: 0=Int(use_integer), 1=Color, 2=Float, 3=Int(ID), 4=Float3, 5=Float2 */
    int key_mode = 1;
    if (use_integer) {
      key_mode = 0;
    }
    else {
      switch (input_in.type()) {
        case ResultType::Color:
          key_mode = 1;
          break;
        case ResultType::Float:
          key_mode = 2;
          break;
        case ResultType::Int:
          key_mode = 3;
          break;
        case ResultType::Float3:
          key_mode = 4;
          break;
        case ResultType::Float2:
          key_mode = 5;
          break;
        default:
          image_out.release();
          return false;
      }
    }

    const std::string key_sh_name = "iuv_keys:" + std::to_string(key_mode);
    gpu::Shader *key_sh = gte_cached_compute_shader(key_sh_name, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.sampler(0, ELEM(key_mode, 0, 3) ? ImageType::Int2D : ImageType::Float2D, "in_tx");
      info.storage_buf(0, Qualifier::write, "uint", "keys[]");
      std::string src = R"GLSL(
uint pack_rgb8(vec3 c)
{
  uint r = uint(clamp(int(round(c.r * 255.0)), 0, 255));
  uint g = uint(clamp(int(round(c.g * 255.0)), 0, 255));
  uint b = uint(clamp(int(round(c.b * 255.0)), 0, 255));
  return (r << 16u) | (g << 8u) | b;
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint k = 0u;
)GLSL";
      if (key_mode == 0) {
        src += "  int id = texelFetch(in_tx, p, 0).x;\n"
               "  k = (id < 0) ? 0u : uint(id) + 1u;\n";
      }
      else if (key_mode == 3) {
        src += "  int id = texelFetch(in_tx, p, 0).x;\n"
               "  k = (id > 0) ? uint(id) : 0u;\n";
      }
      else if (key_mode == 1) {
        src += "  vec4 c = texelFetch(in_tx, p, 0);\n"
               "  float a = (isnan(c.a) || isinf(c.a)) ? 1.0 : c.a;\n"
               "  float peak = max(c.r, max(c.g, c.b)) * a;\n"
               "  if (!isnan(peak) && !isinf(peak) && peak > 0.001) { k = pack_rgb8(c.rgb); }\n";
      }
      else if (key_mode == 4) {
        src += "  vec3 v = texelFetch(in_tx, p, 0).xyz;\n"
               "  float peak = max(v.x, max(v.y, v.z));\n"
               "  if (!isnan(peak) && !isinf(peak) && peak > 0.001) { k = pack_rgb8(v); }\n";
      }
      else {
        src += "  float v = texelFetch(in_tx, p, 0).x;\n"
               "  if (!isnan(v) && !isinf(v) && v > 0.0) { k = uint(max(int(round(v)), 0)); }\n";
      }
      src += "  keys[p.y * sz.x + p.x] = k;\n}\n";
      info.compute_source_generated = src;
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    gpu::Shader *mom_sh = gte_cached_compute_shader("iuv_moments", []() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.storage_buf(0, Qualifier::read, "uint", "labels[]");
      info.storage_buf(1, Qualifier::read_write, "uint", "stats[]");
      info.compute_source_generated = R"GLSL(
void add_f(uint idx, float v)
{
  if (v == 0.0) { return; }
  uint old_u = stats[idx];
  while (true) {
    uint new_u = floatBitsToUint(uintBitsToFloat(old_u) + v);
    uint prev = atomicCompSwap(stats[idx], old_u, new_u);
    if (prev == old_u) { break; }
    old_u = prev;
  }
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint cid = labels[p.y * sz.x + p.x];
  if (cid == 0xFFFFFFFFu) { return; }
  float u = (float(p.x) + 0.5) / float(sz.x);
  float v = (float(p.y) + 0.5) / float(sz.y);
  uint base = cid * 6u;
  atomicAdd(stats[base + 0u], 1u);
  add_f(base + 1u, u);
  add_f(base + 2u, v);
  add_f(base + 3u, u * u);
  add_f(base + 4u, u * v);
  add_f(base + 5u, v * v);
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    gpu::Shader *axes_sh = gte_cached_compute_shader("iuv_axes", []() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(64, 1);
      info.push_constant(Type::int_t, "num_islands");
      info.storage_buf(0, Qualifier::read, "uint", "stats[]");
      info.storage_buf(1, Qualifier::write, "float", "axes[]");
      info.compute_source_generated = R"GLSL(
void main()
{
  int cid = int(gl_GlobalInvocationID.x);
  if (cid >= num_islands) { return; }
  uint base = uint(cid) * 6u;
  float cnt = max(float(stats[base + 0u]), 1.0);
  float cx = uintBitsToFloat(stats[base + 1u]) / cnt;
  float cy = uintBitsToFloat(stats[base + 2u]) / cnt;
  float cxx = uintBitsToFloat(stats[base + 3u]) / cnt - cx * cx;
  float cxy = uintBitsToFloat(stats[base + 4u]) / cnt - cx * cy;
  float cyy = uintBitsToFloat(stats[base + 5u]) / cnt - cy * cy;
  vec2 au = vec2(1.0, 0.0);
  if (abs(cxy) > 1e-10 || abs(cxx - cyy) > 1e-10) {
    float theta = 0.5 * atan(2.0 * cxy, cxx - cyy);
    au = vec2(cos(theta), sin(theta));
  }
  if (au.x < 0.0) { au = -au; }
  vec2 av = vec2(-au.y, au.x);
  if (av.y < 0.0) { av = -av; }
  uint ab = uint(cid) * 4u;
  axes[ab + 0u] = au.x;
  axes[ab + 1u] = au.y;
  axes[ab + 2u] = av.x;
  axes[ab + 3u] = av.y;
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    gpu::Shader *bnd_sh = gte_cached_compute_shader("iuv_bounds", []() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.storage_buf(0, Qualifier::read, "uint", "labels[]");
      info.storage_buf(1, Qualifier::read, "float", "axes[]");
      info.storage_buf(2, Qualifier::read_write, "uint", "bounds[]");
      info.compute_source_generated = R"GLSL(
uint float_to_ordered(float f)
{
  uint u = floatBitsToUint(f == 0.0 ? 0.0 : f);
  return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint cid = labels[p.y * sz.x + p.x];
  if (cid == 0xFFFFFFFFu) { return; }
  vec2 uv = vec2((float(p.x) + 0.5) / float(sz.x), (float(p.y) + 0.5) / float(sz.y));
  uint ab = cid * 4u;
  vec2 au = vec2(axes[ab + 0u], axes[ab + 1u]);
  vec2 av = vec2(axes[ab + 2u], axes[ab + 3u]);
  float du = dot(uv, au);
  float dv = dot(uv, av);
  atomicMax(bounds[ab + 0u], ~float_to_ordered(du));
  atomicMax(bounds[ab + 1u], float_to_ordered(du));
  atomicMax(bounds[ab + 2u], ~float_to_ordered(dv));
  atomicMax(bounds[ab + 3u], float_to_ordered(dv));
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    const std::string out_key = "iuv_write:" + std::to_string(int(out_fmt));
    gpu::Shader *out_sh = gte_cached_compute_shader(out_key, [&]() -> gpu::Shader * {
      using namespace blender::gpu::shader;
      ShaderCreateInfo info("pyGPU_Shader");
      info.local_group_size(16, 16);
      info.push_constant(Type::int2_t, "sz");
      info.push_constant(Type::int_t, "origin_mode");
      info.push_constant(Type::int_t, "scale_mode");
      info.storage_buf(0, Qualifier::read, "uint", "labels[]");
      info.storage_buf(1, Qualifier::read, "float", "axes[]");
      info.storage_buf(2, Qualifier::read, "uint", "bounds[]");
      info.image(0, out_fmt, Qualifier::write, ImageReadWriteType::Float2D, "out_img");
      info.compute_source_generated = R"GLSL(
float ordered_to_float(uint o)
{
  uint u = (o & 0x80000000u) != 0u ? (o & 0x7FFFFFFFu) : ~o;
  return uintBitsToFloat(u);
}
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= sz.x || p.y >= sz.y) { return; }
  uint cid = labels[p.y * sz.x + p.x];
  if (cid == 0xFFFFFFFFu) {
    imageStore(out_img, p, vec4(0.0, 0.0, 0.0, 1.0));
    return;
  }
  vec2 uv = vec2((float(p.x) + 0.5) / float(sz.x), (float(p.y) + 0.5) / float(sz.y));
  uint ab = cid * 4u;
  vec2 au = vec2(axes[ab + 0u], axes[ab + 1u]);
  vec2 av = vec2(axes[ab + 2u], axes[ab + 3u]);
  float umin = ordered_to_float(~bounds[ab + 0u]);
  float umax = ordered_to_float(bounds[ab + 1u]);
  float vmin = ordered_to_float(~bounds[ab + 2u]);
  float vmax = ordered_to_float(bounds[ab + 3u]);
  float du = dot(uv, au);
  float dv = dot(uv, av);
  float u_ext = max(umax - umin, 1e-6);
  float v_ext = max(vmax - vmin, 1e-6);
  float u_c = 0.5 * (umin + umax);
  float v_c = 0.5 * (vmin + vmax);
  float u = 0.0;
  float v = 0.0;
  if (scale_mode == 0) {
    if (origin_mode == 0) { u = (du - u_c) / u_ext; v = (dv - v_c) / v_ext; }
    else { u = (du - umin) / u_ext; v = (dv - vmin) / v_ext; }
  }
  else if (origin_mode == 0) {
    u = du - u_c; v = dv - v_c;
  }
  else {
    u = du - umin; v = dv - vmin;
  }
  imageStore(out_img, p, vec4(u, v, 0.0, 1.0));
}
)GLSL";
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    });

    if (!key_sh || !mom_sh || !axes_sh || !bnd_sh || !out_sh) {
      image_out.release();
      return false;
    }

    const size_t n_bytes = size_t(size.x) * size_t(size.y) * sizeof(uint32_t);
    gpu::StorageBuf *keys_ssbo = GPU_storagebuf_create_ex(
        n_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "iuv_keys");
    gpu::StorageBuf *labels_ssbo = GPU_storagebuf_create_ex(
        n_bytes, nullptr, GPU_USAGE_DEVICE_ONLY, "iuv_labels");

    GPU_shader_bind(key_sh);
    GPU_shader_uniform_2iv(key_sh, "sz", size);
    input_in.bind_as_texture(key_sh, "in_tx");
    GPU_storagebuf_bind(keys_ssbo, 0);
    compute_dispatch_threads_at_least(key_sh, size);
    GPU_storagebuf_unbind(keys_ssbo);
    input_in.unbind_as_texture();
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    const uint32_t num_islands = gte_gpu_ccl_compact(keys_ssbo, labels_ssbo, size, false);
    GPU_storagebuf_free(keys_ssbo);

    if (num_islands == 0u) {
      const float4 zero(0.0f);
      GPU_texture_clear(image_out.gpu_texture(), GPU_DATA_FLOAT, zero);
      GPU_storagebuf_free(labels_ssbo);
      GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
      return true;
    }

    gpu::StorageBuf *stats_ssbo = GPU_storagebuf_create_ex(
        size_t(num_islands) * 6 * sizeof(uint32_t), nullptr, GPU_USAGE_DEVICE_ONLY, "iuv_stats");
    gpu::StorageBuf *axes_ssbo = GPU_storagebuf_create_ex(
        size_t(num_islands) * 4 * sizeof(float), nullptr, GPU_USAGE_DEVICE_ONLY, "iuv_axes");
    gpu::StorageBuf *bounds_ssbo = GPU_storagebuf_create_ex(
        size_t(num_islands) * 4 * sizeof(uint32_t), nullptr, GPU_USAGE_DEVICE_ONLY, "iuv_bounds");
    GPU_storagebuf_clear_to_zero(stats_ssbo);
    GPU_storagebuf_clear_to_zero(bounds_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(mom_sh);
    GPU_shader_uniform_2iv(mom_sh, "sz", size);
    GPU_storagebuf_bind(labels_ssbo, 0);
    GPU_storagebuf_bind(stats_ssbo, 1);
    compute_dispatch_threads_at_least(mom_sh, size);
    GPU_storagebuf_unbind(stats_ssbo);
    GPU_storagebuf_unbind(labels_ssbo);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(axes_sh);
    GPU_shader_uniform_1i(axes_sh, "num_islands", int(num_islands));
    GPU_storagebuf_bind(stats_ssbo, 0);
    GPU_storagebuf_bind(axes_ssbo, 1);
    GPU_compute_dispatch(axes_sh, (int(num_islands) + 63) / 64, 1, 1);
    GPU_storagebuf_unbind(axes_ssbo);
    GPU_storagebuf_unbind(stats_ssbo);
    GPU_shader_unbind();
    GPU_storagebuf_free(stats_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(bnd_sh);
    GPU_shader_uniform_2iv(bnd_sh, "sz", size);
    GPU_storagebuf_bind(labels_ssbo, 0);
    GPU_storagebuf_bind(axes_ssbo, 1);
    GPU_storagebuf_bind(bounds_ssbo, 2);
    compute_dispatch_threads_at_least(bnd_sh, size);
    GPU_storagebuf_unbind(bounds_ssbo);
    GPU_storagebuf_unbind(axes_ssbo);
    GPU_storagebuf_unbind(labels_ssbo);
    GPU_shader_unbind();
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(out_sh);
    GPU_shader_uniform_2iv(out_sh, "sz", size);
    GPU_shader_uniform_1i(out_sh, "origin_mode", int(origin));
    GPU_shader_uniform_1i(out_sh, "scale_mode", int(scale));
    GPU_storagebuf_bind(labels_ssbo, 0);
    GPU_storagebuf_bind(axes_ssbo, 1);
    GPU_storagebuf_bind(bounds_ssbo, 2);
    image_out.bind_as_image(out_sh, "out_img");
    compute_dispatch_threads_at_least(out_sh, size);
    image_out.unbind_as_image();
    GPU_storagebuf_unbind(bounds_ssbo);
    GPU_storagebuf_unbind(axes_ssbo);
    GPU_storagebuf_unbind(labels_ssbo);
    GPU_shader_unbind();

    GPU_storagebuf_free(labels_ssbo);
    GPU_storagebuf_free(axes_ssbo);
    GPU_storagebuf_free(bounds_ssbo);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    return true;
  }

  void execute() override
  {
    const bNodeSocket *integer_socket = bke::node_find_socket(
        this->node(), SOCK_IN, "Integer ID"_ustr);
    const bool use_integer = integer_socket && integer_socket->is_logically_linked();
    const Result &input_in = this->get_input(use_integer ? "Integer ID" : "ID");
    Result &image_out = this->get_result("UV");
    const IslandUVOrigin origin = IslandUVOrigin(
        this->get_input("Origin").get_single_value_default<MenuValue>().value);
    const IslandUVScale scale = IslandUVScale(
        this->get_input("Scale").get_single_value_default<MenuValue>().value);
    if (input_in.is_single_value()) {
      image_out.allocate_single_value();
      image_out.set_single_value(float3(0.0f));
      return;
    }

    if (this->context().use_gpu() &&
        this->execute_gpu(input_in, image_out, use_integer, origin, scale))
    {
      return;
    }

    Result input_storage(this->context());
    const Result &input = cpu_view(input_in, input_storage);
    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    const int w = size.x;
    const int h = size.y;
    const int n = w * h;

    Result cpu_out = this->context().create_result(ResultType::Float3);
    cpu_out.allocate_texture(domain, false, ResultStorageType::CPUImage);

    Array<uint32_t> keys(n);
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        const int2 texel(x, y);
        if (use_integer) {
          const int id = input.load_pixel<int>(texel);
          keys[y * w + x] = id < 0 ? 0u : uint32_t(id) + 1u;
        }
        else {
          keys[y * w + x] = pixel_key(input, texel);
        }
      }
    }

    /* 4-connected components of the same color. Each blob is its own island. */
    Array<int> labels(n, 0);
    Vector<Vector<float2>> islands;
    islands.append({}); /* label 0 unused */
    Vector<int2> stack;
    stack.reserve(256);
    const int2 delta[4] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1)};

    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        const int i0 = y * w + x;
        if (labels[i0] != 0 || keys[i0] == 0) {
          continue;
        }
        const uint32_t k = keys[i0];
        const int label = islands.size();
        Vector<float2> pts;
        stack.clear();
        stack.append(int2(x, y));
        labels[i0] = label;
        while (!stack.is_empty()) {
          const int2 p = stack.pop_last();
          /* Work in the texture's 0-1 UV, not pixel indices. */
          pts.append(float2((float(p.x) + 0.5f) / float(w), (float(p.y) + 0.5f) / float(h)));
          for (const int2 d : delta) {
            const int nx = p.x + d.x;
            const int ny = p.y + d.y;
            if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
              continue;
            }
            const int ni = ny * w + nx;
            if (labels[ni] != 0 || keys[ni] != k) {
              continue;
            }
            labels[ni] = label;
            stack.append(int2(nx, ny));
          }
        }
        islands.append(std::move(pts));
      }
    }

    Array<IslandFrame> frames(islands.size());
    for (int i = 1; i < islands.size(); i++) {
      min_area_obb(islands[i].as_span(), frames[i]);
    }

    parallel_for(size, [&](const int2 texel) {
      const int label = labels[texel.y * w + texel.x];
      if (label <= 0 || label >= frames.size() || !frames[label].valid) {
        cpu_out.store_pixel(texel, float3(0.0f));
        return;
      }
      const IslandFrame &frame = frames[label];
      const float2 p((float(texel.x) + 0.5f) / float(w), (float(texel.y) + 0.5f) / float(h));
      const float du = math::dot(p, frame.axis_u);
      const float dv = math::dot(p, frame.axis_v);
      const float u_ext = math::max(frame.u_max - frame.u_min, 1.0e-6f);
      const float v_ext = math::max(frame.v_max - frame.v_min, 1.0e-6f);
      const float u_c = 0.5f * (frame.u_min + frame.u_max);
      const float v_c = 0.5f * (frame.v_min + frame.v_max);

      float u = 0.0f;
      float v = 0.0f;
      if (scale == IslandUVScale::Fit01) {
        if (origin == IslandUVOrigin::Center) {
          /* OBB fills [-0.5, 0.5], (0,0) at this island's center. */
          u = (du - u_c) / u_ext;
          v = (dv - v_c) / v_ext;
        }
        else {
          /* OBB fills [0, 1], (0,0) at this island's bottom-left. */
          u = (du - frame.u_min) / u_ext;
          v = (dv - frame.v_min) / v_ext;
        }
      }
      else if (origin == IslandUVOrigin::Center) {
        /* Real size in texture 0-1 UV. Island width 0.25 → U spans 0.25. */
        u = du - u_c;
        v = dv - v_c;
      }
      else {
        u = du - frame.u_min;
        v = dv - frame.v_min;
      }
      cpu_out.store_pixel(texel, float3(u, v, 0.0f));
    });

    if (this->context().use_gpu()) {
      Result gpu_out = cpu_out.upload_to_gpu(true);
      image_out.share_data(gpu_out);
      gpu_out.release();
    }
    else {
      image_out.share_data(cpu_out);
    }
    cpu_out.release();
    if (input_storage.is_allocated()) {
      input_storage.release();
    }
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new IslandUVOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeIslandUV"_ustr);
  ntype.ui_name = "Island UV";
  ntype.ui_description =
      "Each same-color connected island gets its own UV from that island's OBB. "
      "Origin: OBB center (0 at center) or bottom-left (0 at min). "
      "Fit 0-1 normalizes the island; Real Size keeps its size in the texture 0-1 UV";
  ntype.nclass = NODE_CLASS_CONVERTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_island_uv_cc
