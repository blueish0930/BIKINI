/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

#include "BLI_array.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_task.hh"

#include "GPU_batch.hh"
#include "GPU_compute.hh"
#include "GPU_framebuffer.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"
#include "gpu_shader_create_info.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"
#include "COM_utilities.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_height_to_caustics_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Color>("Caustics"_ustr)
      .structure_type(StructureType::Dynamic)
      .description("Refractive caustic light irradiance map");

  b.add_input<decl::Float>("Height"_ustr)
      .default_value(0.5f)
      .hide_value()
      .structure_type(StructureType::Dynamic)
      .description("Refractive surface heightfield");
  b.add_input<decl::Float>("Height Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Vertical height scale in local/image-space units");
  b.add_input<decl::Float>("Depth"_ustr)
      .default_value(0.5f)
      .min(0.01f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description("Distance from refractive surface to caustic receiver plane in image-space units");
  b.add_input<decl::Float>("IOR"_ustr)
      .default_value(1.333f)
      .min(1.0f)
      .max(3.0f)
      .structure_type(StructureType::Single)
      .description("Index of refraction (1.333 for water, 1.5 for glass)");
  b.add_input<decl::Vector>("Light Direction"_ustr)
      .default_value({0.0f, 0.0f, 1.0f})
      .structure_type(StructureType::Single)
      .description("Direction toward the light source (+Z = overhead)");
  b.add_input<decl::Float>("Intensity"_ustr)
      .default_value(0.25f)
      .min(0.0f)
      .max(10.0f)
      .structure_type(StructureType::Single)
      .description(
          "Baseline exposure / caustics brightness (0.2-0.3 keeps flat regions dark grey so "
          "bright cusps pop)");
  b.add_input<decl::Float>("Dispersion"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .max(0.5f)
      .structure_type(StructureType::Single)
      .description("Prismatic chromatic dispersion (0 = monochrome, 0.05 = natural water)");
  b.add_input<decl::Int>("Spectral Bands"_ustr)
      .default_value(24)
      .min(1)
      .max(64)
      .structure_type(StructureType::Single)
      .description(
          "Number of continuous Cauchy spectral wavelengths rasterized in hardware (auto-1 when "
          "Dispersion is 0)");
}

static gpu::Shader *caustics_rast_shader_get()
{
  return gte_cached_compute_shader("gte_height_to_caustics_rast_v2", []() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    StageInterfaceInfo iface("caustics_hw_iface", "");
    iface.flat(Type::float3_t, "v_color");
    iface.flat(Type::float2_t, "v_p0");
    iface.flat(Type::float2_t, "v_p1");
    iface.flat(Type::float2_t, "v_p2");
    iface.flat(Type::float_t, "v_area");

    ShaderCreateInfo info("pyGPU_Shader");
    info.builtins(BuiltinBits::VERTEX_ID | BuiltinBits::INSTANCE_ID | BuiltinBits::FRAG_COORD);
    info.vertex_out(iface);
    info.fragment_out(0, Type::float4_t, "fragColor");
    info.sampler(0, ImageType::Float2D, "rays_tx");
    info.push_constant(Type::int2_t, "u_grid_size");
    info.push_constant(Type::int_t, "u_bands");
    info.push_constant(Type::float4_t, "u_inv_norm_exp");

    info.vertex_source_generated = R"GLSL(
vec3 spectrum_rgb(float t)
{
  float dr1 = (t - 0.16) / 0.15;
  float dr2 = (t - 0.96) / 0.07;
  float dg  = (t - 0.50) / 0.16;
  float db  = (t - 0.83) / 0.15;
  float r = exp(-0.5 * dr1 * dr1) + 0.14 * exp(-0.5 * dr2 * dr2);
  float g = exp(-0.5 * dg * dg);
  float b = exp(-0.5 * db * db);
  return vec3(r, g, b);
}

/* Expand triangle conservatively by `pad` pixels along outward bisectors so hardware rasterizer
 * invokes the fragment shader on every pixel whose 1x1 square overlaps the true triangle. */
vec2 expand_corner(vec2 p_cur, vec2 p_prev, vec2 p_next, float sign_w, float pad)
{
  vec2 e_prev = p_cur - p_prev;
  vec2 e_next = p_next - p_cur;
  float l_prev = length(e_prev);
  float l_next = length(e_next);
  if (l_prev < 1e-5 || l_next < 1e-5) {
    return p_cur;
  }
  /* Outward unit normals for CCW (sign_w > 0) or CW (sign_w < 0). */
  vec2 n_prev = sign_w * vec2(e_prev.y, -e_prev.x) / l_prev;
  vec2 n_next = sign_w * vec2(e_next.y, -e_next.x) / l_next;
  vec2 bis = n_prev + n_next;
  float bl = length(bis);
  vec2 dir = (bl > 1e-4) ? (bis / bl) : n_prev;
  float cos_a = max(dot(dir, n_prev), 0.15);
  return p_cur + dir * (pad / cos_a);
}

void main()
{
  int cell_id = gl_VertexID / 6;
  int v_in_cell = gl_VertexID - cell_id * 6;
  int tri_id = v_in_cell / 3;
  int corner = v_in_cell - tri_id * 3;

  int gx = u_grid_size.x;
  int gy = u_grid_size.y;
  int ix = cell_id % gx;
  int iy = cell_id / gx;
  int nx = (ix + 1) % gx;
  int ny = (iy + 1) % gy;

  int band = gl_InstanceID;
  float t = (float(band) + 0.5) / float(max(u_bands, 1));
  float tc = (u_bands > 1) ? (0.68 * t + 0.32 * t * t) : 0.5;

  vec4 ar = texelFetch(rays_tx, ivec2(ix, iy), 0);
  vec4 br = texelFetch(rays_tx, ivec2(nx, iy), 0);
  vec4 cr = texelFetch(rays_tx, ivec2(nx, ny), 0);
  vec4 dr = texelFetch(rays_tx, ivec2(ix, ny), 0);

  vec2 base = vec2(float(ix), float(iy));
  vec2 pa = base + ar.xy + tc * ar.zw;
  vec2 pb = base + vec2(1.0, 0.0) + br.xy + tc * br.zw;
  vec2 pc = base + vec2(1.0, 1.0) + cr.xy + tc * cr.zw;
  vec2 pd = base + vec2(0.0, 1.0) + dr.xy + tc * dr.zw;

  vec2 p0 = pa;
  vec2 p1 = (tri_id == 0) ? pb : pc;
  vec2 p2 = (tri_id == 0) ? pc : pd;

  /* Wrap triangle into [0, gx] x [0, gy] based on centroid so tiling stays seamless. */
  vec2 res = vec2(float(gx), float(gy));
  vec2 centroid_p = (p0 + p1 + p2) * (1.0 / 3.0);
  vec2 shift = floor(centroid_p / res) * res;
  p0 -= shift;
  p1 -= shift;
  p2 -= shift;

  float s2 = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
  float area = 0.5 * abs(s2);
  float sign_w = (s2 >= 0.0) ? 1.0 : -1.0;

  v_color = (u_bands > 1) ? (spectrum_rgb(t) * u_inv_norm_exp.xyz) : vec3(u_inv_norm_exp.w);
  v_p0 = p0;
  v_p1 = p1;
  v_p2 = p2;
  v_area = area;

  /* Conservative 1.5px expansion guarantees every overlapping 1x1 pixel square (including acute
   * vertices) enters the fragment shader -> zero missed pixels, zero moire, exact 1.0 energy. */
  vec2 p_out;
  if (area < 1e-4) {
    /* Tiny degenerate focus cusp: emit a large pad triangle covering all 4 bilinear neighbors. */
    vec2 c = (p0 + p1 + p2) * (1.0 / 3.0);
    p_out = (corner == 0) ? (c + vec2(-1.5, -1.5)) :
            ((corner == 1) ? (c + vec2(4.0, -1.5)) : (c + vec2(-1.5, 4.0)));
  }
  else if (corner == 0) {
    p_out = expand_corner(p0, p2, p1, sign_w, 1.5);
  }
  else if (corner == 1) {
    p_out = expand_corner(p1, p0, p2, sign_w, 1.5);
  }
  else {
    p_out = expand_corner(p2, p1, p0, sign_w, 1.5);
  }

  vec2 ndc = (p_out / res) * 2.0 - 1.0;
  gl_Position = vec4(ndc, 0.0, 1.0);
}
)GLSL";

    info.fragment_source_generated = R"GLSL(
float edge_integral(vec2 a, vec2 b)
{
  float dy = b.y - a.y;
  if (abs(dy) < 1e-7) {
    return 0.0;
  }
  float at_bot = -a.y / dy;
  float at_top = (1.0 - a.y) / dy;
  float start = max(min(at_bot, at_top), 0.0);
  float stop = min(max(at_bot, at_top), 1.0);
  if (stop <= start) {
    return 0.0;
  }
  float x0 = mix(a.x, b.x, start);
  float x1 = mix(a.x, b.x, stop);
  float low = min(x0, x1);
  float high = max(x0, x1);
  float left = clamp(low, 0.0, 1.0);
  float right = clamp(high, 0.0, 1.0);
  float mean = 0.5 * (left + right);
  if (high - low >= 1e-7 && (low < 0.0 || high > 1.0)) {
    float integral = mean * (right - left) + max(high - max(low, 1.0), 0.0);
    mean = integral / (high - low);
  }
  return dy * (stop - start) * mean;
}

void main()
{
  vec2 o = floor(gl_FragCoord.xy);
  float w = 0.0;
  if (v_area < 1e-4) {
    /* Degenerate cusp: exact bilinear weight on the 1x1 pixel square containing centroid. */
    vec2 c = (v_p0 + v_p1 + v_p2) * (1.0 / 3.0) - vec2(0.5);
    vec2 d = abs(o - c);
    w = max(1.0 - d.x, 0.0) * max(1.0 - d.y, 0.0);
  }
  else {
    vec2 a = v_p0 - o;
    vec2 b = v_p1 - o;
    vec2 c = v_p2 - o;
    float cov = abs(edge_integral(a, b) + edge_integral(b, c) + edge_integral(c, a));
    w = min(cov, v_area) / v_area;
  }
  if (w <= 0.0) {
    discard;
  }
  fragColor = vec4(v_color * w, 0.0);
}
)GLSL";

    try {
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    }
    catch (...) {
      return nullptr;
    }
  });
}

static gpu::Shader *caustics_snell_shader_get()
{
  static const char *k_snell_src = R"GLSL(
float read_height(vec2 uv)
{
  /* Exact corner-aligned bilinear sampling matching Wrangle buffer(Height, u*w - 0.5, v*h - 0.5, "repeat"). */
  return texture(height_tx, uv).r;
}

vec2 trace_ior(vec3 normal, float dist_u, float pixels_per_unit, float ior, vec3 incoming)
{
  float cosine = -dot(incoming, normal);
  float eta = 1.0 / max(ior, 1.0);
  float k = 1.0 - eta * eta * (1.0 - cosine * cosine);
  vec3 dir = eta * incoming + (eta * cosine - sqrt(max(k, 0.0))) * normal;
  if (cosine <= 0.0 || k < 0.0 || dir.z >= -0.0001 || dist_u < 0.0) {
    return vec2(0.0);
  }
  float travel = dist_u * pixels_per_unit / -dir.z;
  return dir.xy * travel;
}

void main()
{
  ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
  if (gid.x >= u_size.x || gid.y >= u_size.y) {
    return;
  }
  vec2 inv_sz = 1.0 / vec2(u_size);
  vec2 uv = vec2(gid) * inv_sz;
  float ppu = float(min(u_size.x, u_size.y));
  float gx = read_height(uv + vec2(inv_sz.x, 0.0)) - read_height(uv - vec2(inv_sz.x, 0.0));
  float gy = read_height(uv + vec2(0.0, inv_sz.y)) - read_height(uv - vec2(0.0, inv_sz.y));
  float h_scale = u_params.x;
  float depth = u_params.y;
  float ior = u_params.z;
  float disp = u_params.w;

  vec3 normal = normalize(vec3(-gx * 0.5 * ppu * h_scale, -gy * 0.5 * ppu * h_scale, 1.0));
  float h0 = read_height(uv);
  float dist_u = depth + (h0 - 0.5) * h_scale;
  vec3 incoming = u_light_dir.xyz;

  float ior_r = max(ior - 0.867 * disp, 1.001);
  float ior_v = max(ior + 1.805 * disp, 1.001);
  vec2 hit_r = trace_ior(normal, dist_u, ppu, ior_r, incoming);
  vec2 hit_v = trace_ior(normal, dist_u, ppu, ior_v, incoming);
  imageStore(rays_out, gid, vec4(hit_r.x, hit_r.y, hit_v.x - hit_r.x, hit_v.y - hit_r.y));
}
)GLSL";

  return gte_cached_compute_shader("gte_height_to_caustics_snell_v2", []() -> gpu::Shader * {
    using namespace blender::gpu::shader;
    ShaderCreateInfo info("pyGPU_Shader");
    info.local_group_size(16, 16);
    info.sampler(0, ImageType::Float2D, "height_tx");
    info.image(0,
               gpu::TextureFormat::SFLOAT_32_32_32_32,
               Qualifier::write,
               ImageReadWriteType::Float2D,
               "rays_out");
    info.push_constant(Type::int2_t, "u_size");
    info.push_constant(Type::float4_t, "u_params");
    info.push_constant(Type::float4_t, "u_light_dir");
    info.compute_source_generated = k_snell_src;
    try {
      return GPU_shader_create_from_info_python(
          reinterpret_cast<const GPUShaderCreateInfo *>(&info));
    }
    catch (...) {
      return nullptr;
    }
  });
}

using namespace blender::compositor;

static inline uint32_t hash_u32(uint32_t v)
{
  v ^= v >> 16u;
  v *= 0x7feb352du;
  v ^= v >> 15u;
  v *= 0x846ca68bu;
  v ^= v >> 16u;
  return v;
}

static inline float hash_01(const int x, const int y, const int s, const uint32_t salt)
{
  const uint32_t h = hash_u32(uint32_t(x) * 0x9e3779b9u ^ uint32_t(y) * 0x85ebca6bu ^
                              uint32_t(s) * 0xc2b2ae35u ^ salt);
  return float(h & 0x00ffffffu) / 16777216.0f;
}

/* Smooth continuous CIE-inspired spectral RGB response for u in [0, 1] (red -> violet). */
static inline float3 spectral_rgb(const float u)
{
  const float r = std::exp(-18.0f * (u - 0.16f) * (u - 0.16f)) +
                  0.22f * std::exp(-24.0f * (u - 0.88f) * (u - 0.88f));
  const float g = std::exp(-16.0f * (u - 0.50f) * (u - 0.50f));
  const float b = std::exp(-18.0f * (u - 0.82f) * (u - 0.82f));
  return float3(r, g, b);
}

static inline float3 refract_vec(const float3 &inc, const float3 &n, const float eta)
{
  const float cosi = -math::dot(n, inc);
  const float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
  if (k < 0.0f) {
    return float3(0.0f);
  }
  return eta * inc + (eta * cosi - std::sqrt(k)) * n;
}

class HeightToCausticsOperation : public NodeOperation {
 public:
  using NodeOperation::NodeOperation;

  Domain compute_domain() override
  {
    const Result &h = this->get_input("Height"_ustr);
    if (!h.is_single_value()) {
      return h.domain();
    }
    return this->context().get_compositing_domain();
  }

  bool execute_gpu(gpu::Texture *height_tx,
                   Result &output,
                   const Domain &domain,
                   const float height_scale,
                   const float depth,
                   const float ior,
                   const float3 &light_dir,
                   const float intensity,
                   const float dispersion,
                   const int spectral_bands)
  {
    gpu::Shader *snell_shader = caustics_snell_shader_get();
    gpu::Shader *rast_shader = caustics_rast_shader_get();
    if (!snell_shader || !rast_shader) {
      return false;
    }

    const int2 size = domain.data_size;
    const float l_len = math::length(light_dir);
    float3 inc_ray = (l_len > 1e-5f) ? (-light_dir / l_len) : float3(0.0f, 0.0f, -1.0f);
    if (inc_ray.z > -0.1f) {
      inc_ray = math::normalize(float3(inc_ray.x, inc_ray.y, -0.1f));
    }

    /* Pass 1: Compute per-corner refracted ray offsets (hitR.xy, hitV.xy - hitR.xy). */
    gpu::Texture *rays_tx = GPU_texture_create_2d(
        "caustics_rays",
        size.x,
        size.y,
        1,
        gpu::TextureFormat::SFLOAT_32_32_32_32,
        GPU_TEXTURE_USAGE_SHADER_READ | GPU_TEXTURE_USAGE_SHADER_WRITE,
        nullptr);
    if (!rays_tx) {
      return false;
    }

    GPUSamplerState height_sampler = GPUSamplerState::default_sampler();
    height_sampler.filtering = GPU_SAMPLER_FILTERING_LINEAR;
    height_sampler.extend_x = GPU_SAMPLER_EXTEND_MODE_REPEAT;
    height_sampler.extend_yz = GPU_SAMPLER_EXTEND_MODE_REPEAT;
    GPU_shader_bind(snell_shader);
    GPU_texture_bind_ex(height_tx,
                        height_sampler,
                        GPU_shader_get_sampler_binding(snell_shader, "height_tx"));
    GPU_texture_image_bind(rays_tx, GPU_shader_get_sampler_binding(snell_shader, "rays_out"));

    const int2 u_size = size;
    const float4 u_params(height_scale, depth, ior, dispersion);
    const float4 u_light_dir(inc_ray.x, inc_ray.y, inc_ray.z, 0.0f);
    GPU_shader_uniform_int_ex(
        snell_shader, GPU_shader_get_uniform(snell_shader, "u_size"), 2, 1, &u_size.x);
    GPU_shader_uniform_float_ex(
        snell_shader, GPU_shader_get_uniform(snell_shader, "u_params"), 4, 1, &u_params.x);
    GPU_shader_uniform_float_ex(
        snell_shader, GPU_shader_get_uniform(snell_shader, "u_light_dir"), 4, 1, &u_light_dir.x);

    GPU_compute_dispatch(snell_shader, (size.x + 15) / 16, (size.y + 15) / 16, 1);
    GPU_memory_barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS | GPU_BARRIER_TEXTURE_FETCH);
    GPU_texture_image_unbind(rays_tx);
    GPU_texture_unbind(height_tx);
    GPU_shader_unbind();

    /* Pass 2: Hardware-rasterized instanced spectral triangles with additive ROP blending. */
    output.allocate_texture(domain, true, ResultStorageType::GPUImage);
    gpu::Texture *out_tx = output.gpu_texture();
    if (!out_tx) {
      GPU_texture_free(rays_tx);
      return false;
    }

    const int bands = (dispersion > 1e-5f) ? math::clamp(spectral_bands, 1, 64) : 1;
    const float half_exp = 0.5f * intensity;

    /* Exact spectral normalization matching the vertex shader's spectrum_rgb(t). */
    float3 norm_w(0.0f);
    for (int k = 0; k < bands; k++) {
      const float t = (float(k) + 0.5f) / float(bands);
      const float dr1 = (t - 0.16f) / 0.15f;
      const float dr2 = (t - 0.96f) / 0.07f;
      const float dg = (t - 0.50f) / 0.16f;
      const float db = (t - 0.83f) / 0.15f;
      norm_w.x += std::exp(-0.5f * dr1 * dr1) + 0.14f * std::exp(-0.5f * dr2 * dr2);
      norm_w.y += std::exp(-0.5f * dg * dg);
      norm_w.z += std::exp(-0.5f * db * db);
    }
    const float4 u_inv_norm_exp(half_exp / math::max(norm_w.x, 1e-5f),
                                half_exp / math::max(norm_w.y, 1e-5f),
                                half_exp / math::max(norm_w.z, 1e-5f),
                                half_exp);

    const GPUDepthTest prev_depth = GPU_depth_test_get();
    const bool prev_depth_mask = GPU_depth_mask_get();
    const GPUFaceCullTest prev_cull = GPU_face_culling_get();
    const GPUBlend prev_blend = GPU_blend_get();

    gpu::FrameBuffer *fb = nullptr;
    GPU_framebuffer_ensure_config(&fb, {GPU_ATTACHMENT_NONE, GPU_ATTACHMENT_TEXTURE(out_tx)});
    GPU_clip_control_unit_range(false);
    GPU_scissor_test(false);
    GPU_color_mask(true, true, true, true);
    GPU_depth_mask(false);
    GPU_framebuffer_bind(fb);
    GPU_framebuffer_clear_color(fb, double4(0.0, 0.0, 0.0, 1.0));

    GPU_depth_test(GPU_DEPTH_NONE);
    GPU_face_culling(GPU_CULL_NONE);
    GPU_blend(GPU_BLEND_ADDITIVE_PREMULT);

    gpu::Batch *batch = GPU_batch_create_procedural(GPU_PRIM_TRIS, size.x * size.y * 6);
    GPU_shader_bind(rast_shader);
    GPU_batch_set_shader(batch, rast_shader);
    GPU_texture_bind_ex(rays_tx,
                        GPUSamplerState::default_sampler(),
                        GPU_shader_get_sampler_binding(rast_shader, "rays_tx"));
    GPU_shader_uniform_int_ex(
        rast_shader, GPU_shader_get_uniform(rast_shader, "u_grid_size"), 2, 1, &u_size.x);
    GPU_shader_uniform_int_ex(
        rast_shader, GPU_shader_get_uniform(rast_shader, "u_bands"), 1, 1, &bands);
    GPU_shader_uniform_float_ex(rast_shader,
                                GPU_shader_get_uniform(rast_shader, "u_inv_norm_exp"),
                                4,
                                1,
                                &u_inv_norm_exp.x);

    GPU_batch_draw_instance_range(batch, 0, bands);

    GPU_texture_unbind(rays_tx);
    GPU_shader_unbind();
    GPU_batch_discard(batch);
    GPU_framebuffer_restore();
    GPU_framebuffer_free(fb);

    GPU_depth_test(prev_depth);
    GPU_depth_mask(prev_depth_mask);
    GPU_face_culling(prev_cull);
    GPU_blend(prev_blend);
    GPU_memory_barrier(GPU_BARRIER_FRAMEBUFFER | GPU_BARRIER_TEXTURE_FETCH);

    GPU_texture_free(rays_tx);
    return true;
  }

  void execute() override
  {
    Result &output = this->get_result("Caustics"_ustr);
    if (!this->is_result_needed("Caustics"_ustr)) {
      return;
    }

    const Result &h_in = this->get_input("Height"_ustr);
    const float intensity = math::max(
        this->get_input("Intensity"_ustr).get_single_value_default<float>(), 0.0f);
    if (h_in.is_single_value()) {
      output.allocate_single_value();
      output.set_single_value(Color(intensity, intensity, intensity, 1.0f));
      return;
    }

    const Domain domain = this->compute_domain();
    const int2 size = domain.data_size;
    if (size.x < 1 || size.y < 1) {
      output.allocate_single_value();
      output.set_single_value(Color(intensity, intensity, intensity, 1.0f));
      return;
    }

    const float height_scale = math::max(
        this->get_input("Height Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float depth = math::clamp(
        this->get_input("Depth"_ustr).get_single_value_default<float>(), 0.01f, 10.0f);
    const float ior = math::clamp(
        this->get_input("IOR"_ustr).get_single_value_default<float>(), 1.0f, 3.0f);
    const float3 light_dir = this->get_input("Light Direction"_ustr).get_single_value_default<float3>();
    const float dispersion = math::clamp(
        this->get_input("Dispersion"_ustr).get_single_value_default<float>(), 0.0f, 0.5f);
    const int spectral_bands = math::clamp(
        this->get_input("Spectral Bands"_ustr).get_single_value_default<int>(), 1, 64);

    if (this->context().use_gpu() && h_in.is_stored_on_gpu() && h_in.gpu_texture() != nullptr) {
      if (this->execute_gpu(h_in.gpu_texture(),
                            output,
                            domain,
                            height_scale,
                            depth,
                            ior,
                            light_dir,
                            intensity,
                            dispersion,
                            spectral_bands))
      {
        return;
      }
    }

    const int64_t pixel_count = int64_t(size.x) * int64_t(size.y);

    /* 1. Read heightfield into a contiguous float buffer. */
    Array<float> height_raw(pixel_count, 0.0f);
    if (h_in.is_stored_on_gpu() && h_in.gpu_texture()) {
      GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);
      const size_t read_bytes = GPU_texture_read_size_get(h_in.gpu_texture(), GPU_DATA_FLOAT, 0);
      const size_t floats_per_pixel = math::max(
          size_t(1), read_bytes / (size_t(pixel_count) * sizeof(float)));
      if (floats_per_pixel == 1) {
        GPU_texture_read(h_in.gpu_texture(), GPU_DATA_FLOAT, 0, height_raw.data());
      }
      else {
        Array<float> tmp(pixel_count * int64_t(floats_per_pixel), 0.0f);
        GPU_texture_read(h_in.gpu_texture(), GPU_DATA_FLOAT, 0, tmp.data());
        for (int64_t i = 0; i < pixel_count; i++) {
          height_raw[i] = tmp[i * int64_t(floats_per_pixel)];
        }
      }
    }
    else {
      threading::parallel_for(IndexRange(size.y), 32, [&](const IndexRange y_range) {
        for (const int y : y_range) {
          for (int x = 0; x < size.x; x++) {
            height_raw[int64_t(y) * size.x + x] = h_in.load_pixel<float>(int2(x, y));
          }
        }
      });
    }

    /* 2. Separable 5x5 Gaussian pre-smooth (radius 2, sigma 1.2) + 3x3 Sobel gradient to
     * completely eliminate 8-bit height quantization banding and concentric ripple moire. */
    Array<float> height_tmp(pixel_count, 0.0f);
    Array<float> height_smooth(pixel_count, 0.0f);
    auto h_at = [&](const Array<float> &buf, const int x, const int y) -> float {
      const int cx = math::clamp(x, 0, size.x - 1);
      const int cy = math::clamp(y, 0, size.y - 1);
      return buf[int64_t(cy) * size.x + cx];
    };

    constexpr float k_gauss5[5] = {
        0.08562916f, 0.24266760f, 0.34340648f, 0.24266760f, 0.08562916f};

    threading::parallel_for(IndexRange(size.y), 32, [&](const IndexRange y_range) {
      for (const int y : y_range) {
        const int64_t row = int64_t(y) * size.x;
        for (int x = 0; x < size.x; x++) {
          float s = 0.0f;
          for (int k = -2; k <= 2; k++) {
            s += h_at(height_raw, x + k, y) * k_gauss5[k + 2];
          }
          height_tmp[row + x] = s;
        }
      }
    });

    threading::parallel_for(IndexRange(size.y), 32, [&](const IndexRange y_range) {
      for (const int y : y_range) {
        const int64_t row = int64_t(y) * size.x;
        for (int x = 0; x < size.x; x++) {
          float s = 0.0f;
          for (int k = -2; k <= 2; k++) {
            s += h_at(height_tmp, x, y + k) * k_gauss5[k + 2];
          }
          height_smooth[row + x] = s;
        }
      }
    });

    const float scale_px = float(math::max(size.x, size.y));
    const float h_to_slope = height_scale * scale_px * 0.5f;
    const float depth_px = depth * scale_px * 0.5f;

    Array<float2> grad(pixel_count, float2(0.0f));
    threading::parallel_for(IndexRange(size.y), 32, [&](const IndexRange y_range) {
      for (const int y : y_range) {
        for (int x = 0; x < size.x; x++) {
          const float gx = (-h_at(height_smooth, x - 1, y - 1) +
                            h_at(height_smooth, x + 1, y - 1) -
                            2.0f * h_at(height_smooth, x - 1, y) +
                            2.0f * h_at(height_smooth, x + 1, y) -
                            h_at(height_smooth, x - 1, y + 1) +
                            h_at(height_smooth, x + 1, y + 1)) *
                           (0.125f * h_to_slope);
          const float gy = (-h_at(height_smooth, x - 1, y - 1) -
                            2.0f * h_at(height_smooth, x, y - 1) -
                            h_at(height_smooth, x + 1, y - 1) +
                            h_at(height_smooth, x - 1, y + 1) +
                            2.0f * h_at(height_smooth, x, y + 1) +
                            h_at(height_smooth, x + 1, y + 1)) *
                           (0.125f * h_to_slope);
          grad[int64_t(y) * size.x + x] = float2(gx, gy);
        }
      }
    });

    /* 3. High-density stratified forward photon splatting with subtle jittered CIE dispersion. */
    const float l_len = math::length(light_dir);
    float3 inc_ray = (l_len > 1e-5f) ? (-light_dir / l_len) : float3(0.0f, 0.0f, -1.0f);
    if (inc_ray.z > -0.1f) {
      inc_ray = math::normalize(float3(inc_ray.x, inc_ray.y, -0.1f));
    }

    const bool do_disp = dispersion > 1e-5f;
    const int samples_per_axis = (pixel_count <= 512 * 512) ? 4 : 3;
    const float inv_s = 1.0f / float(samples_per_axis);
    const float sample_energy = intensity / float(samples_per_axis * samples_per_axis);
    constexpr float k_fixed = 4096.0f;

    /* Compute exact normalization of continuous spectral_rgb across [0, 1] so flat areas are
     * strictly neutral grey (R = G = B = intensity). */
    float3 spec_norm(0.0f);
    constexpr int k_norm_steps = 64;
    for (int i = 0; i < k_norm_steps; i++) {
      spec_norm += spectral_rgb((float(i) + 0.5f) / float(k_norm_steps));
    }
    spec_norm /= float(k_norm_steps);
    const float3 inv_spec_norm(1.0f / math::max(spec_norm.x, 1e-5f),
                               1.0f / math::max(spec_norm.y, 1e-5f),
                               1.0f / math::max(spec_norm.z, 1e-5f));
    /* Subtle physical IOR delta matching Houdini Perturbation (0.25 * dispersion). */
    const float ior_spread = 0.25f * dispersion;

    const int channels = do_disp ? 3 : 1;
    Array<std::atomic<uint32_t>> accum(pixel_count * channels);
    for (int64_t i = 0; i < pixel_count * channels; i++) {
      accum[i].store(0u, std::memory_order_relaxed);
    }

    auto sample_grad = [&](const float x, const float y) -> float2 {
      const float cx = math::clamp(x, 0.0f, float(size.x - 1));
      const float cy = math::clamp(y, 0.0f, float(size.y - 1));
      const int x0 = int(std::floor(cx));
      const int y0 = int(std::floor(cy));
      const int x1 = math::min(x0 + 1, size.x - 1);
      const int y1 = math::min(y0 + 1, size.y - 1);
      const float fx = cx - float(x0);
      const float fy = cy - float(y0);
      const float2 g00 = grad[int64_t(y0) * size.x + x0];
      const float2 g10 = grad[int64_t(y0) * size.x + x1];
      const float2 g01 = grad[int64_t(y1) * size.x + x0];
      const float2 g11 = grad[int64_t(y1) * size.x + x1];
      return math::interpolate(math::interpolate(g00, g10, fx),
                               math::interpolate(g01, g11, fx),
                               fy);
    };

    auto splat_mono = [&](const float2 q, const float w) {
      const int x0 = int(std::floor(q.x));
      const int y0 = int(std::floor(q.y));
      const float fx = q.x - float(x0);
      const float fy = q.y - float(y0);
      const float w00 = (1.0f - fx) * (1.0f - fy) * w;
      const float w10 = fx * (1.0f - fy) * w;
      const float w01 = (1.0f - fx) * fy * w;
      const float w11 = fx * fy * w;
      auto add_px = [&](const int px, const int py, const float val) {
        if (px >= 0 && px < size.x && py >= 0 && py < size.y && val > 0.0f) {
          accum[int64_t(py) * size.x + px].fetch_add(uint32_t(val + 0.5f),
                                                     std::memory_order_relaxed);
        }
      };
      add_px(x0, y0, w00);
      add_px(x0 + 1, y0, w10);
      add_px(x0, y0 + 1, w01);
      add_px(x0 + 1, y0 + 1, w11);
    };

    auto splat_rgb = [&](const float2 q, const float3 rgb_w) {
      const int x0 = int(std::floor(q.x));
      const int y0 = int(std::floor(q.y));
      const float fx = q.x - float(x0);
      const float fy = q.y - float(y0);
      const float b00 = (1.0f - fx) * (1.0f - fy);
      const float b10 = fx * (1.0f - fy);
      const float b01 = (1.0f - fx) * fy;
      const float b11 = fx * fy;
      auto add_px = [&](const int px, const int py, const float bw) {
        if (px >= 0 && px < size.x && py >= 0 && py < size.y && bw > 0.0f) {
          const int64_t base = (int64_t(py) * size.x + px) * 3;
          if (rgb_w.x > 0.0f) {
            accum[base + 0].fetch_add(uint32_t(rgb_w.x * bw + 0.5f), std::memory_order_relaxed);
          }
          if (rgb_w.y > 0.0f) {
            accum[base + 1].fetch_add(uint32_t(rgb_w.y * bw + 0.5f), std::memory_order_relaxed);
          }
          if (rgb_w.z > 0.0f) {
            accum[base + 2].fetch_add(uint32_t(rgb_w.z * bw + 0.5f), std::memory_order_relaxed);
          }
        }
      };
      add_px(x0, y0, b00);
      add_px(x0 + 1, y0, b10);
      add_px(x0, y0 + 1, b01);
      add_px(x0 + 1, y0 + 1, b11);
    };

    const float mono_eta = 1.0f / math::max(ior, 1.0001f);
    const int n_total_s = samples_per_axis * samples_per_axis;

    threading::parallel_for(IndexRange(size.y), 16, [&](const IndexRange y_range) {
      for (const int y : y_range) {
        for (int x = 0; x < size.x; x++) {
          const uint32_t px_hash = uint32_t(x) * 374761393u + uint32_t(y) * 668265263u;
          int s_idx = 0;
          for (int sy = 0; sy < samples_per_axis; sy++) {
            for (int sx = 0; sx < samples_per_axis; sx++, s_idx++) {
              /* Stratified jittered sub-pixel position. */
              const float jx = hash_01(x, y, s_idx, 0x12345678u);
              const float jy = hash_01(x, y, s_idx, 0x87654321u);
              const float px = float(x) + (float(sx) + jx) * inv_s - 0.5f;
              const float py = float(y) + (float(sy) + jy) * inv_s - 0.5f;
              const float2 g = sample_grad(px, py);
              const float3 n = math::normalize(float3(-g.x, -g.y, 1.0f));

              /* Continuous per-photon landing splat jitter (±0.65 px, like Houdini's
               * photonjitterradius) to eliminate regular sub-pixel lattice moire. */
              const float sjx = (hash_01(x, y, s_idx, 0x3c6ef372u) - 0.5f) * 1.3f;
              const float sjy = (hash_01(x, y, s_idx, 0xa54ff53au) - 0.5f) * 1.3f;

              if (!do_disp) {
                const float3 r = refract_vec(inc_ray, n, mono_eta);
                if (math::length_squared(r) < 1e-5f) {
                  continue;
                }
                const float rz = math::max(-r.z, 0.15f);
                const float2 q(px + (r.x / rz) * depth_px + sjx,
                               py + (r.y / rz) * depth_px + sjy);
                splat_mono(q, sample_energy * k_fixed);
              }
              else {
                /* Decorrelate wavelength stratum from (sx, sy) via per-pixel bijection so
                 * vertical/horizontal gradients never correlate with wavelength, while keeping
                 * exact 16-stratum spectral coverage per pixel. */
                const int wl_stratum = (n_total_s == 16) ?
                                           (((s_idx * 5 + 3) ^ int(px_hash & 15u)) & 15) :
                                           ((s_idx * 4 + int(px_hash % 9u)) % 9);
                const float jw = hash_01(x, y, s_idx, 0x51a7b3c9u);
                const float u_wl = (float(wl_stratum) + jw) / float(n_total_s);
                const float ch_ior = math::max(ior + (u_wl * 2.0f - 1.0f) * ior_spread, 1.001f);
                const float eta = 1.0f / ch_ior;
                const float3 r = refract_vec(inc_ray, n, eta);
                if (math::length_squared(r) < 1e-5f) {
                  continue;
                }
                const float rz = math::max(-r.z, 0.15f);
                const float2 q(px + (r.x / rz) * depth_px + sjx,
                               py + (r.y / rz) * depth_px + sjy);
                const float3 w_rgb = spectral_rgb(u_wl) * inv_spec_norm *
                                     (sample_energy * k_fixed);
                splat_rgb(q, w_rgb);
              }
            }
          }
        }
      }
    });

    /* 4. Resolve accumulated buffer into RGBA float4. */
    Array<float4> buf_a(pixel_count);
    Array<float4> buf_b(pixel_count);
    constexpr float inv_fixed = 1.0f / k_fixed;
    threading::parallel_for(IndexRange(pixel_count), 4096, [&](const IndexRange range) {
      if (!do_disp) {
        for (const int64_t i : range) {
          const float c = float(accum[i].load(std::memory_order_relaxed)) * inv_fixed;
          buf_a[i] = float4(c, c, c, 1.0f);
        }
      }
      else {
        for (const int64_t i : range) {
          const float r = float(accum[i * 3 + 0].load(std::memory_order_relaxed)) * inv_fixed;
          const float g = float(accum[i * 3 + 1].load(std::memory_order_relaxed)) * inv_fixed;
          const float b = float(accum[i * 3 + 2].load(std::memory_order_relaxed)) * inv_fixed;
          buf_a[i] = float4(r, g, b, 1.0f);
        }
      }
    });

    /* 5. Edge-preserving bilateral denoise (2 passes): eliminates Monte Carlo photon grain on
     * smooth/low-intensity background while preserving razor-sharp bright caustic cusps. */
    const float sigma_r = math::max(0.18f * intensity, 0.03f);
    const float inv_2sigma_r2 = 1.0f / (2.0f * sigma_r * sigma_r);
    constexpr float k_spatial[3] = {0.25f, 0.5f, 0.25f};

    for (int pass = 0; pass < 2; pass++) {
      const Array<float4> &src = (pass == 0) ? buf_a : buf_b;
      Array<float4> &dst = (pass == 0) ? buf_b : buf_a;
      threading::parallel_for(IndexRange(size.y), 32, [&](const IndexRange y_range) {
        for (const int y : y_range) {
          for (int x = 0; x < size.x; x++) {
            const float4 c0 = src[int64_t(y) * size.x + x];
            /* Preserve bright sharp caustic peaks (adaptive range tightens at high irradiance). */
            const float lum0 = (c0.x + c0.y + c0.z) * (1.0f / 3.0f);
            const float peak_protect = 1.0f + 4.0f * math::max(lum0 - intensity * 1.5f, 0.0f);
            const float eff_inv_r2 = inv_2sigma_r2 * peak_protect * peak_protect;

            float3 sum(0.0f);
            float w_sum = 0.0f;
            for (int dy = -1; dy <= 1; dy++) {
              const int ny = math::clamp(y + dy, 0, size.y - 1);
              const float wy = k_spatial[dy + 1];
              for (int dx = -1; dx <= 1; dx++) {
                const int nx = math::clamp(x + dx, 0, size.x - 1);
                const float4 cn = src[int64_t(ny) * size.x + nx];
                const float3 diff(cn.x - c0.x, cn.y - c0.y, cn.z - c0.z);
                const float d2 = diff.x * diff.x + diff.y * diff.y + diff.z * diff.z;
                const float w = wy * k_spatial[dx + 1] * std::exp(-d2 * eff_inv_r2);
                sum += float3(cn.x, cn.y, cn.z) * w;
                w_sum += w;
              }
            }
            const float3 out_rgb = sum / math::max(w_sum, 1e-6f);
            dst[int64_t(y) * size.x + x] = float4(out_rgb.x, out_rgb.y, out_rgb.z, 1.0f);
          }
        }
      });
    }

    if (this->context().use_gpu()) {
      output.allocate_texture(domain, true, ResultStorageType::GPUImage);
      if (output.gpu_texture()) {
        GPU_texture_update(output.gpu_texture(), GPU_DATA_FLOAT, buf_a.data());
        return;
      }
    }
    output.allocate_texture(domain, false, ResultStorageType::CPUImage);
    std::memcpy(output.cpu_data_for_write().data(),
                buf_a.data(),
                buf_a.as_span().size_in_bytes());
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new HeightToCausticsOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodeHeightToCaustics"_ustr);
  ntype.ui_name = "Height to Caustics";
  ntype.ui_description =
      "Compute refractive heightfield caustics via stratified forward photon splatting, "
      "continuous CIE spectral dispersion, and edge-preserving denoising";
  ntype.nclass = NODE_CLASS_OP_FILTER;
  ntype.declare = node_declare;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_height_to_caustics_cc
