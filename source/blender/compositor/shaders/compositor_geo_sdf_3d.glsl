/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/compositor_geo_sdf_infos.hh"

COMPUTE_SHADER_CREATE_INFO(compositor_geo_sdf_3d)

#include "gpu_shader_compositor_texture_utilities.glsl"

float aabb_dist_sq(float3 p, float3 bmin, float3 bmax)
{
  float3 d = max(max(bmin - p, float3(0.0f)), p - bmax);
  return dot(d, d);
}

/* Exact closest point squared distance from point p to triangle (a, b, c) (Ericson, RTCD 5.1.5). */
float point_triangle_dist_sq(float3 p, float3 a, float3 b, float3 c)
{
  float3 ab = b - a;
  float3 ac = c - a;
  float3 ap = p - a;

  float d1 = dot(ab, ap);
  float d2 = dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    return dot(ap, ap);
  }

  float3 bp = p - b;
  float d3 = dot(ab, bp);
  float d4 = dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    return dot(bp, bp);
  }

  float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    float v = d1 / max(d1 - d3, 1e-20f);
    float3 d = p - (a + v * ab);
    return dot(d, d);
  }

  float3 cp = p - c;
  float d5 = dot(ab, cp);
  float d6 = dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    return dot(cp, cp);
  }

  float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    float w = d2 / max(d2 - d6, 1e-20f);
    float3 d = p - (a + w * ac);
    return dot(d, d);
  }

  float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    float w = (d4 - d3) / max((d4 - d3) + (d5 - d6), 1e-20f);
    float3 d = p - (b + w * (c - b));
    return dot(d, d);
  }

  float denom = va + vb + vc;
  if (denom <= 1e-20f) {
    return min(dot(ap, ap), min(dot(bp, bp), dot(cp, cp)));
  }
  float inv_denom = 1.0f / denom;
  float v = vb * inv_denom;
  float w = vc * inv_denom;
  float3 closest = a + ab * v + ac * w;
  float3 d = p - closest;
  return dot(d, d);
}

/* Bit-exact antisymmetric 2D orientation test with symbolic perturbation (+eps_y, +eps_z)
 * for watertight +X ray-parity testing on shared edges and vertices. */
int edge_sign_yz(float2 a, float2 b)
{
  bool swap_ab = (a.x > b.x) || (a.x == b.x && a.y > b.y);
  float2 p = swap_ab ? b : a;
  float2 q = swap_ab ? a : b;
  float d = p.x * q.y - p.y * q.x;
  int s = 0;
  if (d != 0.0f) {
    s = (d > 0.0f) ? 1 : -1;
  }
  else if (p.y != q.y) {
    s = (p.y > q.y) ? 1 : -1;
  }
  else if (p.x != q.x) {
    s = (q.x > p.x) ? 1 : -1;
  }
  return swap_ab ? -s : s;
}

float query_mesh_distance(float3 p, bool compute_signed)
{
  float best_dist_sq = 3.402823466e+38f;
  int stack_node[64];
  float stack_dist[64];
  int sp = 0;

  float3 root_min = tri_bvh_buf[0].xyz;
  float3 root_max = tri_bvh_buf[1].xyz;
  stack_node[sp] = 0;
  stack_dist[sp] = aabb_dist_sq(p, root_min, root_max);
  sp++;

  while (sp > 0) {
    sp--;
    int node_idx = stack_node[sp];
    float node_d2 = stack_dist[sp];
    if (node_d2 >= best_dist_sq) {
      continue;
    }

    float4 n0 = tri_bvh_buf[node_idx * 2];
    float4 n1 = tri_bvh_buf[node_idx * 2 + 1];
    int left_or_first = floatBitsToInt(n0.w);
    int count = floatBitsToInt(n1.w);

    if (count > 0) {
      for (int i = 0; i < count; i++) {
        int base = (left_or_first + i) * 3;
        float3 a = tri_vert_buf[base + 0].xyz;
        float3 b = tri_vert_buf[base + 1].xyz;
        float3 c = tri_vert_buf[base + 2].xyz;
        float d2 = point_triangle_dist_sq(p, a, b, c);
        best_dist_sq = min(best_dist_sq, d2);
      }
    }
    else {
      int child_l = left_or_first;
      int child_r = left_or_first + 1;
      float dL = aabb_dist_sq(p, tri_bvh_buf[child_l * 2].xyz, tri_bvh_buf[child_l * 2 + 1].xyz);
      float dR = aabb_dist_sq(p, tri_bvh_buf[child_r * 2].xyz, tri_bvh_buf[child_r * 2 + 1].xyz);
      bool hit_l = dL < best_dist_sq;
      bool hit_r = dR < best_dist_sq;
      if (hit_l && hit_r) {
        if (dL < dR) {
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
        }
        else {
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
        }
      }
      else if (hit_l && sp < 64) {
        stack_node[sp] = child_l;
        stack_dist[sp] = dL;
        sp++;
      }
      else if (hit_r && sp < 64) {
        stack_node[sp] = child_r;
        stack_dist[sp] = dR;
        sp++;
      }
    }
  }

  float dist = sqrt(max(best_dist_sq, 0.0f));
  if (!compute_signed || dist <= 0.0f) {
    return dist;
  }

  /* Quick reject: points outside the mesh root AABB are guaranteed outside any closed mesh. */
  if (any(lessThan(p, root_min)) || any(greaterThan(p, root_max))) {
    return dist;
  }

  /* Watertight +X ray-parity inside/outside test using BVH2. */
  int crossings = 0;
  sp = 0;
  stack_node[sp++] = 0;

  while (sp > 0) {
    int node_idx = stack_node[--sp];
    float4 n0 = tri_bvh_buf[node_idx * 2];
    float4 n1 = tri_bvh_buf[node_idx * 2 + 1];
    float3 bmin = n0.xyz;
    float3 bmax = n1.xyz;

    if (p.x > bmax.x || p.y < bmin.y || p.y > bmax.y || p.z < bmin.z || p.z > bmax.z) {
      continue;
    }

    int left_or_first = floatBitsToInt(n0.w);
    int count = floatBitsToInt(n1.w);
    if (count > 0) {
      for (int i = 0; i < count; i++) {
        int base = (left_or_first + i) * 3;
        float3 a = tri_vert_buf[base + 0].xyz;
        float3 b = tri_vert_buf[base + 1].xyz;
        float3 c = tri_vert_buf[base + 2].xyz;
        if (max(a.x, max(b.x, c.x)) < p.x) {
          continue;
        }
        float2 yz0 = a.yz - p.yz;
        float2 yz1 = b.yz - p.yz;
        float2 yz2 = c.yz - p.yz;
        int s0 = edge_sign_yz(yz0, yz1);
        int s1 = edge_sign_yz(yz1, yz2);
        if (s0 == 0 || s0 != s1) {
          continue;
        }
        int s2 = edge_sign_yz(yz2, yz0);
        if (s1 != s2) {
          continue;
        }
        float u0 = yz1.x * yz2.y - yz1.y * yz2.x;
        float u1 = yz2.x * yz0.y - yz2.y * yz0.x;
        float u2 = yz0.x * yz1.y - yz0.y * yz1.x;
        float sum = u0 + u1 + u2;
        if (sum != 0.0f) {
          float x_hit = (u0 * a.x + u1 * b.x + u2 * c.x) / sum;
          if (x_hit > p.x) {
            crossings ^= 1;
          }
        }
      }
    }
    else {
      if (sp < 64) {
        stack_node[sp++] = left_or_first + 1;
      }
      if (sp < 64) {
        stack_node[sp++] = left_or_first;
      }
    }
  }

  return (crossings != 0) ? -dist : dist;
}

float pt_node_lower_bound(float3 p, int node_idx, float fallback_radius)
{
  float4 n0 = pt_bvh_buf[node_idx * 2];
  float4 n1 = pt_bvh_buf[node_idx * 2 + 1];
  uint meta = floatBitsToUint(n0.w);
  uint has_fallback = (meta >> 26u) & 1u;
  float max_r = (has_fallback != 0u) ? max(n1.w, fallback_radius) : n1.w;
  return sqrt(aabb_dist_sq(p, n0.xyz, n1.xyz)) - max_r;
}

float query_points_distance(float3 p, float fallback_radius)
{
  float best_dist = 3.402823466e+38f;
  int stack_node[64];
  float stack_dist[64];
  int sp = 0;

  stack_node[sp] = 0;
  stack_dist[sp] = pt_node_lower_bound(p, 0, fallback_radius);
  sp++;

  while (sp > 0) {
    sp--;
    int node_idx = stack_node[sp];
    float node_lb = stack_dist[sp];
    if (node_lb >= best_dist) {
      continue;
    }

    float4 n0 = pt_bvh_buf[node_idx * 2];
    uint meta = floatBitsToUint(n0.w);
    uint count = (meta >> 27u) & 31u;
    int idx_or_first = int(meta & 0x03FFFFFFu);

    if (count > 0u) {
      int end_i = idx_or_first + int(count);
      for (int i = idx_or_first; i < end_i; i++) {
        float4 sph = pt_sphere_buf[i];
        float r = (sph.w >= 0.0f) ? sph.w : fallback_radius;
        float d = length(p - sph.xyz) - r;
        best_dist = min(best_dist, d);
      }
    }
    else {
      int child_l = idx_or_first;
      int child_r = idx_or_first + 1;
      float dL = pt_node_lower_bound(p, child_l, fallback_radius);
      float dR = pt_node_lower_bound(p, child_r, fallback_radius);
      bool hit_l = dL < best_dist;
      bool hit_r = dR < best_dist;
      if (hit_l && hit_r) {
        if (dL < dR) {
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
        }
        else {
          if (sp < 64) {
            stack_node[sp] = child_l;
            stack_dist[sp] = dL;
            sp++;
          }
          if (sp < 64) {
            stack_node[sp] = child_r;
            stack_dist[sp] = dR;
            sp++;
          }
        }
      }
      else if (hit_l && sp < 64) {
        stack_node[sp] = child_l;
        stack_dist[sp] = dL;
        sp++;
      }
      else if (hit_r && sp < 64) {
        stack_node[sp] = child_r;
        stack_dist[sp] = dR;
        sp++;
      }
    }
  }

  return best_dist;
}

void main()
{
  const int2 texel = int2(gl_GlobalInvocationID.xy);
  if (texel.x >= u_size.x || texel.y >= u_size.y) {
    return;
  }

  const float3 p = texture_load(position_tx, texel).xyz;
  if (any(isnan(p)) || any(isinf(p)) || (u_tri_count <= 0 && u_pt_count <= 0)) {
    if ((u_write_flags & 1) != 0) {
      imageStore(distance_img, texel, float4(u_empty_dist));
    }
    if ((u_write_flags & 2) != 0) {
      imageStore(mask_img, texel, float4(0.0f));
    }
    return;
  }

  float final_dist = u_empty_dist;
  float final_mask = 0.0f;

  if (u_tri_count > 0) {
    float mesh_dist = query_mesh_distance(p, u_signed != 0);
    float mesh_mask = (u_signed != 0) ? ((mesh_dist <= 0.0f) ? 1.0f : 0.0f) :
                                        ((mesh_dist <= u_radius) ? 1.0f : 0.0f);
    final_dist = mesh_dist;
    final_mask = mesh_mask;
  }

  if (u_pt_count > 0) {
    float pt_dist = query_points_distance(p, u_radius);
    float pt_mask = (pt_dist <= 0.0f) ? 1.0f : 0.0f;
    final_dist = min(final_dist, pt_dist);
    final_mask = max(final_mask, pt_mask);
  }

  if ((u_write_flags & 1) != 0) {
    imageStore(distance_img, texel, float4(final_dist));
  }
  if ((u_write_flags & 2) != 0) {
    imageStore(mask_img, texel, float4(final_mask));
  }
}
