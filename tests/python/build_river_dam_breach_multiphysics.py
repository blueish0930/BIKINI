# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Build & verify a coupled Multi-Physics River Dam Breach simulation in Blender 5.4:
  - FLIP Liquid: Calm upstream reservoir behind dam + shallow blue-cyan baseline river around
    exposed riverbed boulders (F1..F27) -> catastrophic dam-breach flash-flood surge (F28+)
    colored by exact 0.0-4.0+ m/s velocity heatmap (toggleable to photoreal river water)
  - MPM Granular/Mud: Earthen dam embankment + riverbed mud/sand sediment bars actively
    scoured, fractured, entrained, and transported downstream via two-way FLIP<->MPM coupling,
    meshed smoothly into wet mud + granular gravel clods
  - Jolt RBD: Watertight rugged canyon gorge & riverbed, 12 sculpted static riverbed boulders
    (with central hero boulder), 6 dynamic cobbles, 8 staggered-release fractured dam-core
    blocks, and 14 buoyant forked/Y-shaped deadwood branches drifting and spinning downstream

Usage:
    blender.exe --background --factory-startup --python build_river_dam_breach_multiphysics.py
    blender.exe --background --factory-startup --python build_river_dam_breach_multiphysics.py -- --verify
    blender.exe --background --factory-startup --python build_river_dam_breach_multiphysics.py -- --render
"""

import math
from pathlib import Path
import random
import sys
import time

import bmesh
import bpy
from mathutils import Euler, Vector
import numpy as np


OUT_BLEND = Path(
    r"e:\build_windows_Full_x64_vc17_Release\bin\Release\river_dam_breach_multiphysics.blend"
)
RENDER_DIR = Path(
    r"e:\build_windows_Full_x64_vc17_Release\bin\Release\river_dam_breach_preview"
)

# Physics domain extents (meters): upstream +X -> downstream -X
DOM_MIN = (-6.5, -2.55, 0.0)
DOM_MAX = (7.5, 2.55, 2.75)

# Default solver particle spacing (lower to 0.025-0.03 in Modifier inputs for 1M-3M particles)
DEFAULT_FLIP_PSEP = 0.055
DEFAULT_MPM_PSEP = 0.055
DEFAULT_BREACH_FRAME = 14


# ---------------------------------------------------------------------------
# Helpers & Procedural Noise
# ---------------------------------------------------------------------------

def active_socket(sockets, name):
    matches = [s for s in sockets if s.name == name]
    if not matches:
        raise KeyError(f"Socket '{name}' not found; available: {[s.name for s in sockets]}")
    for s in matches:
        if s.enabled:
            return s
    return matches[0]


def get_output_by_id(node, ident):
    for s in node.outputs:
        if s.identifier == ident or s.name == ident:
            return s
    raise KeyError(f"Output '{ident}' not found on {node.bl_idname}")


def set_inputs(node, **kwargs):
    tree = node.id_data
    for name, val in kwargs.items():
        sock = active_socket(node.inputs, name)
        if isinstance(val, bpy.types.NodeSocket):
            tree.links.new(val, sock)
        else:
            sock.default_value = val


def fbm2(x, y, seed=0, octaves=4):
    """Deterministic multi-octave 2D height noise."""
    v = 0.0
    amp = 0.55
    freq = 0.45
    for i in range(octaves):
        p = seed * 1.37 + i * 2.13
        v += amp * (
            math.sin(x * freq + p) * math.cos(y * freq * 1.17 - p * 0.7)
            + 0.5 * math.sin((x * 0.73 - y * 0.91) * freq * 1.4 + p * 1.3)
        )
        freq *= 2.05
        amp *= 0.48
    return v


def ridged2(x, y, seed=0):
    """Sharp ridged multifractal noise for craggy limestone cliffs and fractured boulders."""
    v = 0.0
    amp = 0.6
    freq = 0.85
    for i in range(4):
        p = seed * 1.71 + i * 2.93
        s = math.sin(x * freq + p) * math.cos(y * freq * 1.13 - p * 0.6)
        v += amp * (1.0 - abs(s))
        freq *= 2.15
        amp *= 0.50
    return v - 0.65


def channel_center_y(x):
    return 0.20 * math.sin((x + 1.2) * 0.32)


def riverbed_z(x, y):
    """Natural canyon elevation z(x, y) sloping from upstream (+X) to downstream (-X),
    extending well past the physics domain so camera sees continuous rocky terrain."""
    t = max(0.0, min(1.0, (x - DOM_MIN[0]) / (DOM_MAX[0] - DOM_MIN[0])))
    base_slope = 0.10 + 0.46 * t

    yc = channel_center_y(x)
    dy = y - yc

    # Gorge narrows gently around the dam site (x ~ 3.1)
    gorge_factor = math.exp(-((x - 3.12) / 1.30) ** 2)
    half_w = 1.66 - 0.20 * gorge_factor

    abs_dy = abs(dy)
    if abs_dy <= half_w:
        bed_curve = 0.15 * ((abs_dy / half_w) ** 2.6)
        rough = 0.04 * fbm2(x * 1.8, y * 1.9, seed=11)
        return base_slope + bed_curve + rough

    bank_dist = abs_dy - half_w
    if dy > 0.0:
        # Far/left steep stratified cliff wall (+Y) + rugged rim plateau extending to y = +6.5
        wall_h = 1.78 * (1.0 - math.exp(-bank_dist * 2.55))
        # Natural fractured limestone rock ledges (non-uniform vertical steps)
        step_phase = wall_h * 4.2 + 0.45 * fbm2(x * 0.9, y * 0.6, seed=19)
        ledges = 0.11 * (math.sin(step_phase) + 0.4 * math.sin(step_phase * 2.3))
        crags = 0.24 * ridged2(x * 1.15, y * 1.25, seed=23)
        plateau_rise = 0.18 * max(0.0, bank_dist - 1.1) + 0.22 * fbm2(x * 0.45, y * 0.45, seed=29) * min(1.0, bank_dist * 0.6)
        return base_slope + 0.15 + wall_h + ledges + crags * min(1.0, bank_dist * 2.2) + plateau_rise
    else:
        # Near/right jagged rocky embankment (-Y), kept lower near foreground-left so camera has clean view
        fg_relief = 1.0 - 0.40 * max(0.0, min(1.0, (-x - 0.6) / 5.5))
        wall_h = 1.18 * fg_relief * (1.0 - math.exp(-bank_dist * 2.15))
        crags = 0.19 * ridged2(x * 1.25, y * 1.35, seed=37)
        outer_slope = 0.10 * max(0.0, bank_dist - 1.2)
        return base_slope + 0.15 + wall_h + crags * min(1.0, bank_dist * 2.0) + outer_slope


# ---------------------------------------------------------------------------
# Procedural Mesh Builders (Watertight Solids & Sculpted Natural Props)
# ---------------------------------------------------------------------------

def build_canyon_terrain_mesh(name="Asset_Canyon_Terrain"):
    """Watertight solid canyon terrain extending wide enough to fill the entire camera frame."""
    nx, ny = 136, 76
    xs = np.linspace(DOM_MIN[0] - 2.2, DOM_MAX[0] + 2.5, nx)
    ys = np.linspace(-5.8, 6.4, ny)

    bm = bmesh.new()
    top_verts = [[None] * ny for _ in range(nx)]
    bot_verts = [[None] * ny for _ in range(nx)]
    z_bot = -0.55

    for ix, x in enumerate(xs):
        xf = float(x)
        yc = channel_center_y(xf)
        for iy, y in enumerate(ys):
            yf = float(y)
            z = riverbed_z(xf, yf)

            # Solid back wall closing upstream reservoir beyond x = +7.3
            if xf > DOM_MAX[0] - 0.22:
                back_t = min(1.0, (xf - (DOM_MAX[0] - 0.22)) / 0.35)
                z = max(z, 2.25 * back_t + 0.6 * (1.0 - back_t))

            # Strong static stone dam wing abutments flanking the central 1.68m breach spillway (x in [2.85, 3.45])
            if 2.75 <= xf <= 3.55:
                dy = abs(yf - yc)
                if dy >= 0.84:
                    wing_blend = min(1.0, (dy - 0.84) / 0.18)
                    x_blend = math.sin(math.pi * (xf - 2.75) / 0.80)
                    z = max(z, 0.50 + 1.48 * wing_blend * (0.72 + 0.28 * x_blend))
                else:
                    # Slight solid concrete spillway sill under the dam blocks so zero seepage beneath
                    x_sill = math.sin(math.pi * (xf - 2.75) / 0.80)
                    z = max(z, riverbed_z(3.12, yc) + 0.08 * x_sill)

            top_verts[ix][iy] = bm.verts.new((xf, yf, float(z)))
            bot_verts[ix][iy] = bm.verts.new((xf, yf, z_bot))

    bm.verts.ensure_lookup_table()
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            bm.faces.new((
                top_verts[ix][iy], top_verts[ix + 1][iy],
                top_verts[ix + 1][iy + 1], top_verts[ix][iy + 1],
            ))
            bm.faces.new((
                bot_verts[ix][iy], bot_verts[ix][iy + 1],
                bot_verts[ix + 1][iy + 1], bot_verts[ix + 1][iy],
            ))
    for ix in range(nx - 1):
        bm.faces.new((top_verts[ix][0], bot_verts[ix][0], bot_verts[ix + 1][0], top_verts[ix + 1][0]))
        bm.faces.new((top_verts[ix + 1][ny - 1], bot_verts[ix + 1][ny - 1], bot_verts[ix][ny - 1], top_verts[ix][ny - 1]))
    for iy in range(ny - 1):
        bm.faces.new((top_verts[0][iy + 1], bot_verts[0][iy + 1], bot_verts[0][iy], top_verts[0][iy]))
        bm.faces.new((top_verts[nx - 1][iy], bot_verts[nx - 1][iy], bot_verts[nx - 1][iy + 1], top_verts[nx - 1][iy + 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    return mesh


def build_sculpted_rock_mesh(name, radii=(0.35, 0.30, 0.24), seed=1, subdiv=3, angularity=0.22):
    """Build a craggy, faceted river boulder mesh (natural flat faces + weathered edges)."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
    rx, ry, rz = radii
    rng = random.Random(seed)
    # Generate 5 random fracture planes to give natural angular rock facets
    planes = []
    for _ in range(5):
        n = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.4, 1.0))).normalized()
        d = rng.uniform(0.68, 0.92)
        planes.append((n, d))

    for v in bm.verts:
        p = v.co.copy()
        # Facet clipping along natural rock fracture planes
        for n, d in planes:
            proj = p.dot(n)
            if proj > d:
                p -= n * (proj - d) * 0.62
        n1 = fbm2(p.x * 2.4 + seed * 3.1, p.y * 2.4 + p.z * 1.9, seed=seed)
        n2 = ridged2(p.z * 2.8 - seed * 1.7, p.x * 2.5 - p.y * 2.2, seed=seed + 17)
        disp = 1.0 + 0.14 * n1 + angularity * 0.45 * n2
        x = p.x * rx * disp
        y = p.y * ry * disp
        z = p.z * rz * disp
        if z < -rz * 0.68:
            z = -rz * 0.68 + (z + rz * 0.68) * 0.30
        v.co = Vector((x, y, z))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    return mesh


def build_fractured_dam_block_mesh(name, size=(0.45, 0.44, 0.56), seed=10):
    """Weathered fractured concrete/masonry dam block centered at local origin."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=2, use_grid_fill=True)
    sx, sy, sz = size
    for v in bm.verts:
        p = v.co
        j = 0.055 * ridged2(p.x * 4.2 + p.z * 3.0, p.y * 4.2 - p.z * 2.3, seed=seed)
        v.co = Vector((p.x * sx * (1.0 + j), p.y * sy * (1.0 - j * 0.4), p.z * sz * (1.0 + j * 0.3)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def add_closed_tapered_tube(bm, points, radii, segs=7):
    rings = []
    n_pts = len(points)
    for i, (pt, rad) in enumerate(zip(points, radii)):
        if i == 0:
            tangent = (points[1] - points[0]).normalized()
        elif i == n_pts - 1:
            tangent = (points[-1] - points[-2]).normalized()
        else:
            tangent = (points[i + 1] - points[i - 1]).normalized()
        up = Vector((0.0, 0.0, 1.0)) if abs(tangent.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        side = tangent.cross(up).normalized()
        ortho = side.cross(tangent).normalized()
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            offset = (side * math.cos(ang) + ortho * math.sin(ang)) * rad
            ring.append(bm.verts.new(pt + offset))
        rings.append(ring)

    for i in range(n_pts - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def build_forked_branch_mesh(name, length=1.05, base_rad=0.036, seed=1):
    """Multi-island forked/Y-shaped deadwood limb for Compound Jolt RBD buoyancy & snagging."""
    rng = random.Random(seed)
    bm = bmesh.new()

    n_main = 7
    main_pts, main_rads = [], []
    curve_y = rng.uniform(-0.16, 0.16)
    curve_z = rng.uniform(-0.05, 0.07)
    for i in range(n_main):
        t = i / (n_main - 1)
        x = (t - 0.5) * length
        y = curve_y * math.sin(t * math.pi) + rng.uniform(-0.025, 0.025)
        z = curve_z * math.sin(t * math.pi * 1.2) + rng.uniform(-0.015, 0.015)
        main_pts.append(Vector((x, y, z)))
        main_rads.append(base_rad * (1.0 - 0.55 * t))
    add_closed_tapered_tube(bm, main_pts, main_rads, segs=7)

    # Fork 1
    root1 = main_pts[3]
    dir1 = Vector((rng.uniform(0.55, 0.85), rng.choice([-1, 1]) * rng.uniform(0.48, 0.82), rng.uniform(-0.12, 0.25))).normalized()
    len1 = length * rng.uniform(0.40, 0.58)
    pts1 = [root1 + dir1 * (len1 * k / 4.0) + Vector((0.0, rng.uniform(-0.02, 0.02), rng.uniform(-0.015, 0.02))) for k in range(5)]
    rads1 = [base_rad * 0.70 * (1.0 - 0.60 * k / 4.0) for k in range(5)]
    add_closed_tapered_tube(bm, pts1, rads1, segs=6)

    # Fork 2
    root2 = main_pts[4]
    dir2 = Vector((rng.uniform(0.45, 0.80), -math.copysign(1.0, dir1.y) * rng.uniform(0.42, 0.78), rng.uniform(-0.15, 0.22))).normalized()
    len2 = length * rng.uniform(0.30, 0.46)
    pts2 = [root2 + dir2 * (len2 * k / 3.0) + Vector((0.0, rng.uniform(-0.015, 0.015), rng.uniform(-0.01, 0.015))) for k in range(4)]
    rads2 = [base_rad * 0.54 * (1.0 - 0.62 * k / 3.0) for k in range(4)]
    add_closed_tapered_tube(bm, pts2, rads2, segs=6)

    if seed % 2 == 0:
        root3 = pts1[2]
        dir3 = (dir1 + Vector((0.2, math.copysign(0.5, dir1.y), rng.uniform(0.1, 0.35)))).normalized()
        len3 = len1 * 0.45
        pts3 = [root3 + dir3 * (len3 * k / 2.0) for k in range(3)]
        rads3 = [base_rad * 0.36 * (1.0 - 0.52 * k / 2.0) for k in range(3)]
        add_closed_tapered_tube(bm, pts3, rads3, segs=5)

    center = sum((v.co for v in bm.verts), Vector((0.0, 0.0, 0.0))) / max(1, len(bm.verts))
    for v in bm.verts:
        v.co -= center

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    return mesh


def build_mpm_dam_embankment_mesh(name="Asset_MPM_Dam_Embankment"):
    """Earthen dam embankment resting cleanly on the downstream slope of the dam core (x in [1.75, 2.84]),
    with a small clearance from the dam blocks at x=3.12 (half-x=0.22 -> face at x=2.90)."""
    nx, ny = 22, 28
    xs = np.linspace(1.75, 2.84, nx)
    ys = np.linspace(-1.38, 1.38, ny)

    bm = bmesh.new()
    top_v = [[None] * ny for _ in range(nx)]
    bot_v = [[None] * ny for _ in range(nx)]

    for ix, x in enumerate(xs):
        tx = (x - 1.75) / (2.84 - 1.75)
        yc = channel_center_y(float(x))
        for iy, y in enumerate(ys):
            zb = riverbed_z(float(x), float(y)) + 0.04
            notch = 0.20 * math.exp(-((y - yc) / 0.52) ** 2)
            embank_h = (0.14 + 0.88 * (tx ** 0.85)) - notch * tx
            embank_h = max(0.08, embank_h + 0.04 * fbm2(x * 2.5, y * 2.5, seed=71))
            top_v[ix][iy] = bm.verts.new((float(x), float(y), float(zb + embank_h)))
            bot_v[ix][iy] = bm.verts.new((float(x), float(y), float(zb)))

    bm.verts.ensure_lookup_table()
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            bm.faces.new((top_v[ix][iy], top_v[ix + 1][iy], top_v[ix + 1][iy + 1], top_v[ix][iy + 1]))
            bm.faces.new((bot_v[ix][iy], bot_v[ix][iy + 1], bot_v[ix + 1][iy + 1], bot_v[ix + 1][iy]))
    for ix in range(nx - 1):
        bm.faces.new((top_v[ix][0], bot_v[ix][0], bot_v[ix + 1][0], top_v[ix + 1][0]))
        bm.faces.new((top_v[ix + 1][ny - 1], bot_v[ix + 1][ny - 1], bot_v[ix][ny - 1], top_v[ix][ny - 1]))
    for iy in range(ny - 1):
        bm.faces.new((top_v[0][iy + 1], bot_v[0][iy + 1], bot_v[0][iy], top_v[0][iy]))
        bm.faces.new((top_v[nx - 1][iy], bot_v[nx - 1][iy], bot_v[nx - 1][iy + 1], top_v[nx - 1][iy + 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_mpm_riverbed_sediment_mesh(name="Asset_MPM_Riverbed_Sediment"):
    """Sculpted MPM mud/sand bars lining the riverbed & banks (x in [-3.4, 1.72])."""
    nx, ny = 36, 24
    xs = np.linspace(-3.4, 1.72, nx)
    ys = np.linspace(-1.42, 1.42, ny)

    bm = bmesh.new()
    top_v = [[None] * ny for _ in range(nx)]
    bot_v = [[None] * ny for _ in range(nx)]

    for ix, x in enumerate(xs):
        yc = channel_center_y(float(x))
        for iy, y in enumerate(ys):
            zb = riverbed_z(float(x), float(y)) + 0.035
            # Thicker muddy gravel bars along the left/right edges and near dam toe
            bar = 0.14 + 0.11 * max(0.0, math.sin(x * 1.15 + y * 1.4)) + 0.08 * min(1.0, abs(y - yc) / 1.1)
            edge_x = min(1.0, (x - (-3.4)) / 0.7)
            thickness = max(0.06, bar * (0.45 + 0.55 * edge_x))
            top_v[ix][iy] = bm.verts.new((float(x), float(y), float(zb + thickness)))
            bot_v[ix][iy] = bm.verts.new((float(x), float(y), float(zb)))

    bm.verts.ensure_lookup_table()
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            bm.faces.new((top_v[ix][iy], top_v[ix + 1][iy], top_v[ix + 1][iy + 1], top_v[ix][iy + 1]))
            bm.faces.new((bot_v[ix][iy], bot_v[ix][iy + 1], bot_v[ix + 1][iy + 1], bot_v[ix + 1][iy]))
    for ix in range(nx - 1):
        bm.faces.new((top_v[ix][0], bot_v[ix][0], bot_v[ix + 1][0], top_v[ix + 1][0]))
        bm.faces.new((top_v[ix + 1][ny - 1], bot_v[ix + 1][ny - 1], bot_v[ix][ny - 1], top_v[ix][ny - 1]))
    for iy in range(ny - 1):
        bm.faces.new((top_v[0][iy + 1], bot_v[0][iy + 1], bot_v[0][iy], top_v[0][iy]))
        bm.faces.new((top_v[nx - 1][iy], bot_v[nx - 1][iy], bot_v[nx - 1][iy + 1], top_v[nx - 1][iy + 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_water_channel_mesh(name, x_min, x_max, y_half, z_surface_fn, z_floor_offset=0.10):
    """Watertight fluid seeding volume strictly inside canyon banks (zero wall penetration!)."""
    nx, ny = 30, 18
    xs = np.linspace(x_min, x_max, nx)

    bm = bmesh.new()
    top_v = [[None] * ny for _ in range(nx)]
    bot_v = [[None] * ny for _ in range(nx)]

    for ix, x in enumerate(xs):
        xf = float(x)
        yc = channel_center_y(xf)
        ys = np.linspace(yc - y_half, yc + y_half, ny)
        for iy, y in enumerate(ys):
            yf = float(y)
            zb = riverbed_z(xf, yf) + z_floor_offset
            zt = max(zb + 0.05, z_surface_fn(xf, yf))
            top_v[ix][iy] = bm.verts.new((xf, yf, float(zt)))
            bot_v[ix][iy] = bm.verts.new((xf, yf, float(zb)))

    bm.verts.ensure_lookup_table()
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            bm.faces.new((top_v[ix][iy], top_v[ix + 1][iy], top_v[ix + 1][iy + 1], top_v[ix][iy + 1]))
            bm.faces.new((bot_v[ix][iy], bot_v[ix][iy + 1], bot_v[ix + 1][iy + 1], bot_v[ix + 1][iy]))
    for ix in range(nx - 1):
        bm.faces.new((top_v[ix][0], bot_v[ix][0], bot_v[ix + 1][0], top_v[ix + 1][0]))
        bm.faces.new((top_v[ix + 1][ny - 1], bot_v[ix + 1][ny - 1], bot_v[ix][ny - 1], top_v[ix][ny - 1]))
    for iy in range(ny - 1):
        bm.faces.new((top_v[0][iy + 1], bot_v[0][iy + 1], bot_v[0][iy], top_v[0][iy]))
        bm.faces.new((top_v[nx - 1][iy], bot_v[nx - 1][iy], bot_v[nx - 1][iy + 1], top_v[nx - 1][iy + 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def build_canyon_dressing(collection, rock_mat, scrub_mat):
    """Add rim boulders perched on canyon ledges + arid dry scrub tufts (pure visual dressing)."""
    rng = random.Random(2026)

    # 1. Rim & bank boulders along cliff top (+Y) and near rocky bank (-Y) matching reference video
    rim_spots = [
        (-4.5, 2.35, (0.55, 0.45, 0.38)),
        (-2.8, 2.65, (0.62, 0.48, 0.42)),
        (-1.1, 2.55, (0.52, 0.42, 0.36)),
        (0.7, 2.45, (0.65, 0.50, 0.45)),
        (2.3, 2.55, (0.58, 0.46, 0.40)),
        (4.1, 2.65, (0.70, 0.54, 0.48)),
        (-3.2, -2.35, (0.48, 0.40, 0.32)),
        (-1.5, -2.25, (0.52, 0.42, 0.34)),
        (0.4, -2.18, (0.46, 0.38, 0.30)),
        (1.9, -2.25, (0.54, 0.42, 0.36)),
        (-0.4, -2.65, (0.62, 0.50, 0.40)),
        (-2.4, -2.85, (0.58, 0.46, 0.36)),
    ]
    for i, (rx, ry, rr) in enumerate(rim_spots):
        rm = build_sculpted_rock_mesh(f"RimBoulder_{i:02d}", radii=rr, seed=600 + i, subdiv=2, angularity=0.32)
        rz = riverbed_z(rx, ry) + rr[2] * 0.45
        robj = bpy.data.objects.new(f"Dressing_RimBoulder_{i:02d}", rm)
        robj.location = (rx, ry, rz)
        robj.rotation_euler = (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(0, 6.28))
        robj.data.materials.append(rock_mat)
        collection.objects.link(robj)

    # 2. Dry Mediterranean scrub grass/bush clumps
    bm = bmesh.new()
    for i in range(44):
        x = rng.uniform(-5.8, 6.0)
        side = 1.0 if i % 2 == 0 else -1.0
        y = side * rng.uniform(1.95, 3.25)
        z = riverbed_z(x, y) - 0.04
        sc = rng.uniform(0.24, 0.52)
        n_blades = rng.randint(14, 22)
        for _ in range(n_blades):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            lean = rng.uniform(0.25, 0.65)
            h = sc * rng.uniform(0.55, 1.15)
            w = 0.022 * sc
            dx, dy = math.cos(ang), math.sin(ang)
            base = Vector((x + rng.uniform(-0.12, 0.12), y + rng.uniform(-0.12, 0.12), z))
            p0 = base + Vector((-dy * w, dx * w, 0.0))
            p1 = base + Vector((dy * w, -dx * w, 0.0))
            mid = base + Vector((dx * lean * h * 0.48, dy * lean * h * 0.48, h * 0.55))
            p2 = mid + Vector((dy * w * 0.5, -dx * w * 0.5, 0.0))
            p3 = mid + Vector((-dy * w * 0.5, dx * w * 0.5, 0.0))
            tip = base + Vector((dx * lean * h, dy * lean * h, h))
            v0, v1, v2, v3, v4 = (bm.verts.new(p) for p in (p0, p1, p2, p3, tip))
            bm.faces.new((v0, v1, v2, v3))
            bm.faces.new((v3, v2, v4))

    mesh = bpy.data.meshes.new("Dressing_DryScrub")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Dressing_DryScrub", mesh)
    obj.data.materials.append(scrub_mat)
    collection.objects.link(obj)


# ---------------------------------------------------------------------------
# Shaders (Calibrated Physically-Exposed Canyon Rock + Exact Velocity Heatmap)
# ---------------------------------------------------------------------------

def make_canyon_rock_material():
    """Photoreal stratified arid canyon sandstone/limestone (distorted strata + grit, no Voronoi tiling)."""
    mat = bpy.data.materials.new("Mat_Canyon_Rock")
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (1020, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (700, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord"); tc.location = (-1040, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); sep.location = (-820, 280)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])

    # Heavy organic coordinate warp so rock layers look naturally fractured and geological
    noise_warp = nt.nodes.new("ShaderNodeTexNoise"); noise_warp.location = (-820, 40)
    noise_warp.inputs["Scale"].default_value = 0.9
    noise_warp.inputs["Detail"].default_value = 8.0
    noise_warp.inputs["Roughness"].default_value = 0.68
    nt.links.new(tc.outputs["Object"], noise_warp.inputs["Vector"])

    mix_coord = nt.nodes.new("ShaderNodeMix"); mix_coord.data_type = "VECTOR"; mix_coord.location = (-580, 60)
    mix_coord.inputs["Factor"].default_value = 0.28
    nt.links.new(tc.outputs["Object"], mix_coord.inputs["A"])
    nt.links.new(noise_warp.outputs["Color"], mix_coord.inputs["B"])

    # Irregular horizontal limestone strata
    wave = nt.nodes.new("ShaderNodeTexWave"); wave.location = (-360, 140)
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.wave_profile = "SAW"
    wave.inputs["Scale"].default_value = 1.45
    wave.inputs["Distortion"].default_value = 7.5
    wave.inputs["Detail"].default_value = 8.0
    wave.inputs["Detail Scale"].default_value = 2.2
    nt.links.new(mix_coord.outputs["Result"], wave.inputs["Vector"])

    # Multi-scale stone surface grit
    noise_fine = nt.nodes.new("ShaderNodeTexNoise"); noise_fine.location = (-360, -140)
    noise_fine.inputs["Scale"].default_value = 9.5
    noise_fine.inputs["Detail"].default_value = 12.0
    noise_fine.inputs["Roughness"].default_value = 0.74
    nt.links.new(tc.outputs["Object"], noise_fine.inputs["Vector"])

    mix_tex = nt.nodes.new("ShaderNodeMix"); mix_tex.data_type = "FLOAT"; mix_tex.location = (-100, 80)
    mix_tex.inputs["Factor"].default_value = 0.42
    nt.links.new(wave.outputs["Fac"], mix_tex.inputs["A"])
    nt.links.new(noise_fine.outputs["Fac"], mix_tex.inputs["B"])

    # Sun-baked arid canyon rock palette (warm tan/ochre/slate grey)
    ramp_dry = nt.nodes.new("ShaderNodeValToRGB"); ramp_dry.location = (120, 140)
    cr = ramp_dry.color_ramp
    cr.elements[0].position = 0.16; cr.elements[0].color = (0.11, 0.088, 0.068, 1.0)
    cr.elements[1].position = 0.84; cr.elements[1].color = (0.37, 0.305, 0.225, 1.0)
    em = cr.elements.new(0.50); em.color = (0.24, 0.195, 0.145, 1.0)
    nt.links.new(mix_tex.outputs["Result"], ramp_dry.inputs["Fac"])

    # Wet darkening near riverbed waterline (z < 0.92m)
    wet_map = nt.nodes.new("ShaderNodeMapRange"); wet_map.location = (-220, 340)
    wet_map.clamp = True
    wet_map.inputs["From Min"].default_value = 0.42
    wet_map.inputs["From Max"].default_value = 1.02
    nt.links.new(sep.outputs["Z"], wet_map.inputs["Value"])

    wet_ramp = nt.nodes.new("ShaderNodeValToRGB"); wet_ramp.location = (120, 340)
    wet_ramp.color_ramp.elements[0].position = 0.0; wet_ramp.color_ramp.elements[0].color = (0.42, 0.39, 0.36, 1.0)
    wet_ramp.color_ramp.elements[1].position = 1.0; wet_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(wet_map.outputs["Result"], wet_ramp.inputs["Fac"])

    mul_wet = nt.nodes.new("ShaderNodeMix"); mul_wet.data_type = "RGBA"; mul_wet.blend_type = "MULTIPLY"; mul_wet.location = (440, 160)
    mul_wet.inputs["Factor"].default_value = 1.0
    nt.links.new(ramp_dry.outputs["Color"], mul_wet.inputs["A"])
    nt.links.new(wet_ramp.outputs["Color"], mul_wet.inputs["B"])
    nt.links.new(mul_wet.outputs["Result"], bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange"); rough_map.location = (440, -60)
    rough_map.clamp = True
    rough_map.inputs["To Min"].default_value = 0.35
    rough_map.inputs["To Max"].default_value = 0.92
    nt.links.new(wet_map.outputs["Result"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump"); bump.location = (440, -240)
    bump.inputs["Strength"].default_value = 0.70
    bump.inputs["Distance"].default_value = 0.055
    nt.links.new(mix_tex.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_river_boulder_material():
    """Dark wet weathered granite/sandstone riverbed boulders."""
    mat = bpy.data.materials.new("Mat_River_Boulder")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (760, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (480, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord"); tc.location = (-580, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.location = (-340, 100)
    noise.inputs["Scale"].default_value = 5.2
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.70
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    vor = nt.nodes.new("ShaderNodeTexVoronoi"); vor.location = (-340, -140)
    vor.feature = "DISTANCE_TO_EDGE"
    vor.inputs["Scale"].default_value = 4.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.location = (0, 120)
    ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.065, 0.058, 0.050, 1.0)
    ramp.color_ramp.elements[1].position = 0.80; ramp.color_ramp.elements[1].color = (0.20, 0.17, 0.135, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.40

    bump = nt.nodes.new("ShaderNodeBump"); bump.location = (220, -140)
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.035
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_dam_masonry_material():
    mat = bpy.data.materials.new("Mat_Dam_Masonry")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (640, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (360, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord"); tc.location = (-440, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.location = (-200, 80)
    noise.inputs["Scale"].default_value = 8.0
    noise.inputs["Detail"].default_value = 9.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.location = (60, 100)
    ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.14, 0.125, 0.105, 1.0)
    ramp.color_ramp.elements[1].position = 0.82; ramp.color_ramp.elements[1].color = (0.28, 0.25, 0.21, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.82

    bump = nt.nodes.new("ShaderNodeBump"); bump.location = (160, -140)
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.03
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_branch_wood_material():
    """Dark wet driftwood/deadwood bark (high visual contrast against velocity-colored river)."""
    mat = bpy.data.materials.new("Mat_Branch_Deadwood")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (640, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (360, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord"); tc.location = (-440, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.location = (-200, 60)
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.location = (60, 100)
    ramp.color_ramp.elements[0].position = 0.25; ramp.color_ramp.elements[0].color = (0.025, 0.015, 0.008, 1.0)
    ramp.color_ramp.elements[1].position = 0.80; ramp.color_ramp.elements[1].color = (0.095, 0.058, 0.032, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.48
    return mat


def make_mpm_mud_material():
    """Rich dark wet earthy mud/silt material for meshed MPM dam embankment & riverbed sediment."""
    mat = bpy.data.materials.new("Mat_MPM_MudSediment")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (780, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (480, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord"); tc.location = (-520, 0)
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.location = (-280, 80)
    noise.inputs["Scale"].default_value = 12.0
    noise.inputs["Detail"].default_value = 10.0
    noise.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB"); ramp.location = (120, 120)
    ramp.color_ramp.elements[0].position = 0.20; ramp.color_ramp.elements[0].color = (0.075, 0.045, 0.022, 1.0)
    ramp.color_ramp.elements[1].position = 0.82; ramp.color_ramp.elements[1].color = (0.22, 0.145, 0.078, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.36
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.40
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.18

    bump = nt.nodes.new("ShaderNodeBump"); bump.location = (240, -140)
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.03
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_water_velocity_heatmap_material():
    """Reads precomputed RGBA Color Attribute 'flow_color' (computed directly in Geometry Nodes
    from length(velocity) mapped across 0.0-4.2 m/s: Blue->Cyan->Green->Yellow->Orange->Red).
    Using ShaderNodeVertexColor guarantees 100% faithful heatmap rendering in Cycles, EEVEE & Viewport.
    """
    mat = bpy.data.materials.new("Mat_Water_VelocityHeatmap")
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial"); out.location = (640, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled"); bsdf.location = (340, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    vcol = nt.nodes.new("ShaderNodeVertexColor"); vcol.location = (-40, 80)
    vcol.layer_name = "flow_color"
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])

    bsdf.inputs["Roughness"].default_value = 0.14
    bsdf.inputs["IOR"].default_value = 1.333
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.55
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Emission Color" in bsdf.inputs:
        nt.links.new(vcol.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = 0.16
    return mat


def make_water_realistic_material():
    mat = bpy.data.materials.new("Mat_Water_Realistic")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.10, 0.24, 0.26, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.06
    bsdf.inputs["IOR"].default_value = 1.333
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.78
    return mat


def make_spray_droplet_material():
    mat = bpy.data.materials.new("Mat_Water_Spray")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.80, 0.88, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.22
    return mat


def make_scrub_material():
    mat = bpy.data.materials.new("Mat_Dry_Scrub")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.16, 0.145, 0.072, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88
    return mat


# ---------------------------------------------------------------------------
# Scene & Multi-Physics Node Graph Assembly
# ---------------------------------------------------------------------------

def add_asset_object(collection, name, mesh, location=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0), mat=None):
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    if mat is not None:
        obj.data.materials.append(mat)
    collection.objects.link(obj)
    obj.hide_viewport = True
    obj.hide_render = True
    return obj


def object_info_world(tree, obj, x=0, y=0):
    oi = tree.nodes.new("GeometryNodeObjectInfo")
    oi.location = (x, y)
    oi.transform_space = "RELATIVE"
    oi.inputs["Object"].default_value = obj
    oi.inputs["As Instance"].default_value = False
    return oi.outputs["Geometry"]


def set_mat_node(tree, geo_sock, mat, x=0, y=0):
    sm = tree.nodes.new("GeometryNodeSetMaterial")
    sm.location = (x, y)
    tree.links.new(geo_sock, sm.inputs["Geometry"])
    sm.inputs["Material"].default_value = mat
    return sm.outputs["Geometry"]


def build_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "River_Dam_Breach_MultiPhysics"
    scene.render.fps = 25
    scene.frame_start = 1
    scene.frame_end = 180
    scene.frame_set(1)

    # Render & Color Management (balanced physical exposure - zero blowout!)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = True
    except Exception:
        scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = -0.35

    # Calibrated sky ambient + crisp directional canyon sun (matches sunlit Mediterranean gorge)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Canyon_World")
    wnt = scene.world.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld"); w_out.location = (400, 0)
    w_bg = wnt.nodes.new("ShaderNodeBackground"); w_bg.location = (160, 0)
    w_bg.inputs["Color"].default_value = (0.38, 0.52, 0.74, 1.0)
    w_bg.inputs["Strength"].default_value = 0.65
    wnt.links.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    sun_data = bpy.data.lights.new("Sun_Canyon", type="SUN")
    sun_data.energy = 3.6
    sun_data.angle = math.radians(1.2)
    sun_data.color = (1.0, 0.95, 0.86)
    sun_obj = bpy.data.objects.new("Sun_Canyon", sun_data)
    sun_obj.rotation_euler = Euler((math.radians(46.0), math.radians(14.0), math.radians(138.0)))
    scene.collection.objects.link(sun_obj)

    # Immersive elevated 3/4 oblique camera matching reference video framing:
    # Upstream dam breach at upper-right -> boulder-strewn channel diagonally across center -> lower-left exit!
    cam_data = bpy.data.cameras.new("Cam_Canyon_Main")
    cam_data.lens = 36.0
    cam_data.clip_end = 200.0
    cam_obj = bpy.data.objects.new("Cam_Canyon_Main", cam_data)
    cam_obj.location = (-4.85, -4.65, 3.25)
    cam_target = Vector((0.45, 0.45, 0.68))
    cam_obj.rotation_euler = (cam_target - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Materials
    mats = {
        "canyon": make_canyon_rock_material(),
        "boulder": make_river_boulder_material(),
        "dam": make_dam_masonry_material(),
        "wood": make_branch_wood_material(),
        "mud": make_mpm_mud_material(),
        "water_vel": make_water_velocity_heatmap_material(),
        "water_real": make_water_realistic_material(),
        "spray": make_spray_droplet_material(),
        "scrub": make_scrub_material(),
    }

    col_assets = bpy.data.collections.new("Physics_Source_Assets")
    scene.collection.children.link(col_assets)
    col_dressing = bpy.data.collections.new("Environment_Dressing")
    scene.collection.children.link(col_dressing)

    print("[BUILD] 1. dressing & terrain...", file=sys.stderr, flush=True)
    build_canyon_dressing(col_dressing, mats["boulder"], mats["scrub"])

    # 1. Canyon Terrain (Watertight solid static collider + render mesh)
    terrain_mesh = build_canyon_terrain_mesh("Asset_Canyon_Terrain")
    terrain_obj = add_asset_object(col_assets, "Asset_Canyon_Terrain", terrain_mesh, mat=mats["canyon"])

    print("[BUILD] 2. boulders, cobbles & dam blocks...", file=sys.stderr, flush=True)
    # 2. Static Riverbed Boulders (12 angular weathered river boulders matching reference video)
    boulder_specs = [
        ("Boulder_Hero", -0.35, 0.28, (0.56, 0.45, 0.56), 0.15, 0.35, 101),
        ("Boulder_01", 1.15, -0.52, (0.40, 0.32, 0.36), 0.11, 0.90, 102),
        ("Boulder_02", 0.92, 0.74, (0.38, 0.31, 0.34), 0.11, -0.40, 103),
        ("Boulder_03", 0.25, -0.88, (0.35, 0.29, 0.32), 0.11, 1.20, 104),
        ("Boulder_04", -0.15, 1.06, (0.40, 0.34, 0.36), 0.12, 0.50, 105),
        ("Boulder_05", -1.20, -0.55, (0.42, 0.35, 0.36), 0.12, -0.75, 106),
        ("Boulder_06", -1.45, 0.65, (0.38, 0.31, 0.34), 0.11, 0.20, 107),
        ("Boulder_07", -2.25, -0.18, (0.42, 0.34, 0.35), 0.11, 1.50, 108),
        ("Boulder_08", -2.75, 0.85, (0.39, 0.32, 0.35), 0.11, -1.10, 109),
        ("Boulder_09", -3.35, -0.82, (0.44, 0.35, 0.36), 0.12, 0.65, 110),
        ("Boulder_10", -3.85, 0.25, (0.38, 0.31, 0.33), 0.10, -0.25, 111),
        ("Boulder_11", 1.85, 0.30, (0.34, 0.28, 0.30), 0.10, 0.85, 112),
    ]
    static_boulder_objs = []
    for bname, bx, by, brads, embed, rz, seed in boulder_specs:
        bm = build_sculpted_rock_mesh(f"Mesh_{bname}", radii=brads, seed=seed, subdiv=3, angularity=0.28)
        bz = riverbed_z(bx, by) + brads[2] - embed
        bobj = add_asset_object(
            col_assets, bname, bm, location=(bx, by, bz), rotation=(0.0, 0.0, rz), mat=mats["boulder"]
        )
        static_boulder_objs.append(bobj)

    # 3. Dynamic Riverbed Cobbles (6 smaller rocks that roll/shift under peak dam-breach flood)
    cobble_specs = [
        ("Cobble_Dyn_01", 1.52, -0.14, (0.17, 0.14, 0.13), 201),
        ("Cobble_Dyn_02", 1.32, 0.38, (0.16, 0.14, 0.12), 202),
        ("Cobble_Dyn_03", 0.55, 0.15, (0.18, 0.15, 0.14), 203),
        ("Cobble_Dyn_04", 0.42, -0.35, (0.16, 0.14, 0.13), 204),
        ("Cobble_Dyn_05", -0.85, -0.08, (0.16, 0.14, 0.12), 205),
        ("Cobble_Dyn_06", -1.80, 0.22, (0.17, 0.15, 0.13), 206),
    ]
    dyn_cobble_objs = []
    for cname, cx, cy, crads, seed in cobble_specs:
        cm = build_sculpted_rock_mesh(f"Mesh_{cname}", radii=crads, seed=seed, subdiv=2, angularity=0.26)
        cz = riverbed_z(cx, cy) + crads[2] + 0.24
        cobj = add_asset_object(col_assets, cname, cm, location=(cx, cy, cz), mat=mats["boulder"])
        dyn_cobble_objs.append(cobj)

    # 4. Fractured Dam Core Blocks (2 tiers x 4 columns sealing the gorge spillway at x=3.12)
    # Tight clearance (0.415m width vs 0.44m column pitch) prevents any pre-breach inter-block jitter!
    dam_block_objs = []
    dam_x = 3.12
    yc_dam = channel_center_y(dam_x)
    col_ys = [yc_dam - 0.66, yc_dam - 0.22, yc_dam + 0.22, yc_dam + 0.66]
    col_offsets = [3, 0, 0, 3]
    for ci, (by, col_off) in enumerate(zip(col_ys, col_offsets)):
        z_sill = riverbed_z(dam_x, yc_dam) + 0.08
        for tier in range(2):
            bh = 0.60 if tier == 0 else 0.56
            bz = z_sill + (0.31 if tier == 0 else 0.91)
            bname = f"DamBlock_C{ci}_T{tier}"
            dm = build_fractured_dam_block_mesh(
                f"Mesh_{bname}", size=(0.42, 0.415, bh), seed=300 + ci * 10 + tier
            )
            dobj = add_asset_object(col_assets, bname, dm, location=(dam_x, by, bz), mat=mats["dam"])
            tier_off = 0 if tier == 1 else 2
            dam_block_objs.append((dobj, col_off + tier_off))

    print("[BUILD] 3. branches & mpm/flip meshes...", file=sys.stderr, flush=True)
    # 5. Buoyant Forked/Y-Shaped Deadwood Branches (14 branches floating downstream)
    branch_specs = [
        # Upstream reservoir surface (swept right through the breaching dam!)
        ("Branch_01", 4.10, 0.05, 1.56, 1.08, 0.036, 0.25, 401),
        ("Branch_02", 4.42, -0.42, 1.58, 0.95, 0.033, -0.55, 402),
        ("Branch_03", 4.82, 0.45, 1.56, 1.18, 0.037, 0.70, 403),
        ("Branch_04", 5.20, -0.14, 1.58, 0.90, 0.032, -0.30, 404),
        ("Branch_05", 5.62, 0.30, 1.60, 1.24, 0.038, 1.15, 405),
        ("Branch_06", 6.02, -0.48, 1.62, 0.98, 0.034, -0.85, 406),
        ("Branch_07", 4.58, 0.72, 1.58, 0.88, 0.031, 0.40, 407),
        # Channel & near-dam branches (centered on baseline water surface so they drift cleanly downstream!)
        ("Branch_08", 1.75, -0.30, 0.72, 1.02, 0.035, 0.45, 408),
        ("Branch_09", 1.35, 0.32, 0.68, 1.12, 0.036, -0.35, 409),
        ("Branch_10", 0.85, -0.18, 0.64, 0.92, 0.032, 0.75, 410),
        ("Branch_11", 0.35, 0.38, 0.60, 1.04, 0.034, -0.55, 411),
        ("Branch_12", -0.25, -0.42, 0.56, 0.94, 0.033, 0.30, 412),
        ("Branch_13", -0.95, 0.25, 0.54, 1.10, 0.036, -0.80, 413),
        ("Branch_14", -1.75, -0.22, 0.50, 0.88, 0.031, 0.45, 414),
    ]
    branch_objs = []
    for br_name, bx, by, bz_min, br_len, br_rad, rz, seed in branch_specs:
        brm = build_forked_branch_mesh(f"Mesh_{br_name}", length=br_len, base_rad=br_rad, seed=seed)
        zb = max(bz_min, riverbed_z(bx, by) + 0.38)
        brobj = add_asset_object(
            col_assets, br_name, brm, location=(bx, by, zb), rotation=(0.04, -0.03, rz), mat=mats["wood"]
        )
        branch_objs.append(brobj)

    # 6. MPM Source Meshes (Earthen Dam Embankment + Riverbed Mud/Sand Sediment)
    mpm_dam_mesh = build_mpm_dam_embankment_mesh("Asset_MPM_Dam_Embankment")
    mpm_dam_obj = add_asset_object(col_assets, "Asset_MPM_Dam_Embankment", mpm_dam_mesh, mat=mats["mud"])

    mpm_bed_mesh = build_mpm_riverbed_sediment_mesh("Asset_MPM_Riverbed_Sediment")
    mpm_bed_obj = add_asset_object(col_assets, "Asset_MPM_Riverbed_Sediment", mpm_bed_mesh, mat=mats["mud"])

    # 7. FLIP Source Meshes (Strictly clear of walls, dam blocks & sediment -> 100% calm F1..F27!)
    reservoir_mesh = build_water_channel_mesh(
        "Asset_FLIP_Reservoir",
        x_min=3.66,
        x_max=6.92,
        y_half=1.14,
        z_surface_fn=lambda x, y: 1.68,
        z_floor_offset=0.16,
    )
    reservoir_obj = add_asset_object(col_assets, "Asset_FLIP_Reservoir", reservoir_mesh)

    # Shallow calm baseline stream sitting cleanly above the riverbed sediment (boulders carved out via Boolean!)
    baseline_mesh = build_water_channel_mesh(
        "Asset_FLIP_BaselineStream",
        x_min=-6.15,
        x_max=1.35,
        y_half=1.12,
        z_surface_fn=lambda x, y: riverbed_z(x, channel_center_y(x)) + 0.46,
        z_floor_offset=0.26,
    )
    baseline_obj = add_asset_object(col_assets, "Asset_FLIP_BaselineStream", baseline_mesh)

    # Post-breach sustained upstream river inflow (balanced height z=1.24 so hero boulder crest stays visible!)
    inflow_mesh = build_water_channel_mesh(
        "Asset_FLIP_UpstreamInflow",
        x_min=6.35,
        x_max=7.02,
        y_half=1.04,
        z_surface_fn=lambda x, y: 1.24,
        z_floor_offset=0.16,
    )
    inflow_obj = add_asset_object(col_assets, "Asset_FLIP_UpstreamInflow", inflow_mesh)

    print("[BUILD] 4. building Geometry Nodes tree...", file=sys.stderr, flush=True)
    sim_mesh = bpy.data.meshes.new("RiverDamBreach_Sim_Mesh")
    sim_obj = bpy.data.objects.new("RiverDamBreach_MultiPhysics", sim_mesh)
    scene.collection.objects.link(sim_obj)

    tree = bpy.data.node_groups.new("GN_RiverDamBreach_MultiPhysics", "GeometryNodeTree")

    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    s_flip_psep = tree.interface.new_socket("FLIP Particle Separation", in_out="INPUT", socket_type="NodeSocketFloat")
    s_flip_psep.default_value = DEFAULT_FLIP_PSEP
    s_flip_psep.min_value = 0.015
    s_flip_psep.max_value = 0.15

    s_mpm_psep = tree.interface.new_socket("MPM Particle Separation", in_out="INPUT", socket_type="NodeSocketFloat")
    s_mpm_psep.default_value = DEFAULT_MPM_PSEP
    s_mpm_psep.min_value = 0.02
    s_mpm_psep.max_value = 0.15

    s_breach_f = tree.interface.new_socket("Breach Frame", in_out="INPUT", socket_type="NodeSocketInt")
    s_breach_f.default_value = DEFAULT_BREACH_FRAME
    s_breach_f.min_value = 1
    s_breach_f.max_value = 150

    s_heatmap = tree.interface.new_socket("Use Velocity Heatmap", in_out="INPUT", socket_type="NodeSocketBool")
    s_heatmap.default_value = True

    g_in = tree.nodes.new("NodeGroupInput"); g_in.location = (-2200, 0)
    g_out = tree.nodes.new("NodeGroupOutput"); g_out.location = (2400, 0)

    # -----------------------------------------------------------------------
    # A. RBD WORLD SETUP
    # -----------------------------------------------------------------------
    jb_rbd = tree.nodes.new("NodeJoinBundle"); jb_rbd.location = (-720, 620)

    terrain_geo = object_info_world(tree, terrain_obj, x=-1680, y=1080)
    rbd_terrain = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rbd_terrain.location = (-1320, 1080)
    set_inputs(
        rbd_terrain,
        Geometry=terrain_geo,
        **{"Name Prefix": "CanyonTerrain", "Body Type": "Static", "Shape": "Triangle Mesh", "Friction": 0.65, "Restitution": 0.05},
    )
    tree.links.new(rbd_terrain.outputs["World"], jb_rbd.inputs["Bundle"])

    # A2. Static Riverbed Boulders (12 boulders; also joined to carve out clean initial water pockets)
    join_boulders = tree.nodes.new("GeometryNodeJoinGeometry"); join_boulders.location = (-1320, 380)
    for i, bobj in enumerate(static_boulder_objs):
        bg = object_info_world(tree, bobj, x=-1680, y=880 - i * 45)
        tree.links.new(bg, join_boulders.inputs["Geometry"])
        rbd_b = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rbd_b.location = (-1320, 880 - i * 45)
        set_inputs(
            rbd_b,
            Geometry=bg,
            **{"Name Prefix": bobj.name, "Body Type": "Static", "Shape": "Convex Hull", "Friction": 0.60, "Restitution": 0.05},
        )
        tree.links.new(rbd_b.outputs["World"], jb_rbd.inputs["Bundle"])

    for i, cobj in enumerate(dyn_cobble_objs):
        cg = object_info_world(tree, cobj, x=-1680, y=280 - i * 45)
        rbd_c = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rbd_c.location = (-1320, 280 - i * 45)
        set_inputs(
            rbd_c,
            Geometry=cg,
            **{
                "Name Prefix": cobj.name, "Body Type": "Dynamic", "Shape": "Convex Hull",
                "Density": 2350.0, "Friction": 0.60, "Restitution": 0.06,
                "Linear Damping": 0.06, "Angular Damping": 0.14,
            },
        )
        tree.links.new(rbd_c.outputs["World"], jb_rbd.inputs["Bundle"])

    scene_time = tree.nodes.new("GeometryNodeInputSceneTime"); scene_time.location = (-1960, -140)
    for i, (dobj, rel_off) in enumerate(dam_block_objs):
        add_off = tree.nodes.new("ShaderNodeMath"); add_off.operation = "ADD"; add_off.location = (-1740, -60 - i * 50)
        tree.links.new(g_in.outputs["Breach Frame"], add_off.inputs[0])
        add_off.inputs[1].default_value = float(rel_off)

        cmp_anim = tree.nodes.new("FunctionNodeCompare"); cmp_anim.data_type = "FLOAT"; cmp_anim.operation = "LESS_THAN"
        cmp_anim.location = (-1560, -60 - i * 50)
        tree.links.new(scene_time.outputs["Frame"], cmp_anim.inputs["A"])
        tree.links.new(add_off.outputs["Value"], cmp_anim.inputs["B"])

        dg = object_info_world(tree, dobj, x=-1380, y=-60 - i * 50)
        rbd_d = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rbd_d.location = (-1140, -60 - i * 50)
        set_inputs(
            rbd_d,
            Geometry=dg,
            Animated=cmp_anim.outputs["Result"],
            **{
                "Name Prefix": dobj.name, "Body Type": "Dynamic", "Shape": "Convex Hull",
                "Density": 1900.0, "Friction": 0.55, "Restitution": 0.05,
                "Linear Damping": 0.04, "Angular Damping": 0.10,
            },
        )
        tree.links.new(rbd_d.outputs["World"], jb_rbd.inputs["Bundle"])

    for i, brobj in enumerate(branch_objs):
        brg = object_info_world(tree, brobj, x=-1680, y=-540 - i * 45)
        rbd_br = tree.nodes.new("GeometryNodeJoltSetRigidBody"); rbd_br.location = (-1320, -540 - i * 45)
        set_inputs(
            rbd_br,
            Geometry=brg,
            **{
                "Name Prefix": brobj.name, "Body Type": "Dynamic", "Shape": "Compound",
                "Density": 450.0, "Friction": 0.45, "Restitution": 0.04,
                "Linear Damping": 0.06, "Angular Damping": 0.15,
            },
        )
        tree.links.new(rbd_br.outputs["World"], jb_rbd.inputs["Bundle"])

    # -----------------------------------------------------------------------
    # B. MPM WORLD SETUP (Earthen Dam Embankment + Riverbed Mud/Sand Erosion)
    # -----------------------------------------------------------------------
    mpm_cont = tree.nodes.new("GeometryNodeMpmContainer"); mpm_cont.location = (-1180, -1350)
    set_inputs(
        mpm_cont,
        **{
            "Bounds Mode": "Box", "Domain Min": DOM_MIN, "Domain Max": DOM_MAX,
            "Particle Separation": g_in.outputs["MPM Particle Separation"],
            "Grid Scale": 2.0, "Kill Outside": True,
            "Wall -X": False, "Wall +X": True, "Wall -Y": True, "Wall +Y": True,
            "Wall -Z": True, "Wall +Z": False, "Boundary Friction": 0.50,
        },
    )

    mpm_mat_dam = tree.nodes.new("GeometryNodeMpmMaterial"); mpm_mat_dam.location = (-1180, -1620)
    set_inputs(
        mpm_mat_dam,
        Preset="Granular Sand", Density=1650.0,
        **{
            "Material Tag": "dam_earth",
            "Young's Modulus": 110000.0, "Poisson's Ratio": 0.25,
            "Friction Angle": 32.0, "Cohesion": 0.016,
            "Breakable Cohesion": True, "Cohesion Break Strain": 0.032, "Volume Correction": 0.5,
        },
    )

    mpm_mat_bed = tree.nodes.new("GeometryNodeMpmMaterial"); mpm_mat_bed.location = (-1180, -1860)
    set_inputs(
        mpm_mat_bed,
        Preset="Granular Sand", Density=1500.0,
        **{
            "Material Tag": "river_sediment",
            "Young's Modulus": 90000.0, "Poisson's Ratio": 0.22,
            "Friction Angle": 25.0, "Cohesion": 0.005,
            "Breakable Cohesion": False, "Volume Correction": 0.45,
        },
    )

    mpm_dam_geo = object_info_world(tree, mpm_dam_obj, x=-1460, y=-1520)
    mpm_src_dam = tree.nodes.new("GeometryNodeMpmSource"); mpm_src_dam.location = (-920, -1520)
    set_inputs(
        mpm_src_dam, Geometry=mpm_dam_geo, Material=mpm_mat_dam.outputs["Material"],
        **{"Emit Mode": "Initial Fill", "Fill Method": "Volume", "Jitter": 0.35},
    )

    mpm_bed_geo = object_info_world(tree, mpm_bed_obj, x=-1460, y=-1780)
    mpm_src_bed = tree.nodes.new("GeometryNodeMpmSource"); mpm_src_bed.location = (-920, -1780)
    set_inputs(
        mpm_src_bed, Geometry=mpm_bed_geo, Material=mpm_mat_bed.outputs["Material"],
        **{"Emit Mode": "Initial Fill", "Fill Method": "Volume", "Jitter": 0.35},
    )

    jb_mpm = tree.nodes.new("NodeJoinBundle"); jb_mpm.location = (-660, -1580)
    tree.links.new(mpm_cont.outputs["Container"], jb_mpm.inputs["Bundle"])
    tree.links.new(mpm_src_dam.outputs["Source"], jb_mpm.inputs["Bundle"])
    tree.links.new(mpm_src_bed.outputs["Source"], jb_mpm.inputs["Bundle"])

    # -----------------------------------------------------------------------
    # C. FLIP WORLD SETUP
    # -----------------------------------------------------------------------
    flip_dom = tree.nodes.new("GeometryNodeFlipDomain"); flip_dom.location = (-1180, -2140)
    set_inputs(
        flip_dom,
        **{
            "Bounds Mode": "Box", "Domain Min": DOM_MIN, "Domain Max": DOM_MAX,
            "Particle Separation": g_in.outputs["FLIP Particle Separation"],
            "Grid Scale": 2.0, "Kill Outside": True,
            "Wall -X": False, "Wall +X": True, "Wall -Y": True, "Wall +Y": True,
            "Wall -Z": True, "Wall +Z": False,
        },
    )

    res_geo = object_info_world(tree, reservoir_obj, x=-1460, y=-2340)
    flip_src_res = tree.nodes.new("GeometryNodeFlipSource"); flip_src_res.location = (-920, -2340)
    set_inputs(
        flip_src_res, Geometry=res_geo,
        **{"Emit Mode": "Initial Fill", "Boundary Type": "None", "Velocity": (0.0, 0.0, 0.0), "Enable Narrow Band": False},
    )

    base_geo_raw = object_info_world(tree, baseline_obj, x=-1640, y=-2560)
    # Subtract static riverbed boulders from initial baseline water so zero particles spawn inside rocks!
    bool_base = tree.nodes.new("GeometryNodeMeshBoolean"); bool_base.operation = "DIFFERENCE"; bool_base.location = (-1260, -2560)
    tree.links.new(base_geo_raw, bool_base.inputs["Mesh 1"])
    tree.links.new(join_boulders.outputs["Geometry"], bool_base.inputs["Mesh 2"])

    flip_src_base = tree.nodes.new("GeometryNodeFlipSource"); flip_src_base.location = (-920, -2560)
    set_inputs(
        flip_src_base, Geometry=bool_base.outputs["Mesh"],
        **{"Emit Mode": "Initial Fill", "Boundary Type": "None", "Velocity": (-0.65, 0.0, 0.0), "Enable Narrow Band": False},
    )

    # Post-breach sustained upstream flood river inflow (active once Frame >= Breach Frame)
    cmp_post = tree.nodes.new("FunctionNodeCompare"); cmp_post.data_type = "FLOAT"; cmp_post.operation = "GREATER_EQUAL"
    cmp_post.location = (-1680, -2820)
    tree.links.new(scene_time.outputs["Frame"], cmp_post.inputs["A"])
    tree.links.new(g_in.outputs["Breach Frame"], cmp_post.inputs["B"])

    inf_geo = object_info_world(tree, inflow_obj, x=-1460, y=-2820)
    sw_post = tree.nodes.new("GeometryNodeSwitch"); sw_post.input_type = "GEOMETRY"; sw_post.location = (-1200, -2820)
    tree.links.new(cmp_post.outputs["Result"], sw_post.inputs["Switch"])
    tree.links.new(inf_geo, sw_post.inputs["True"])

    flip_src_inflow = tree.nodes.new("GeometryNodeFlipSource"); flip_src_inflow.location = (-920, -2820)
    set_inputs(
        flip_src_inflow, Geometry=sw_post.outputs["Output"],
        **{"Emit Mode": "Continuous Emitter", "Boundary Type": "None", "Velocity": (-2.35, 0.0, 0.0), "Enable Narrow Band": False},
    )

    jb_flip = tree.nodes.new("NodeJoinBundle"); jb_flip.location = (-640, -2520)
    tree.links.new(flip_dom.outputs["Domain"], jb_flip.inputs["Bundle"])
    tree.links.new(flip_src_res.outputs["Source"], jb_flip.inputs["Bundle"])
    tree.links.new(flip_src_base.outputs["Source"], jb_flip.inputs["Bundle"])
    tree.links.new(flip_src_inflow.outputs["Source"], jb_flip.inputs["Bundle"])

    # -----------------------------------------------------------------------
    # D. SIMULATION ZONE + MULTI-PHYSICS COUPLING SOLVER
    # -----------------------------------------------------------------------
    sim_in = tree.nodes.new("GeometryNodeSimulationInput"); sim_in.location = (-300, 0)
    sim_out = tree.nodes.new("GeometryNodeSimulationOutput"); sim_out.location = (640, 0)
    sim_in.pair_with_output(sim_out)
    sim_out.state_items.clear()
    sim_out.state_items.new("BUNDLE", "World")

    f_grav = tree.nodes.new("GeometryNodeMultiPhysicsForce"); f_grav.location = (-40, -480)
    set_inputs(f_grav, Mode="Gravity", Strength=1.0, Direction=(0.0, 0.0, -9.81))

    m_sol = tree.nodes.new("GeometryNodeMultiPhysicsSolver"); m_sol.location = (340, 0)
    tree.links.new(sim_in.outputs["World"], m_sol.inputs["Worlds"])
    tree.links.new(sim_in.outputs["Delta Time"], m_sol.inputs["Delta Time"])
    tree.links.new(f_grav.outputs["Force"], m_sol.inputs["Effectors"])
    set_inputs(m_sol, **{"Coupling Substeps": 2})

    rbd_sol = tree.nodes.new("GeometryNodeJoltSolver"); rbd_sol.location = (40, 260)
    tree.links.new(jb_rbd.outputs["Bundle"], rbd_sol.inputs["World"])
    tree.links.new(sim_in.outputs["Delta Time"], rbd_sol.inputs["Delta Time"])
    tree.links.new(rbd_sol.outputs["World"], m_sol.inputs["Worlds"])

    mpm_sol = tree.nodes.new("GeometryNodeMpmSolver"); mpm_sol.location = (40, 0)
    tree.links.new(jb_mpm.outputs["Bundle"], mpm_sol.inputs["World"])
    tree.links.new(sim_in.outputs["Delta Time"], mpm_sol.inputs["Delta Time"])
    set_inputs(
        mpm_sol,
        **{"APIC Damping": 0.08, "Velocity Damping": 0.02, "Adaptive Substeps": True, "CFL Number": 0.4, "Max Substeps": 128},
    )
    tree.links.new(mpm_sol.outputs["World"], m_sol.inputs["Worlds"])

    flip_sol = tree.nodes.new("GeometryNodeFlipSolver"); flip_sol.location = (40, -240)
    tree.links.new(jb_flip.outputs["Bundle"], flip_sol.inputs["World"])
    tree.links.new(sim_in.outputs["Delta Time"], flip_sol.inputs["Delta Time"])
    set_inputs(
        flip_sol,
        **{"Velocity Transfer": "APIC", "Min Substeps": 1, "Max Substeps": 4, "CFL Number": 2.0, "Pressure Iterations": 120},
    )
    tree.links.new(flip_sol.outputs["World"], m_sol.inputs["Worlds"])

    tree.links.new(m_sol.outputs["World"], sim_out.inputs["World"])

    # -----------------------------------------------------------------------
    # E. EXTRACTION, MPM MUD MESHING, FLIP SURFACING + 'flow_color' HEATMAP
    # -----------------------------------------------------------------------
    # E1. RBD (canyon terrain, static boulders, dynamic cobbles, dam blocks, buoyant branches)
    # Strip internal Jolt helper PointCloud via SeparateComponents so zero stray white dots appear!
    ext_rbd = tree.nodes.new("GeometryNodeMultiPhysicsExtract"); ext_rbd.location = (920, 340)
    set_inputs(ext_rbd, Domain="RBD")
    tree.links.new(sim_out.outputs["World"], ext_rbd.inputs["World"])

    sep_rbd = tree.nodes.new("GeometryNodeSeparateComponents"); sep_rbd.location = (1180, 340)
    tree.links.new(ext_rbd.outputs["Geometry"], sep_rbd.inputs["Geometry"])

    # E2. MPM mud/sediment -> smooth continuous wet mud surface via Points to Volume -> Volume to Mesh!
    ext_mpm = tree.nodes.new("GeometryNodeMultiPhysicsExtract"); ext_mpm.location = (920, 40)
    set_inputs(ext_mpm, Domain="MPM")
    tree.links.new(sim_out.outputs["World"], ext_mpm.inputs["World"])

    mpm_vox = tree.nodes.new("ShaderNodeMath"); mpm_vox.operation = "MULTIPLY"; mpm_vox.location = (920, -120)
    tree.links.new(g_in.outputs["MPM Particle Separation"], mpm_vox.inputs[0])
    mpm_vox.inputs[1].default_value = 0.85

    mpm_rad = tree.nodes.new("ShaderNodeMath"); mpm_rad.operation = "MULTIPLY"; mpm_rad.location = (920, -240)
    tree.links.new(g_in.outputs["MPM Particle Separation"], mpm_rad.inputs[0])
    mpm_rad.inputs[1].default_value = 1.22

    p2v_mud = tree.nodes.new("GeometryNodePointsToVolume"); p2v_mud.location = (1180, 40)
    set_inputs(p2v_mud, **{"Resolution Mode": "Size", "Density": 1.0})
    tree.links.new(ext_mpm.outputs["Geometry"], p2v_mud.inputs["Points"])
    tree.links.new(mpm_vox.outputs["Value"], p2v_mud.inputs["Voxel Size"])
    tree.links.new(mpm_rad.outputs["Value"], p2v_mud.inputs["Radius"])

    v2m_mud = tree.nodes.new("GeometryNodeVolumeToMesh"); v2m_mud.location = (1420, 40)
    tree.links.new(p2v_mud.outputs["Volume"], v2m_mud.inputs["Volume"])
    v2m_mud.inputs["Threshold"].default_value = 0.14
    v2m_mud.inputs["Adaptivity"].default_value = 0.06

    smooth_mud = tree.nodes.new("GeometryNodeSetShadeSmooth"); smooth_mud.location = (1640, 40)
    tree.links.new(v2m_mud.outputs["Mesh"], smooth_mud.inputs["Geometry"])
    smooth_mud.inputs["Shade Smooth"].default_value = True

    mpm_mat_out = set_mat_node(tree, smooth_mud.outputs["Geometry"], mats["mud"], x=1860, y=40)

    # E3. FLIP fluid surface reconstruction + precompute 'flow_speed' & RGBA 'flow_color' heatmap!
    ext_flip = tree.nodes.new("GeometryNodeMultiPhysicsExtract"); ext_flip.location = (920, -440)
    set_inputs(ext_flip, Domain="FLIP")
    tree.links.new(sim_out.outputs["World"], ext_flip.inputs["World"])

    surf_vox = tree.nodes.new("ShaderNodeMath"); surf_vox.operation = "MULTIPLY"; surf_vox.location = (920, -600)
    tree.links.new(g_in.outputs["FLIP Particle Separation"], surf_vox.inputs[0])
    surf_vox.inputs[1].default_value = 0.88

    surf_rad = tree.nodes.new("ShaderNodeMath"); surf_rad.operation = "MULTIPLY"; surf_rad.location = (920, -720)
    tree.links.new(g_in.outputs["FLIP Particle Separation"], surf_rad.inputs[0])
    surf_rad.inputs[1].default_value = 0.74

    flip_surf = tree.nodes.new("GeometryNodeFlipSurface"); flip_surf.location = (1180, -440)
    tree.links.new(ext_flip.outputs["Geometry"], flip_surf.inputs["Points"])
    tree.links.new(surf_vox.outputs["Value"], flip_surf.inputs["Voxel Size"])
    tree.links.new(surf_rad.outputs["Value"], flip_surf.inputs["Particle Radius"])
    set_inputs(flip_surf, **{"Smoothing Iterations": 2})

    # Read FLIP surface 'velocity' -> length -> store scalar 'flow_speed' AND exact Pococo RGBA 'flow_color'
    na_vsurf = tree.nodes.new("GeometryNodeInputNamedAttribute"); na_vsurf.data_type = "FLOAT_VECTOR"; na_vsurf.location = (1120, -680)
    na_vsurf.inputs["Name"].default_value = "velocity"
    vsurf_len = tree.nodes.new("ShaderNodeVectorMath"); vsurf_len.operation = "LENGTH"; vsurf_len.location = (1300, -680)
    tree.links.new(active_socket(na_vsurf.outputs, "Attribute"), vsurf_len.inputs[0])

    store_spd = tree.nodes.new("GeometryNodeStoreNamedAttribute"); store_spd.data_type = "FLOAT"; store_spd.domain = "POINT"
    store_spd.location = (1460, -440)
    store_spd.inputs["Name"].default_value = "flow_speed"
    tree.links.new(flip_surf.outputs["Mesh"], store_spd.inputs["Geometry"])
    tree.links.new(vsurf_len.outputs["Value"], active_socket(store_spd.inputs, "Value"))

    mr_heat = tree.nodes.new("ShaderNodeMapRange"); mr_heat.clamp = True; mr_heat.location = (1480, -680)
    mr_heat.inputs["From Min"].default_value = 0.0
    mr_heat.inputs["From Max"].default_value = 5.6
    mr_heat.inputs["To Min"].default_value = 0.0
    mr_heat.inputs["To Max"].default_value = 1.0
    tree.links.new(vsurf_len.outputs["Value"], mr_heat.inputs["Value"])

    ramp_heat = tree.nodes.new("ShaderNodeValToRGB"); ramp_heat.location = (1660, -680)
    cr_h = ramp_heat.color_ramp
    cr_h.interpolation = "LINEAR"
    cr_h.elements[0].position = 0.00; cr_h.elements[0].color = (0.015, 0.09, 0.62, 1.0)   # 0.0 m/s Deep Blue
    cr_h.elements[1].position = 1.00; cr_h.elements[1].color = (0.85, 0.035, 0.02, 1.0)   # 4.2+ m/s Crimson Red
    for pos, col in (
        (0.20, (0.02, 0.50, 0.82, 1.0)),   # 0.8 m/s Cyan
        (0.40, (0.08, 0.72, 0.25, 1.0)),   # 1.7 m/s Green
        (0.60, (0.94, 0.80, 0.04, 1.0)),   # 2.5 m/s Yellow
        (0.80, (0.96, 0.30, 0.02, 1.0)),   # 3.4 m/s Orange
    ):
        el = cr_h.elements.new(pos)
        el.color = col
    tree.links.new(mr_heat.outputs["Result"], ramp_heat.inputs["Fac"])

    store_col = tree.nodes.new("GeometryNodeStoreNamedAttribute"); store_col.data_type = "FLOAT_COLOR"; store_col.domain = "POINT"
    store_col.location = (1720, -440)
    store_col.inputs["Name"].default_value = "flow_color"
    tree.links.new(store_spd.outputs["Geometry"], store_col.inputs["Geometry"])
    tree.links.new(ramp_heat.outputs["Color"], active_socket(store_col.inputs, "Value"))

    mat_sw = tree.nodes.new("GeometryNodeSwitch"); mat_sw.input_type = "MATERIAL"; mat_sw.location = (1820, -860)
    tree.links.new(g_in.outputs["Use Velocity Heatmap"], mat_sw.inputs["Switch"])
    mat_sw.inputs["False"].default_value = mats["water_real"]
    mat_sw.inputs["True"].default_value = mats["water_vel"]

    sm_water = tree.nodes.new("GeometryNodeSetMaterial"); sm_water.location = (1960, -440)
    tree.links.new(store_col.outputs["Geometry"], sm_water.inputs["Geometry"])
    tree.links.new(mat_sw.outputs["Output"], sm_water.inputs["Material"])

    # Join all coupled domains (clean: RBD Mesh+Instances only, MPM smooth mud, FLIP heatmap water)
    join_all = tree.nodes.new("GeometryNodeJoinGeometry"); join_all.location = (2200, 0)
    for sock in (
        sep_rbd.outputs["Mesh"],
        sep_rbd.outputs["Instances"],
        mpm_mat_out,
        sm_water.outputs["Geometry"],
    ):
        tree.links.new(sock, join_all.inputs["Geometry"])
    tree.links.new(join_all.outputs["Geometry"], g_out.inputs["Geometry"])

    # Attach modifier AFTER full node graph is constructed (Blender 5.4 inherits interface defaults)
    mod = sim_obj.modifiers.new("MultiPhysics_RiverDamBreach", "NODES")
    mod.node_group = tree

    print("[BUILD] 5. saving .blend...", file=sys.stderr, flush=True)
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"[SAVED] {OUT_BLEND}", file=sys.stderr, flush=True)
    return scene, sim_obj


# ---------------------------------------------------------------------------
# Headless Physics Verification & Multi-Frame Preview Rendering
# ---------------------------------------------------------------------------

def inspect_frame_metrics(sim_obj, frame):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = sim_obj.evaluated_get(dg)
    mesh = ev.to_mesh()
    n_verts = len(mesh.vertices)
    finite = True
    mean_spd = p95_spd = max_spd = 0.0
    if n_verts > 0:
        co = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape((-1, 3))
        finite = bool(np.isfinite(co).all())
        spd_attr = mesh.attributes.get("flow_speed")
        if spd_attr is not None and spd_attr.data_type == "FLOAT":
            spd = np.empty(len(spd_attr.data), dtype=np.float32)
            spd_attr.data.foreach_get("value", spd)
            nz = spd[spd > 1e-4]
            if len(nz) > 0:
                mean_spd = float(np.mean(nz))
                p95_spd = float(np.percentile(nz, 95))
                max_spd = float(np.max(nz))
    ev.to_mesh_clear()

    inst_xs_wood = []
    inst_xs_dam = []
    for inst in dg.object_instances:
        if inst.parent == ev or inst.object == ev:
            ob = inst.object
            mats = getattr(ob.data, "materials", None) if ob and ob.data else None
            mname = mats[0].name if mats and len(mats) > 0 and mats[0] else ""
            x_loc = float(inst.matrix_world.translation.x)
            if mname == "Mat_Branch_Deadwood":
                inst_xs_wood.append(x_loc)
            elif mname == "Mat_Dam_Masonry":
                inst_xs_dam.append(x_loc)

    wood_str = f"wood(n={len(inst_xs_wood)}, dx_mean={np.mean(inst_xs_wood):.2f}, dx_min={np.min(inst_xs_wood):.2f})" if inst_xs_wood else "wood(0)"
    dam_str = f"dam(n={len(inst_xs_dam)}, dx_mean={np.mean(inst_xs_dam):.2f})" if inst_xs_dam else "dam(0)"

    print(
        f"[F{frame:03d}] verts={n_verts:,} finite={finite} "
        f"flow_speed(mean={mean_spd:.2f}, p95={p95_spd:.2f}, max={max_spd:.2f} m/s) "
        f"| {dam_str} | {wood_str}",
        file=sys.stderr,
        flush=True,
    )
    return finite


def run_verify_and_render(do_verify=True, do_render=False, max_frame=120):
    bpy.ops.wm.open_mainfile(filepath=str(OUT_BLEND))
    scene = bpy.context.scene
    sim_obj = bpy.data.objects["RiverDamBreach_MultiPhysics"]

    key_render_frames = {1, 12, 28, 48, 75, 105}
    if do_render:
        RENDER_DIR.mkdir(parents=True, exist_ok=True)
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        scene.cycles.device = "CPU"
        scene.cycles.samples = 28
        scene.cycles.use_denoising = True

    t_start = time.perf_counter()
    step_ms = []
    for f in range(1, max_frame + 1):
        t0 = time.perf_counter()
        scene.frame_set(f)
        bpy.context.evaluated_depsgraph_get()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        step_ms.append(dt_ms)
        if f <= 3 or f % 15 == 0 or f == max_frame:
            print(f"[STEP F{f:03d}] {dt_ms:.1f} ms", file=sys.stderr, flush=True)

        if f in (1, 12, 20, 28, 48, 75, 105, 120) or f == max_frame:
            ok = inspect_frame_metrics(sim_obj, f)
            assert ok, f"Non-finite vertex coordinates detected at frame {f}!"

        if do_render and f in key_render_frames:
            out_png = RENDER_DIR / f"final_f{f:03d}.png"
            scene.render.filepath = str(out_png)
            r0 = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            print(f"  -> Rendered {out_png.name} in {time.perf_counter() - r0:.1f}s", file=sys.stderr, flush=True)

    avg_ms = float(np.mean(step_ms[1:])) if len(step_ms) > 1 else step_ms[0]
    print(
        f"[DONE] 1..{max_frame} total={time.perf_counter() - t_start:.1f}s "
        f"avg_step={avg_ms:.1f}ms ({1000.0 / max(avg_ms, 1e-3):.2f} FPS)",
        file=sys.stderr,
        flush=True,
    )


def main():
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    do_verify = "--verify" in extra or "--render" in extra
    do_render = "--render" in extra
    max_frame = 120
    for arg in extra:
        if arg.startswith("--frames="):
            max_frame = int(arg.split("=", 1)[1])

    build_scene()
    if do_verify:
        run_verify_and_render(do_verify=do_verify, do_render=do_render, max_frame=max_frame)


if __name__ == "__main__":
    main()
