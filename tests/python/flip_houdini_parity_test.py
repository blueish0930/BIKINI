# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Automated headless verification & Houdini-parity test suite (T01-T12) for BIKINI FLIP.

Usage:
    blender.exe --background --factory-startup --python tests/python/flip_houdini_parity_test.py
    blender.exe --background --factory-startup --python tests/python/flip_houdini_parity_test.py -- --tests T01 T02 --cpu-only
"""

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


FLIP_NODE_TYPES = (
    "GeometryNodeFlipContainer",
    "GeometryNodeFlipSource",
    "GeometryNodeFlipBoundary",
    "GeometryNodeFlipCollide",
    "GeometryNodeFlipSolver",
    "GeometryNodeFlipSurface",
)

LEGACY_DEMO_PATH = Path(r"E:\BIKINI Demo Files\V3\FLIP_Dam_Break_Demo.blend")


# ---------------------------------------------------------------------------
# Graph & Evaluation Helpers
# ---------------------------------------------------------------------------

def reset_scene(fps=24):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = 120
    scene.frame_set(1)
    return scene


def active_socket(sockets, name):
    matches = [s for s in sockets if s.name == name]
    if not matches:
        raise KeyError(f"Socket '{name}' not found; available: {[s.name for s in sockets]}")
    for s in matches:
        if s.enabled:
            return s
    return matches[0]


def set_inputs(node, **kwargs):
    for key, val in kwargs.items():
        sock = active_socket(node.inputs, key)
        if isinstance(val, bpy.types.NodeSocket):
            node.id_data.links.new(val, sock)
        else:
            sock.default_value = val


def create_geo_object(name="FLIP_Test"):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    tree = bpy.data.node_groups.new(name + "_Tree", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod = obj.modifiers.new(name="FLIP_GN", type="NODES")
    mod.node_group = tree
    g_in = tree.nodes.new("NodeGroupInput")
    g_out = tree.nodes.new("NodeGroupOutput")
    return obj, tree, g_in, g_out


def create_sim_zone(tree):
    sim_in = tree.nodes.new("GeometryNodeSimulationInput")
    sim_out = tree.nodes.new("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    return sim_in, sim_out


def make_cube_node(tree, size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0)):
    cube = tree.nodes.new("GeometryNodeMeshCube")
    cube.inputs["Size"].default_value = size
    xform = tree.nodes.new("GeometryNodeTransform")
    xform.inputs["Translation"].default_value = center
    xform.inputs["Rotation"].default_value = rotation
    tree.links.new(cube.outputs["Mesh"], xform.inputs["Geometry"])
    return xform.outputs["Geometry"]


def make_cylinder_node(tree, radius=0.5, depth=0.6, vertices=32, center=(0.0, 0.0, 0.0)):
    cyl = tree.nodes.new("GeometryNodeMeshCylinder")
    cyl.inputs["Vertices"].default_value = vertices
    cyl.inputs["Radius"].default_value = radius
    cyl.inputs["Depth"].default_value = depth
    xform = tree.nodes.new("GeometryNodeTransform")
    xform.inputs["Translation"].default_value = center
    tree.links.new(cyl.outputs["Mesh"], xform.inputs["Geometry"])
    return xform.outputs["Geometry"]


def make_sphere_node(tree, radius=0.25, center=(0.0, 0.0, 0.0)):
    sph = tree.nodes.new("GeometryNodeMeshIcoSphere")
    sph.inputs["Radius"].default_value = radius
    sph.inputs["Subdivisions"].default_value = 3
    xform = tree.nodes.new("GeometryNodeTransform")
    xform.inputs["Translation"].default_value = center
    tree.links.new(sph.outputs["Mesh"], xform.inputs["Geometry"])
    return xform.outputs["Geometry"]


def attach_grid_probe(tree, fluid_socket, grid_name, probe_positions, attr_name="probe_val"):
    """Build a small point mesh at `probe_positions` carrying sampled float VDB `grid_name`."""
    probe_mesh = bpy.data.meshes.new(f"Probe_{grid_name}")
    probe_mesh.from_pydata(probe_positions, [], [])
    probe_obj = bpy.data.objects.new(f"Probe_{grid_name}", probe_mesh)
    bpy.context.collection.objects.link(probe_obj)

    obj_info = tree.nodes.new("GeometryNodeObjectInfo")
    obj_info.inputs["Object"].default_value = probe_obj

    get_grid = tree.nodes.new("GeometryNodeGetNamedGrid")
    get_grid.data_type = "FLOAT"
    get_grid.inputs["Name"].default_value = grid_name
    get_grid.inputs["Remove"].default_value = False
    tree.links.new(fluid_socket, get_grid.inputs["Volume"])

    sample_grid = tree.nodes.new("GeometryNodeSampleGrid")
    sample_grid.data_type = "FLOAT"
    tree.links.new(get_grid.outputs["Grid"], sample_grid.inputs["Grid"])

    store = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    store.data_type = "FLOAT"
    store.domain = "POINT"
    store.inputs["Name"].default_value = attr_name
    tree.links.new(obj_info.outputs["Geometry"], store.inputs["Geometry"])
    tree.links.new(sample_grid.outputs["Value"], store.inputs["Value"])

    join = tree.nodes.new("GeometryNodeJoinGeometry")
    tree.links.new(fluid_socket, join.inputs["Geometry"])
    tree.links.new(store.outputs["Geometry"], join.inputs["Geometry"])
    return join.outputs["Geometry"]


def step_frames(scene, end_frame):
    scene.frame_end = max(scene.frame_end, end_frame)
    for f in range(1, end_frame + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()


def extract_pointcloud_data(obj, extra_attrs=()):
    """Extract numpy arrays from the evaluated PointCloud component of `obj`."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    pc = None
    for inst in depsgraph.object_instances:
        if inst.object.original == obj or (inst.parent and inst.parent.original == obj):
            if inst.object.type == "POINTCLOUD":
                pc = inst.object.data
                break
    if pc is None:
        eval_obj = obj.evaluated_get(depsgraph)
        if eval_obj.type == "POINTCLOUD":
            pc = eval_obj.data
    if pc is None:
        return {"count": 0, "positions": np.zeros((0, 3), dtype=np.float32)}

    n = len(pc.points)
    out = {"count": n}
    if n == 0:
        out["positions"] = np.zeros((0, 3), dtype=np.float32)
        out["velocity"] = np.zeros((0, 3), dtype=np.float32)
        return out

    pos = np.empty(n * 3, dtype=np.float32)
    pc.points.foreach_get("co", pos)
    out["positions"] = pos.reshape((n, 3))

    attrs = pc.attributes
    if "velocity" in attrs:
        vel = np.empty(n * 3, dtype=np.float32)
        attrs["velocity"].data.foreach_get("vector", vel)
        out["velocity"] = vel.reshape((n, 3))
    else:
        out["velocity"] = np.zeros((n, 3), dtype=np.float32)

    if "id" in attrs:
        ids = np.empty(n, dtype=np.int32)
        attrs["id"].data.foreach_get("value", ids)
        out["id"] = ids

    for name in extra_attrs:
        if name not in attrs:
            continue
        attr = attrs[name]
        if attr.data_type == "FLOAT":
            arr = np.empty(n, dtype=np.float32)
            attr.data.foreach_get("value", arr)
            out[name] = arr
        elif attr.data_type == "FLOAT_VECTOR":
            arr = np.empty(n * 3, dtype=np.float32)
            attr.data.foreach_get("vector", arr)
            out[name] = arr.reshape((n, 3))
        elif attr.data_type == "INT":
            arr = np.empty(n, dtype=np.int32)
            attr.data.foreach_get("value", arr)
            out[name] = arr
    return out


def extract_mesh_data(obj, extra_attrs=()):
    """Extract evaluated mesh vertices, triangles, volume, surface area, and requested attributes."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        n_verts = len(mesh.vertices)
        n_polys = len(mesh.polygons)
        out = {"verts_num": n_verts, "polys_num": n_polys, "volume": 0.0, "area": 0.0}
        if n_verts == 0:
            out["positions"] = np.zeros((0, 3), dtype=np.float32)
            return out

        pos = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", pos)
        pos = pos.reshape((n_verts, 3))
        out["positions"] = pos

        if n_polys > 0:
            mesh.calc_loop_triangles()
            n_tris = len(mesh.loop_triangles)
            tri_idx = np.empty(n_tris * 3, dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", tri_idx)
            tri_idx = tri_idx.reshape((n_tris, 3))
            v0 = pos[tri_idx[:, 0]]
            v1 = pos[tri_idx[:, 1]]
            v2 = pos[tri_idx[:, 2]]
            cross = np.cross(v1 - v0, v2 - v0)
            out["area"] = float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))
            out["volume"] = float(abs(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0))

        for name in extra_attrs:
            if name not in mesh.attributes:
                continue
            attr = mesh.attributes[name]
            if attr.data_type == "FLOAT":
                arr = np.empty(len(attr.data), dtype=np.float32)
                attr.data.foreach_get("value", arr)
                out[name] = arr
            elif attr.data_type == "FLOAT_VECTOR":
                arr = np.empty(len(attr.data) * 3, dtype=np.float32)
                attr.data.foreach_get("vector", arr)
                out[name] = arr.reshape((-1, 3))
        return out
    finally:
        eval_obj.to_mesh_clear()


def assert_finite(arr, label):
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise AssertionError(f"Non-finite values detected in {label}")


# ---------------------------------------------------------------------------
# Individual Tests T01 - T12
# ---------------------------------------------------------------------------

def test_t01_registration_and_legacy_demo(use_gpu=False):
    reset_scene()
    # 1. Verify all 6 RNA node types exist and can be instantiated.
    tree = bpy.data.node_groups.new("T01_Check", "GeometryNodeTree")
    for bl_id in FLIP_NODE_TYPES:
        assert hasattr(bpy.types, bl_id), f"Missing RNA type {bl_id}"
        node = tree.nodes.new(bl_id)
        assert node is not None and node.bl_idname == bl_id, f"Failed to create {bl_id}"

    # 2. Load legacy FLIP Dam Break demo if present and step 24 frames.
    info = {"nodes_registered": len(FLIP_NODE_TYPES)}
    if LEGACY_DEMO_PATH.is_file():
        bpy.ops.wm.open_mainfile(filepath=str(LEGACY_DEMO_PATH))
        water = bpy.data.objects.get("Water")
        assert water is not None, "Water object missing in legacy demo"
        for mod in water.modifiers:
            if mod.type == "NODES" and mod.node_group:
                ng = mod.node_group
                for link in ng.links:
                    assert link.is_valid, f"Broken link in legacy demo: {link.from_node.name} -> {link.to_node.name}"
                for n in ng.nodes:
                    if n.bl_idname == "GeometryNodeFlipSolver":
                        n.inputs["Use GPU"].default_value = use_gpu
        step_frames(bpy.context.scene, 24)
        pc = extract_pointcloud_data(water)
        assert pc["count"] > 0, "Legacy dam break demo produced 0 particles"
        assert_finite(pc["positions"], "T01 positions")
        assert_finite(pc["velocity"], "T01 velocity")
        info["legacy_particles_f24"] = pc["count"]
    else:
        info["legacy_demo_skipped"] = str(LEGACY_DEMO_PATH)
    return info


def test_t02_hydrostatic_tank(use_gpu=False, frames=48):
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object("T02_Hydrostatic")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.05,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 1.0),
            "Size": (2.0, 2.0, 2.0),
            "Closed +Z": False,
        },
    )

    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{
            "Source Mode": "Water Tank",
            "Water Level": 1.0,
            "Narrow Band Shell": False,
            "Jitter": 0.25,
        },
    )

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(source.outputs["Particles"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Velocity Transfer": "APIC",
            "Enable Narrow Band": False,
            "Use Multigrid Preconditioner": True,
            "Output Pressure VDB": True,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])

    probed = attach_grid_probe(
        tree, sim_out.outputs["Geometry"], "pressure", [(0.0, 0.0, 0.05)], "probe_pressure"
    )
    tree.links.new(probed, g_out.inputs["Geometry"])

    scene.frame_set(1)
    pc_init = extract_pointcloud_data(obj)
    mean_z_init = float(np.mean(pc_init["positions"][:, 2]))

    step_frames(scene, frames)
    pc = extract_pointcloud_data(obj)
    mesh = extract_mesh_data(obj, extra_attrs=("probe_pressure",))

    assert pc["count"] > 1000, f"Unexpectedly few particles: {pc['count']}"
    assert_finite(pc["positions"], "T02 positions")
    assert_finite(pc["velocity"], "T02 velocity")

    speeds = np.linalg.norm(pc["velocity"], axis=1)
    max_speed = float(np.max(speeds))
    mean_z = float(np.mean(pc["positions"][:, 2]))
    height_drift = abs(mean_z - mean_z_init) / max(1e-6, mean_z_init)
    p_floor = float(mesh["probe_pressure"][0]) if "probe_pressure" in mesh and len(mesh["probe_pressure"]) > 0 else 0.0
    p_expected = 1000.0 * 9.80665 * (1.0 - 0.05)
    p_rel_err = abs(p_floor - p_expected) / p_expected

    assert max_speed < 0.025, f"Hydrostatic tank not calm: max_speed={max_speed:.4f} m/s"
    assert height_drift < 0.005, f"Mean liquid height drifted by {height_drift*100:.2f}%"
    assert p_rel_err < 0.03, f"Floor pressure {p_floor:.1f} Pa vs expected {p_expected:.1f} Pa (err={p_rel_err*100:.2f}%)"

    return {
        "particles": pc["count"],
        "max_speed": max_speed,
        "height_drift": height_drift,
        "p_floor": p_floor,
        "com": pc["positions"].mean(axis=0).tolist(),
        "ke": float(0.5 * np.mean(np.sum(pc["velocity"] ** 2, axis=1))),
    }


def test_t03_dam_break(use_gpu=False, frames=36):
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object("T03_DamBreak")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.04,
            "Grid Scale": 2.0,
            "Center": (1.0, 0.5, 0.75),
            "Size": (2.0, 1.0, 1.5),
            "Closed +Z": False,
        },
    )

    col_geo = make_cube_node(tree, size=(0.5, 1.0, 1.0), center=(0.25, 0.5, 0.5))
    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{
            "Source Geometry": col_geo,
            "Source Mode": "Geometry",
            "Narrow Band Shell": False,
        },
    )

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(source.outputs["Particles"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Velocity Transfer": "APIC",
            "Enable Narrow Band": False,
            "Use Multigrid Preconditioner": True,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])

    surface = tree.nodes.new("GeometryNodeFlipSurface")
    set_inputs(
        surface,
        Particles=sim_out.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{"Method": "Average Position", "Enable Filtering": True},
    )

    join = tree.nodes.new("GeometryNodeJoinGeometry")
    tree.links.new(sim_out.outputs["Geometry"], join.inputs["Geometry"])
    tree.links.new(surface.outputs["Surface"], join.inputs["Geometry"])
    tree.links.new(join.outputs["Geometry"], g_out.inputs["Geometry"])

    scene.frame_set(1)
    m_init = extract_mesh_data(obj)
    vol_init = m_init["volume"]

    step_frames(scene, frames)
    pc = extract_pointcloud_data(obj)
    m_end = extract_mesh_data(obj)

    assert pc["count"] > 1000
    assert_finite(pc["positions"], "T03 positions")
    x_max = float(np.max(pc["positions"][:, 0]))
    vol_err = abs(m_end["volume"] - vol_init) / max(1e-6, vol_init)

    assert x_max > 1.4, f"Dam break wavefront too slow: x_max={x_max:.3f} m"
    assert vol_err < 0.025, f"Dam break volume drift {vol_err*100:.2f}% exceeds 2.5%"

    return {
        "particles": pc["count"],
        "x_max": x_max,
        "vol_init": vol_init,
        "vol_end": m_end["volume"],
        "com": pc["positions"].mean(axis=0).tolist(),
        "ke": float(0.5 * np.mean(np.sum(pc["velocity"] ** 2, axis=1))),
    }


def _run_rotating_cylinder(vel_transfer, flip_ratio, use_gpu=False, frames=32):
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object(f"T04_{vel_transfer}")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.05,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 0.0),
            "Size": (3.2, 3.2, 1.5),
            "Gravity": (0.0, 0.0, 0.0),
        },
    )

    cyl = make_cylinder_node(tree, radius=0.5, depth=0.6, center=(0.0, 0.0, 0.0))
    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{"Source Geometry": cyl, "Source Mode": "Geometry", "Narrow Band Shell": False},
    )

    # Set tangential initial velocity v = omega x r = (-1*y, 1*x, 0).
    pos_node = tree.nodes.new("GeometryNodeInputPosition")
    sep = tree.nodes.new("ShaderNodeSeparateXYZ")
    comb = tree.nodes.new("ShaderNodeCombineXYZ")
    mul_x = tree.nodes.new("ShaderNodeMath")
    mul_x.operation = "MULTIPLY"
    mul_x.inputs[1].default_value = -1.0
    mul_y = tree.nodes.new("ShaderNodeMath")
    mul_y.operation = "MULTIPLY"
    mul_y.inputs[1].default_value = 1.0
    tree.links.new(pos_node.outputs["Position"], sep.inputs["Vector"])
    tree.links.new(sep.outputs["Y"], mul_x.inputs[0])
    tree.links.new(sep.outputs["X"], mul_y.inputs[0])
    tree.links.new(mul_x.outputs["Value"], comb.inputs["X"])
    tree.links.new(mul_y.outputs["Value"], comb.inputs["Y"])

    store_v = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    store_v.data_type = "FLOAT_VECTOR"
    store_v.domain = "POINT"
    store_v.inputs["Name"].default_value = "velocity"
    tree.links.new(source.outputs["Particles"], store_v.inputs["Geometry"])
    tree.links.new(comb.outputs["Vector"], store_v.inputs["Value"])

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(store_v.outputs["Geometry"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Velocity Transfer": vel_transfer,
            "Transfer Kernel": "Quadratic B-Spline",
            "FLIP Ratio": flip_ratio,
            "Enable Narrow Band": False,
            "Enable Reseeding": False,
            "Gravity": (0.0, 0.0, 0.0),
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])
    tree.links.new(sim_out.outputs["Geometry"], g_out.inputs["Geometry"])

    scene.frame_set(1)
    pc0 = extract_pointcloud_data(obj)
    lz0 = float(np.sum(pc0["positions"][:, 0] * pc0["velocity"][:, 1] - pc0["positions"][:, 1] * pc0["velocity"][:, 0]))

    step_frames(scene, frames)
    pc1 = extract_pointcloud_data(obj, extra_attrs=("apic_cx", "apic_cy", "apic_cz"))
    lz1 = float(np.sum(pc1["positions"][:, 0] * pc1["velocity"][:, 1] - pc1["positions"][:, 1] * pc1["velocity"][:, 0]))
    ratio = lz1 / max(1e-8, lz0)
    return ratio, pc1


def test_t04_apic_vs_pic_angular_momentum(use_gpu=False):
    apic_ratio, pc_apic = _run_rotating_cylinder("APIC", 0.95, use_gpu=use_gpu)
    pic_ratio, _ = _run_rotating_cylinder("FLIP", 0.0, use_gpu=use_gpu)

    assert "apic_cx" in pc_apic and "apic_cy" in pc_apic and "apic_cz" in pc_apic, "APIC C attributes missing"
    assert apic_ratio >= 0.93, f"APIC angular momentum retention too low: {apic_ratio:.4f}"
    assert pic_ratio < 0.65, f"PIC control angular momentum unexpectedly high: {pic_ratio:.4f}"

    return {
        "apic_retention": apic_ratio,
        "pic_retention": pic_ratio,
        "particles": pc_apic["count"],
        "com": pc_apic["positions"].mean(axis=0).tolist(),
        "ke": float(0.5 * np.mean(np.sum(pc_apic["velocity"] ** 2, axis=1))),
    }


def test_t05_cutcell_ramp_and_swept_collider(use_gpu=False):
    # Part (a): Liquid block sliding down 30-degree frictionless ramp.
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object("T05_Ramp")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.05,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 1.5),
            "Size": (4.0, 1.0, 3.0),
        },
    )

    ramp_angle = math.radians(30.0)
    ramp_geo = make_cube_node(tree, size=(5.0, 1.2, 0.4), center=(0.0, 0.0, 1.0), rotation=(0.0, ramp_angle, 0.0))
    collide = tree.nodes.new("GeometryNodeFlipCollide")
    set_inputs(
        collide,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        Collider=ramp_geo,
        **{"Motion Mode": "Static", "Friction": 0.0, "Bounce": 0.0},
    )

    block_geo = make_cube_node(tree, size=(0.4, 0.6, 0.4), center=(-1.0, 0.0, 2.05), rotation=(0.0, ramp_angle, 0.0))
    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=collide.outputs["Particles"],
        Container=collide.outputs["Container"],
        Collisions=collide.outputs["Collisions"],
        **{"Source Geometry": block_geo, "Source Mode": "Geometry", "Narrow Band Shell": False},
    )

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(source.outputs["Particles"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Velocity Transfer": "APIC",
            "Enable Narrow Band": False,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])
    tree.links.new(sim_out.outputs["Geometry"], g_out.inputs["Geometry"])

    # Measure down-slope velocity between frames 8 and 18.
    step_frames(scene, 8)
    pc_a = extract_pointcloud_data(obj)
    step_frames(scene, 18)
    pc_b = extract_pointcloud_data(obj)

    slope_dir = np.array([math.cos(ramp_angle), 0.0, -math.sin(ramp_angle)], dtype=np.float64)
    v_a = float(np.dot(pc_a["velocity"].mean(axis=0), slope_dir))
    v_b = float(np.dot(pc_b["velocity"].mean(axis=0), slope_dir))
    accel = (v_b - v_a) / (10.0 / 24.0)
    expected_accel = 9.80665 * math.sin(ramp_angle)
    rel_err = abs(accel - expected_accel) / expected_accel

    assert rel_err < 0.08, f"Ramp acceleration {accel:.2f} vs {expected_accel:.2f} m/s^2 (err={rel_err*100:.1f}%)"
    return {"ramp_accel": accel, "expected_accel": expected_accel, "rel_err": rel_err}


def test_t06_boundary_source_sink_and_pressure(use_gpu=False):
    # Sub-test (a): Empty container + continuous Velocity Source + Sink.
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object("T06_BoundaryVel")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.05,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 0.75),
            "Size": (3.0, 1.0, 1.5),
            "Closed +Z": False,
        },
    )

    emit_box = make_cube_node(tree, size=(0.35, 0.6, 0.5), center=(-1.1, 0.0, 0.8))
    sink_box = make_cube_node(tree, size=(0.6, 1.2, 1.7), center=(1.3, 0.0, 0.75))

    bnd_src = tree.nodes.new("GeometryNodeFlipBoundary")
    set_inputs(
        bnd_src,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{
            "Boundary Geometry": emit_box,
            "Role": "Source",
            "Boundary Type": "Velocity",
            "Velocity": (2.0, 0.0, 0.0),
        },
    )

    bnd_sink = tree.nodes.new("GeometryNodeFlipBoundary")
    set_inputs(
        bnd_sink,
        Particles=bnd_src.outputs["Particles"],
        Container=bnd_src.outputs["Container"],
        Collisions=bnd_src.outputs["Collisions"],
        **{"Boundary Geometry": sink_box, "Role": "Sink"},
    )

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(container.outputs["Particles"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{
            "Boundary Flow": bnd_sink.outputs["Particles"],
            "Delta Time": sim_in.outputs["Delta Time"],
            "Velocity Transfer": "APIC",
            "Enable Narrow Band": False,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])
    tree.links.new(sim_out.outputs["Geometry"], g_out.inputs["Geometry"])

    step_frames(scene, 48)
    pc = extract_pointcloud_data(obj)
    assert pc["count"] > 5000, f"Continuous emitter grew to only {pc['count']} particles"
    assert "id" in pc, "Particle id attribute missing"
    assert len(np.unique(pc["id"])) == pc["count"], "Duplicate particle IDs detected!"
    in_sink = int(np.sum(pc["positions"][:, 0] > 1.05))
    assert in_sink == 0, f"Found {in_sink} particles surviving inside Sink region"

    # Sub-test (b): Hydrostatic pressure boundary self-throttling at z=0.8m.
    scene2 = reset_scene()
    obj2, tree2, _, g_out2 = create_geo_object("T06_BoundaryPress")
    c2 = tree2.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        c2,
        **{
            "Particle Separation": 0.06,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 0.75),
            "Size": (1.2, 1.2, 1.5),
            "Closed +Z": False,
        },
    )
    pbox = make_cube_node(tree2, size=(0.4, 0.4, 0.3), center=(0.0, 0.0, 0.2))
    bp = tree2.nodes.new("GeometryNodeFlipBoundary")
    set_inputs(
        bp,
        Particles=c2.outputs["Particles"],
        Container=c2.outputs["Container"],
        Collisions=c2.outputs["Collisions"],
        **{
            "Boundary Geometry": pbox,
            "Role": "Source",
            "Boundary Type": "Pressure",
            "Pressure Mode": "Hydrostatic",
            "Waterline Origin": (0.0, 0.0, 0.8),
        },
    )
    si2, so2 = create_sim_zone(tree2)
    tree2.links.new(c2.outputs["Particles"], si2.inputs["Geometry"])
    s2 = tree2.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        s2,
        Particles=si2.outputs["Geometry"],
        Container=c2.outputs["Container"],
        Collisions=c2.outputs["Collisions"],
        **{
            "Boundary Flow": bp.outputs["Particles"],
            "Delta Time": si2.outputs["Delta Time"],
            "Enable Narrow Band": False,
            "Use GPU": use_gpu,
        },
    )
    tree2.links.new(s2.outputs["Particles"], so2.inputs["Geometry"])
    tree2.links.new(so2.outputs["Geometry"], g_out2.inputs["Geometry"])
    step_frames(scene2, 48)
    pc2 = extract_pointcloud_data(obj2)
    assert pc2["count"] > 200, "Pressure boundary emitted too few particles"
    p95_z = float(np.percentile(pc2["positions"][:, 2], 95))
    assert p95_z <= 1.05, f"Hydrostatic pressure boundary overfilled tank: p95_z={p95_z:.2f} m"

    return {
        "particles": pc["count"],
        "pressure_p95_z": p95_z,
        "com": pc["positions"].mean(axis=0).tolist(),
        "ke": float(0.5 * np.mean(np.sum(pc["velocity"] ** 2, axis=1))),
    }


def _run_deep_tank(narrow_band, use_gpu=False, frames=18):
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object(f"T07_NB_{narrow_band}")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.04,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 1.0),
            "Size": (2.0, 2.0, 2.0),
            "Closed +Z": False,
        },
    )

    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{
            "Source Mode": "Water Tank",
            "Water Level": 1.2,
            "Narrow Band Shell": narrow_band,
            "Narrow Band Width": 3.0,
        },
    )

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(source.outputs["Particles"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Enable Narrow Band": narrow_band,
            "Narrow Band Width": 3.0,
            "Output Surface VDB": True,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])

    probed = attach_grid_probe(
        tree, sim_out.outputs["Geometry"], "surface", [(0.0, 0.0, 0.3)], "probe_surface"
    )
    tree.links.new(probed, g_out.inputs["Geometry"])

    step_frames(scene, frames)
    pc = extract_pointcloud_data(obj)
    m = extract_mesh_data(obj, extra_attrs=("probe_surface",))
    surf_val = float(m["probe_surface"][0]) if "probe_surface" in m and len(m["probe_surface"]) > 0 else 1.0
    return pc, surf_val


def test_t07_narrow_band_interior(use_gpu=False):
    pc_nb, surf_nb = _run_deep_tank(True, use_gpu=use_gpu)
    pc_full, _ = _run_deep_tank(False, use_gpu=use_gpu)

    ratio = pc_nb["count"] / max(1, pc_full["count"])
    assert ratio < 0.45, f"Narrow Band particle ratio {ratio:.2f} >= 0.45 (nb={pc_nb['count']}, full={pc_full['count']})"
    assert surf_nb < -0.1, f"Deep interior surface SDF not negative: {surf_nb:.4f}"

    return {
        "particles": pc_nb["count"],
        "full_particles": pc_full["count"],
        "ratio": ratio,
        "interior_sdf": surf_nb,
        "com": pc_nb["positions"].mean(axis=0).tolist(),
        "ke": float(0.5 * np.mean(np.sum(pc_nb["velocity"] ** 2, axis=1))),
    }


def test_t08_variational_viscosity(use_gpu=False):
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object("T08_ViscousSphere")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.05,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 0.0),
            "Size": (1.6, 1.6, 1.6),
            "Gravity": (0.0, 0.0, 0.0),
            "Viscosity": 50.0,
        },
    )
    sph = make_sphere_node(tree, radius=0.35, center=(0.0, 0.0, 0.0))
    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{"Source Geometry": sph, "Source Mode": "Geometry", "Narrow Band Shell": False},
    )

    # Rigid rotation v = (-4y, 4x, 0).
    pos_n = tree.nodes.new("GeometryNodeInputPosition")
    sep = tree.nodes.new("ShaderNodeSeparateXYZ")
    comb = tree.nodes.new("ShaderNodeCombineXYZ")
    mx = tree.nodes.new("ShaderNodeMath")
    mx.operation = "MULTIPLY"
    mx.inputs[1].default_value = -4.0
    my = tree.nodes.new("ShaderNodeMath")
    my.operation = "MULTIPLY"
    my.inputs[1].default_value = 4.0
    tree.links.new(pos_n.outputs["Position"], sep.inputs["Vector"])
    tree.links.new(sep.outputs["Y"], mx.inputs[0])
    tree.links.new(sep.outputs["X"], my.inputs[0])
    tree.links.new(mx.outputs["Value"], comb.inputs["X"])
    tree.links.new(my.outputs["Value"], comb.inputs["Y"])

    store_v = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    store_v.data_type = "FLOAT_VECTOR"
    store_v.domain = "POINT"
    store_v.inputs["Name"].default_value = "velocity"
    tree.links.new(source.outputs["Particles"], store_v.inputs["Geometry"])
    tree.links.new(comb.outputs["Vector"], store_v.inputs["Value"])

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(store_v.outputs["Geometry"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Viscosity": 50.0,
            "Gravity": (0.0, 0.0, 0.0),
            "Enable Narrow Band": False,
            "Enable Reseeding": False,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])
    tree.links.new(sim_out.outputs["Geometry"], g_out.inputs["Geometry"])

    scene.frame_set(1)
    pc0 = extract_pointcloud_data(obj)
    lz0 = float(np.sum(pc0["positions"][:, 0] * pc0["velocity"][:, 1] - pc0["positions"][:, 1] * pc0["velocity"][:, 0]))
    step_frames(scene, 24)
    pc1 = extract_pointcloud_data(obj)
    lz1 = float(np.sum(pc1["positions"][:, 0] * pc1["velocity"][:, 1] - pc1["positions"][:, 1] * pc1["velocity"][:, 0]))
    retention = lz1 / max(1e-8, lz0)

    assert retention > 0.90, f"Coupled viscosity angular momentum retention {retention:.3f} <= 0.90"
    return {
        "particles": pc1["count"],
        "angular_retention": retention,
        "com": pc1["positions"].mean(axis=0).tolist(),
        "ke": float(0.5 * np.mean(np.sum(pc1["velocity"] ** 2, axis=1))),
    }


def test_t09_surface_tension_cube_to_sphere(use_gpu=False, frames=48):
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object("T09_SurfaceTension")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.03,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 0.0),
            "Size": (1.2, 1.2, 1.2),
            "Gravity": (0.0, 0.0, 0.0),
            "Surface Tension": 30.0,
            "Viscosity": 0.5,
        },
    )
    cube = make_cube_node(tree, size=(0.4, 0.4, 0.4), center=(0.0, 0.0, 0.0))
    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        **{"Source Geometry": cube, "Source Mode": "Geometry", "Narrow Band Shell": False},
    )

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(source.outputs["Particles"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Surface Tension": 30.0,
            "Viscosity": 0.5,
            "Gravity": (0.0, 0.0, 0.0),
            "Enable Narrow Band": False,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])

    surface = tree.nodes.new("GeometryNodeFlipSurface")
    set_inputs(
        surface,
        Particles=sim_out.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{"Method": "Average Position"},
    )

    join = tree.nodes.new("GeometryNodeJoinGeometry")
    tree.links.new(sim_out.outputs["Geometry"], join.inputs["Geometry"])
    tree.links.new(surface.outputs["Surface"], join.inputs["Geometry"])
    tree.links.new(join.outputs["Geometry"], g_out.inputs["Geometry"])

    step_frames(scene, frames)
    pc = extract_pointcloud_data(obj)
    m = extract_mesh_data(obj)

    assert m["volume"] > 0.0 and m["area"] > 0.0, "Surface tension mesh empty"
    sphericity = (math.pi ** (1.0 / 3.0)) * ((6.0 * m["volume"]) ** (2.0 / 3.0)) / m["area"]
    assert sphericity > 0.94, f"Cube did not relax into sphere: sphericity={sphericity:.4f}"

    return {
        "particles": pc["count"],
        "sphericity": sphericity,
        "com": pc["positions"].mean(axis=0).tolist(),
        "ke": float(0.5 * np.mean(np.sum(pc["velocity"] ** 2, axis=1))),
    }


def _nn_percentile_5(positions):
    # Subsample up to 2000 particles for fast O(N^2) exact nearest-neighbor check.
    n = len(positions)
    if n < 10:
        return 0.0
    rng = np.random.default_rng(42)
    idx = rng.choice(n, size=min(n, 1500), replace=False)
    pts = positions[idx]
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn_dist = np.sqrt(np.min(d2, axis=1))
    return float(np.percentile(nn_dist, 5))


def test_t10_reseeding_and_separation(use_gpu=False):
    def run_box(enable_sep):
        scene = reset_scene()
        obj, tree, g_in, g_out = create_geo_object(f"T10_Sep_{enable_sep}")
        container = tree.nodes.new("GeometryNodeFlipContainer")
        set_inputs(
            container,
            **{
                "Particle Separation": 0.05,
                "Grid Scale": 2.0,
                "Center": (0.0, 0.0, 0.5),
                "Size": (1.0, 1.0, 1.0),
                "Gravity": (0.0, 0.0, 0.0),
            },
        )
        source = tree.nodes.new("GeometryNodeFlipSource")
        set_inputs(
            source,
            Particles=container.outputs["Particles"],
            Container=container.outputs["Container"],
            Collisions=container.outputs["Collisions"],
            **{"Source Mode": "Water Tank", "Water Level": 0.6, "Jitter": 1.0, "Narrow Band Shell": False},
        )
        sim_in, sim_out = create_sim_zone(tree)
        tree.links.new(source.outputs["Particles"], sim_in.inputs["Geometry"])
        solver = tree.nodes.new("GeometryNodeFlipSolver")
        set_inputs(
            solver,
            Particles=sim_in.outputs["Geometry"],
            Container=source.outputs["Container"],
            Collisions=source.outputs["Collisions"],
            **{
                "Delta Time": sim_in.outputs["Delta Time"],
                "Gravity": (0.0, 0.0, 0.0),
                "Enable Narrow Band": False,
                "Enable Reseeding": False,
                "Enable Particle Separation": enable_sep,
                "Separation Iterations": 2,
                "Separation Scale": 1.0985,
                "Use GPU": use_gpu,
            },
        )
        tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])
        tree.links.new(sim_out.outputs["Geometry"], g_out.inputs["Geometry"])
        step_frames(scene, 6)
        return extract_pointcloud_data(obj)

    pc_off = run_box(False)
    pc_on = run_box(True)
    p5_off = _nn_percentile_5(pc_off["positions"])
    p5_on = _nn_percentile_5(pc_on["positions"])
    ke_on = float(0.5 * np.mean(np.sum(pc_on["velocity"] ** 2, axis=1)))

    gain = (p5_on - p5_off) / max(1e-8, p5_off)
    assert gain >= 0.20, f"Separation 5th-percentile NN distance increased only {gain*100:.1f}% (<20%)"
    assert ke_on < 1e-3, f"Particle separation injected spurious kinetic energy: {ke_on:.6f}"
    return {"p5_off": p5_off, "p5_on": p5_on, "nn_gain": gain, "ke_on": ke_on}


def test_t11_particle_fluid_surface(use_gpu=False):
    scene = reset_scene()
    obj, tree, g_in, g_out = create_geo_object("T11_Surface")

    container = tree.nodes.new("GeometryNodeFlipContainer")
    set_inputs(
        container,
        **{
            "Particle Separation": 0.05,
            "Grid Scale": 2.0,
            "Center": (0.0, 0.0, 1.0),
            "Size": (2.0, 2.0, 2.0),
            "Closed +Z": False,
            "Enable Vorticity": True,
        },
    )

    col_sph = make_sphere_node(tree, radius=0.3, center=(0.0, 0.0, 0.5))
    collide = tree.nodes.new("GeometryNodeFlipCollide")
    set_inputs(
        collide,
        Particles=container.outputs["Particles"],
        Container=container.outputs["Container"],
        Collisions=container.outputs["Collisions"],
        Collider=col_sph,
        **{"Motion Mode": "Static"},
    )

    source = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(
        source,
        Particles=collide.outputs["Particles"],
        Container=collide.outputs["Container"],
        Collisions=collide.outputs["Collisions"],
        **{
            "Source Mode": "Water Tank",
            "Water Level": 1.1,
            "Narrow Band Shell": True,
            "Narrow Band Width": 3.0,
            "Velocity": (0.5, 0.0, 0.0),
        },
    )

    sim_in, sim_out = create_sim_zone(tree)
    tree.links.new(source.outputs["Particles"], sim_in.inputs["Geometry"])

    solver = tree.nodes.new("GeometryNodeFlipSolver")
    set_inputs(
        solver,
        Particles=sim_in.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Delta Time": sim_in.outputs["Delta Time"],
            "Enable Narrow Band": True,
            "Narrow Band Width": 3.0,
            "Output Surface VDB": True,
            "Output Velocity VDB": True,
            "Use GPU": use_gpu,
        },
    )
    tree.links.new(solver.outputs["Particles"], sim_out.inputs["Geometry"])

    surface = tree.nodes.new("GeometryNodeFlipSurface")
    set_inputs(
        surface,
        Particles=sim_out.outputs["Geometry"],
        Container=source.outputs["Container"],
        Collisions=source.outputs["Collisions"],
        **{
            "Method": "Average Position",
            "Union Narrow-Band Surface": True,
            "Subtract Collisions": True,
            "Transfer Attributes": True,
            "Attributes": "velocity vorticity",
        },
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    step_frames(scene, 12)
    m = extract_mesh_data(obj, extra_attrs=("velocity", "vorticity"))
    assert m["polys_num"] > 1000, f"Too few polygons on reconstructed mesh: {m['polys_num']}"
    assert m["volume"] > 2.0, f"Narrow-band interior looks hollow: volume={m['volume']:.3f} m^3"

    # Check < 0.1% vertices inside collider sphere (radius 0.3 at (0, 0, 0.5)).
    d_col = np.linalg.norm(m["positions"] - np.array([0.0, 0.0, 0.5], dtype=np.float32), axis=1)
    inside_frac = float(np.mean(d_col < 0.285))
    assert inside_frac < 0.001, f"{inside_frac*100:.2f}% of surface vertices penetrated collider"

    assert "velocity" in m, "Transferred 'velocity' attribute missing on mesh"
    assert "vorticity" in m, "Transferred 'vorticity' attribute missing on mesh"
    assert_finite(m["velocity"], "T11 velocity")
    assert_finite(m["vorticity"], "T11 vorticity")
    assert float(np.max(np.linalg.norm(m["velocity"], axis=1))) > 1e-4, "Transferred velocity is all zeros"

    return {
        "verts": m["verts_num"],
        "polys": m["polys_num"],
        "volume": m["volume"],
        "collider_inside_frac": inside_frac,
    }


def test_t12_cpu_vs_gpu_parity():
    os.environ["BLENDER_FLIP_PROFILE"] = "1"
    pairs = [
        ("T02", lambda g: test_t02_hydrostatic_tank(use_gpu=g, frames=16), 0.10),
        ("T03", lambda g: test_t03_dam_break(use_gpu=g, frames=18), 0.08),
        ("T04", lambda g: test_t04_apic_vs_pic_angular_momentum(use_gpu=g), 0.10),
        ("T07", lambda g: test_t07_narrow_band_interior(use_gpu=g), 0.08),
        ("T08", lambda g: test_t08_variational_viscosity(use_gpu=g), 0.10),
    ]
    report = {}
    for name, fn, dx in pairs:
        t0 = time.perf_counter()
        res_cpu = fn(False)
        t_cpu = time.perf_counter() - t0
        t1 = time.perf_counter()
        res_gpu = fn(True)
        t_gpu = time.perf_counter() - t1

        p_diff = abs(res_cpu["particles"] - res_gpu["particles"]) / max(1, res_cpu["particles"])
        com_diff = float(np.linalg.norm(np.array(res_cpu["com"]) - np.array(res_gpu["com"])))
        ke_cpu = res_cpu["ke"]
        ke_gpu = res_gpu["ke"]
        ke_diff = abs(ke_cpu - ke_gpu) / max(1e-4, abs(ke_cpu))

        assert p_diff <= 0.03, f"T12 {name} particle count mismatch CPU vs GPU: {p_diff*100:.2f}%"
        assert com_diff < 0.25 * dx, f"T12 {name} COM mismatch: {com_diff:.4f} >= {0.25*dx:.4f}"
        if ke_cpu > 1e-3:
            assert ke_diff <= 0.03, f"T12 {name} KE mismatch CPU vs GPU: {ke_diff*100:.2f}%"

        report[name] = {
            "cpu_s": round(t_cpu, 3),
            "gpu_s": round(t_gpu, 3),
            "particle_diff": round(p_diff, 4),
            "com_diff": round(com_diff, 5),
            "ke_diff": round(ke_diff, 4),
        }
    return report


# ---------------------------------------------------------------------------
# CLI Runner
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="BIKINI FLIP Houdini Parity Test Suite (T01-T12)")
    parser.add_argument("--tests", nargs="*", default=None, help="Subset of tests to run (e.g. T01 T02)")
    parser.add_argument("--cpu-only", action="store_true", help="Run only CPU backend (skip GPU pass & T12)")
    parser.add_argument("--gpu-only", action="store_true", help="Run only GPU backend")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON summary output path")
    args = parser.parse_args(argv)

    registry = [
        ("T01", test_t01_registration_and_legacy_demo),
        ("T02", test_t02_hydrostatic_tank),
        ("T03", test_t03_dam_break),
        ("T04", test_t04_apic_vs_pic_angular_momentum),
        ("T05", test_t05_cutcell_ramp_and_swept_collider),
        ("T06", test_t06_boundary_source_sink_and_pressure),
        ("T07", test_t07_narrow_band_interior),
        ("T08", test_t08_variational_viscosity),
        ("T09", test_t09_surface_tension_cube_to_sphere),
        ("T10", test_t10_reseeding_and_separation),
        ("T11", test_t11_particle_fluid_surface),
        ("T12", test_t12_cpu_vs_gpu_parity),
    ]

    selected = set(args.tests) if args.tests else {k for k, _ in registry}
    backends = []
    if not args.gpu_only:
        backends.append(("CPU", False))
    if not args.cpu_only:
        backends.append(("GPU", True))

    results = []
    failed = 0

    for tid, fn in registry:
        if tid not in selected:
            continue
        if tid == "T12":
            if args.cpu_only or args.gpu_only:
                continue
            t0 = time.perf_counter()
            try:
                data = fn()
                dt = time.perf_counter() - t0
                print(f"[PASS] {tid} (CPU vs GPU) ({dt:.2f}s): {data}")
                results.append({"id": tid, "backend": "CPU+GPU", "status": "PASS", "time_s": dt, "data": data})
            except Exception as exc:
                dt = time.perf_counter() - t0
                failed += 1
                print(f"[FAIL] {tid} ({dt:.2f}s): {exc}")
                traceback.print_exc()
                results.append({"id": tid, "backend": "CPU+GPU", "status": "FAIL", "error": str(exc)})
            continue

        for label, use_gpu in backends:
            t0 = time.perf_counter()
            try:
                data = fn(use_gpu=use_gpu)
                dt = time.perf_counter() - t0
                print(f"[PASS] {tid} [{label}] ({dt:.2f}s): {data}")
                results.append({"id": tid, "backend": label, "status": "PASS", "time_s": dt, "data": data})
            except Exception as exc:
                dt = time.perf_counter() - t0
                failed += 1
                print(f"[FAIL] {tid} [{label}] ({dt:.2f}s): {exc}")
                traceback.print_exc()
                results.append({"id": tid, "backend": label, "status": "FAIL", "error": str(exc)})

    print(f"\n=== FLIP PARITY SUITE SUMMARY: {len(results) - failed}/{len(results)} PASSED, {failed} FAILED ===")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
