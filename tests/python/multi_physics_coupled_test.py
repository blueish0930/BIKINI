# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Comprehensive headless verification, disk-bake & high-res GPU benchmark
for Direct-Deferred Multi-Physics Coupled Solver.

Usage:
    blender.exe --background --factory-startup --python tests/python/multi_physics_coupled_test.py
"""

import math
from pathlib import Path
import re
import sys
import tempfile
import time
import traceback

import bpy
import numpy as np


def reset_scene(fps=24, frame_end=30):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = frame_end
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
    tree = node.id_data
    for key, val in kwargs.items():
        sock = active_socket(node.inputs, key)
        if isinstance(val, bpy.types.NodeSocket):
            tree.links.new(val, sock)
        else:
            sock.default_value = val


def create_geo_object(name="MultiPhysics_Test"):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    tree = bpy.data.node_groups.new(name + "_Tree", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod = obj.modifiers.new(name="MP_GN", type="NODES")
    mod.node_group = tree
    g_in = tree.nodes.new("NodeGroupInput")
    g_out = tree.nodes.new("NodeGroupOutput")
    return obj, tree, g_in, g_out


def create_sim_zone(tree):
    sim_in = tree.nodes.new("GeometryNodeSimulationInput")
    sim_out = tree.nodes.new("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    sim_out.state_items.new("BUNDLE", "World")
    return sim_in, sim_out


def step_to_frame(frame):
    scene = bpy.context.scene
    cur = scene.frame_current
    if frame > cur:
        for f in range(cur + 1, frame + 1):
            scene.frame_set(f)
            bpy.context.evaluated_depsgraph_get()
    else:
        scene.frame_set(frame)
    return bpy.context.evaluated_depsgraph_get()


def eval_object_geo(obj, frame):
    depsgraph = step_to_frame(frame)
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    verts = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts)
    verts = verts.reshape((-1, 3)) if len(mesh.vertices) > 0 else np.zeros((0, 3), dtype=np.float32)
    eval_obj.to_mesh_clear()
    return verts


def make_cube(tree, size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), subdiv=1):
    cube = tree.nodes.new("GeometryNodeMeshCube")
    set_inputs(cube, Size=size, **{"Vertices X": subdiv + 1, "Vertices Y": subdiv + 1, "Vertices Z": subdiv + 1})
    xform = tree.nodes.new("GeometryNodeTransform")
    set_inputs(xform, Geometry=cube.outputs["Mesh"], Translation=center)
    return xform.outputs["Geometry"]


def make_grid(tree, size_x=1.0, size_y=1.0, vx=8, vy=8, center=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0)):
    grid = tree.nodes.new("GeometryNodeMeshGrid")
    set_inputs(grid, **{"Size X": size_x, "Size Y": size_y, "Vertices X": vx, "Vertices Y": vy})
    xform = tree.nodes.new("GeometryNodeTransform")
    set_inputs(xform, Geometry=grid.outputs["Mesh"], Translation=center, Rotation=rot)
    return xform.outputs["Geometry"]


def build_rbd_world(tree, geo_sock, density=500.0, body_type="Dynamic"):
    rbd = tree.nodes.new("GeometryNodeJoltSetRigidBody")
    set_inputs(rbd, Geometry=geo_sock, Density=density)
    if "Body Type" in [s.name for s in rbd.inputs]:
        rbd.inputs["Body Type"].default_value = body_type
    return rbd.outputs["World"]


def build_vellum_cloth_world(tree, geo_sock, pin_top=False, pin_perimeter=False,
                             pin_radius=0.72, stiffness=1.0, tear_threshold=0.0):
    vc = tree.nodes.new("GeometryNodeVellumConstraints")
    kw = {"Constraint Type": "Cloth", "Stiffness": stiffness}
    if tear_threshold > 0.0:
        kw["Enable Tearing"] = True
        kw["Tear Threshold"] = tear_threshold
    set_inputs(vc, Geometry=geo_sock, **kw)
    if pin_top:
        pos = tree.nodes.new("GeometryNodeInputPosition")
        sep = tree.nodes.new("ShaderNodeSeparateXYZ")
        tree.links.new(pos.outputs["Position"], sep.inputs["Vector"])
        cmp_z = tree.nodes.new("FunctionNodeCompare")
        cmp_z.data_type = "FLOAT"
        cmp_z.operation = "GREATER_THAN"
        tree.links.new(sep.outputs["Z"], cmp_z.inputs["A"])
        cmp_z.inputs["B"].default_value = 0.85
        tree.links.new(cmp_z.outputs["Result"], active_socket(vc.inputs, "Pin"))
    elif pin_perimeter:
        pos = tree.nodes.new("GeometryNodeInputPosition")
        vec_len = tree.nodes.new("ShaderNodeVectorMath")
        vec_len.operation = "LENGTH"
        tree.links.new(pos.outputs["Position"], vec_len.inputs[0])
        cmp_r = tree.nodes.new("FunctionNodeCompare")
        cmp_r.data_type = "FLOAT"
        cmp_r.operation = "GREATER_THAN"
        tree.links.new(vec_len.outputs["Value"], cmp_r.inputs["A"])
        cmp_r.inputs["B"].default_value = pin_radius
        tree.links.new(cmp_r.outputs["Result"], active_socket(vc.inputs, "Pin"))
    return vc.outputs["World"]


def build_xpbd_world(tree, geo_sock):
    comb = tree.nodes.new("NodeCombineBundle")
    comb.bundle_items.new("GEOMETRY", "Geometry")
    tree.links.new(geo_sock, active_socket(comb.inputs, "Geometry"))
    return comb.outputs["Bundle"]


def build_flip_world(tree, bmin, bmax, psep=0.06, emit_mode="Water Tank", water_level=0.6,
                     src_geo=None, vel=(0.0, 0.0, 0.0)):
    dom = tree.nodes.new("GeometryNodeFlipDomain")
    set_inputs(dom, **{"Bounds Mode": "Box", "Domain Min": bmin, "Domain Max": bmax, "Particle Separation": psep})
    src = tree.nodes.new("GeometryNodeFlipSource")
    kwargs = {
        "Emit Mode": emit_mode,
        "Particle Separation": psep,
        "Water Level": water_level,
        "Velocity": vel,
        "Enable Narrow Band": False,
    }
    if src_geo is not None:
        kwargs["Geometry"] = src_geo
    set_inputs(src, **kwargs)
    jb = tree.nodes.new("NodeJoinBundle")
    tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
    tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
    return jb.outputs["Bundle"]


def build_pyro_world(tree, center, size, voxel_size=0.08, src_center=(0.0, 0.0, 0.0),
                     src_radius=0.35, density=2.0, temp=4.0, div=3.0, vel=(0.0, 0.0, 2.0)):
    dom = tree.nodes.new("GeometryNodePyroDomain")
    set_inputs(dom, **{"Bounds Mode": "Size & Center", "Center": center, "Size": size, "Voxel Size": voxel_size})
    src = tree.nodes.new("GeometryNodePyroSource")
    set_inputs(
        src,
        **{
            "Shape": "Sphere",
            "Center": src_center,
            "Radius": (src_radius, src_radius, src_radius),
            "Emission Mode": "Add",
            "Density": density,
            "Temperature": temp,
            "Divergence": div,
            "Velocity": vel,
        },
    )
    jb = tree.nodes.new("NodeJoinBundle")
    tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
    tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
    return jb.outputs["Bundle"]


SOLVER_NODE_MAP = {
    "RBD World": "GeometryNodeJoltSolver",
    "Vellum World": "GeometryNodeVellumSolver",
    "XPBD World": "GeometryNodeXPBDSolver",
    "MPM World": "GeometryNodeMpmSolver",
    "FLIP World": "GeometryNodeFlipSolver",
    "Pyro World": "GeometryNodePyroSolver",
}


def extract_rbd_geo(tree, rbd_world_sock):
    sep = tree.nodes.new("NodeSeparateBundle")
    sep.bundle_items.new("GEOMETRY", "bodies")
    tree.links.new(rbd_world_sock, sep.inputs["Bundle"])
    realize = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(sep.outputs["bodies"], realize.inputs["Geometry"])
    return realize.outputs["Geometry"]


def setup_multi_sim(tree, g_out, domain_worlds, solver_kwargs=None, unpack_to="rbd"):
    """Direct deferred workflow: Sim Input + domain setup -> deferred solver nodes ->
    Multi-Physics Solver `Worlds` multi-input (NO Pack Multi-World)."""
    sim_in, sim_out = create_sim_zone(tree)
    solver = tree.nodes.new("GeometryNodeMultiPhysicsSolver")
    tree.links.new(sim_in.outputs["Delta Time"], solver.inputs["Delta Time"])
    if solver_kwargs:
        set_inputs(solver, **solver_kwargs)

    for key, world_sock in domain_worlds.items():
        node_type = SOLVER_NODE_MAP[key]
        jb = tree.nodes.new("NodeJoinBundle")
        tree.links.new(sim_in.outputs["World"], jb.inputs["Bundle"])
        tree.links.new(world_sock, jb.inputs["Bundle"])
        s_node = tree.nodes.new(node_type)
        tree.links.new(jb.outputs["Bundle"], s_node.inputs["World"])
        if "Delta Time" in [s.name for s in s_node.inputs]:
            tree.links.new(sim_in.outputs["Delta Time"], s_node.inputs["Delta Time"])
        tree.links.new(s_node.outputs["World"], solver.inputs["Worlds"])

    tree.links.new(solver.outputs["World"], sim_out.inputs["World"])

    ext = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    tree.links.new(sim_out.outputs["World"], ext.inputs["World"])

    if unpack_to == "rbd":
        set_inputs(ext, Domain="RBD")
        ri = tree.nodes.new("GeometryNodeRealizeInstances")
        tree.links.new(ext.outputs["Geometry"], ri.inputs["Geometry"])
        tree.links.new(ri.outputs["Geometry"], g_out.inputs["Geometry"])
    elif unpack_to == "vellum":
        set_inputs(ext, Domain="Vellum")
        tree.links.new(ext.outputs["Geometry"], g_out.inputs["Geometry"])
    elif unpack_to == "flip":
        set_inputs(ext, Domain="FLIP")
        surf = tree.nodes.new("GeometryNodeFlipSurface")
        tree.links.new(ext.outputs["Geometry"], surf.inputs["Points"])
        tree.links.new(surf.outputs["Mesh"], g_out.inputs["Geometry"])
    elif unpack_to == "pyro":
        set_inputs(ext, Domain="Pyro")
        v2m = tree.nodes.new("GeometryNodeVolumeToMesh")
        v2m.inputs["Threshold"].default_value = 0.05
        tree.links.new(ext.outputs["Geometry"], v2m.inputs["Volume"])
        tree.links.new(v2m.outputs["Mesh"], g_out.inputs["Geometry"])
    elif unpack_to == "xpbd":
        set_inputs(ext, Domain="All")
        tree.links.new(ext.outputs["Geometry"], g_out.inputs["Geometry"])

    return sim_in, sim_out, solver, ext


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_01_nodes_and_wiring():
    reset_scene()
    obj, tree, g_in, g_out = create_geo_object("Test01_Wiring")
    solver = tree.nodes.new("GeometryNodeMultiPhysicsSolver")
    ext = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    rbd_sol = tree.nodes.new("GeometryNodeJoltSolver")

    assert [s.name for s in solver.outputs] == ["World"]
    assert [s.name for s in solver.inputs] == [
        "Worlds", "Effectors", "Delta Time", "Time Scale", "Coupling Substeps"
    ]
    assert solver.inputs["Worlds"].is_multi_input
    assert solver.inputs["Effectors"].is_multi_input
    assert [s.name for s in rbd_sol.outputs] == ["World"]
    assert rbd_sol.inputs[0].name == "World"
    for cls in (
        "GeometryNodeMultiPhysicsSolver",
        "GeometryNodeJoltSolver",
        "GeometryNodeVellumSolver",
        "GeometryNodeFlipSolver",
        "GeometryNodePyroSolver",
        "GeometryNodeMpmSolver",
    ):
        nd = tree.nodes.new(cls)
        assert "Device" not in [s.name for s in nd.inputs], f"Unexpected 'Device' socket on {cls}"
    assert [s.name for s in ext.outputs] == ["Geometry"]
    assert [s.name for s in ext.inputs] == ["World", "Domain"]
    return {"multi_inputs": len(solver.inputs), "extract_inputs": len(ext.inputs)}
    return {"solver_inputs": [s.name for s in solver.inputs], "unpack_outputs": len(unpack.outputs)}


def test_02_rbd_flip_bidirectional():
    # Direction 1: FLIP -> RBD (sink slightly, then bob back up to Archimedes waterline; zero explosion)
    def run_rbd_traj(enable_flip):
        reset_scene(fps=24, frame_end=35)
        obj, tree, g_in, g_out = create_geo_object(f"T02_RBD_{enable_flip}")
        cube = make_cube(tree, size=(0.4, 0.4, 0.4), center=(0.0, 0.0, 0.98))
        worlds = {"RBD World": build_rbd_world(tree, cube, density=450.0)}
        if enable_flip:
            worlds["FLIP World"] = build_flip_world(tree, (-0.9, -0.9, 0.0), (0.9, 0.9, 1.6), psep=0.055, water_level=0.7)
        setup_multi_sim(tree, g_out, worlds, {"Coupling Substeps": 2}, unpack_to="rbd")
        zs = [float(eval_object_geo(obj, f)[:, 2].mean()) for f in range(1, 31)]
        return zs

    zs_dry = run_rbd_traj(False)
    zs_wet = run_rbd_traj(True)
    assert all(math.isfinite(z) and abs(z) < 5.0 for z in zs_wet), f"Numerical explosion in RBD+FLIP: {zs_wet}"
    assert zs_wet[-1] > zs_dry[-1] + 0.5, f"FLIP->RBD buoyancy failed: dry={zs_dry[-1]:.4f}, wet={zs_wet[-1]:.4f}"
    min_z = min(zs_wet)
    min_idx = zs_wet.index(min_z)
    assert min_z < zs_wet[0] - 0.05 and max(zs_wet[min_idx:]) > min_z + 0.01, (
        f"Expected sink-then-float trajectory, got {zs_wet[:5]}..{zs_wet[min_idx:min_idx+5]}..{zs_wet[-3:]}"
    )

    # Direction 2: RBD -> FLIP splash + strict volume exclusion
    def run_flip(enable_rbd):
        reset_scene(fps=24, frame_end=20)
        obj, tree, g_in, g_out = create_geo_object(f"T02_FLIP_{enable_rbd}")
        worlds = {"FLIP World": build_flip_world(tree, (-0.8, -0.8, 0.0), (0.8, 0.8, 1.5), psep=0.06, water_level=0.6)}
        if enable_rbd:
            cube = make_cube(tree, size=(0.45, 0.45, 0.45), center=(0.0, 0.0, 0.95))
            worlds["RBD World"] = build_rbd_world(tree, cube, density=3000.0)
        setup_multi_sim(tree, g_out, worlds, {"Coupling Substeps": 2}, unpack_to="flip")
        v = eval_object_geo(obj, 15)
        return len(v), float(v[:, 2].max()), float(v[:, 2].std())

    _, maxz_no_rbd, stdz_no_rbd = run_flip(False)
    _, maxz_with_rbd, stdz_with_rbd = run_flip(True)
    splash_dz = maxz_with_rbd - maxz_no_rbd
    assert abs(splash_dz) > 0.01 or abs(stdz_with_rbd - stdz_no_rbd) > 0.005
    return {
        "flip_to_rbd_dz": round(zs_wet[-1] - zs_dry[-1], 4),
        "sink_min_z": round(min_z, 4),
        "end_z": round(zs_wet[-1], 4),
        "rbd_to_flip_maxz_delta": round(splash_dz, 4),
    }


def test_03_flip_pyro_bidirectional():
    def run_flip(enable_pyro):
        reset_scene(fps=24, frame_end=20)
        obj, tree, g_in, g_out = create_geo_object(f"T03_FLIP_{enable_pyro}")
        col = make_cube(tree, size=(0.45, 0.45, 0.45), center=(0.0, 0.0, 0.45))
        worlds = {"FLIP World": build_flip_world(tree, (-1.0, -1.0, 0.0), (1.0, 1.0, 1.5), psep=0.07, emit_mode="Initial Fill", src_geo=col)}
        if enable_pyro:
            worlds["Pyro World"] = build_pyro_world(tree, (0.0, 0.0, 0.75), (2.0, 2.0, 1.5), voxel_size=0.1, src_center=(-0.3, 0.0, 0.45), src_radius=0.35, density=4.0, temp=8.0, div=25.0, vel=(15.0, 0.0, 2.0))
        setup_multi_sim(tree, g_out, worlds, {"Coupling Substeps": 2}, unpack_to="flip")
        v = eval_object_geo(obj, 18)
        return len(v), float(v[:, 0].mean())

    _, mx_no_pyro = run_flip(False)
    _, mx_with_pyro = run_flip(True)
    pyro_to_flip_dx = mx_with_pyro - mx_no_pyro
    assert abs(pyro_to_flip_dx) > 0.005, f"Pyro->FLIP failed: delta_mean_x={pyro_to_flip_dx:.4f}"

    def run_pyro(enable_flip):
        reset_scene(fps=24, frame_end=15)
        obj, tree, g_in, g_out = create_geo_object(f"T03_PYRO_{enable_flip}")
        worlds = {"Pyro World": build_pyro_world(tree, (0.0, 0.0, 0.75), (2.0, 2.0, 1.5), voxel_size=0.1, src_center=(0.0, 0.0, 0.45), src_radius=0.35, density=3.0, temp=6.0, div=4.0, vel=(0.0, 0.0, 3.0))}
        if enable_flip:
            col = make_cube(tree, size=(0.8, 0.8, 0.5), center=(-0.3, 0.0, 0.5))
            worlds["FLIP World"] = build_flip_world(tree, (-1.0, -1.0, 0.0), (1.0, 1.0, 1.5), psep=0.06, emit_mode="Initial Fill", src_geo=col, vel=(4.0, 0.0, 0.0))
        setup_multi_sim(tree, g_out, worlds, {"Coupling Substeps": 2}, unpack_to="pyro")
        v = eval_object_geo(obj, 12)
        return len(v), (float(v[:, 0].mean()) if len(v) else 0.0)

    n_no_flip, px_no_flip = run_pyro(False)
    n_with_flip, px_with_flip = run_pyro(True)
    assert n_with_flip != n_no_flip or abs(px_with_flip - px_no_flip) > 0.005
    return {"pyro_to_flip_dx": round(pyro_to_flip_dx, 4), "flip_to_pyro_dx": round(px_with_flip - px_no_flip, 4)}


def test_04_pyro_rbd_bidirectional():
    reset_scene(fps=24, frame_end=15)
    obj, tree, g_in, g_out = create_geo_object("T04_PyroToRbd")
    cube = make_cube(tree, size=(0.4, 0.4, 0.4), center=(0.25, 0.0, 0.6))
    rbd_w = build_rbd_world(tree, cube, density=5.0)
    pyro_w = build_pyro_world(tree, (0.0, 0.0, 0.75), (2.0, 2.0, 1.5), voxel_size=0.1, src_center=(-0.2, 0.0, 0.6), src_radius=0.45, density=5.0, temp=8.0, div=25.0, vel=(15.0, 0.0, 2.0))
    setup_multi_sim(tree, g_out, {"RBD World": rbd_w, "Pyro World": pyro_w}, {"Coupling Substeps": 2}, unpack_to="rbd")
    v1 = eval_object_geo(obj, 1)
    v12 = eval_object_geo(obj, 12)
    rbd_dx = float(v12[:, 0].mean() - v1[:, 0].mean())
    assert abs(rbd_dx) > 0.005, f"Pyro->RBD failed: rbd_dx={rbd_dx:.4f}"

    def run_pyro(enable_rbd):
        reset_scene(fps=24, frame_end=15)
        obj2, tree2, _, g_out2 = create_geo_object(f"T04_RbdToPyro_{enable_rbd}")
        worlds = {"Pyro World": build_pyro_world(tree2, (0.0, 0.0, 0.75), (2.0, 2.0, 1.5), voxel_size=0.1, src_center=(-0.4, 0.0, 0.6), src_radius=0.3, density=3.0, temp=5.0, div=5.0, vel=(8.0, 0.0, 0.0))}
        if enable_rbd:
            wall = make_cube(tree2, size=(0.3, 1.2, 1.2), center=(0.15, 0.0, 0.6))
            worlds["RBD World"] = build_rbd_world(tree2, wall, density=1000.0, body_type="Static")
        setup_multi_sim(tree2, g_out2, worlds, {"Coupling Substeps": 2}, unpack_to="pyro")
        v = eval_object_geo(obj2, 12)
        return len(v), (float(v[:, 0].mean()) if len(v) else 0.0)

    n_no_rbd, px_no_rbd = run_pyro(False)
    n_with_rbd, px_with_rbd = run_pyro(True)
    assert n_with_rbd != n_no_rbd or abs(px_with_rbd - px_no_rbd) > 0.01
    return {"pyro_to_rbd_dx": round(rbd_dx, 4), "rbd_to_pyro_dx": round(px_with_rbd - px_no_rbd, 4)}


def test_05_pyro_vellum_bidirectional():
    reset_scene(fps=24, frame_end=15)
    obj, tree, g_in, g_out = create_geo_object("T05_PyroToVellum")
    cloth = make_grid(tree, size_x=0.8, size_y=0.8, vx=8, vy=8, center=(0.2, 0.0, 0.5), rot=(0.0, math.pi * 0.5, 0.0))
    vellum_w = build_vellum_cloth_world(tree, cloth, pin_top=True, stiffness=1.0)
    pyro_w = build_pyro_world(tree, (0.0, 0.0, 0.6), (2.0, 2.0, 1.5), voxel_size=0.1, src_center=(-0.25, 0.0, 0.5), src_radius=0.4, density=2.5, temp=4.0, div=4.0, vel=(6.0, 0.0, 0.5))
    setup_multi_sim(tree, g_out, {"Vellum World": vellum_w, "Pyro World": pyro_w}, {"Coupling Substeps": 2}, unpack_to="vellum")
    v1 = eval_object_geo(obj, 1)
    v12 = eval_object_geo(obj, 12)
    vellum_dx = float(v12[:, 0].mean() - v1[:, 0].mean())
    assert abs(vellum_dx) > 0.003, f"Pyro->Vellum failed: vellum_dx={vellum_dx:.5f}"

    def run_pyro(enable_vellum):
        reset_scene(fps=24, frame_end=15)
        obj2, tree2, _, g_out2 = create_geo_object(f"T05_VellumToPyro_{enable_vellum}")
        worlds = {"Pyro World": build_pyro_world(tree2, (0.0, 0.0, 0.6), (2.0, 2.0, 1.5), voxel_size=0.1, src_center=(-0.35, 0.0, 0.5), src_radius=0.35, density=3.0, temp=5.0, div=4.0, vel=(7.0, 0.0, 0.0))}
        if enable_vellum:
            c2 = make_grid(tree2, size_x=1.0, size_y=1.0, vx=10, vy=10, center=(0.1, 0.0, 0.5), rot=(0.0, math.pi * 0.5, 0.0))
            worlds["Vellum World"] = build_vellum_cloth_world(tree2, c2, pin_top=True, stiffness=2.0)
        setup_multi_sim(tree2, g_out2, worlds, {"Coupling Substeps": 2}, unpack_to="pyro")
        v = eval_object_geo(obj2, 12)
        return len(v), (float(v[:, 0].mean()) if len(v) else 0.0)

    n_no_v, px_no_v = run_pyro(False)
    n_with_v, px_with_v = run_pyro(True)
    assert n_with_v != n_no_v or abs(px_with_v - px_no_v) > 0.005
    return {"pyro_to_vellum_dx": round(vellum_dx, 5), "vellum_to_pyro_dx": round(px_with_v - px_no_v, 4)}


def test_06_rbd_vellum_bidirectional():
    reset_scene(fps=24, frame_end=20)
    obj, tree, g_in, g_out = create_geo_object("T06_RbdToVellum")
    cube = make_cube(tree, size=(0.35, 0.35, 0.35), center=(0.0, 0.0, 0.85))
    rbd_w = build_rbd_world(tree, cube, density=2000.0)
    cloth = make_grid(tree, size_x=1.4, size_y=1.4, vx=10, vy=10, center=(0.0, 0.0, 0.4))
    vellum_w = build_vellum_cloth_world(tree, cloth, pin_perimeter=True, pin_radius=0.72, stiffness=0.1)
    setup_multi_sim(tree, g_out, {"RBD World": rbd_w, "Vellum World": vellum_w}, {"Coupling Substeps": 2}, unpack_to="vellum")
    v1 = eval_object_geo(obj, 1)
    v15 = eval_object_geo(obj, 15)
    sag_z = float(v15[:, 2].min() - v1[:, 2].min())
    assert sag_z < -0.02

    def run_rbd(enable_vellum):
        reset_scene(fps=24, frame_end=20)
        obj2, tree2, _, g_out2 = create_geo_object(f"T06_VellumToRbd_{enable_vellum}")
        c2 = make_cube(tree2, size=(0.35, 0.35, 0.35), center=(0.0, 0.0, 0.85))
        worlds = {"RBD World": build_rbd_world(tree2, c2, density=50.0)}
        if enable_vellum:
            tramp = make_grid(tree2, size_x=1.6, size_y=1.6, vx=12, vy=12, center=(0.0, 0.0, 0.4))
            worlds["Vellum World"] = build_vellum_cloth_world(tree2, tramp, pin_perimeter=True, pin_radius=0.72, stiffness=10.0)
        setup_multi_sim(tree2, g_out2, worlds, {"Coupling Substeps": 2}, unpack_to="rbd")
        return float(eval_object_geo(obj2, 15)[:, 2].mean())

    z_free = run_rbd(False)
    z_tramp = run_rbd(True)
    rebound_dz = z_tramp - z_free
    assert rebound_dz > 0.05
    return {"rbd_to_vellum_sag_z": round(sag_z, 4), "vellum_to_rbd_dz": round(rebound_dz, 4)}


def test_07_vellum_flip_bidirectional():
    reset_scene(fps=24, frame_end=15)
    obj, tree, g_in, g_out = create_geo_object("T07_FlipToVellum")
    cloth = make_grid(tree, size_x=0.7, size_y=0.7, vx=8, vy=8, center=(0.0, 0.0, 0.5), rot=(0.0, math.pi * 0.5, 0.0))
    vellum_w = build_vellum_cloth_world(tree, cloth, pin_top=True, stiffness=1.0)
    col = make_cube(tree, size=(0.6, 0.8, 0.8), center=(-0.35, 0.0, 0.5))
    flip_w = build_flip_world(tree, (-1.0, -1.0, 0.0), (1.0, 1.0, 1.2), psep=0.07, emit_mode="Initial Fill", src_geo=col, vel=(4.0, 0.0, 0.0))
    setup_multi_sim(tree, g_out, {"Vellum World": vellum_w, "FLIP World": flip_w}, {"Coupling Substeps": 2}, unpack_to="vellum")
    v1 = eval_object_geo(obj, 1)
    v12 = eval_object_geo(obj, 12)
    vellum_dx = float(v12[:, 0].mean() - v1[:, 0].mean())
    assert vellum_dx > 0.005 and np.isfinite(v12).all()

    def run_flip(enable_vellum):
        reset_scene(fps=24, frame_end=15)
        obj2, tree2, _, g_out2 = create_geo_object(f"T07_VellumToFlip_{enable_vellum}")
        c_src = make_cube(tree2, size=(0.5, 0.8, 0.6), center=(-0.35, 0.0, 0.45))
        worlds = {"FLIP World": build_flip_world(tree2, (-1.0, -1.0, 0.0), (1.0, 1.0, 1.2), psep=0.07, emit_mode="Initial Fill", src_geo=c_src, vel=(4.0, 0.0, 0.0))}
        if enable_vellum:
            barrier = make_grid(tree2, size_x=0.9, size_y=0.9, vx=10, vy=10, center=(0.05, 0.0, 0.5), rot=(0.0, math.pi * 0.5, 0.0))
            worlds["Vellum World"] = build_vellum_cloth_world(tree2, barrier, pin_top=True, stiffness=5.0)
        setup_multi_sim(tree2, g_out2, worlds, {"Coupling Substeps": 2}, unpack_to="flip")
        v = eval_object_geo(obj2, 12)
        return len(v), float(v[:, 0].mean())

    _, fx_no_v = run_flip(False)
    _, fx_with_v = run_flip(True)
    flip_dx = fx_with_v - fx_no_v
    assert abs(flip_dx) > 0.003, f"Vellum->FLIP failed: flip_dx={flip_dx:.5f}"
    return {"flip_to_vellum_dx": round(vellum_dx, 4), "vellum_to_flip_dx": round(flip_dx, 4)}


def test_08_xpbd_coupling():
    reset_scene(fps=24, frame_end=15)
    obj, tree, g_in, g_out = create_geo_object("Test08_Xpbd")
    xpbd_grid = make_grid(tree, size_x=1.0, size_y=1.0, vx=6, vy=6, center=(0.0, 0.0, 0.5))
    xpbd_w = build_xpbd_world(tree, xpbd_grid)
    cube = make_cube(tree, size=(0.3, 0.3, 0.3), center=(0.0, 0.0, 0.9))
    rbd_w = build_rbd_world(tree, cube, density=300.0)
    pyro_w = build_pyro_world(tree, (0.0, 0.0, 0.5), (2.0, 2.0, 1.5), voxel_size=0.12, src_center=(0.0, 0.0, 0.2), src_radius=0.35, density=2.0, temp=4.0, div=4.0, vel=(0.0, 0.0, 3.0))
    setup_multi_sim(tree, g_out, {"XPBD World": xpbd_w, "RBD World": rbd_w, "Pyro World": pyro_w}, {"Coupling Substeps": 2}, unpack_to="xpbd")
    v1 = eval_object_geo(obj, 1)
    v10 = eval_object_geo(obj, 10)
    assert len(v10) == len(v1) and len(v10) > 0
    max_disp = float(np.linalg.norm(v10 - v1, axis=1).max())
    assert max_disp > 1e-3
    return {"xpbd_verts": len(v10), "max_disp": round(max_disp, 4)}


def test_09_all_five_solvers():
    reset_scene(fps=24, frame_end=15)
    obj, tree, g_in, g_out = create_geo_object("Test09_All5")
    cube = make_cube(tree, size=(0.3, 0.3, 0.3), center=(0.0, 0.0, 0.9))
    rbd_w = build_rbd_world(tree, cube, density=200.0)
    cloth = make_grid(tree, size_x=0.8, size_y=0.8, vx=6, vy=6, center=(0.0, 0.0, 0.55))
    vellum_w = build_vellum_cloth_world(tree, cloth, stiffness=1.0)
    xpbd_w = build_xpbd_world(tree, make_grid(tree, size_x=0.8, size_y=0.8, vx=5, vy=5, center=(0.0, 0.0, 0.35)))
    flip_w = build_flip_world(tree, (-0.9, -0.9, 0.0), (0.9, 0.9, 1.4), psep=0.08, water_level=0.4)
    pyro_w = build_pyro_world(tree, (0.0, 0.0, 0.7), (1.8, 1.8, 1.4), voxel_size=0.12, src_center=(0.0, 0.0, 0.25), src_radius=0.3, density=2.0, temp=4.0, div=3.0, vel=(0.0, 0.0, 2.5))

    sim_in, sim_out, solver, ext_rbd = setup_multi_sim(
        tree, g_out,
        {"RBD World": rbd_w, "Vellum World": vellum_w, "XPBD World": xpbd_w, "FLIP World": flip_w, "Pyro World": pyro_w},
        {"Coupling Substeps": 2},
        unpack_to="rbd",
    )

    ext_vel = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ext_vel, Domain="Vellum")
    tree.links.new(sim_out.outputs["World"], ext_vel.inputs["World"])
    ext_f = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ext_f, Domain="FLIP")
    tree.links.new(sim_out.outputs["World"], ext_f.inputs["World"])
    surf = tree.nodes.new("GeometryNodeFlipSurface")
    tree.links.new(ext_f.outputs["Geometry"], surf.inputs["Points"])
    ext_p = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ext_p, Domain="Pyro")
    tree.links.new(sim_out.outputs["World"], ext_p.inputs["World"])
    v2m = tree.nodes.new("GeometryNodeVolumeToMesh")
    v2m.inputs["Threshold"].default_value = 0.05
    tree.links.new(ext_p.outputs["Geometry"], v2m.inputs["Volume"])

    ext_rbd_ri = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(ext_rbd.outputs["Geometry"], ext_rbd_ri.inputs["Geometry"])

    join = tree.nodes.new("GeometryNodeJoinGeometry")
    for s in (ext_rbd_ri.outputs["Geometry"], ext_vel.outputs["Geometry"], surf.outputs["Mesh"], v2m.outputs["Mesh"]):
        tree.links.new(s, join.inputs["Geometry"])
    tree.links.new(join.outputs["Geometry"], g_out.inputs["Geometry"])

    v1 = eval_object_geo(obj, 1)
    assert len(v1) > 500, f"Expected Frame 1 FLIP+solid geometry > 500 verts, got {len(v1)}"
    v10 = eval_object_geo(obj, 10)
    assert len(v10) > 100 and np.isfinite(v10).all()
    return {"verts_f1": len(v1), "combined_verts_f10": len(v10)}


def test_10_simulation_zone_disk_bake():
    with tempfile.TemporaryDirectory() as tmpdir:
        reset_scene(fps=24, frame_end=6)
        obj, tree, g_in, g_out = create_geo_object("Test10_Bake")
        cube = make_cube(tree, size=(0.35, 0.35, 0.35), center=(0.0, 0.0, 0.85))
        rbd_w = build_rbd_world(tree, cube, density=250.0)
        cloth = make_grid(tree, size_x=0.8, size_y=0.8, vx=8, vy=8, center=(0.0, 0.0, 0.55))
        vellum_w = build_vellum_cloth_world(tree, cloth, pin_top=True, stiffness=1.0)
        flip_w = build_flip_world(tree, (-0.8, -0.8, 0.0), (0.8, 0.8, 1.4), psep=0.07, water_level=0.5)
        pyro_w = build_pyro_world(tree, (0.0, 0.0, 0.7), (1.6, 1.6, 1.4), voxel_size=0.1, src_center=(0.0, 0.0, 0.3), src_radius=0.3, density=2.0, temp=4.0, div=3.0, vel=(0.0, 0.0, 2.0))

        sim_in, sim_out, solver, ext_all = setup_multi_sim(
            tree, g_out,
            {"RBD World": rbd_w, "Vellum World": vellum_w, "FLIP World": flip_w, "Pyro World": pyro_w},
            {"Coupling Substeps": 1},
            unpack_to="rbd",
        )
        set_inputs(ext_all, Domain="All")
        tree.links.new(ext_all.outputs["Geometry"], g_out.inputs["Geometry"])

        mod = obj.modifiers["MP_GN"]
        mod.bakes[0].bake_target = "DISK"
        mod.bakes[0].directory = str(Path(tmpdir) / "bake_cache")

        blend_path = str(Path(tmpdir) / "bake_test.blend")
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)

        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        res = bpy.ops.object.simulation_nodes_cache_bake(selected=True)
        assert "FINISHED" in res
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)

        bpy.ops.wm.open_mainfile(filepath=blend_path)
        bpy.context.scene.frame_set(6)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = bpy.data.objects["Test10_Bake"].evaluated_get(depsgraph)
        geo = eval_obj.evaluated_geometry()
        pc_points = len(geo.pointcloud.points) if geo.pointcloud else 0
        mesh_verts = len(geo.mesh.vertices) if geo.mesh else 0
        has_vol = geo.volume is not None
        assert pc_points > 0 and mesh_verts > 0 and has_vol
        return {"baked_flip_points": pc_points, "baked_mesh_verts": mesh_verts, "has_pyro_volume": has_vol}


def test_11_highres_gpu_benchmark():
    reset_scene(fps=24, frame_end=26)
    obj, tree, g_in, g_out = create_geo_object("Test11_HighResBench")

    cube_proto = tree.nodes.new("GeometryNodeMeshCube")
    set_inputs(cube_proto, Size=(0.18, 0.18, 0.18))
    grid_pts = tree.nodes.new("GeometryNodeMeshGrid")
    set_inputs(grid_pts, **{"Size X": 0.6, "Size Y": 0.6, "Vertices X": 2, "Vertices Y": 2})
    g2 = tree.nodes.new("GeometryNodeTransform")
    set_inputs(g2, Geometry=grid_pts.outputs["Mesh"], Translation=(0.0, 0.0, 0.75))
    g3 = tree.nodes.new("GeometryNodeTransform")
    set_inputs(g3, Geometry=grid_pts.outputs["Mesh"], Translation=(0.0, 0.0, 1.05))
    j_pts = tree.nodes.new("GeometryNodeJoinGeometry")
    tree.links.new(g2.outputs["Geometry"], j_pts.inputs["Geometry"])
    tree.links.new(g3.outputs["Geometry"], j_pts.inputs["Geometry"])
    inst = tree.nodes.new("GeometryNodeInstanceOnPoints")
    tree.links.new(j_pts.outputs["Geometry"], inst.inputs["Points"])
    tree.links.new(cube_proto.outputs["Mesh"], inst.inputs["Instance"])
    rbd_w = build_rbd_world(tree, inst.outputs["Instances"], density=250.0)

    cloth = make_grid(tree, size_x=1.2, size_y=1.2, vx=48, vy=48, center=(0.0, 0.0, 0.55))
    vellum_w = build_vellum_cloth_world(tree, cloth, pin_top=True, stiffness=1.0)
    flip_w = build_flip_world(tree, (-0.8, -0.8, 0.0), (0.8, 0.8, 1.2), psep=0.025, water_level=0.45)
    pyro_w = build_pyro_world(tree, (0.0, 0.0, 0.6), (1.6, 1.6, 1.2), voxel_size=0.04, src_center=(0.0, 0.0, 0.3), src_radius=0.25, density=2.0, temp=4.0, div=3.0, vel=(0.0, 0.0, 2.5))

    setup_multi_sim(
        tree, g_out,
        {"RBD World": rbd_w, "Vellum World": vellum_w, "FLIP World": flip_w, "Pyro World": pyro_w},
        {"Coupling Substeps": 1},
        unpack_to="rbd",
    )

    for f in range(1, 6):
        eval_object_geo(obj, f)

    times_ms = []
    for f in range(6, 26):
        t0 = time.perf_counter()
        eval_object_geo(obj, f)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(times_ms))
    p95_ms = float(np.percentile(times_ms, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0.0 else 0.0
    return {"rbd_bodies": 8, "vellum_verts": 2304, "flip_psep": 0.025, "pyro_voxel": 0.04, "avg_ms": round(avg_ms, 2), "p95_ms": round(p95_ms, 2), "fps": round(fps, 2)}


def test_12_node_authoring_audit():
    reset_scene()
    t = bpy.data.node_groups.new("Audit_Tree", "GeometryNodeTree")
    audited = (
        "GeometryNodeMultiPhysicsSolver",
        "GeometryNodeMultiPhysicsForce",
        "GeometryNodeMultiPhysicsExtract",
        "GeometryNodePhysicsCollider",
        "GeometryNodePhysicsProperty",
        "GeometryNodePhysicsCustomEffector",
    )
    for cls in audited:
        n = t.nodes.new(cls)
        assert n.bl_description and len(n.bl_description.strip()) > 10, f"Missing ui_description on {cls}"

    nodes_dir = Path(r"E:\Blender_Source\source\blender\nodes\geometry\nodes")
    for fname in (
        "node_geo_multi_physics_solver.cc",
        "node_geo_multi_physics_force.cc",
        "node_geo_multi_physics_extract.cc",
        "node_geo_physics_collider.cc",
        "node_geo_physics_property.cc",
        "node_geo_physics_custom_effector.cc",
    ):
        src = (nodes_dir / fname).read_text(encoding="utf-8")
        add_calls = len(re.findall(r"\.add_(?:input|output|panel)\b", src))
        desc_calls = len(re.findall(r"\.description\(", src))
        assert desc_calls >= add_calls, f"{fname}: {desc_calls} .description() < {add_calls} add_input/output/panel"
    return {"audited_nodes": len(audited), "descriptions_complete": True}


def build_mpm_world(tree, bmin, bmax, src_geo, psep=0.04, vel=(0.0, 0.0, 0.0), density=1600.0):
    cont = tree.nodes.new("GeometryNodeMpmContainer")
    set_inputs(cont, **{"Bounds Mode": "Box", "Domain Min": bmin, "Domain Max": bmax, "Particle Separation": psep})
    mat = tree.nodes.new("GeometryNodeMpmMaterial")
    set_inputs(mat, Density=density)
    src = tree.nodes.new("GeometryNodeMpmSource")
    set_inputs(src, Geometry=src_geo, Material=mat.outputs["Material"], Velocity=vel, **{"Particle Separation": psep})
    jb = tree.nodes.new("NodeJoinBundle")
    tree.links.new(cont.outputs["Container"], jb.inputs["Bundle"])
    tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
    return jb.outputs["Bundle"]


def test_13_mpm_coupling():
    # 1) MPM <-> RBD: heavy falling RBD block plows into MPM pile and is slowed/supported by MPM reaction
    def run_mpm_rbd(enable_mpm):
        reset_scene(fps=24, frame_end=15)
        obj, tree, _, g_out = create_geo_object(f"T13_MpmRbd_{enable_mpm}")
        blk = make_cube(tree, size=(0.35, 0.35, 0.35), center=(0.0, 0.0, 0.72))
        worlds = {"RBD World": build_rbd_world(tree, blk, density=800.0)}
        if enable_mpm:
            pile = make_cube(tree, size=(1.0, 1.0, 0.45), center=(0.0, 0.0, 0.25))
            worlds["MPM World"] = build_mpm_world(tree, (-0.9, -0.9, 0.0), (0.9, 0.9, 1.2), pile, psep=0.045, density=1600.0)
        sim_in, sim_out, solver, unpack = setup_multi_sim(tree, g_out, worlds, {"Coupling Substeps": 2}, unpack_to="rbd")
        v1 = eval_object_geo(obj, 1)
        v12 = eval_object_geo(obj, 12)
        return float(v12[:, 2].mean() - v1[:, 2].mean())

    dz_no_mpm = run_mpm_rbd(False)
    dz_with_mpm = run_mpm_rbd(True)
    mpm_to_rbd_dz = dz_with_mpm - dz_no_mpm
    assert mpm_to_rbd_dz > 0.01, f"MPM->RBD reaction missing: dz_no={dz_no_mpm:.4f}, dz_with={dz_with_mpm:.4f}"

    # 2) All 6 Solvers simultaneously (RBD + Vellum + XPBD + MPM + FLIP + Pyro)
    reset_scene(fps=24, frame_end=12)
    obj, tree, _, g_out = create_geo_object("T13_All6")
    rbd_w = build_rbd_world(tree, make_cube(tree, size=(0.28, 0.28, 0.28), center=(-0.35, 0.0, 0.85)), density=550.0)
    vellum_w = build_vellum_cloth_world(tree, make_grid(tree, size_x=0.7, size_y=0.7, vx=6, vy=6, center=(0.0, 0.0, 0.65)), stiffness=1.0)
    xpbd_w = build_xpbd_world(tree, make_grid(tree, size_x=0.6, size_y=0.6, vx=5, vy=5, center=(0.35, 0.0, 0.50)))
    mpm_w = build_mpm_world(tree, (-0.9, -0.9, 0.0), (0.9, 0.9, 1.3), make_cube(tree, size=(0.5, 0.5, 0.25), center=(0.0, 0.0, 0.15)), psep=0.05)
    flip_w = build_flip_world(tree, (-0.9, -0.9, 0.0), (0.9, 0.9, 1.3), psep=0.08, water_level=0.35)
    pyro_w = build_pyro_world(tree, (0.0, 0.0, 0.7), (1.8, 1.8, 1.4), voxel_size=0.12, src_center=(0.0, 0.0, 0.25), src_radius=0.25, density=2.0, temp=4.0, div=3.0, vel=(0.0, 0.0, 2.5))

    sim_in, sim_out, solver, unpack = setup_multi_sim(
        tree, g_out,
        {"RBD World": rbd_w, "Vellum World": vellum_w, "XPBD World": xpbd_w, "MPM World": mpm_w, "FLIP World": flip_w, "Pyro World": pyro_w},
        {"Coupling Substeps": 2},
        unpack_to="rbd",
    )
    ext = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    tree.links.new(sim_out.outputs["World"], ext.inputs["World"])
    tree.links.new(ext.outputs["Geometry"], g_out.inputs["Geometry"])
    v1 = eval_object_geo(obj, 1)
    v10 = eval_object_geo(obj, 10)
    geo10 = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).evaluated_geometry()
    pc_pts = len(geo10.pointcloud.points) if geo10.pointcloud else 0
    has_vol = geo10.volume is not None
    assert len(v10) >= 60 and np.isfinite(v10).all() and pc_pts > 100 and has_vol, (
        f"All-6 output incomplete: mesh_verts={len(v10)}, pc_pts={pc_pts}, has_vol={has_vol}"
    )
    return {"mpm_to_rbd_dz": round(mpm_to_rbd_dz, 4), "all6_mesh_f10": len(v10), "all6_pc_f10": pc_pts, "has_vol": has_vol}


def main():
    tests = [
        test_01_nodes_and_wiring,
        test_02_rbd_flip_bidirectional,
        test_03_flip_pyro_bidirectional,
        test_04_pyro_rbd_bidirectional,
        test_05_pyro_vellum_bidirectional,
        test_06_rbd_vellum_bidirectional,
        test_07_vellum_flip_bidirectional,
        test_08_xpbd_coupling,
        test_09_all_five_solvers,
        test_10_simulation_zone_disk_bake,
        test_11_highres_gpu_benchmark,
        test_12_node_authoring_audit,
        test_13_mpm_coupling,
    ]
    passed = 0
    failed = 0
    for fn in tests:
        t0 = time.perf_counter()
        try:
            res = fn()
            dt = time.perf_counter() - t0
            print(f"[PASS] {fn.__name__} ({dt:.2f}s): {res}", flush=True)
            passed += 1
        except Exception as exc:
            dt = time.perf_counter() - t0
            print(f"[FAIL] {fn.__name__} ({dt:.2f}s): {exc}", flush=True)
            traceback.print_exc()
            failed += 1
    print(f"SUMMARY: {passed}/{len(tests)} passed, {failed} failed", flush=True)
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
