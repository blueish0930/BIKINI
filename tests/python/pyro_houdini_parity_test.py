# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Automated headless verification & Houdini-parity test suite (P01-P11) for BIKINI Pyro.

Usage:
    blender.exe --background --factory-startup --python tests/python/pyro_houdini_parity_test.py
    blender.exe --background --factory-startup --python tests/python/pyro_houdini_parity_test.py -- --tests P01 P08 --gpu-only
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import bpy
import numpy as np


PYRO_NODE_TYPES = (
    "GeometryNodePyroDomain",
    "GeometryNodePyroSource",
    "GeometryNodePyroCombustion",
    "GeometryNodePyroShaping",
    "GeometryNodePyroCollider",
    "GeometryNodePyroSolver",
    "GeometryNodePyroExtractVolume",
)

DYNAMICS_ASSET_PATH = Path(
    r"E:\build_windows_Full_x64_vc17_Release\bin\Release\5.4\datafiles\assets\nodes\geometry_nodes_dynamics_assets.blend"
)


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


def create_geo_object(name="Pyro_Test"):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    tree = bpy.data.node_groups.new(name + "_Tree", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod = obj.modifiers.new(name="Pyro_GN", type="NODES")
    mod.node_group = tree
    g_in = tree.nodes.new("NodeGroupInput")
    g_out = tree.nodes.new("NodeGroupOutput")
    return obj, tree, g_in, g_out


def create_sim_zone(tree):
    sim_in = tree.nodes.new("GeometryNodeSimulationInput")
    sim_out = tree.nodes.new("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    return sim_in, sim_out


def build_modular_pyro_sim(
    tree,
    size=(2.0, 2.0, 3.0),
    center=(0.0, 0.0, 1.5),
    voxel_size=0.05,
    ground_collision=True,
    ground_height=0.0,
    closed_walls=False,
    source_cfgs=(),
    combustion_cfg=None,
    shaping_cfgs=(),
    collider_bundles=(),
    solver_kwargs=None,
    carry_world_state=True,
    sim_zone_internal=False,
):
    jb = tree.nodes.new("NodeJoinBundle")

    dom = tree.nodes.new("GeometryNodePyroDomain")
    set_inputs(
        dom,
        **{
            "Bounds Mode": "Size & Center",
            "Size": size,
            "Center": center,
            "Voxel Size": voxel_size,
            "Ground Collision": ground_collision,
            "Ground Height": ground_height,
            "Closed -X": closed_walls,
            "Closed +X": closed_walls,
            "Closed -Y": closed_walls,
            "Closed +Y": closed_walls,
            "Closed -Z": closed_walls,
            "Closed +Z": closed_walls,
        },
    )
    tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])

    for sc in source_cfgs:
        sn = tree.nodes.new("GeometryNodePyroSource")
        set_inputs(sn, **sc)
        tree.links.new(sn.outputs["Source"], jb.inputs["Bundle"])

    if combustion_cfg is not None:
        cn = tree.nodes.new("GeometryNodePyroCombustion")
        set_inputs(cn, **combustion_cfg)
        tree.links.new(cn.outputs["Combustion"], jb.inputs["Bundle"])

    for shc in shaping_cfgs:
        shn = tree.nodes.new("GeometryNodePyroShaping")
        set_inputs(shn, **shc)
        tree.links.new(shn.outputs["Shaping"], jb.inputs["Bundle"])

    for cb in collider_bundles:
        tree.links.new(cb, jb.inputs["Bundle"])

    sim_in, sim_out = create_sim_zone(tree)
    slv = tree.nodes.new("GeometryNodePyroSolver")
    if solver_kwargs:
        set_inputs(slv, **solver_kwargs)

    if carry_world_state and not sim_zone_internal:
        sim_out.state_items.new("BUNDLE", "World")
        tree.links.new(jb.outputs["Bundle"], sim_in.inputs["World"])
        tree.links.new(sim_in.outputs["World"], slv.inputs["World"])
        tree.links.new(slv.outputs["World"], sim_out.inputs["World"])
    elif carry_world_state and sim_zone_internal:
        sim_out.state_items.new("BUNDLE", "World")
        tree.links.new(jb.outputs["Bundle"], slv.inputs["World"])
        tree.links.new(slv.outputs["World"], sim_out.inputs["World"])
    else:
        tree.links.new(jb.outputs["Bundle"], slv.inputs["World"])

    tree.links.new(sim_in.outputs["Geometry"], slv.inputs["Volume"])
    tree.links.new(sim_in.outputs["Delta Time"], slv.inputs["Delta Time"])
    tree.links.new(slv.outputs["Volume"], sim_out.inputs["Geometry"])
    return sim_in, sim_out, slv, jb


def attach_volume_probes(tree, volume_socket, probe_positions, grids=("density", "temperature", "fuel", "flame")):
    pm = bpy.data.meshes.new("ProbeMesh")
    pm.from_pydata(probe_positions, [], [])
    po = bpy.data.objects.new("ProbeObj", pm)
    bpy.context.collection.objects.link(po)

    oi = tree.nodes.new("GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = po
    cur = oi.outputs["Geometry"]

    for gname in grids:
        is_vec = gname == "vel"
        gg = tree.nodes.new("GeometryNodeGetNamedGrid")
        vec_enum = "FLOAT_VECTOR" if any(
            i.identifier == "FLOAT_VECTOR" for i in gg.bl_rna.properties["data_type"].enum_items
        ) else "VECTOR"
        gg.data_type = vec_enum if is_vec else "FLOAT"
        gg.inputs["Name"].default_value = gname
        gg.inputs["Remove"].default_value = False
        tree.links.new(volume_socket, gg.inputs["Volume"])

        sg = tree.nodes.new("GeometryNodeSampleGrid")
        sg_vec_enum = "FLOAT_VECTOR" if any(
            i.identifier == "FLOAT_VECTOR" for i in sg.bl_rna.properties["data_type"].enum_items
        ) else "VECTOR"
        sg.data_type = sg_vec_enum if is_vec else "FLOAT"
        tree.links.new(gg.outputs["Grid"], sg.inputs["Grid"])

        sa = tree.nodes.new("GeometryNodeStoreNamedAttribute")
        sa.data_type = "FLOAT_VECTOR" if is_vec else "FLOAT"
        sa.domain = "POINT"
        sa.inputs["Name"].default_value = gname
        tree.links.new(cur, sa.inputs["Geometry"])
        tree.links.new(sg.outputs["Value"], sa.inputs["Value"])
        cur = sa.outputs["Geometry"]

    return cur


def make_grid_points(bmin, bmax, nx, ny, nz):
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    return [tuple(map(float, p)) for p in pts], pts


def extract_probe_values(obj, grids=("density", "temperature", "fuel", "flame")):
    dg = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(dg)
    mesh = eo.to_mesh()
    try:
        n = len(mesh.vertices)
        out = {}
        for g in grids:
            if g not in mesh.attributes:
                out[g] = np.zeros((n, 3) if g == "vel" else n, dtype=np.float32)
                continue
            attr = mesh.attributes[g]
            if attr.data_type == "FLOAT_VECTOR":
                arr = np.empty(n * 3, dtype=np.float32)
                attr.data.foreach_get("vector", arr)
                out[g] = arr.reshape((n, 3))
            else:
                arr = np.empty(n, dtype=np.float32)
                attr.data.foreach_get("value", arr)
                out[g] = arr
        return out
    finally:
        eo.to_mesh_clear()


def step_frames(scene, end_frame, start_frame=1):
    scene.frame_end = max(scene.frame_end, end_frame)
    for f in range(start_frame, end_frame + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()


def assert_finite(arr, label):
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise AssertionError(f"Non-finite values in {label}")


def parse_profile_lines(stderr_text):
    rows = []
    for line in stderr_text.splitlines():
        if not line.startswith("PYRO_PROFILE "):
            continue
        rec = {}
        for tok in line.split()[1:]:
            k, v = tok.split("=", 1)
            if k == "grid":
                rec[k] = v
            elif any(c in v for c in (".", "e", "E")):
                rec[k] = float(v)
            else:
                try:
                    rec[k] = int(v)
                except ValueError:
                    rec[k] = float(v)
        rows.append(rec)
    return rows


def run_profiled_subproc(script_body):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script_body)
        script_path = tf.name
    try:
        env = os.environ.copy()
        env["BLENDER_PYRO_PROFILE"] = "1"
        proc = subprocess.run(
            [
                bpy.app.binary_path,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                script_path,
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        combined = proc.stdout + "\n" + proc.stderr
        return parse_profile_lines(combined), proc.stdout, proc.stderr
    finally:
        try:
            os.remove(script_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Individual Tests P01 - P11
# ---------------------------------------------------------------------------

def test_p01_registration_menus_and_asset(use_gpu=True):
    reset_scene()
    tree = bpy.data.node_groups.new("P01_Nodes", "GeometryNodeTree")
    for ntype in PYRO_NODE_TYPES:
        assert hasattr(bpy.types, ntype), f"Missing RNA type {ntype}"
        node = tree.nodes.new(ntype)
        assert node is not None and node.bl_idname == ntype
    slv = tree.nodes.new("GeometryNodePyroSolver")
    assert len(slv.inputs) <= 22, f"Pyro Solver too many inputs: {len(slv.inputs)}"

    assert hasattr(bpy.types, "ImageNodePyroFromVolume"), "Missing ImageNodePyroFromVolume"
    itree = bpy.data.node_groups.new("P01_Img", "ImageNodeTree")
    fv = itree.nodes.new("ImageNodePyroFromVolume")
    assert fv is not None and "Volume" in fv.outputs

    # Verify UI menus contain Pyro entries cleanly
    from bl_ui import node_add_menu_geometry, node_add_menu_image
    assert hasattr(node_add_menu_geometry, "NODE_MT_gn_bikini_simulation_pyro_base")
    assert hasattr(node_add_menu_image, "NODE_MT_image_node_simulation_pyro_base")
    assert hasattr(bpy.types, "NODE_MT_geometry_node_bikini_simulation_pyro")
    assert hasattr(bpy.types, "NODE_MT_category_image_simulation_pyro")

    # Verify Pyro Dynamics asset loads & simulates cleanly
    assert DYNAMICS_ASSET_PATH.is_file(), f"Asset file missing: {DYNAMICS_ASSET_PATH}"
    with bpy.data.libraries.load(str(DYNAMICS_ASSET_PATH), link=False) as (df, dt):
        assert "Pyro Dynamics" in df.node_groups, f"Pyro Dynamics missing in {DYNAMICS_ASSET_PATH}"
        dt.node_groups = ["Pyro Dynamics"]
    pd = bpy.data.node_groups["Pyro Dynamics"]
    assert pd.asset_data is not None

    scene = bpy.context.scene
    obj, gtree, _, gout = create_geo_object("P01_AssetSim")
    grp = gtree.nodes.new("GeometryNodeGroup")
    grp.node_tree = pd
    grp.inputs["Use GPU"].default_value = use_gpu
    probe_list, _ = make_grid_points((-0.6, -0.6, 0.2), (0.6, 0.6, 1.8), 7, 7, 9)
    probe_out = attach_volume_probes(gtree, grp.outputs["Volume"], probe_list, ("density", "temperature", "flame"))
    gtree.links.new(probe_out, gout.inputs["Geometry"])
    step_frames(scene, 8)
    vals = extract_probe_values(obj, ("density", "temperature", "flame"))
    assert_finite(vals["density"], "P01 density")
    assert float(vals["density"].max()) > 0.15, f"Asset sim produced too little density: {vals['density'].max()}"
    assert float(vals["flame"].max()) > 0.01, f"Asset sim failed to ignite flame: {vals['flame'].max()}"
    return {"max_density": float(vals["density"].max()), "max_flame": float(vals["flame"].max())}


def test_p02_mg_pcg_incompressibility(use_gpu=True):
    code = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
scene.frame_set(1)
mesh = bpy.data.meshes.new("M")
obj = bpy.data.objects.new("O", mesh)
bpy.context.collection.objects.link(obj)
tree = bpy.data.node_groups.new("T", "GeometryNodeTree")
tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
obj.modifiers.new("GN", "NODES").node_group = tree
g_out = tree.nodes.new("NodeGroupOutput")
dom = tree.nodes.new("GeometryNodePyroDomain")
dom.inputs["Size"].default_value = (2.0, 2.0, 3.0)
dom.inputs["Center"].default_value = (0.0, 0.0, 1.5)
dom.inputs["Voxel Size"].default_value = 0.05
src = tree.nodes.new("GeometryNodePyroSource")
src.inputs["Center"].default_value = (0.0, 0.0, 0.5)
src.inputs["Radius"].default_value = (0.3, 0.3, 0.3)
src.inputs["Density"].default_value = 3.0
src.inputs["Temperature"].default_value = 5.0
src.inputs["Fuel"].default_value = 1.5
src.inputs["Radial Speed"].default_value = 2.0
comb = tree.nodes.new("GeometryNodePyroCombustion")
shap = tree.nodes.new("GeometryNodePyroShaping")
jb = tree.nodes.new("NodeJoinBundle")
tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
tree.links.new(comb.outputs["Combustion"], jb.inputs["Bundle"])
tree.links.new(shap.outputs["Shaping"], jb.inputs["Bundle"])
si = tree.nodes.new("GeometryNodeSimulationInput")
so = tree.nodes.new("GeometryNodeSimulationOutput")
si.pair_with_output(so)
so.state_items.new("BUNDLE", "World")
tree.links.new(jb.outputs["Bundle"], si.inputs["World"])
slv = tree.nodes.new("GeometryNodePyroSolver")
slv.inputs["Use GPU"].default_value = {repr(use_gpu)}
slv.inputs["Use Multigrid"].default_value = True
slv.inputs["Do Advect"].default_value = False
slv.inputs["Pressure Tolerance"].default_value = 1.0e-4
tree.links.new(si.outputs["World"], slv.inputs["World"])
tree.links.new(si.outputs["Geometry"], slv.inputs["Volume"])
tree.links.new(si.outputs["Delta Time"], slv.inputs["Delta Time"])
tree.links.new(slv.outputs["World"], so.inputs["World"])
tree.links.new(slv.outputs["Volume"], so.inputs["Geometry"])
tree.links.new(so.outputs["Geometry"], g_out.inputs["Geometry"])
for f in range(1, 7):
    scene.frame_set(f)
"""
    rows, _, _ = run_profiled_subproc(code)
    assert len(rows) >= 6, rows
    active = rows[1:]
    max_res = max(r["pres_res"] for r in active)
    max_iters = max(r["pres_iters"] for r in active)
    max_div = max(r["max_div"] for r in active)
    assert max_res <= 1.2e-4, f"MG-PCG residual did not converge: {max_res}"
    assert max_iters <= 30, f"MG-PCG took too many iterations: {max_iters}"
    assert max_div <= 0.05, f"Constrained divergence |D(u)-S| too high: {max_div}"
    if use_gpu:
        assert all(r["gpu_fallback"] == 0 and r["gpu"] == 1 for r in active), active

    code_ar = code.replace(
        'slv.inputs["Do Advect"].default_value = False',
        'slv.inputs["Do Advect"].default_value = True\nslv.inputs["Advection-Reflection"].default_value = True',
    )
    rows_ar, _, _ = run_profiled_subproc(code_ar)
    assert len(rows_ar) >= 6, rows_ar
    active_ar = rows_ar[1:]
    max_mid_div = max(r.get("mid_div", 0.0) for r in active_ar)
    max_fin_div_ar = max(r["max_div"] for r in active_ar)
    assert max_mid_div <= 0.05, f"Reflection-mid constrained |D(u)-S| too high: {max_mid_div}"
    assert max_fin_div_ar <= 0.05, f"Final constrained |D(u)-S| too high: {max_fin_div_ar}"
    if use_gpu:
        assert all(r["gpu_fallback"] == 0 and r["gpu"] == 1 for r in active_ar), active_ar
    return {
        "max_res": max_res,
        "max_iters": max_iters,
        "max_div": max_div,
        "ar_mid_div": max_mid_div,
        "ar_fin_div": max_fin_div_ar,
    }


def test_p03_plume_rise_and_ground_blast_skirt(use_gpu=True):
    scene = reset_scene()
    obj, tree, _, gout = create_geo_object("P03_Plume")
    probe_list, probe_arr = make_grid_points((-1.3, -1.3, 0.05), (1.3, 1.3, 2.8), 11, 11, 15)

    # Buoyancy-driven rising plume
    _, sim_out, _, _ = build_modular_pyro_sim(
        tree,
        size=(3.0, 3.0, 3.2),
        center=(0.0, 0.0, 1.6),
        voxel_size=0.06,
        ground_collision=True,
        ground_height=0.0,
        source_cfgs=(
            {
                "Continuous": False,
                "Center": (0.0, 0.0, 0.45),
                "Radius": (0.3, 0.3, 0.3),
                "Density": 3.0,
                "Temperature": 6.0,
                "Fuel": 0.0,
                "Velocity": (0.0, 0.0, 0.5),
            },
        ),
        shaping_cfgs=(
            {
                "Enable Buoyancy": True,
                "Buoyancy Lift": 6.0,
                "Enable Vorticity": True,
                "Vorticity": 2.0,
                "Enable Dissipation": False,
            },
        ),
        solver_kwargs={"Use GPU": use_gpu},
    )
    tree.links.new(attach_volume_probes(tree, sim_out.outputs["Geometry"], probe_list, ("density",)), gout.inputs["Geometry"])
    scene.frame_set(1)
    v1 = extract_probe_values(obj, ("density",))["density"]
    z1 = float(np.sum(v1 * probe_arr[:, 2]) / max(float(np.sum(v1)), 1e-8))
    step_frames(scene, 18, 2)
    v18 = extract_probe_values(obj, ("density",))["density"]
    z18 = float(np.sum(v18 * probe_arr[:, 2]) / max(float(np.sum(v18)), 1e-8))
    assert z18 > z1 + 0.45, f"Plume failed to rise via buoyancy: z1={z1:.3f} -> z18={z18:.3f}"

    # Ground blast radial skirt check (downward impulse impinging on solid z=0 floor)
    scene = reset_scene()
    obj2, tree2, _, gout2 = create_geo_object("P03_Skirt")
    ring_pts, ring_arr = make_grid_points((-1.4, -1.4, 0.05), (1.4, 1.4, 0.35), 15, 15, 3)
    _, sim_out2, _, _ = build_modular_pyro_sim(
        tree2,
        size=(3.2, 3.2, 2.4),
        center=(0.0, 0.0, 1.2),
        voxel_size=0.06,
        ground_collision=True,
        ground_height=0.0,
        source_cfgs=(
            {
                "Continuous": True,
                "Center": (0.0, 0.0, 0.25),
                "Radius": (0.28, 0.28, 0.22),
                "Density": 6.0,
                "Temperature": 0.5,
                "Fuel": 0.0,
                "Velocity": (0.0, 0.0, -14.0),
                "Radial Speed": 10.0,
            },
        ),
        shaping_cfgs=(
            {"Enable Buoyancy": False, "Enable Vorticity": False, "Enable Dissipation": False},
        ),
        solver_kwargs={"Use GPU": use_gpu},
    )
    tree2.links.new(attach_volume_probes(tree2, sim_out2.outputs["Geometry"], ring_pts, ("density",)), gout2.inputs["Geometry"])
    step_frames(scene, 16)
    vd = extract_probe_values(obj2, ("density",))["density"]
    r_xy = np.hypot(ring_arr[:, 0], ring_arr[:, 1])
    outer_skirt = vd[(r_xy > 0.55) & (r_xy < 1.3)]
    assert float(outer_skirt.max()) > 0.05, f"Ground blast failed to spread radially: max={outer_skirt.max()}"
    return {"z_rise": z18 - z1, "skirt_max": float(outer_skirt.max())}


def test_p04_combustion_ignition_and_expansion(use_gpu=True):
    def run_comb(temp_val, expansion_rate, frames=10):
        scene = reset_scene()
        obj, tree, _, gout = create_geo_object("P04_Comb")
        probe_list, probe_arr = make_grid_points((-0.9, -0.9, 0.2), (0.9, 0.9, 1.8), 11, 11, 11)
        _, sim_out, _, _ = build_modular_pyro_sim(
            tree,
            size=(2.4, 2.4, 2.4),
            center=(0.0, 0.0, 1.2),
            voxel_size=0.06,
            ground_collision=True,
            source_cfgs=(
                {
                    "Continuous": False,
                    "Center": (0.0, 0.0, 1.0),
                    "Radius": (0.3, 0.3, 0.3),
                    "Density": 0.2,
                    "Temperature": temp_val,
                    "Fuel": 2.0,
                    "Velocity": (0.0, 0.0, 0.0),
                },
            ),
            combustion_cfg={
                "Enable": True,
                "Ignition Temp": 0.8,
                "Burn Rate": 4.0,
                "Heat Emit": 5.0,
                "Smoke Emit": 2.0,
                "Expansion Rate": expansion_rate,
                "Flame Emit": 2.5,
                "Flame Decay": 2.0,
                "Cooling Rate": 0.1,
            },
            shaping_cfgs=(
                {"Enable Buoyancy": False, "Enable Vorticity": False, "Enable Dissipation": False},
            ),
            solver_kwargs={"Use GPU": use_gpu},
        )
        tree.links.new(
            attach_volume_probes(tree, sim_out.outputs["Geometry"], probe_list, ("density", "temperature", "fuel", "flame", "vel")),
            gout.inputs["Geometry"],
        )
        step_frames(scene, frames)
        return extract_probe_values(obj, ("density", "temperature", "fuel", "flame", "vel")), probe_arr

    cold, _ = run_comb(temp_val=0.25, expansion_rate=3.8, frames=10)
    hot, _ = run_comb(temp_val=2.0, expansion_rate=3.8, frames=10)
    assert float(cold["flame"].max()) < 1e-4, f"Cold fuel ignited below Ignition Temp: {cold['flame'].max()}"
    assert float(hot["flame"].max()) > 0.25, f"Hot fuel failed to ignite flame: {hot['flame'].max()}"
    assert float(hot["fuel"].max()) < float(cold["fuel"].max()) * 0.50, "Peak fuel was not consumed during combustion"
    assert float(hot["fuel"].sum()) < float(cold["fuel"].sum()) * 0.75, "Fuel was not consumed during combustion"
    assert float(hot["density"].max()) > float(cold["density"].max()) + 0.3, "Combustion failed to emit smoke"
    spd = np.linalg.norm(hot["vel"], axis=1)
    assert float(spd.max()) > 0.16, f"Thermal expansion failed to drive outward velocity: {spd.max()}"
    return {
        "cold_flame": float(cold["flame"].max()),
        "hot_flame": float(hot["flame"].max()),
        "expansion_max_spd": float(spd.max()),
    }


def test_p05_collider_obstruction_and_sweep(use_gpu=True):
    # Static sphere collider blocking smoke interior
    scene = reset_scene()
    obj, tree, _, gout = create_geo_object("P05_Collider")

    sph = tree.nodes.new("GeometryNodeMeshIcoSphere")
    sph.inputs["Radius"].default_value = 0.45
    sph.inputs["Subdivisions"].default_value = 3
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.inputs["Translation"].default_value = (0.0, 0.0, 1.25)
    tree.links.new(sph.outputs["Mesh"], xf.inputs["Geometry"])

    col = tree.nodes.new("GeometryNodePyroCollider")
    set_inputs(col, Geometry=xf.outputs["Geometry"], **{"Motion Mode": "Static", "Voxel Size": 0.05})

    _, sim_out, _, _ = build_modular_pyro_sim(
        tree,
        size=(2.4, 2.4, 3.0),
        center=(0.0, 0.0, 1.5),
        voxel_size=0.05,
        source_cfgs=(
            {
                "Continuous": True,
                "Center": (0.0, 0.0, 0.45),
                "Radius": (0.35, 0.35, 0.25),
                "Density": 6.0,
                "Temperature": 6.0,
                "Fuel": 0.0,
                "Velocity": (0.0, 0.0, 5.0),
            },
        ),
        shaping_cfgs=(
            {"Enable Buoyancy": True, "Buoyancy Lift": 7.0, "Enable Vorticity": False, "Enable Dissipation": False},
        ),
        collider_bundles=(col.outputs["Collider"],),
        solver_kwargs={"Use GPU": use_gpu},
    )
    in_pts, _ = make_grid_points((-0.22, -0.22, 1.03), (0.22, 0.22, 1.47), 5, 5, 5)
    around_pts, _ = make_grid_points((-0.9, -0.9, 1.15), (0.9, 0.9, 1.75), 9, 9, 5)
    all_pts = in_pts + around_pts
    n_in = len(in_pts)

    tree.links.new(attach_volume_probes(tree, sim_out.outputs["Geometry"], all_pts, ("density",)), gout.inputs["Geometry"])
    step_frames(scene, 22)
    vals = extract_probe_values(obj, ("density",))["density"]
    inside_max = float(vals[:n_in].max())
    around_max = float(vals[n_in:].max())
    assert inside_max < 1e-4, f"Smoke leaked inside solid 3D mesh collider! max={inside_max}"
    assert around_max > 0.25, f"Smoke failed to flow around collider: max={around_max}"

    # Animated sweeping collider pushing resting smoke
    scene = reset_scene()
    obj2, tree2, _, gout2 = create_geo_object("P05_AnimCol")
    cube = tree2.nodes.new("GeometryNodeMeshCube")
    cube.inputs["Size"].default_value = (0.5, 0.5, 0.5)
    scenetime = tree2.nodes.new("GeometryNodeInputSceneTime")
    cmb = tree2.nodes.new("ShaderNodeCombineXYZ")
    math_m = tree2.nodes.new("ShaderNodeMath")
    math_m.operation = "MULTIPLY"
    math_m.inputs[1].default_value = 1.8
    math_add = tree2.nodes.new("ShaderNodeMath")
    math_add.operation = "ADD"
    math_add.inputs[1].default_value = -0.8
    tree2.links.new(scenetime.outputs["Seconds"], math_m.inputs[0])
    tree2.links.new(math_m.outputs["Value"], math_add.inputs[0])
    tree2.links.new(math_add.outputs["Value"], cmb.inputs["X"])
    cmb.inputs["Z"].default_value = 0.8
    xf2 = tree2.nodes.new("GeometryNodeTransform")
    tree2.links.new(cube.outputs["Mesh"], xf2.inputs["Geometry"])
    tree2.links.new(cmb.outputs["Vector"], xf2.inputs["Translation"])

    sim_in2, sim_out2 = create_sim_zone(tree2)
    sim_out2.state_items.new("BUNDLE", "World")
    sim_out2.state_items.new("GEOMETRY", "PrevCol")
    tree2.links.new(xf2.outputs["Geometry"], sim_in2.inputs["PrevCol"])
    tree2.links.new(xf2.outputs["Geometry"], sim_out2.inputs["PrevCol"])

    dom2 = tree2.nodes.new("GeometryNodePyroDomain")
    set_inputs(dom2, Size=(2.6, 1.8, 1.8), Center=(0.0, 0.0, 0.9), **{"Voxel Size": 0.06})
    src2 = tree2.nodes.new("GeometryNodePyroSource")
    set_inputs(src2, Continuous=False, Center=(0.0, 0.0, 0.8), Radius=(0.45, 0.45, 0.45), Density=4.0, Temperature=0.0, Fuel=0.0, Velocity=(0.0, 0.0, 0.0))
    sh2 = tree2.nodes.new("GeometryNodePyroShaping")
    set_inputs(sh2, **{"Enable Buoyancy": False, "Enable Vorticity": False, "Enable Dissipation": False})
    col2 = tree2.nodes.new("GeometryNodePyroCollider")
    set_inputs(col2, Geometry=xf2.outputs["Geometry"], **{"Previous Geometry": sim_in2.outputs["PrevCol"], "Motion Mode": "Animated", "Voxel Size": 0.06})
    jb2 = tree2.nodes.new("NodeJoinBundle")
    tree2.links.new(dom2.outputs["Domain"], jb2.inputs["Bundle"])
    tree2.links.new(src2.outputs["Source"], jb2.inputs["Bundle"])
    tree2.links.new(sh2.outputs["Shaping"], jb2.inputs["Bundle"])
    tree2.links.new(col2.outputs["Collider"], jb2.inputs["Bundle"])
    slv2 = tree2.nodes.new("GeometryNodePyroSolver")
    set_inputs(slv2, **{"Use GPU": use_gpu})
    tree2.links.new(jb2.outputs["Bundle"], slv2.inputs["World"])
    tree2.links.new(sim_in2.outputs["Geometry"], slv2.inputs["Volume"])
    tree2.links.new(sim_in2.outputs["Delta Time"], slv2.inputs["Delta Time"])
    tree2.links.new(slv2.outputs["World"], sim_out2.inputs["World"])
    tree2.links.new(slv2.outputs["Volume"], sim_out2.inputs["Geometry"])

    sweep_pts, _ = make_grid_points((-0.2, -0.35, 0.65), (0.8, 0.35, 0.95), 7, 5, 3)
    tree2.links.new(attach_volume_probes(tree2, sim_out2.outputs["Geometry"], sweep_pts, ("vel",)), gout2.inputs["Geometry"])
    step_frames(scene, 14)
    vel2 = extract_probe_values(obj2, ("vel",))["vel"]
    max_vx = float(vel2[:, 0].max())
    assert max_vx > 0.35, f"Animated collider failed to impart +X velocity impulse: max_vx={max_vx}"
    return {"inside_max": inside_max, "around_max": around_max, "anim_max_vx": max_vx}


def test_p06_flip_collider_interop(use_gpu=True):
    scene = reset_scene()
    obj, tree, _, gout = create_geo_object("P06_FlipCol")
    sph = tree.nodes.new("GeometryNodeMeshIcoSphere")
    sph.inputs["Radius"].default_value = 0.45
    sph.inputs["Subdivisions"].default_value = 3
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.inputs["Translation"].default_value = (0.0, 0.0, 1.25)
    tree.links.new(sph.outputs["Mesh"], xf.inputs["Geometry"])

    flip_col = tree.nodes.new("GeometryNodeFlipCollide")
    set_inputs(flip_col, Geometry=xf.outputs["Geometry"], **{"Motion Mode": "Static"})

    _, sim_out, _, _ = build_modular_pyro_sim(
        tree,
        size=(2.4, 2.4, 2.8),
        center=(0.0, 0.0, 1.4),
        voxel_size=0.05,
        source_cfgs=(
            {
                "Continuous": True,
                "Center": (0.0, 0.0, 0.45),
                "Radius": (0.35, 0.35, 0.25),
                "Density": 6.0,
                "Temperature": 6.0,
                "Fuel": 0.0,
                "Velocity": (0.0, 0.0, 5.0),
            },
        ),
        shaping_cfgs=(
            {"Enable Buoyancy": True, "Buoyancy Lift": 7.0, "Enable Vorticity": False, "Enable Dissipation": False},
        ),
        collider_bundles=(flip_col.outputs["Collider"],),
        solver_kwargs={"Use GPU": use_gpu},
    )
    in_pts, _ = make_grid_points((-0.2, -0.2, 1.05), (0.2, 0.2, 1.45), 5, 5, 5)
    out_pts, _ = make_grid_points((-0.85, -0.85, 1.2), (0.85, 0.85, 1.7), 7, 7, 3)
    tree.links.new(attach_volume_probes(tree, sim_out.outputs["Geometry"], in_pts + out_pts, ("density",)), gout.inputs["Geometry"])
    step_frames(scene, 28)
    vals = extract_probe_values(obj, ("density",))["density"]
    in_max = float(vals[: len(in_pts)].max())
    out_max = float(vals[len(in_pts) :].max())
    assert in_max < 1e-4, f"FlipCollider leaked smoke inside obstacle: {in_max}"
    assert out_max > 0.2, f"Smoke blocked globally instead of around FlipCollider: {out_max}"
    return {"flip_col_inside_max": in_max, "around_max": out_max}


def test_p07_geometry_sources_and_maccormack(use_gpu=True):
    # Test Mesh, PointCloud, and Volume emitters
    res = {}
    for kind in ("MESH", "POINTS", "VOLUME"):
        scene = reset_scene()
        obj, tree, _, gout = create_geo_object(f"P07_{kind}")
        sph = tree.nodes.new("GeometryNodeMeshIcoSphere")
        sph.inputs["Radius"].default_value = 0.35
        sph.inputs["Subdivisions"].default_value = 2
        xf = tree.nodes.new("GeometryNodeTransform")
        xf.inputs["Translation"].default_value = (0.0, 0.0, 0.7)
        tree.links.new(sph.outputs["Mesh"], xf.inputs["Geometry"])
        src_geo = xf.outputs["Geometry"]
        if kind == "POINTS":
            m2p = tree.nodes.new("GeometryNodeMeshToPoints")
            m2p.mode = "VERTICES"
            tree.links.new(src_geo, m2p.inputs["Mesh"])
            src_geo = m2p.outputs["Points"]
        elif kind == "VOLUME":
            m2v = tree.nodes.new("GeometryNodeMeshToVolume")
            m2v.inputs["Resolution Mode"].default_value = "Size"
            m2v.inputs["Voxel Size"].default_value = 0.06
            m2v.inputs["Density"].default_value = 2.5
            tree.links.new(src_geo, m2v.inputs["Mesh"])
            src_geo = m2v.outputs["Volume"]

        _, sim_out, _, _ = build_modular_pyro_sim(
            tree,
            size=(2.0, 2.0, 2.4),
            center=(0.0, 0.0, 1.2),
            voxel_size=0.06,
            source_cfgs=(
                {
                    "Geometry": src_geo,
                    "Continuous": True,
                    "Density": 3.0,
                    "Temperature": 3.0,
                    "Fuel": 0.5,
                    "Velocity": (0.0, 0.0, 0.5),
                },
            ),
            shaping_cfgs=({"Enable Dissipation": False},),
            solver_kwargs={"Use GPU": use_gpu},
        )
        pts, _ = make_grid_points((-0.6, -0.6, 0.3), (0.6, 0.6, 1.5), 7, 7, 7)
        tree.links.new(attach_volume_probes(tree, sim_out.outputs["Geometry"], pts, ("density", "temperature")), gout.inputs["Geometry"])
        step_frames(scene, 6)
        v = extract_probe_values(obj, ("density", "temperature"))
        dmax = float(v["density"].max())
        assert dmax > 0.1, f"{kind} source failed to emit density: {dmax}"
        res[kind] = round(dmax, 4)

    # Compare MacCormack vs Semi-Lagrangian sharpness on pure translation
    def adv_peak(method):
        scene = reset_scene()
        obj, tree, _, gout = create_geo_object(f"P07_{method}")
        _, sim_out, _, _ = build_modular_pyro_sim(
            tree,
            size=(4.0, 1.6, 1.6),
            center=(0.0, 0.0, 0.8),
            voxel_size=0.06,
            ground_collision=False,
            source_cfgs=(
                {
                    "Continuous": False,
                    "Center": (-1.0, 0.0, 0.8),
                    "Radius": (0.28, 0.28, 0.28),
                    "Density": 5.0,
                    "Temperature": 0.0,
                    "Fuel": 0.0,
                    "Velocity": (2.5, 0.0, 0.0),
                    "Falloff": 0.25,
                },
                {
                    "Shape": "Box",
                    "Continuous": True,
                    "Emission Mode": "Set",
                    "Center": (0.0, 0.0, 0.8),
                    "Radius": (2.2, 0.9, 0.9),
                    "Density": 0.0,
                    "Temperature": 0.0,
                    "Fuel": 0.0,
                    "Velocity": (2.5, 0.0, 0.0),
                    "Falloff": 0.01,
                },
            ),
            shaping_cfgs=({"Enable Buoyancy": False, "Enable Vorticity": False, "Enable Dissipation": False},),
            solver_kwargs={"Use GPU": use_gpu, "Advection": method, "Do Project": False},
        )
        # Box overwrite sets density=0, so instead pass background vel via non-density puff?
        return obj

    # Cleaner translation comparison with continuous background + single puff using Set/Max or initial puff + velocity field
    def run_mc_vs_sl(method):
        scene = reset_scene()
        obj, tree, _, gout = create_geo_object(f"P07_Adv_{method}")
        _, sim_out, _, _ = build_modular_pyro_sim(
            tree,
            size=(3.6, 1.6, 1.6),
            center=(0.0, 0.0, 0.8),
            voxel_size=0.06,
            ground_collision=False,
            source_cfgs=(
                {
                    "Continuous": False,
                    "Center": (-0.6, 0.0, 0.8),
                    "Radius": (0.25, 0.25, 0.25),
                    "Density": 6.0,
                    "Temperature": 0.0,
                    "Fuel": 0.0,
                    "Velocity": (2.2, 0.0, 0.0),
                    "Falloff": 0.2,
                },
            ),
            shaping_cfgs=({"Enable Buoyancy": False, "Enable Vorticity": False, "Enable Dissipation": False},),
            solver_kwargs={"Use GPU": use_gpu, "Advection": method, "Do Project": True},
        )
        pts, _ = make_grid_points((-1.0, -0.4, 0.4), (1.4, 0.4, 1.2), 21, 7, 7)
        tree.links.new(attach_volume_probes(tree, sim_out.outputs["Geometry"], pts, ("density",)), gout.inputs["Geometry"])
        step_frames(scene, 12)
        return float(extract_probe_values(obj, ("density",))["density"].max())

    mc_peak = run_mc_vs_sl("MacCormack")
    sl_peak = run_mc_vs_sl("Semi-Lagrangian")
    assert mc_peak >= sl_peak * 0.99, f"MacCormack peak {mc_peak:.4f} < Semi-Lagrangian {sl_peak:.4f}"
    res["mc_peak"] = round(mc_peak, 4)
    res["sl_peak"] = round(sl_peak, 4)
    return res


def test_p08_512_cubed_sparse_vram_benchmark(use_gpu=True):
    if not use_gpu:
        return {"skipped_on_cpu": True}
    # 5.12m cube / 0.01m voxel size == 512 x 512 x 512 virtual resolution!
    code = """
import time, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
scene.frame_set(1)
mesh = bpy.data.meshes.new("M512")
obj = bpy.data.objects.new("O512", mesh)
bpy.context.collection.objects.link(obj)
tree = bpy.data.node_groups.new("T512", "GeometryNodeTree")
tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
obj.modifiers.new("GN", "NODES").node_group = tree
g_out = tree.nodes.new("NodeGroupOutput")
dom = tree.nodes.new("GeometryNodePyroDomain")
dom.inputs["Size"].default_value = (5.12, 5.12, 5.12)
dom.inputs["Center"].default_value = (0.0, 0.0, 2.56)
dom.inputs["Voxel Size"].default_value = 0.01
src = tree.nodes.new("GeometryNodePyroSource")
src.inputs["Center"].default_value = (0.0, 0.0, 0.35)
src.inputs["Radius"].default_value = (0.20, 0.20, 0.20)
src.inputs["Density"].default_value = 4.0
src.inputs["Temperature"].default_value = 5.0
src.inputs["Fuel"].default_value = 2.0
src.inputs["Velocity"].default_value = (0.0, 0.0, 1.5)
comb = tree.nodes.new("GeometryNodePyroCombustion")
shap = tree.nodes.new("GeometryNodePyroShaping")
jb = tree.nodes.new("NodeJoinBundle")
tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
tree.links.new(comb.outputs["Combustion"], jb.inputs["Bundle"])
tree.links.new(shap.outputs["Shaping"], jb.inputs["Bundle"])
si = tree.nodes.new("GeometryNodeSimulationInput")
so = tree.nodes.new("GeometryNodeSimulationOutput")
si.pair_with_output(so)
so.state_items.new("BUNDLE", "World")
tree.links.new(jb.outputs["Bundle"], si.inputs["World"])
slv = tree.nodes.new("GeometryNodePyroSolver")
slv.inputs["Use GPU"].default_value = True
slv.inputs["Use Multigrid"].default_value = True
slv.inputs["Export Velocity"].default_value = False
tree.links.new(si.outputs["World"], slv.inputs["World"])
tree.links.new(si.outputs["Geometry"], slv.inputs["Volume"])
tree.links.new(si.outputs["Delta Time"], slv.inputs["Delta Time"])
tree.links.new(slv.outputs["World"], so.inputs["World"])
tree.links.new(slv.outputs["Volume"], so.inputs["Geometry"])
tree.links.new(so.outputs["Geometry"], g_out.inputs["Geometry"])
for f in range(1, 7):
    scene.frame_set(f)
"""
    rows, _, _ = run_profiled_subproc(code)
    assert len(rows) >= 6, rows
    active = rows[1:]
    assert all(r["grid"] == "512x512x512" for r in active), active
    assert all(r["gpu"] == 1 and r["gpu_fallback"] == 0 for r in active), active
    peak_vram_mb = max(r["vram_mb"] for r in active)
    assert peak_vram_mb < 3000.0, f"512^3 exceeded safe RTX 4050 VRAM budget: {peak_vram_mb:.1f} MB"
    last = active[-1]
    assert last["pres_res"] <= 1.5e-4, f"512^3 pressure residual too high: {last}"
    assert last["max_d"] > 0.1, f"512^3 failed to emit density: {last}"
    avg_ms = sum(r["total_ms"] for r in active) / len(active)
    return {
        "grid": last["grid"],
        "active_tiles": last["tiles"],
        "active_voxels": last["voxels"],
        "occupancy_pct": round(100.0 * last["voxels"] / (512.0 ** 3), 3),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "avg_ms_per_frame": round(avg_ms, 2),
        "last_pres_iters": last["pres_iters"],
        "last_pres_res": last["pres_res"],
    }


def test_p09_rewind_determinism_and_worldless_zone(use_gpu=True):
    # 1. Rewind determinism on standard World state zone
    scene = reset_scene()
    obj, tree, _, gout = create_geo_object("P09_Rewind")
    _, sim_out, _, _ = build_modular_pyro_sim(
        tree,
        size=(2.0, 2.0, 2.8),
        center=(0.0, 0.0, 1.4),
        voxel_size=0.06,
        source_cfgs=(
            {
                "Continuous": True,
                "Center": (0.0, 0.0, 0.5),
                "Radius": (0.3, 0.3, 0.3),
                "Density": 3.0,
                "Temperature": 4.0,
                "Fuel": 1.5,
                "Velocity": (0.0, 0.0, 0.8),
                "Noise Amount": 0.3,
            },
        ),
        combustion_cfg={"Enable": True},
        shaping_cfgs=({"Enable Buoyancy": True, "Enable Turbulence": True, "Turbulence Strength": 0.8},),
        solver_kwargs={"Use GPU": use_gpu},
    )
    pts, _ = make_grid_points((-0.6, -0.6, 0.2), (0.6, 0.6, 1.8), 7, 7, 9)
    tree.links.new(attach_volume_probes(tree, sim_out.outputs["Geometry"], pts, ("density", "temperature")), gout.inputs["Geometry"])

    step_frames(scene, 8)
    d8_a = extract_probe_values(obj, ("density", "temperature"))

    scene.frame_set(1)
    bpy.context.view_layer.update()
    step_frames(scene, 8, 2)
    d8_b = extract_probe_values(obj, ("density", "temperature"))
    diff = float(max(np.max(np.abs(d8_a["density"] - d8_b["density"])), np.max(np.abs(d8_a["temperature"] - d8_b["temperature"]))))
    assert diff < 1e-4, f"Rewind determinism mismatch: {diff}"

    # 2. World-less Simulation Zone (only Geometry state item, relies on bikini_pyro_sim OpenVDB metadata)
    scene = reset_scene()
    obj2, tree2, _, gout2 = create_geo_object("P09_NoWorldState")
    _, sim_out2, _, _ = build_modular_pyro_sim(
        tree2,
        size=(2.0, 2.0, 2.6),
        center=(0.0, 0.0, 1.3),
        voxel_size=0.06,
        source_cfgs=(
            {
                "Continuous": False,
                "Center": (0.0, 0.0, 0.6),
                "Radius": (0.3, 0.3, 0.3),
                "Density": 4.0,
                "Temperature": 3.0,
                "Fuel": 0.0,
                "Velocity": (0.0, 0.0, 0.5),
            },
        ),
        shaping_cfgs=({"Enable Dissipation": False},),
        solver_kwargs={"Use GPU": use_gpu},
        carry_world_state=False,
    )
    tree2.links.new(attach_volume_probes(tree2, sim_out2.outputs["Geometry"], pts, ("density",)), gout2.inputs["Geometry"])
    step_frames(scene, 6)
    mass_f6 = float(extract_probe_values(obj2, ("density",))["density"].sum())
    assert mass_f6 > 1.0, f"World-less zone failed to retain initial one-shot source: {mass_f6}"
    return {"rewind_diff": diff, "worldless_f6_mass": mass_f6}


def test_p10_cpu_vs_gpu_parity():
    def run_backend(use_gpu):
        code = f"""
import bpy, numpy as np
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
scene.frame_set(1)
pm = bpy.data.meshes.new("P")
xs = np.linspace(-0.7, 0.7, 7, dtype=np.float32)
ys = np.linspace(-0.7, 0.7, 7, dtype=np.float32)
zs = np.linspace(0.2, 2.0, 9, dtype=np.float32)
X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
pts_arr = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
pm.from_pydata([tuple(map(float, p)) for p in pts_arr], [], [])
po = bpy.data.objects.new("PO", pm)
bpy.context.collection.objects.link(po)

mesh = bpy.data.meshes.new("M")
obj = bpy.data.objects.new("O", mesh)
bpy.context.collection.objects.link(obj)
tree = bpy.data.node_groups.new("T", "GeometryNodeTree")
tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
obj.modifiers.new("GN", "NODES").node_group = tree
g_out = tree.nodes.new("NodeGroupOutput")

sph = tree.nodes.new("GeometryNodeMeshIcoSphere")
sph.inputs["Radius"].default_value = 0.32
sph.inputs["Subdivisions"].default_value = 2
xf = tree.nodes.new("GeometryNodeTransform")
xf.inputs["Translation"].default_value = (0.0, 0.0, 1.3)
tree.links.new(sph.outputs["Mesh"], xf.inputs["Geometry"])
col = tree.nodes.new("GeometryNodePyroCollider")
col.inputs["Voxel Size"].default_value = 0.06
tree.links.new(xf.outputs["Geometry"], col.inputs["Geometry"])

dom = tree.nodes.new("GeometryNodePyroDomain")
dom.inputs["Size"].default_value = (2.2, 2.2, 2.8)
dom.inputs["Center"].default_value = (0.0, 0.0, 1.4)
dom.inputs["Voxel Size"].default_value = 0.06
src = tree.nodes.new("GeometryNodePyroSource")
src.inputs["Center"].default_value = (0.0, 0.0, 0.5)
src.inputs["Radius"].default_value = (0.3, 0.3, 0.3)
src.inputs["Density"].default_value = 3.0
src.inputs["Temperature"].default_value = 4.0
src.inputs["Fuel"].default_value = 1.5
src.inputs["Noise Amount"].default_value = 0.0
comb = tree.nodes.new("GeometryNodePyroCombustion")
shap = tree.nodes.new("GeometryNodePyroShaping")
shap.inputs["Turbulence Strength"].default_value = 0.0
shap.inputs["Disturbance Strength"].default_value = 0.0

jb = tree.nodes.new("NodeJoinBundle")
tree.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
tree.links.new(src.outputs["Source"], jb.inputs["Bundle"])
tree.links.new(comb.outputs["Combustion"], jb.inputs["Bundle"])
tree.links.new(shap.outputs["Shaping"], jb.inputs["Bundle"])
tree.links.new(col.outputs["Collider"], jb.inputs["Bundle"])
si = tree.nodes.new("GeometryNodeSimulationInput")
so = tree.nodes.new("GeometryNodeSimulationOutput")
si.pair_with_output(so)
so.state_items.new("BUNDLE", "World")
tree.links.new(jb.outputs["Bundle"], si.inputs["World"])
slv = tree.nodes.new("GeometryNodePyroSolver")
slv.inputs["Use GPU"].default_value = {repr(use_gpu)}
tree.links.new(si.outputs["World"], slv.inputs["World"])
tree.links.new(si.outputs["Geometry"], slv.inputs["Volume"])
tree.links.new(si.outputs["Delta Time"], slv.inputs["Delta Time"])
tree.links.new(slv.outputs["World"], so.inputs["World"])
tree.links.new(slv.outputs["Volume"], so.inputs["Geometry"])

oi = tree.nodes.new("GeometryNodeObjectInfo")
oi.inputs["Object"].default_value = po
cur = oi.outputs["Geometry"]
for gname in ("density", "temperature"):
    gg = tree.nodes.new("GeometryNodeGetNamedGrid")
    gg.data_type = "FLOAT"
    gg.inputs["Name"].default_value = gname
    gg.inputs["Remove"].default_value = False
    tree.links.new(so.outputs["Geometry"], gg.inputs["Volume"])
    sg = tree.nodes.new("GeometryNodeSampleGrid")
    sg.data_type = "FLOAT"
    tree.links.new(gg.outputs["Grid"], sg.inputs["Grid"])
    sa = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    sa.data_type = "FLOAT"
    sa.domain = "POINT"
    sa.inputs["Name"].default_value = gname
    tree.links.new(cur, sa.inputs["Geometry"])
    tree.links.new(sg.outputs["Value"], sa.inputs["Value"])
    cur = sa.outputs["Geometry"]
tree.links.new(cur, g_out.inputs["Geometry"])

for f in range(1, 13):
    scene.frame_set(f)
dg = bpy.context.evaluated_depsgraph_get()
em = obj.evaluated_get(dg).to_mesh()
n = len(em.vertices)
d = np.empty(n, dtype=np.float32)
t = np.empty(n, dtype=np.float32)
em.attributes["density"].data.foreach_get("value", d)
em.attributes["temperature"].data.foreach_get("value", t)
com_z = float(np.sum(d * pts_arr[:, 2]) / max(float(np.sum(d)), 1e-8))
print(f"PARITY_RESULT mass={{float(d.sum()):.6f}} max_d={{float(d.max()):.6f}} max_t={{float(t.max()):.6f}} com_z={{com_z:.6f}}")
"""
        rows, stdout, _ = run_profiled_subproc(code)
        m = re.search(r"PARITY_RESULT mass=([\d.eE+-]+) max_d=([\d.eE+-]+) max_t=([\d.eE+-]+) com_z=([\d.eE+-]+)", stdout)
        assert m is not None, stdout
        return rows, {
            "mass": float(m.group(1)),
            "max_d": float(m.group(2)),
            "max_t": float(m.group(3)),
            "com_z": float(m.group(4)),
        }

    rows_cpu, cpu_res = run_backend(False)
    rows_gpu, gpu_res = run_backend(True)
    assert all(r["gpu_fallback"] == 0 and r["gpu"] == 1 for r in rows_gpu[1:]), rows_gpu
    assert cpu_res["mass"] > 1.0 and gpu_res["mass"] > 1.0, (
        f"P10 empty/diverged simulation: cpu={cpu_res}, gpu={gpu_res}"
    )
    mass_rel = abs(cpu_res["mass"] - gpu_res["mass"]) / max(cpu_res["mass"], 1e-6)
    maxd_rel = abs(cpu_res["max_d"] - gpu_res["max_d"]) / max(cpu_res["max_d"], 1e-6)
    comz_diff = abs(cpu_res["com_z"] - gpu_res["com_z"])
    assert mass_rel < 0.05, f"CPU vs GPU smoke mass diverged: {mass_rel*100:.2f}% ({cpu_res} vs {gpu_res})"
    assert maxd_rel < 0.05, f"CPU vs GPU peak density diverged: {maxd_rel*100:.2f}%"
    assert comz_diff < 0.06, f"CPU vs GPU Z centroid diverged: {comz_diff:.4f}m"
    return {"cpu": cpu_res, "gpu": gpu_res, "mass_rel": round(mass_rel, 5), "comz_diff": round(comz_diff, 5)}


def test_p11_gte_40_frame_and_gn_volume_bridge(use_gpu=True):
    # Part A: 40-frame GTE Pyro Simulation Zone fireball + Pyro Light via shared sparse backend
    reset_scene()
    scene = bpy.context.scene
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        area = max(window.screen.areas, key=lambda a: a.width * a.height)
        area.type = "NODE_EDITOR"
        area.spaces.active.tree_type = "ImageNodeTree"

        tree = bpy.data.node_groups.new("P11_GTE_Fireball", "ImageNodeTree")
        tree.image_resolution = (96, 96)
        zin = tree.nodes.new("ImageNodePyroSimInput")
        zout = tree.nodes.new("ImageNodePyroSimOutput")
        assert zin.pair_with_output(zout)
        zout.inputs["Voxel Resolution"].default_value = 64
        zout.inputs["Iterations"].default_value = 2

        emit = tree.nodes.new("ImageNodePyroEmit")
        emit.inputs["Center"].default_value = (0.5, 0.22, 0.5)
        emit.inputs["Radius"].default_value = (0.14, 0.14, 0.14)
        emit.inputs["Density Scale"].default_value = 12.0
        emit.inputs["Temperature Scale"].default_value = 10.0
        emit.inputs["Fuel Scale"].default_value = 3.0
        comb = tree.nodes.new("ImageNodePyroCombustion")
        buoy = tree.nodes.new("ImageNodePyroBuoyancy")
        turb = tree.nodes.new("ImageNodePyroTurbulence")
        dist = tree.nodes.new("ImageNodePyroDisturbance")
        diss = tree.nodes.new("ImageNodePyroDissipate")
        light = tree.nodes.new("ImageNodePyroLight")
        light.inputs["Steps"].default_value = 48
        out = tree.nodes.new("ImageNodeFileOutput")
        out.inputs["Name"].default_value = "P11_GTE_Fireball_Img"

        tree.links.new(zin.outputs["Volume"], emit.inputs["Volume"])
        tree.links.new(emit.outputs["Volume"], comb.inputs["Volume"])
        tree.links.new(comb.outputs["Volume"], buoy.inputs["Volume"])
        tree.links.new(buoy.outputs["Volume"], turb.inputs["Volume"])
        tree.links.new(turb.outputs["Volume"], dist.inputs["Volume"])
        tree.links.new(dist.outputs["Volume"], diss.inputs["Volume"])
        tree.links.new(diss.outputs["Volume"], zout.inputs["Volume"])
        tree.links.new(zout.outputs["Volume"], light.inputs["Volume"])
        tree.links.new(light.outputs["Color"], out.inputs["Image"])

        area.spaces.active.selected_node_group = tree
        assert tree.evaluate() == (True, True)
        for f in range(2, 41):
            scene.frame_set(f)

        img = bpy.data.images["P11_GTE_Fireball_Img"]
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        buf = buf.reshape((h, w, 4))
        assert_finite(buf, "P11 GTE 40f image")
        assert float(buf[..., 3].max()) > 0.2 and float(buf[..., :3].max()) > 0.1

        # Part B: End-to-end GN Pyro -> ImageNodePyroFromVolume -> ImageNodePyroLight
        reset_scene()
        scene = bpy.context.scene
        obj, gtree, _, gout = create_geo_object("P11_GN_BridgeSrc")
        _, sim_out, _, _ = build_modular_pyro_sim(
            gtree,
            size=(2.4, 2.4, 3.2),
            center=(0.0, 0.0, 1.6),
            voxel_size=0.05,
            source_cfgs=(
                {
                    "Continuous": True,
                    "Center": (0.0, 0.0, 0.6),
                    "Radius": (0.35, 0.35, 0.35),
                    "Density": 5.0,
                    "Temperature": 5.0,
                    "Fuel": 2.0,
                    "Velocity": (0.0, 0.0, 1.0),
                },
            ),
            combustion_cfg={"Enable": True},
            shaping_cfgs=({"Enable Buoyancy": True, "Enable Turbulence": True, "Turbulence Strength": 1.0},),
            solver_kwargs={"Use GPU": use_gpu},
        )
        gtree.links.new(sim_out.outputs["Geometry"], gout.inputs["Geometry"])
        step_frames(scene, 10)

        itree = bpy.data.node_groups.new("P11_BridgeTree", "ImageNodeTree")
        itree.image_resolution = (192, 192)
        fv = itree.nodes.new("ImageNodePyroFromVolume")
        fv.inputs["Object"].default_value = obj
        fv.inputs["Max Resolution"].default_value = 160
        blight = itree.nodes.new("ImageNodePyroLight")
        blight.inputs["Steps"].default_value = 64
        blight.inputs["Camera Distance"].default_value = 1.9
        bout = itree.nodes.new("ImageNodeFileOutput")
        bout.inputs["Name"].default_value = "P11_Bridge_Img"
        itree.links.new(fv.outputs["Volume"], blight.inputs["Volume"])
        itree.links.new(blight.outputs["Color"], bout.inputs["Image"])

        area2 = max(bpy.context.window_manager.windows[0].screen.areas, key=lambda a: a.width * a.height)
        area2.type = "NODE_EDITOR"
        area2.spaces.active.tree_type = "ImageNodeTree"
        area2.spaces.active.selected_node_group = itree
        assert itree.evaluate() == (True, True)
        bimg = bpy.data.images["P11_Bridge_Img"]
        bw, bh = bimg.size
        bbuf = np.empty(bw * bh * 4, dtype=np.float32)
        bimg.pixels.foreach_get(bbuf)
        bbuf = bbuf.reshape((bh, bw, 4))
        assert_finite(bbuf, "P11 GN->GTE Bridge")
        assert float(bbuf[..., 3].max()) > 0.25 and float(bbuf[..., :3].max()) > 0.1
        return {
            "gte_40f_alpha": float(buf[..., 3].max()),
            "gte_40f_rgb": float(buf[..., :3].max()),
            "bridge_alpha": float(bbuf[..., 3].max()),
            "bridge_rgb": float(bbuf[..., :3].max()),
        }


def test_p12_volume_sdf_collider_empty_mesh_and_multicollider(use_gpu=True):
    # Part A: Volume SDF collider (MeshToSDFGrid -> StoreNamedGrid("collision") -> PyroCollider)
    def run_sdf_col(enable_col):
        reset_scene()
        scene = bpy.context.scene
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0.0, 0.0, 1.3))
        col_obj = bpy.context.active_object

        obj, tree, _, gout = create_geo_object("P12_SDF_Col")
        col_bundles = ()
        if enable_col:
            oi = tree.nodes.new("GeometryNodeObjectInfo")
            oi.inputs["Object"].default_value = col_obj
            oi.transform_space = "RELATIVE"
            msdf = tree.nodes.new("GeometryNodeMeshToSDFGrid")
            msdf.inputs["Voxel Size"].default_value = 0.04
            tree.links.new(oi.outputs["Geometry"], msdf.inputs["Mesh"])
            sng = tree.nodes.new("GeometryNodeStoreNamedGrid")
            sng.data_type = "FLOAT"
            sng.inputs["Name"].default_value = "collision"
            tree.links.new(msdf.outputs["SDF Grid"], sng.inputs["Grid"])
            pc = tree.nodes.new("GeometryNodePyroCollider")
            pc.inputs["Solid Offset"].default_value = 0.02
            tree.links.new(sng.outputs["Volume"], pc.inputs["Geometry"])
            col_bundles = (pc.outputs["Collider"],)

        _, sim_out, _, _ = build_modular_pyro_sim(
            tree,
            size=(1.6, 1.6, 2.4),
            center=(0.0, 0.0, 1.2),
            voxel_size=0.05,
            source_cfgs=(
                {
                    "Center": (0.0, 0.0, 0.5),
                    "Radius": (0.28, 0.28, 0.28),
                    "Density": 4.0,
                    "Temperature": 6.0,
                    "Velocity": (0.0, 0.0, 2.0),
                },
            ),
            shaping_cfgs=({"Enable Buoyancy": True},),
            collider_bundles=col_bundles,
            solver_kwargs={"Use GPU": use_gpu},
        )
        in_pts = [(0.0, 0.0, 1.3), (0.08, 0.0, 1.3), (0.0, 0.08, 1.3), (0.0, 0.0, 1.2), (0.0, 0.0, 1.4)]
        out_pts = [
            (0.45, 0.0, 1.15), (-0.45, 0.0, 1.15), (0.0, 0.45, 1.15), (0.0, -0.45, 1.15),
            (0.45, 0.0, 1.3), (-0.45, 0.0, 1.3), (0.0, 0.45, 1.3), (0.0, -0.45, 1.3),
        ]
        probes = attach_volume_probes(tree, sim_out.outputs["Geometry"], in_pts + out_pts, ("density",))
        tree.links.new(probes, gout.inputs["Geometry"])
        step_frames(scene, 24)
        d = extract_probe_values(obj, ("density",))["density"]
        return float(d[:len(in_pts)].max()), float(d[len(in_pts):].max())

    no_col_in, no_col_out = run_sdf_col(False)
    sdf_col_in, sdf_col_out = run_sdf_col(True)
    assert no_col_in > 0.5, f"P12 baseline plume did not reach sphere interior: {no_col_in}"
    assert sdf_col_in < 1e-4, f"P12 Volume SDF collider leaked density inside sphere: {sdf_col_in}"
    assert sdf_col_out > 0.05 and sdf_col_out > no_col_out * 2.0, (
        f"P12 Volume SDF collider failed to deflect exterior plume: sdf={sdf_col_out}, no_col={no_col_out}"
    )

    # Part B: Empty 0-vert mesh passed into Pyro Source (Shape="Auto") falls back to Sphere
    reset_scene()
    scene = bpy.context.scene
    obj_empty, tree_empty, g_in_empty, g_out_empty = create_geo_object("P12_EmptyAutoSrc")
    dom = tree_empty.nodes.new("GeometryNodePyroDomain")
    dom.inputs["Size"].default_value = (1.5, 1.5, 1.5)
    dom.inputs["Center"].default_value = (0.0, 0.0, 0.75)
    dom.inputs["Voxel Size"].default_value = 0.06
    src = tree_empty.nodes.new("GeometryNodePyroSource")
    src.inputs["Center"].default_value = (0.0, 0.0, 0.6)
    src.inputs["Radius"].default_value = (0.25, 0.25, 0.25)
    src.inputs["Density"].default_value = 2.0
    tree_empty.links.new(g_in_empty.outputs["Geometry"], src.inputs["Geometry"])
    jb = tree_empty.nodes.new("NodeJoinBundle")
    tree_empty.links.new(dom.outputs["Domain"], jb.inputs["Bundle"])
    tree_empty.links.new(src.outputs["Source"], jb.inputs["Bundle"])
    si, so = create_sim_zone(tree_empty)
    so.state_items.new("BUNDLE", "World")
    tree_empty.links.new(jb.outputs["Bundle"], si.inputs["World"])
    slv = tree_empty.nodes.new("GeometryNodePyroSolver")
    slv.inputs["Use GPU"].default_value = use_gpu
    tree_empty.links.new(si.outputs["World"], slv.inputs["World"])
    tree_empty.links.new(si.outputs["Geometry"], slv.inputs["Volume"])
    tree_empty.links.new(si.outputs["Delta Time"], slv.inputs["Delta Time"])
    tree_empty.links.new(slv.outputs["World"], so.inputs["World"])
    tree_empty.links.new(slv.outputs["Volume"], so.inputs["Geometry"])
    p_empty = attach_volume_probes(tree_empty, so.outputs["Geometry"], [(0.0, 0.0, 0.6)], ("density",))
    tree_empty.links.new(p_empty, g_out_empty.inputs["Geometry"])
    step_frames(scene, 2)
    empty_auto_d = float(extract_probe_values(obj_empty, ("density",))["density"][0])
    assert empty_auto_d > 0.05, f"P12 empty 0-vert mesh Auto source emitted no density: {empty_auto_d}"

    # Part C: Multi-collider overlapping stationary + moving collider order independence & zero svel clobbering
    def run_multi_col(reverse_order):
        reset_scene()
        scene = bpy.context.scene
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(-0.15, 0.0, 1.0))
        col_a = bpy.context.active_object
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.35, location=(0.15, 0.0, 1.0))
        col_b = bpy.context.active_object
        col_b.location = (0.15, 0.0, 1.0)
        col_b.keyframe_insert(data_path="location", frame=1)
        col_b.location = (0.45, 0.0, 1.0)
        col_b.keyframe_insert(data_path="location", frame=6)

        obj_mc, tree_mc, _, gout_mc = create_geo_object("P12_MultiCol")
        dom_mc = tree_mc.nodes.new("GeometryNodePyroDomain")
        dom_mc.inputs["Size"].default_value = (1.6, 1.2, 1.6)
        dom_mc.inputs["Center"].default_value = (0.0, 0.0, 1.0)
        dom_mc.inputs["Voxel Size"].default_value = 0.05
        src_mc = tree_mc.nodes.new("GeometryNodePyroSource")
        src_mc.inputs["Center"].default_value = (0.0, 0.0, 0.6)
        src_mc.inputs["Radius"].default_value = (0.3, 0.3, 0.3)
        src_mc.inputs["Density"].default_value = 1.0
        jb_init = tree_mc.nodes.new("NodeJoinBundle")
        tree_mc.links.new(dom_mc.outputs["Domain"], jb_init.inputs["Bundle"])
        tree_mc.links.new(src_mc.outputs["Source"], jb_init.inputs["Bundle"])

        si_mc, so_mc = create_sim_zone(tree_mc)
        so_mc.state_items.new("BUNDLE", "World")
        tree_mc.links.new(jb_init.outputs["Bundle"], si_mc.inputs["World"])

        def make_col(cobj):
            oi_c = tree_mc.nodes.new("GeometryNodeObjectInfo")
            oi_c.inputs["Object"].default_value = cobj
            oi_c.transform_space = "RELATIVE"
            pc_c = tree_mc.nodes.new("GeometryNodePyroCollider")
            pc_c.inputs["Solid Offset"].default_value = 0.02
            tree_mc.links.new(oi_c.outputs["Geometry"], pc_c.inputs["Geometry"])
            return pc_c

        pc_a = make_col(col_a)
        pc_b = make_col(col_b)
        jb_step = tree_mc.nodes.new("NodeJoinBundle")
        tree_mc.links.new(si_mc.outputs["World"], jb_step.inputs["Bundle"])
        for pc_node in ([pc_b, pc_a] if reverse_order else [pc_a, pc_b]):
            tree_mc.links.new(pc_node.outputs["Collider"], jb_step.inputs["Bundle"])

        slv_mc = tree_mc.nodes.new("GeometryNodePyroSolver")
        slv_mc.inputs["Use GPU"].default_value = use_gpu
        tree_mc.links.new(jb_step.outputs["Bundle"], slv_mc.inputs["World"])
        tree_mc.links.new(si_mc.outputs["Geometry"], slv_mc.inputs["Volume"])
        tree_mc.links.new(si_mc.outputs["Delta Time"], slv_mc.inputs["Delta Time"])
        tree_mc.links.new(slv_mc.outputs["World"], so_mc.inputs["World"])
        tree_mc.links.new(slv_mc.outputs["Volume"], so_mc.inputs["Geometry"])
        p_mc = attach_volume_probes(
            tree_mc, so_mc.outputs["Geometry"], [(-0.30, 0.0, 1.0), (0.45, 0.0, 1.0)], ("vel",)
        )
        tree_mc.links.new(p_mc, gout_mc.inputs["Geometry"])
        step_frames(scene, 4)
        v = extract_probe_values(obj_mc, ("vel",))["vel"]
        return float(v[0][0]), float(v[1][0])

    vx_a_ab, vx_b_ab = run_multi_col(False)
    vx_a_ba, vx_b_ba = run_multi_col(True)
    assert abs(vx_a_ab) < 0.05 and abs(vx_a_ba) < 0.05, (
        f"P12 stationary collider interior velocity clobbered: AB={vx_a_ab}, BA={vx_a_ba}"
    )
    assert vx_b_ab > 1.0 and abs(vx_b_ab - vx_b_ba) < 0.01, (
        f"P12 moving collider velocity order mismatch: AB={vx_b_ab}, BA={vx_b_ba}"
    )

    return {
        "no_col_in": no_col_in,
        "sdf_col_in": sdf_col_in,
        "sdf_col_out": sdf_col_out,
        "empty_auto_d": empty_auto_d,
        "mc_AB": (vx_a_ab, vx_b_ab),
        "mc_BA": (vx_a_ba, vx_b_ba),
    }


def test_p13_gte_simzone_cow_isolation_and_pyro_dynamics_default(use_gpu=True):
    # Part A: Pyro Dynamics asset directly on empty 0-vert Mesh object + linked empty mesh
    reset_scene()
    scene = bpy.context.scene
    with bpy.data.libraries.load(str(DYNAMICS_ASSET_PATH), link=False) as (df, dt):
        assert "Pyro Dynamics" in df.node_groups
        dt.node_groups = ["Pyro Dynamics"]
    pd = bpy.data.node_groups["Pyro Dynamics"]

    obj_dyn, gtree, gin, gout = create_geo_object("P13_DynEmptyWrap")
    grp = gtree.nodes.new("GeometryNodeGroup")
    grp.node_tree = pd
    grp.inputs["Use GPU"].default_value = use_gpu
    gtree.links.new(gin.outputs["Geometry"], grp.inputs["Geometry"])
    pts = [(x, y, z) for x in (-0.3, 0.0, 0.3) for y in (-0.3, 0.0, 0.3) for z in (0.2, 0.4, 0.8, 1.2)]
    p_dyn = attach_volume_probes(gtree, grp.outputs["Volume"], pts, ("density", "temperature", "flame", "fuel", "vel"))
    gtree.links.new(p_dyn, gout.inputs["Geometry"])

    # Direct modifier on 0-vert mesh object with Pyro Dynamics as top-level node group
    m_direct = bpy.data.meshes.new("P13_DirectEmpty")
    obj_direct = bpy.data.objects.new("P13_DirectEmpty", m_direct)
    bpy.context.collection.objects.link(obj_direct)
    obj_direct.modifiers.new("PyroDynDirect", "NODES").node_group = pd

    step_frames(scene, 6)
    vals_dyn = extract_probe_values(obj_dyn, ("density", "temperature", "flame", "fuel", "vel"))
    max_d = float(vals_dyn["density"].max())
    max_flame = float(vals_dyn["flame"].max())
    max_v = float(np.linalg.norm(vals_dyn["vel"], axis=-1).max())
    assert max_d > 0.2 and max_flame > 0.005 and max_v > 0.1, (
        f"P13 Pyro Dynamics on empty mesh under-simulated: d={max_d}, flame={max_flame}, v={max_v}"
    )

    # Part B: PyroDomain Geometry Bounds & Min/Max + PyroExtractVolume outputs (Volume, Colliders, Domain)
    reset_scene()
    scene = bpy.context.scene
    obj_b, tree_b, _, gout_b = create_geo_object("P13_DomainExtract")
    dom_gb = tree_b.nodes.new("GeometryNodePyroDomain")
    dom_gb.inputs["Bounds Mode"].default_value = "Geometry Bounds"
    dom_gb.inputs["Voxel Size"].default_value = 0.1
    cube = tree_b.nodes.new("GeometryNodeMeshCube")
    cube.inputs["Size"].default_value = (1.4, 1.4, 2.0)
    xf = tree_b.nodes.new("GeometryNodeTransform")
    xf.inputs["Translation"].default_value = (0.2, -0.1, 1.0)
    tree_b.links.new(cube.outputs["Mesh"], xf.inputs["Geometry"])
    tree_b.links.new(xf.outputs["Geometry"], dom_gb.inputs["Geometry"])

    src_gb = tree_b.nodes.new("GeometryNodePyroSource")
    src_gb.inputs["Center"].default_value = (0.2, -0.1, 0.6)
    src_gb.inputs["Radius"].default_value = (0.25, 0.25, 0.25)
    src_gb.inputs["Density"].default_value = 2.0

    col_sphere = tree_b.nodes.new("GeometryNodeMeshUVSphere")
    col_sphere.inputs["Radius"].default_value = 0.25
    xf_c = tree_b.nodes.new("GeometryNodeTransform")
    xf_c.inputs["Translation"].default_value = (0.2, -0.1, 1.2)
    tree_b.links.new(col_sphere.outputs["Mesh"], xf_c.inputs["Geometry"])
    pc_gb = tree_b.nodes.new("GeometryNodePyroCollider")
    tree_b.links.new(xf_c.outputs["Geometry"], pc_gb.inputs["Geometry"])

    jb_gb = tree_b.nodes.new("NodeJoinBundle")
    tree_b.links.new(dom_gb.outputs["Domain"], jb_gb.inputs["Bundle"])
    tree_b.links.new(src_gb.outputs["Source"], jb_gb.inputs["Bundle"])
    tree_b.links.new(pc_gb.outputs["Collider"], jb_gb.inputs["Bundle"])

    si_gb, so_gb = create_sim_zone(tree_b)
    so_gb.state_items.new("BUNDLE", "World")
    tree_b.links.new(jb_gb.outputs["Bundle"], si_gb.inputs["World"])
    slv_gb = tree_b.nodes.new("GeometryNodePyroSolver")
    slv_gb.inputs["Use GPU"].default_value = use_gpu
    tree_b.links.new(si_gb.outputs["World"], slv_gb.inputs["World"])
    tree_b.links.new(si_gb.outputs["Geometry"], slv_gb.inputs["Volume"])
    tree_b.links.new(si_gb.outputs["Delta Time"], slv_gb.inputs["Delta Time"])
    tree_b.links.new(slv_gb.outputs["World"], so_gb.inputs["World"])
    tree_b.links.new(slv_gb.outputs["Volume"], so_gb.inputs["Geometry"])

    ext = tree_b.nodes.new("GeometryNodePyroExtractVolume")
    tree_b.links.new(so_gb.outputs["World"], ext.inputs["World"])
    # Join Domain, Colliders, and a sampled Volume probe vertex to verify all 3 ExtractVolume outputs
    p_ext = attach_volume_probes(tree_b, ext.outputs["Volume"], [(0.2, -0.1, 0.6)], ("density",))
    jg_hull = tree_b.nodes.new("GeometryNodeJoinGeometry")
    tree_b.links.new(ext.outputs["Domain"], jg_hull.inputs["Geometry"])
    tree_b.links.new(ext.outputs["Colliders"], jg_hull.inputs["Geometry"])
    tree_b.links.new(p_ext, jg_hull.inputs["Geometry"])
    tree_b.links.new(jg_hull.outputs["Geometry"], gout_b.inputs["Geometry"])

    # Also test Min/Max Bounds Mode mesh output via separate helper object
    obj_mm, tree_mm, _, gout_mm = create_geo_object("P13_MinMaxBounds")
    dom_mm = tree_mm.nodes.new("GeometryNodePyroDomain")
    dom_mm.inputs["Bounds Mode"].default_value = "Min / Max"
    dom_mm.inputs["Min"].default_value = (-0.8, -0.6, 0.1)
    dom_mm.inputs["Max"].default_value = (0.9, 0.7, 1.9)
    tree_mm.links.new(dom_mm.outputs["Bounds"], gout_mm.inputs["Geometry"])

    step_frames(scene, 2)
    deps = bpy.context.evaluated_depsgraph_get()
    em_hull = obj_b.evaluated_get(deps).to_mesh()
    assert len(em_hull.vertices) > 13, f"P13 ExtractVolume Domain+Colliders too few verts: {len(em_hull.vertices)}"
    assert "density" in em_hull.attributes, "P13 ExtractVolume Volume missing density grid"
    ext_d = np.empty(len(em_hull.vertices), dtype=np.float32)
    em_hull.attributes["density"].data.foreach_get("value", ext_d)
    assert float(ext_d.max()) > 0.05, f"P13 ExtractVolume Volume density empty: {float(ext_d.max())}"
    obj_b.evaluated_get(deps).to_mesh_clear()

    em_mm = obj_mm.evaluated_get(deps).to_mesh()
    mm_coords = np.array([v.co[:] for v in em_mm.vertices], dtype=np.float32)
    obj_mm.evaluated_get(deps).to_mesh_clear()
    assert mm_coords.shape[0] >= 8
    assert np.allclose(mm_coords.min(axis=0), (-0.8, -0.6, 0.1), atol=1e-4)
    assert np.allclose(mm_coords.max(axis=0), (0.9, 0.7, 1.9), atol=1e-4)

    # Part C: GTE PyroSimulationZone CoW isolation on downstream branch @ res=160
    def run_gte_branch(with_dissipate_branch):
        reset_scene()
        sc = bpy.context.scene
        win = bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=win):
            area = max(win.screen.areas, key=lambda a: a.width * a.height)
            area.type = "NODE_EDITOR"
            area.spaces.active.tree_type = "ImageNodeTree"
            itree = bpy.data.node_groups.new("P13_GTE_CoW", "ImageNodeTree")
            itree.image_resolution = (96, 96)
            zin = itree.nodes.new("ImageNodePyroSimInput")
            zout = itree.nodes.new("ImageNodePyroSimOutput")
            assert zin.pair_with_output(zout)
            zout.inputs["Voxel Resolution"].default_value = 160
            zout.inputs["Iterations"].default_value = 2
            emit = itree.nodes.new("ImageNodePyroEmit")
            emit.inputs["Center"].default_value = (0.5, 0.25, 0.5)
            emit.inputs["Radius"].default_value = (0.16, 0.16, 0.16)
            emit.inputs["Density Scale"].default_value = 10.0
            emit.inputs["Temperature Scale"].default_value = 8.0
            emit.inputs["Fuel Scale"].default_value = 2.0
            comb = itree.nodes.new("ImageNodePyroCombustion")
            buoy = itree.nodes.new("ImageNodePyroBuoyancy")
            l1 = itree.nodes.new("ImageNodePyroLight")
            l1.inputs["Steps"].default_value = 32
            o1 = itree.nodes.new("ImageNodeFileOutput")
            o1.inputs["Name"].default_value = "P13_Primary"
            itree.links.new(zin.outputs["Volume"], emit.inputs["Volume"])
            itree.links.new(emit.outputs["Volume"], comb.inputs["Volume"])
            itree.links.new(comb.outputs["Volume"], buoy.inputs["Volume"])
            itree.links.new(buoy.outputs["Volume"], zout.inputs["Volume"])
            itree.links.new(zout.outputs["Volume"], l1.inputs["Volume"])
            itree.links.new(l1.outputs["Color"], o1.inputs["Image"])
            if with_dissipate_branch:
                diss = itree.nodes.new("ImageNodePyroDissipate")
                diss.inputs["Rate"].default_value = 20.0
                diss.inputs["Invert Control"].default_value = False
                diss.inputs["Control Field"].default_value = "None"
                l2 = itree.nodes.new("ImageNodePyroLight")
                l2.inputs["Steps"].default_value = 32
                o2 = itree.nodes.new("ImageNodeFileOutput")
                o2.inputs["Name"].default_value = "P13_Branch"
                itree.links.new(zout.outputs["Volume"], diss.inputs["Volume"])
                itree.links.new(diss.outputs["Volume"], l2.inputs["Volume"])
                itree.links.new(l2.outputs["Color"], o2.inputs["Image"])
            area.spaces.active.selected_node_group = itree
            assert itree.evaluate() == (True, True)
            for f in range(2, 6):
                sc.frame_set(f)

            def read_img_sum(iname):
                im = bpy.data.images[iname]
                w, h = im.size
                b = np.empty(w * h * 4, dtype=np.float32)
                im.pixels.foreach_get(b)
                b = b.reshape((h, w, 4))
                return float(b[..., 3].sum()), float(b[..., :3].sum())

            out = [read_img_sum("P13_Primary")]
            if with_dissipate_branch:
                out.append(read_img_sum("P13_Branch"))
            return out

    base_res = run_gte_branch(False)[0]
    branch_res = run_gte_branch(True)
    prim_with_branch = branch_res[0]
    branch_img = branch_res[1]
    rel_a = abs(prim_with_branch[0] - base_res[0]) / max(base_res[0], 1e-6)
    rel_rgb = abs(prim_with_branch[1] - base_res[1]) / max(base_res[1], 1e-6)
    diff_branch = abs(branch_img[1] - base_res[1]) / max(base_res[1], 1e-6)
    assert rel_a < 1e-4 and rel_rgb < 1e-4, (
        f"P13 GTE SimZone CoW leak on primary output: base={base_res}, with_branch={prim_with_branch}"
    )
    assert diff_branch > 1e-3, f"P13 GTE dissipate branch did not fork/execute: branch={branch_img}"

    return {
        "dyn_empty_max_d": max_d,
        "dyn_empty_max_flame": max_flame,
        "gte_cow_rel_rgb": rel_rgb,
        "gte_branch_diff_rgb": diff_branch,
    }


# ---------------------------------------------------------------------------
# CLI Runner
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="BIKINI Pyro Houdini Parity Test Suite (P01-P13)")
    parser.add_argument("--tests", nargs="*", default=None)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    registry = [
        ("P01", test_p01_registration_menus_and_asset),
        ("P02", test_p02_mg_pcg_incompressibility),
        ("P03", test_p03_plume_rise_and_ground_blast_skirt),
        ("P04", test_p04_combustion_ignition_and_expansion),
        ("P05", test_p05_collider_obstruction_and_sweep),
        ("P06", test_p06_flip_collider_interop),
        ("P07", test_p07_geometry_sources_and_maccormack),
        ("P08", test_p08_512_cubed_sparse_vram_benchmark),
        ("P09", test_p09_rewind_determinism_and_worldless_zone),
        ("P10", test_p10_cpu_vs_gpu_parity),
        ("P11", test_p11_gte_40_frame_and_gn_volume_bridge),
        ("P12", test_p12_volume_sdf_collider_empty_mesh_and_multicollider),
        ("P13", test_p13_gte_simzone_cow_isolation_and_pyro_dynamics_default),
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
        if tid in ("P08", "P10", "P11", "P13"):
            if tid == "P08" and args.cpu_only:
                continue
            if tid == "P10" and (args.cpu_only or args.gpu_only):
                continue
            t0 = time.perf_counter()
            try:
                data = fn() if tid == "P10" else fn(use_gpu=not args.cpu_only)
                dt = time.perf_counter() - t0
                print(f"[PASS] {tid} ({dt:.2f}s): {data}", flush=True)
                results.append({"id": tid, "backend": "GPU" if tid == "P08" else "CPU+GPU", "status": "PASS", "time_s": dt, "data": data})
            except Exception as exc:
                dt = time.perf_counter() - t0
                failed += 1
                print(f"[FAIL] {tid} ({dt:.2f}s): {exc}", flush=True)
                traceback.print_exc()
                results.append({"id": tid, "status": "FAIL", "error": str(exc)})
            continue

        for label, use_gpu in backends:
            t0 = time.perf_counter()
            try:
                data = fn(use_gpu=use_gpu)
                dt = time.perf_counter() - t0
                print(f"[PASS] {tid} [{label}] ({dt:.2f}s): {data}", flush=True)
                results.append({"id": tid, "backend": label, "status": "PASS", "time_s": dt, "data": data})
            except Exception as exc:
                dt = time.perf_counter() - t0
                failed += 1
                print(f"[FAIL] {tid} [{label}] ({dt:.2f}s): {exc}", flush=True)
                traceback.print_exc()
                results.append({"id": tid, "backend": label, "status": "FAIL", "error": str(exc)})

    print(f"\n=== PYRO PARITY SUITE SUMMARY: {len(results) - failed}/{len(results)} PASSED, {failed} FAILED ===", flush=True)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
