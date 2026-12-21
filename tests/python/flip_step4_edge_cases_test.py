"""Step 4 edge-case & long-horizon verification suite for VRAM-resident FLIP handle.

Tests:
  E01: Rewind > 4 frames (1..18 -> 5 -> 6 -> 18) with bypassed CPU PointCloud -> GPU FLIP Surface
  E02: Branching Switch node toggling GPU Surface vs Set Position -> Surface
  E03: Dual objects sharing tree (eval_instance_key / solver_cache_key isolation)
  E04: Continuous source append inside Simulation Zone while CPU PointCloud is bypassed
  E05: Upstream Set Position (O(1) ImplicitSharingInfo invalidation) + Store Named Attribute
  E06: Mid-flight Use GPU toggle (True -> False CPU fallback -> True GPU)
  E07: Downstream FLIP Surface Filtering=True & Output Mode=VDB lazy materialization
  E08: T07_NB 120-frame continuous narrow-band mesh stability & volume conservation
"""

import os
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flip_houdini_parity_test as parity  # noqa: E402


def step_frames(scene, start_f, end_f):
    for f in range(start_f, end_f + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()


def test_e01_rewind_beyond_4_frames():
    print("[E01] Rewind > 4 frames with GPU-resident Surface bypass...")
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object("E01_Rewind")
    bmin, bmax = parity.domain_bounds((1.2, 0.5, 1.1), (2.4, 1.0, 2.2))
    col_geo = parity.make_cube_node(tree, size=(1.0, 1.0, 1.0), center=(0.5, 0.5, 0.5))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        Geometry=col_geo,
        **{"Emit Mode": "Initial Fill", "Particle Separation": 0.05},
    )
    _, sim_out, solver, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.05,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        particle_control_cfg={"Enable Reseeding": True, "Max Particles / Cell": 12},
        solver_kwargs={
            "Velocity Transfer": "APIC",
            "CFL Number": 1.0,
            "Max Substeps": 4,
            "Use GPU": True,
        },
    )
    surface = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surface,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{
            "Method": "Average Position",
            "Particle Separation": 0.05,
            "Grid Scale": 2.0,
            "Union Narrow Band": False,
            "Transfer Attributes": True,
            "Attributes": "velocity",
            "Use GPU": True,
        },
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    step_frames(scene, 1, 6)
    m6_a = parity.extract_mesh_data(obj, extra_attrs=("velocity",))
    assert m6_a["verts_num"] > 100 and m6_a["polys_num"] > 100, f"Empty mesh at f6: {m6_a}"
    assert "velocity" in m6_a and m6_a["velocity"].shape[0] == m6_a["verts_num"]

    step_frames(scene, 7, 18)
    m18_a = parity.extract_mesh_data(obj, extra_attrs=("velocity",))
    assert m18_a["verts_num"] > 100 and m18_a["volume"] > 0.05

    # Rewind > 4 frames back to frame 5 and re-advance to 6 and 18.
    scene.frame_set(5)
    bpy.context.view_layer.update()
    step_frames(scene, 6, 6)
    m6_b = parity.extract_mesh_data(obj, extra_attrs=("velocity",))
    assert abs(m6_b["verts_num"] - m6_a["verts_num"]) <= max(10, int(0.02 * m6_a["verts_num"])), (
        f"Rewind mismatch at f6: {m6_a['verts_num']} vs {m6_b['verts_num']}"
    )
    step_frames(scene, 7, 18)
    m18_b = parity.extract_mesh_data(obj, extra_attrs=("velocity",))
    assert abs(m18_b["volume"] - m18_a["volume"]) / max(1e-6, m18_a["volume"]) < 0.03, (
        f"Rewind volume divergence at f18: {m18_a['volume']} vs {m18_b['volume']}"
    )
    print(f"  PASS E01: f6 verts={m6_a['verts_num']}->{m6_b['verts_num']}, f18 vol={m18_a['volume']:.4f}->{m18_b['volume']:.4f}")


def test_e02_branching_switch():
    print("[E02] Branching Switch toggling GPU Surface vs Set Position...")
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object("E02_Switch")
    bmin, bmax = parity.domain_bounds((1.0, 0.5, 1.0), (2.0, 1.0, 2.0))
    col_geo = parity.make_cube_node(tree, size=(0.8, 0.8, 0.8), center=(0.45, 0.5, 0.45))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        Geometry=col_geo,
        **{"Emit Mode": "Initial Fill", "Particle Separation": 0.05},
    )
    _, sim_out, solver, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.05,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        solver_kwargs={"Use GPU": True, "Max Substeps": 4},
    )
    surf_gpu = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surf_gpu,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{"Particle Separation": 0.05, "Use GPU": True},
    )
    set_pos = tree.nodes.new("GeometryNodeSetPosition")
    parity.set_inputs(set_pos, Geometry=surf_gpu.outputs["Surface"], Offset=(10.0, 0.0, 0.0))

    sw = tree.nodes.new("GeometryNodeSwitch")
    sw.input_type = "GEOMETRY"
    sw.inputs["Switch"].default_value = False
    tree.links.new(surf_gpu.outputs["Surface"], sw.inputs["False"])
    tree.links.new(set_pos.outputs["Geometry"], sw.inputs["True"])
    tree.links.new(sw.outputs["Output"], g_out.inputs["Geometry"])

    step_frames(scene, 1, 6)
    m_a = parity.extract_mesh_data(obj)
    cx_a = float(np.mean(m_a["positions"][:, 0]))
    assert cx_a < 3.0

    # Branch to offset geometry on frame 7..10, then back at 11..12.
    sw.inputs["Switch"].default_value = True
    step_frames(scene, 7, 10)
    m_b = parity.extract_mesh_data(obj)
    cx_b = float(np.mean(m_b["positions"][:, 0]))
    assert cx_b > 8.0, f"Switch branch did not take effect: cx={cx_b}"

    sw.inputs["Switch"].default_value = False
    step_frames(scene, 11, 12)
    m_c = parity.extract_mesh_data(obj)
    cx_c = float(np.mean(m_c["positions"][:, 0]))
    assert cx_c < 3.0 and m_c["verts_num"] > 100
    print(f"  PASS E02: cx={cx_a:.2f} -> {cx_b:.2f} -> {cx_c:.2f}")


def test_e03_dual_objects_cache_isolation():
    print("[E03] Dual objects sharing node tree (cache isolation)...")
    scene = parity.reset_scene(fps=24)
    obj1, tree, _, g_out = parity.create_geo_object("E03_Obj1")
    bmin, bmax = parity.domain_bounds((1.0, 0.5, 1.0), (2.0, 1.0, 2.0))
    col_geo = parity.make_cube_node(tree, size=(0.8, 0.8, 0.8), center=(0.45, 0.5, 0.45))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        Geometry=col_geo,
        **{"Emit Mode": "Initial Fill", "Particle Separation": 0.05},
    )
    _, sim_out, _, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.05,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        solver_kwargs={"Use GPU": True, "Max Substeps": 4},
    )
    surface = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surface,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{"Particle Separation": 0.05, "Use GPU": True},
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    # Second object sharing the SAME node group!
    mesh2 = bpy.data.meshes.new("E03_Obj2_Mesh")
    obj2 = bpy.data.objects.new("E03_Obj2", mesh2)
    scene.collection.objects.link(obj2)
    obj2.location = (5.0, 0.0, 0.0)
    mod2 = obj2.modifiers.new(name="FlipSim", type="NODES")
    mod2.node_group = tree

    step_frames(scene, 1, 8)
    m1 = parity.extract_mesh_data(obj1)
    m2 = parity.extract_mesh_data(obj2)
    assert m1["verts_num"] > 100 and m2["verts_num"] > 100
    assert abs(m1["volume"] - m2["volume"]) / max(1e-6, m1["volume"]) < 0.02
    print(f"  PASS E03: obj1 verts={m1['verts_num']}, obj2 verts={m2['verts_num']}")


def test_e04_continuous_source_with_bypass():
    print("[E04] Continuous emitter source append with GPU-resident Surface bypass...")
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object("E04_Continuous")
    bmin, bmax = parity.domain_bounds((1.0, 0.5, 1.0), (2.0, 1.0, 2.0))
    emit_geo = parity.make_cube_node(tree, size=(0.35, 0.35, 0.35), center=(0.5, 0.5, 1.4))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        Geometry=emit_geo,
        **{
            "Emit Mode": "Continuous Emitter",
            "Particle Separation": 0.05,
            "Velocity": (0.2, 0.0, -0.5),
        },
    )
    _, sim_out, _, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.05,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        solver_kwargs={"Use GPU": True, "Max Substeps": 4},
    )
    surface = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surface,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{"Particle Separation": 0.05, "Use GPU": True},
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    step_frames(scene, 1, 4)
    v_early = parity.extract_mesh_data(obj)["volume"]
    step_frames(scene, 5, 14)
    v_late = parity.extract_mesh_data(obj)["volume"]
    assert v_late > v_early * 1.4, (
        f"Continuous emitter failed to grow fluid volume: early={v_early}, late={v_late}"
    )
    print(f"  PASS E04: continuous volume {v_early:.4f} -> {v_late:.4f}")


def test_e05_upstream_set_pos_and_custom_attr():
    print("[E05] Upstream Set Position invalidation + custom attribute transfer...")
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object("E05_EditAttr")
    bmin, bmax = parity.domain_bounds((1.0, 0.5, 1.0), (2.0, 1.0, 2.0))
    col_geo = parity.make_cube_node(tree, size=(0.8, 0.8, 0.8), center=(0.45, 0.5, 0.45))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        Geometry=col_geo,
        **{"Emit Mode": "Initial Fill", "Particle Separation": 0.05},
    )
    sim_in, sim_out, solver, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.05,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        solver_kwargs={"Use GPU": True, "Max Substeps": 4},
    )
    # Inject a Set Position + Store Named Attribute BEFORE Solver inside Simulation Zone!
    pre_move = tree.nodes.new("GeometryNodeSetPosition")
    parity.set_inputs(pre_move, Geometry=sim_in.outputs["Geometry"], Offset=(0.0, 0.0, 0.0))

    store_cw = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    store_cw.data_type = "FLOAT"
    store_cw.domain = "POINT"
    parity.set_inputs(
        store_cw, Geometry=pre_move.outputs["Geometry"], Name="custom_weight", Value=2.75
    )
    tree.links.new(store_cw.outputs["Geometry"], solver.inputs["Fluid"])

    surface = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surface,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{
            "Particle Separation": 0.05,
            "Use GPU": True,
            "Transfer Attributes": True,
            "Attributes": "velocity custom_weight",
        },
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    step_frames(scene, 1, 6)
    m6 = parity.extract_mesh_data(obj, extra_attrs=("custom_weight",))
    z_before = float(np.mean(m6["positions"][:, 2]))
    assert "custom_weight" in m6 and np.allclose(m6["custom_weight"], 2.75, atol=0.1), (
        f"Custom attr lost across sim zone + surface: {m6.get('custom_weight')}"
    )

    # Note: with pre_move disabled by Switch or nonzero offset before solver, z must jump up!
    pre_move.inputs["Offset"].default_value = (0.0, 0.0, 0.25)
    step_frames(scene, 7, 7)
    z_after = float(np.mean(parity.extract_mesh_data(obj)["positions"][:, 2]))
    assert z_after > z_before + 0.15, (
        f"Upstream Set Position offset failed to invalidate resident cache: {z_before} -> {z_after}"
    )
    print(f"  PASS E05: z jumped cleanly {z_before:.3f} -> {z_after:.3f}, custom_weight=2.75 preserved")


def test_e06_cpu_fallback_toggle_mid_flight():
    print("[E06] Use GPU True -> False (CPU) -> True mid-flight toggle...")
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object("E06_ToggleGPU")
    bmin, bmax = parity.domain_bounds((1.0, 0.5, 1.0), (2.0, 1.0, 2.0))
    col_geo = parity.make_cube_node(tree, size=(0.8, 0.8, 0.8), center=(0.45, 0.5, 0.45))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        Geometry=col_geo,
        **{"Emit Mode": "Initial Fill", "Particle Separation": 0.05},
    )
    _, sim_out, solver, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.05,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        particle_control_cfg={"Enable Narrow Band": True, "Narrow Band Width": 3.0},
        solver_kwargs={"Use GPU": True, "Max Substeps": 4},
    )
    surface = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surface,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{"Particle Separation": 0.05, "Union Narrow Band": True, "Use GPU": True},
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    step_frames(scene, 1, 5)
    v5 = parity.extract_mesh_data(obj)["volume"]

    solver.inputs["Use GPU"].default_value = False
    step_frames(scene, 6, 7)
    v7 = parity.extract_mesh_data(obj)["volume"]

    solver.inputs["Use GPU"].default_value = True
    step_frames(scene, 8, 10)
    v10 = parity.extract_mesh_data(obj)["volume"]

    assert v5 > 0.05 and v7 > 0.05 and v10 > 0.05
    assert abs(v7 - v5) / max(1e-6, v5) < 0.05 and abs(v10 - v7) / max(1e-6, v7) < 0.05
    print(f"  PASS E06: volume continuity {v5:.4f} (GPU) -> {v7:.4f} (CPU) -> {v10:.4f} (GPU)")


def test_e07_surface_filtering_and_vdb_materialization():
    print("[E07] FLIP Surface Filtering=True & VDB Output Mode lazy materialization...")
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object("E07_MatSurf")
    bmin, bmax = parity.domain_bounds((1.0, 0.5, 1.0), (2.0, 1.0, 2.0))
    col_geo = parity.make_cube_node(tree, size=(0.8, 0.8, 0.8), center=(0.45, 0.5, 0.45))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        Geometry=col_geo,
        **{"Emit Mode": "Initial Fill", "Particle Separation": 0.05},
    )
    _, sim_out, solver, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.05,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        particle_control_cfg={"Enable Narrow Band": True, "Narrow Band Width": 3.0},
        solver_kwargs={"Use GPU": True, "Max Substeps": 4},
    )
    surface = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surface,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{"Particle Separation": 0.05, "Union Narrow Band": True, "Use GPU": True},
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    step_frames(scene, 1, 5)
    m5 = parity.extract_mesh_data(obj)
    assert m5["verts_num"] > 100

    # Toggle Filtering ON mid-sim -> forces CPU OpenVDB materialization in flip_surface_meshing!
    surface.inputs["Filtering"].default_value = True
    step_frames(scene, 6, 7)
    m7 = parity.extract_mesh_data(obj)
    assert m7["verts_num"] > 100 and m7["volume"] > 0.05

    # Toggle Output Mode = VDB + probe!
    surface.inputs["Output Mode"].default_value = "Surface VDB"
    step_frames(scene, 8, 8)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    # Volume component must exist!
    has_vol = False
    if eval_obj.type == "VOLUME":
        has_vol = True
    for inst in depsgraph.object_instances:
        if inst.parent == eval_obj and inst.object.type == "VOLUME":
            has_vol = True
    assert has_vol, "Surface VDB mode failed to lazily materialize Volume!"
    print(f"  PASS E07: GPU verts={m5['verts_num']} -> Filtered verts={m7['verts_num']} -> VDB ok")


def test_e08_t07_nb_120_frame_horizon():
    print("[E08] T07_NB 120-frame narrow-band GPU Surface mesh volume stability...")
    scene = parity.reset_scene(fps=24)
    obj, tree, g_in, g_out = parity.create_geo_object("E08_T07_120")
    bmin, bmax = parity.domain_bounds((0.0, 0.0, 1.0), (2.0, 2.0, 2.0))
    source = tree.nodes.new("GeometryNodeFlipSource")
    parity.set_inputs(
        source,
        **{
            "Emit Mode": "Water Tank",
            "Particle Separation": 0.04,
            "Water Level": 1.2,
            "Enable Narrow Band": True,
            "Narrow Band Width": 3.0,
        },
    )
    _, sim_out, _, _ = parity.build_modular_flip_sim(
        tree,
        bmin,
        bmax,
        psep=0.04,
        grid_scale=2.0,
        open_top=True,
        source_bundles=(source.outputs["Source"],),
        particle_control_cfg={
            "Enable Reseeding": True,
            "Max Particles / Cell": 12,
            "Enable Narrow Band": True,
            "Narrow Band Width": 3.0,
        },
        solver_kwargs={"Use GPU": True, "Max Substeps": 8, "CFL Number": 1.0},
    )
    surface = tree.nodes.new("GeometryNodeFlipSurface")
    parity.set_inputs(
        surface,
        World=sim_out.outputs["World"],
        Particles=sim_out.outputs["Geometry"],
        **{
            "Method": "Average Position",
            "Particle Separation": 0.04,
            "Grid Scale": 2.0,
            "Union Narrow Band": True,
            "Clip to Domain": True,
            "Transfer Attributes": True,
            "Attributes": "velocity",
            "Use GPU": True,
        },
    )
    tree.links.new(surface.outputs["Surface"], g_out.inputs["Geometry"])

    scene.frame_end = 125
    step_frames(scene, 1, 2)
    vol0 = parity.extract_mesh_data(obj)["volume"]
    step_frames(scene, 3, 120)
    vol120 = parity.extract_mesh_data(obj)["volume"]
    drift = abs(vol120 - vol0) / max(1e-6, vol0)
    assert vol0 > 1.0 and drift < 0.025, f"T07_NB 120-frame drift={drift*100:.2f}% (v0={vol0:.3f}, v120={vol120:.3f})"
    print(f"  PASS E08: 120f T07_NB vol0={vol0:.4f} -> vol120={vol120:.4f} (drift={drift*100:.2f}%)")


def main():
    tests = [
        test_e01_rewind_beyond_4_frames,
        test_e02_branching_switch,
        test_e03_dual_objects_cache_isolation,
        test_e04_continuous_source_with_bypass,
        test_e05_upstream_set_pos_and_custom_attr,
        test_e06_cpu_fallback_toggle_mid_flight,
        test_e07_surface_filtering_and_vdb_materialization,
        test_e08_t07_nb_120_frame_horizon,
    ]
    passed = 0
    failed = 0
    for fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            print(f"  FAIL {fn.__name__}: {exc}")
            failed += 1
    print(f"\n=== STEP 4 EDGE CASE SUMMARY: {passed}/{passed + failed} PASSED, {failed} FAILED ===")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
