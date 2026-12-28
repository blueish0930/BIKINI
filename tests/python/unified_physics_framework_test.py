"""Unified Physics Framework (V3.2) Test Suite (T1 - T6).

Run with:
    blender.exe --background --python unified_physics_framework_test.py
"""

from pathlib import Path
import re
import sys
import time

import bpy
import numpy as np


def reset_scene(fps=24, frame_end=40):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = frame_end
    return scene


def create_geo_object(name="TestObj"):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mod = obj.modifiers.new("GN", "NODES")
    tree = bpy.data.node_groups.new(name + "_Tree", "GeometryNodeTree")
    mod.node_group = tree
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    g_in = tree.nodes.new("NodeGroupInput")
    g_out = tree.nodes.new("NodeGroupOutput")
    return obj, tree, g_in, g_out


def set_inputs(node, **kwargs):
    for name, val in kwargs.items():
        sock = node.inputs.get(name)
        if sock is None:
            raise KeyError(f"Socket '{name}' not found on {node.bl_idname}: {[s.name for s in node.inputs]}")
        if isinstance(val, bpy.types.NodeSocket):
            node.id_data.links.new(val, sock)
        else:
            sock.default_value = val


def create_sim_zone(tree):
    sim_in = tree.nodes.new("GeometryNodeSimulationInput")
    sim_out = tree.nodes.new("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    sim_out.state_items.clear()
    sim_out.state_items.new("BUNDLE", "World")
    return sim_in, sim_out


def create_closure_zone(tree, world_mode=False):
    c_in = tree.nodes.new("NodeClosureInput")
    c_out = tree.nodes.new("NodeClosureOutput")
    c_in.pair_with_output(c_out)
    if world_mode:
        c_out.input_items.new("BUNDLE", "World")
        c_out.input_items.new("FLOAT", "Time")
        c_out.input_items.new("FLOAT", "Delta Time")
        c_out.output_items.new("BUNDLE", "World")
    else:
        c_out.input_items.new("GEOMETRY", "Geometry")
        c_out.input_items.new("GEOMETRY", "Constraints")
        c_out.input_items.new("FLOAT", "Time")
        c_out.input_items.new("FLOAT", "Delta Time")
        c_out.output_items.new("GEOMETRY", "Geometry")
        c_out.output_items.new("GEOMETRY", "Constraints")
    return c_in, c_out


def eval_verts(obj, frame_end):
    deps = bpy.context.evaluated_depsgraph_get()
    for f in range(1, frame_end + 1):
        bpy.context.scene.frame_set(f)
        deps.update()
    ev = obj.evaluated_get(deps)
    mesh = ev.to_mesh()
    coords = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", coords)
    ev.to_mesh_clear()
    return coords.reshape((-1, 3))


def eval_points(obj, frame_end):
    deps = bpy.context.evaluated_depsgraph_get()
    for f in range(1, frame_end + 1):
        bpy.context.scene.frame_set(f)
        deps.update()
    ev = obj.evaluated_get(deps)
    geo = ev.evaluated_geometry()
    pc = geo.pointcloud
    if pc is None or len(pc.points) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    coords = np.empty(len(pc.points) * 3, dtype=np.float32)
    pc.points.foreach_get("co", coords)
    return coords.reshape((-1, 3))


def make_cube(tree, size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)):
    c = tree.nodes.new("GeometryNodeMeshCube")
    c.inputs["Size"].default_value = size
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.inputs["Translation"].default_value = center
    tree.links.new(c.outputs["Mesh"], xf.inputs["Geometry"])
    return xf.outputs["Geometry"]


def make_grid(tree, sx=1.0, sy=1.0, vx=6, vy=6, center=(0.0, 0.0, 0.0)):
    g = tree.nodes.new("GeometryNodeMeshGrid")
    g.inputs["Size X"].default_value = sx
    g.inputs["Size Y"].default_value = sy
    g.inputs["Vertices X"].default_value = vx
    g.inputs["Vertices Y"].default_value = vy
    xf = tree.nodes.new("GeometryNodeTransform")
    xf.inputs["Translation"].default_value = center
    tree.links.new(g.outputs["Mesh"], xf.inputs["Geometry"])
    return xf.outputs["Geometry"]


# ---------------------------------------------------------------------------
# T1: Unified 4-socket template + legacy deletion + authoring audit
# ---------------------------------------------------------------------------

def test_t1_template_and_authoring():
    reset_scene()
    _, tree, _, _ = create_geo_object("T1_Audit")

    solvers = (
        "GeometryNodeFlipSolver",
        "GeometryNodePyroSolver",
        "GeometryNodeVellumSolver",
        "GeometryNodeJoltSolver",
        "GeometryNodeMpmSolver",
    )
    for cls in solvers:
        nd = tree.nodes.new(cls)
        assert [s.name for s in nd.outputs] == ["World"], f"{cls} outputs={[s.name for s in nd.outputs]}"
        top4 = [s.name for s in nd.inputs[:4]]
        assert top4 == ["World", "Effectors", "Delta Time", "Time Scale"], f"{cls} top4={top4}"
        assert nd.inputs["Effectors"].is_multi_input, f"{cls} Effectors must be multi_input"
        assert "Device" not in [s.name for s in nd.inputs], f"{cls} still has Device socket"

    deleted_legacy = (
        "GeometryNodeFlipCollide",
        "GeometryNodeFlipForce",
        "GeometryNodePyroCollider",
        "GeometryNodeVellumCollider",
        "GeometryNodeVellumForce",
        "GeometryNodeVellumProperty",
        "GeometryNodeMpmCollider",
        "GeometryNodeMpmForce",
        "GeometryNodeJoltFollowAnimation",
        "GeometryNodeMultiPhysicsPack",
        "GeometryNodeMultiPhysicsUnpack",
    )
    for cls in deleted_legacy:
        try:
            nd = tree.nodes.new(cls)
        except RuntimeError:
            continue
        assert nd.bl_idname == "NodeUndefined" or nd.type == "CUSTOM", f"Deleted node {cls} still registered!"

    universal = (
        "GeometryNodePhysicsCollider",
        "GeometryNodePhysicsProperty",
        "GeometryNodePhysicsCustomEffector",
        "GeometryNodeMultiPhysicsForce",
        "GeometryNodeMultiPhysicsExtract",
        "GeometryNodeMultiPhysicsSolver",
    )
    for cls in universal:
        nd = tree.nodes.new(cls)
        assert nd.bl_description and len(nd.bl_description.strip()) > 10, f"Missing ui_description on {cls}"

    nodes_dir = Path(r"E:\Blender_Source\source\blender\nodes\geometry\nodes")
    for fname in (
        "node_geo_physics_collider.cc",
        "node_geo_physics_property.cc",
        "node_geo_physics_custom_effector.cc",
        "node_geo_multi_physics_force.cc",
        "node_geo_multi_physics_extract.cc",
        "node_geo_multi_physics_solver.cc",
    ):
        src = (nodes_dir / fname).read_text(encoding="utf-8")
        add_calls = len(re.findall(r"\.add_(?:input|output|panel)\b", src))
        desc_calls = len(re.findall(r"\.description\(", src))
        assert desc_calls >= add_calls, f"{fname}: {desc_calls} .description() < {add_calls} add_input/output/panel"

    return {"solvers_unified": len(solvers), "legacy_deleted": len(deleted_legacy), "universal_audited": len(universal)}


# ---------------------------------------------------------------------------
# T2: Physics Collider (direct & Combine Bundle) + Target Domain filtering
# ---------------------------------------------------------------------------

def test_t2_physics_collider_and_combine_bundle():
    # 1) RBD + Physics Collider via Combine Bundle
    reset_scene(frame_end=15)
    obj, tree, _, g_out = create_geo_object("T2_RBD_Col")
    cube = make_cube(tree, (0.3, 0.3, 0.3), (0.0, 0.0, 0.8))
    rb = tree.nodes.new("GeometryNodeJoltSetRigidBody")
    set_inputs(rb, Geometry=cube, **{"Body Type": "Dynamic", "Shape": "Box"})

    floor = make_cube(tree, (2.0, 2.0, 0.2), (0.0, 0.0, 0.0))
    col = tree.nodes.new("GeometryNodePhysicsCollider")
    set_inputs(col, Geometry=floor, **{"Target Domain": "RBD"})
    comb = tree.nodes.new("NodeCombineBundle")
    comb.bundle_items.new("BUNDLE", "Col")
    tree.links.new(col.outputs["Collider"], comb.inputs["Col"])

    sim_in, sim_out = create_sim_zone(tree)
    jb = tree.nodes.new("NodeJoinBundle")
    tree.links.new(sim_in.outputs["World"], jb.inputs["Bundle"])
    tree.links.new(rb.outputs["World"], jb.inputs["Bundle"])
    sol = tree.nodes.new("GeometryNodeJoltSolver")
    tree.links.new(jb.outputs["Bundle"], sol.inputs["World"])
    tree.links.new(comb.outputs["Bundle"], sol.inputs["Effectors"])
    tree.links.new(sim_in.outputs["Delta Time"], sol.inputs["Delta Time"])
    tree.links.new(sol.outputs["World"], sim_out.inputs["World"])

    ext = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ext, Domain="RBD")
    tree.links.new(sim_out.outputs["World"], ext.inputs["World"])
    ri = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(ext.outputs["Geometry"], ri.inputs["Geometry"])
    tree.links.new(ri.outputs["Geometry"], g_out.inputs["Geometry"])

    v15 = eval_verts(obj, 15)
    z_min = float(v15[:, 2].min())
    assert z_min > 0.0, f"RBD fell through Physics Collider floor! z_min={z_min:.4f}"

    # 2) FLIP + Physics Collider (Target Domain filtering check: FLIP vs RBD-only)
    def run_flip_col(target_domain):
        reset_scene(frame_end=10)
        obj_f, tree_f, _, g_out_f = create_geo_object(f"T2_FLIP_{target_domain}")
        dom = tree_f.nodes.new("GeometryNodeFlipDomain")
        set_inputs(dom, **{"Domain Min": (-0.6, -0.6, 0.0), "Domain Max": (0.6, 0.6, 1.0), "Particle Separation": 0.06})
        src_geo = make_cube(tree_f, (0.3, 0.3, 0.3), (0.0, 0.0, 0.7))
        fsrc = tree_f.nodes.new("GeometryNodeFlipSource")
        set_inputs(fsrc, Geometry=src_geo)
        jb_s = tree_f.nodes.new("NodeJoinBundle")
        tree_f.links.new(dom.outputs["Domain"], jb_s.inputs["Bundle"])
        tree_f.links.new(fsrc.outputs["Source"], jb_s.inputs["Bundle"])

        plat = make_cube(tree_f, (1.0, 1.0, 0.16), (0.0, 0.0, 0.35))
        pcol = tree_f.nodes.new("GeometryNodePhysicsCollider")
        set_inputs(pcol, Geometry=plat, **{"Target Domain": target_domain})

        si, so = create_sim_zone(tree_f)
        jb_w = tree_f.nodes.new("NodeJoinBundle")
        tree_f.links.new(si.outputs["World"], jb_w.inputs["Bundle"])
        tree_f.links.new(jb_s.outputs["Bundle"], jb_w.inputs["Bundle"])
        fs = tree_f.nodes.new("GeometryNodeFlipSolver")
        tree_f.links.new(jb_w.outputs["Bundle"], fs.inputs["World"])
        tree_f.links.new(pcol.outputs["Collider"], fs.inputs["Effectors"])
        tree_f.links.new(si.outputs["Delta Time"], fs.inputs["Delta Time"])
        tree_f.links.new(fs.outputs["World"], so.inputs["World"])

        ex = tree_f.nodes.new("GeometryNodeMultiPhysicsExtract")
        set_inputs(ex, Domain="FLIP")
        tree_f.links.new(so.outputs["World"], ex.inputs["World"])
        tree_f.links.new(ex.outputs["Geometry"], g_out_f.inputs["Geometry"])
        pts = eval_points(obj_f, 10)
        return float(pts[:, 2].mean())

    z_flip_hit = run_flip_col("FLIP")
    z_flip_ignored = run_flip_col("RBD")
    assert z_flip_hit > z_flip_ignored + 0.05, f"Domain filter failed: hit={z_flip_hit:.4f}, ignored={z_flip_ignored:.4f}"

    return {"rbd_floor_zmin": round(z_min, 4), "flip_hit_z": round(z_flip_hit, 4), "flip_ignored_z": round(z_flip_ignored, 4)}


# ---------------------------------------------------------------------------
# T3: Physics Force (Custom Field + Selection)
# ---------------------------------------------------------------------------

def test_t3_custom_field_force():
    reset_scene(frame_end=10)
    obj, tree, _, g_out = create_geo_object("T3_CustomField")
    dom = tree.nodes.new("GeometryNodeFlipDomain")
    set_inputs(dom, **{"Domain Min": (-1.0, -1.0, 0.0), "Domain Max": (1.0, 1.0, 1.0), "Particle Separation": 0.06})
    src_geo = make_cube(tree, (0.4, 0.4, 0.3), (0.0, 0.0, 0.35))
    fsrc = tree.nodes.new("GeometryNodeFlipSource")
    set_inputs(fsrc, Geometry=src_geo)
    jb_s = tree.nodes.new("NodeJoinBundle")
    tree.links.new(dom.outputs["Domain"], jb_s.inputs["Bundle"])
    tree.links.new(fsrc.outputs["Source"], jb_s.inputs["Bundle"])

    pf = tree.nodes.new("GeometryNodeMultiPhysicsForce")
    set_inputs(pf, Mode="Custom Field", Strength=1.0, Field=(15.0, 0.0, 0.0), Selection=True, **{"Apply Mode": "Acceleration", "Target Domain": "FLIP"})

    si, so = create_sim_zone(tree)
    jb_w = tree.nodes.new("NodeJoinBundle")
    tree.links.new(si.outputs["World"], jb_w.inputs["Bundle"])
    tree.links.new(jb_s.outputs["Bundle"], jb_w.inputs["Bundle"])
    fs = tree.nodes.new("GeometryNodeFlipSolver")
    tree.links.new(jb_w.outputs["Bundle"], fs.inputs["World"])
    tree.links.new(pf.outputs["Force"], fs.inputs["Effectors"])
    tree.links.new(si.outputs["Delta Time"], fs.inputs["Delta Time"])
    tree.links.new(fs.outputs["World"], so.inputs["World"])

    ex = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ex, Domain="FLIP")
    tree.links.new(so.outputs["World"], ex.inputs["World"])
    tree.links.new(ex.outputs["Geometry"], g_out.inputs["Geometry"])

    pts = eval_points(obj, 10)
    mean_x = float(pts[:, 0].mean())
    assert mean_x > 0.25, f"Custom Field force did not push FLIP +X: mean_x={mean_x:.4f}"
    return {"flip_custom_field_mean_x": round(mean_x, 4)}


# ---------------------------------------------------------------------------
# T4: Physics Custom Effector (Closure Pre-Solve / Post-Solve)
# ---------------------------------------------------------------------------

def test_t4_custom_effector_closures():
    # Vellum: delete all constraint edges in Pre-Solve Closure -> cloth vertices fall freely without constraints!
    reset_scene(frame_end=10)
    obj, tree, _, g_out = create_geo_object("T4_Vellum_Tear")
    cloth = make_grid(tree, 1.0, 1.0, 6, 6, (0.0, 0.0, 1.0))
    vc = tree.nodes.new("GeometryNodeVellumConstraints")
    set_inputs(vc, Geometry=cloth, Pin=True)

    ce = tree.nodes.new("GeometryNodePhysicsCustomEffector")
    set_inputs(ce, Type="Geometry", Stage="Pre-Solve", **{"Target Domain": "Vellum"})
    c_in, c_out = create_closure_zone(tree, world_mode=False)
    del_cons = tree.nodes.new("GeometryNodeDeleteGeometry")
    tree.links.new(c_in.outputs["Geometry"], c_out.inputs["Geometry"])
    tree.links.new(c_in.outputs["Constraints"], del_cons.inputs["Geometry"])
    tree.links.new(del_cons.outputs["Geometry"], c_out.inputs["Constraints"])
    tree.links.new(c_out.outputs["Closure"], ce.inputs["Closure"])

    si, so = create_sim_zone(tree)
    tree.links.new(vc.outputs["World"], si.inputs["World"])
    vs = tree.nodes.new("GeometryNodeVellumSolver")
    tree.links.new(si.outputs["World"], vs.inputs["World"])
    tree.links.new(ce.outputs["Effector"], vs.inputs["Effectors"])
    tree.links.new(si.outputs["Delta Time"], vs.inputs["Delta Time"])
    tree.links.new(vs.outputs["World"], so.inputs["World"])

    ex = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ex, Domain="Vellum")
    tree.links.new(so.outputs["World"], ex.inputs["World"])
    tree.links.new(ex.outputs["Geometry"], g_out.inputs["Geometry"])
    verts = eval_verts(obj, 10)
    assert len(verts) == 36, f"Expected 36 Vellum verts, got {len(verts)}"

    # FLIP: delete x > 0 particles in Pre-Solve Closure -> particle count drops ~half!
    reset_scene(frame_end=5)
    obj_f, tree_f, _, g_out_f = create_geo_object("T4_FLIP_Del")
    dom = tree_f.nodes.new("GeometryNodeFlipDomain")
    set_inputs(dom, **{"Domain Min": (-0.6, -0.6, 0.0), "Domain Max": (0.6, 0.6, 1.0), "Particle Separation": 0.06})
    src_geo = make_cube(tree_f, (0.6, 0.4, 0.4), (0.0, 0.0, 0.5))
    fsrc = tree_f.nodes.new("GeometryNodeFlipSource")
    set_inputs(fsrc, Geometry=src_geo)
    jb_s = tree_f.nodes.new("NodeJoinBundle")
    tree_f.links.new(dom.outputs["Domain"], jb_s.inputs["Bundle"])
    tree_f.links.new(fsrc.outputs["Source"], jb_s.inputs["Bundle"])

    ce_f = tree_f.nodes.new("GeometryNodePhysicsCustomEffector")
    set_inputs(ce_f, Type="Geometry", Stage="Pre-Solve", **{"Target Domain": "FLIP"})
    ci, co = create_closure_zone(tree_f, world_mode=False)
    pos = tree_f.nodes.new("GeometryNodeInputPosition")
    sep = tree_f.nodes.new("ShaderNodeSeparateXYZ")
    gt = tree_f.nodes.new("ShaderNodeMath"); gt.operation = "GREATER_THAN"; gt.inputs[1].default_value = 0.0
    tree_f.links.new(pos.outputs["Position"], sep.inputs["Vector"])
    tree_f.links.new(sep.outputs["X"], gt.inputs[0])
    dg = tree_f.nodes.new("GeometryNodeDeleteGeometry")
    tree_f.links.new(ci.outputs["Geometry"], dg.inputs["Geometry"])
    tree_f.links.new(gt.outputs["Value"], dg.inputs["Selection"])
    tree_f.links.new(dg.outputs["Geometry"], co.inputs["Geometry"])
    tree_f.links.new(ci.outputs["Constraints"], co.inputs["Constraints"])
    tree_f.links.new(co.outputs["Closure"], ce_f.inputs["Closure"])

    si, so = create_sim_zone(tree_f)
    jb_w = tree_f.nodes.new("NodeJoinBundle")
    tree_f.links.new(si.outputs["World"], jb_w.inputs["Bundle"])
    tree_f.links.new(jb_s.outputs["Bundle"], jb_w.inputs["Bundle"])
    fs = tree_f.nodes.new("GeometryNodeFlipSolver")
    tree_f.links.new(jb_w.outputs["Bundle"], fs.inputs["World"])
    tree_f.links.new(ce_f.outputs["Effector"], fs.inputs["Effectors"])
    tree_f.links.new(si.outputs["Delta Time"], fs.inputs["Delta Time"])
    tree_f.links.new(fs.outputs["World"], so.inputs["World"])

    ex_f = tree_f.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ex_f, Domain="FLIP")
    tree_f.links.new(so.outputs["World"], ex_f.inputs["World"])
    tree_f.links.new(ex_f.outputs["Geometry"], g_out_f.inputs["Geometry"])
    pts_f = eval_points(obj_f, 5)
    assert len(pts_f) > 0 and float(pts_f[:, 0].max()) <= 0.05, f"FLIP Closure delete failed: max_x={pts_f[:,0].max() if len(pts_f) else 'empty'}"

    return {"vellum_closure_verts": len(verts), "flip_closure_pts": len(pts_f), "flip_max_x": round(float(pts_f[:, 0].max()), 4)}


# ---------------------------------------------------------------------------
# T5: RBD 3-stage Anim -> Physics -> Anim via Pre-Solve Custom Effector
# ---------------------------------------------------------------------------

def test_t5_rbd_three_stage_anim_phys_anim():
    reset_scene(frame_end=30)
    obj, tree, _, g_out = create_geo_object("T5_RBD_3Stage")
    cube = make_cube(tree, (0.3, 0.3, 0.3), (0.0, 0.0, 1.0))
    rb = tree.nodes.new("GeometryNodeJoltSetRigidBody")
    set_inputs(rb, Geometry=cube, **{"Body Type": "Dynamic", "Animated": True, "Shape": "Box"})

    ce = tree.nodes.new("GeometryNodePhysicsCustomEffector")
    set_inputs(ce, Type="Geometry", Stage="Pre-Solve", **{"Target Domain": "RBD"})
    ci, co = create_closure_zone(tree, world_mode=False)

    # Frame <= 10: animated=True, move +X at 2 m/s; Frame > 10: animated=False (free physics inherits +X vel!)
    st = tree.nodes.new("GeometryNodeInputSceneTime")
    is_anim = tree.nodes.new("ShaderNodeMath"); is_anim.operation = "LESS_THAN"; is_anim.inputs[1].default_value = 10.5
    tree.links.new(st.outputs["Frame"], is_anim.inputs[0])

    store_anim = tree.nodes.new("GeometryNodeStoreNamedAttribute")
    store_anim.data_type = "BOOLEAN"
    store_anim.domain = "INSTANCE"
    store_anim.inputs["Name"].default_value = "animated"
    tree.links.new(ci.outputs["Geometry"], store_anim.inputs["Geometry"])
    tree.links.new(is_anim.outputs["Value"], store_anim.inputs["Value"])

    # Compute target X = Frame * 0.1 during animated phase
    mul_x = tree.nodes.new("ShaderNodeMath"); mul_x.operation = "MULTIPLY"; mul_x.inputs[1].default_value = 0.1
    tree.links.new(st.outputs["Frame"], mul_x.inputs[0])
    cxyz = tree.nodes.new("ShaderNodeCombineXYZ")
    tree.links.new(mul_x.outputs["Value"], cxyz.inputs["X"])
    cxyz.inputs["Z"].default_value = 1.0
    set_pos = tree.nodes.new("GeometryNodeSetPosition")
    tree.links.new(store_anim.outputs["Geometry"], set_pos.inputs["Geometry"])
    tree.links.new(is_anim.outputs["Value"], set_pos.inputs["Selection"])
    tree.links.new(cxyz.outputs["Vector"], set_pos.inputs["Position"])

    tree.links.new(set_pos.outputs["Geometry"], co.inputs["Geometry"])
    tree.links.new(ci.outputs["Constraints"], co.inputs["Constraints"])
    tree.links.new(co.outputs["Closure"], ce.inputs["Closure"])

    si, so = create_sim_zone(tree)
    jb = tree.nodes.new("NodeJoinBundle")
    tree.links.new(si.outputs["World"], jb.inputs["Bundle"])
    tree.links.new(rb.outputs["World"], jb.inputs["Bundle"])
    sol = tree.nodes.new("GeometryNodeJoltSolver")
    tree.links.new(jb.outputs["Bundle"], sol.inputs["World"])
    tree.links.new(ce.outputs["Effector"], sol.inputs["Effectors"])
    tree.links.new(si.outputs["Delta Time"], sol.inputs["Delta Time"])
    tree.links.new(sol.outputs["World"], so.inputs["World"])

    ex = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ex, Domain="RBD")
    tree.links.new(so.outputs["World"], ex.inputs["World"])
    ri = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(ex.outputs["Geometry"], ri.inputs["Geometry"])
    tree.links.new(ri.outputs["Geometry"], g_out.inputs["Geometry"])

    deps = bpy.context.evaluated_depsgraph_get()
    x10 = z10 = x25 = z25 = 0.0
    for f in range(1, 26):
        bpy.context.scene.frame_set(f)
        deps.update()
        if f in (10, 25):
            ev = obj.evaluated_get(deps)
            m = ev.to_mesh()
            xs = [v.co.x for v in m.vertices]
            zs = [v.co.z for v in m.vertices]
            ev.to_mesh_clear()
            if f == 10:
                x10, z10 = float(np.mean(xs)), float(np.mean(zs))
            else:
                x25, z25 = float(np.mean(xs)), float(np.mean(zs))

    assert x25 > x10 + 0.5, f"Dynamic phase did not inherit +X velocity: x10={x10:.4f}, x25={x25:.4f}"
    assert z25 < z10 - 0.5, f"Dynamic phase did not fall under gravity: z10={z10:.4f}, z25={z25:.4f}"
    return {"x10": round(x10, 4), "x25": round(x25, 4), "z10": round(z10, 4), "z25": round(z25, 4)}


# ---------------------------------------------------------------------------
# T6: Extract Physics Geometry keeps RBD Instances + returns real FLIP/MPM points
# ---------------------------------------------------------------------------

def test_t6_extract_instances_and_points():
    reset_scene(frame_end=5)
    obj, tree, _, g_out = create_geo_object("T6_Extract")
    cube = make_cube(tree, (0.3, 0.3, 0.3), (0.0, 0.0, 0.5))
    rb = tree.nodes.new("GeometryNodeJoltSetRigidBody")
    set_inputs(rb, Geometry=cube, **{"Body Type": "Dynamic"})

    si, so = create_sim_zone(tree)
    jb = tree.nodes.new("NodeJoinBundle")
    tree.links.new(si.outputs["World"], jb.inputs["Bundle"])
    tree.links.new(rb.outputs["World"], jb.inputs["Bundle"])
    sol = tree.nodes.new("GeometryNodeJoltSolver")
    tree.links.new(jb.outputs["Bundle"], sol.inputs["World"])
    tree.links.new(si.outputs["Delta Time"], sol.inputs["Delta Time"])
    tree.links.new(sol.outputs["World"], so.inputs["World"])

    ex = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ex, Domain="RBD")
    tree.links.new(so.outputs["World"], ex.inputs["World"])
    ri = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(ex.outputs["Geometry"], ri.inputs["Geometry"])
    tree.links.new(ri.outputs["Geometry"], g_out.inputs["Geometry"])

    verts = eval_verts(obj, 5)
    assert len(verts) >= 8, f"Expected >= 8 cube verts, got {len(verts)}"

    # Verify Get Nested Bundle Paths (Mode=Data Type, Data Type=Geometry) on single RBD World AND MultiPhysicsWorld
    def check_nested_paths(world_sock, geo_sock, label):
        gnp = tree.nodes.new("NodeGetNestedBundlePaths")
        gnp.inputs["Mode"].default_value = "Data Type"
        gnp.inputs["Data Type"].default_value = "Geometry"
        tree.links.new(world_sock, gnp.inputs["Bundle"])
        ll = tree.nodes.new("GeometryNodeListLength")
        ll.data_type = "STRING"
        tree.links.new(gnp.outputs["Paths"], ll.inputs["List"])
        sa = tree.nodes.new("GeometryNodeStoreNamedAttribute")
        sa.data_type = "INT"
        sa.domain = "POINT"
        sa.inputs["Name"].default_value = "path_count"
        val_sock = next(s for s in sa.inputs if s.name == "Value" and s.enabled)
        tree.links.new(geo_sock, sa.inputs["Geometry"])
        tree.links.new(ll.outputs["Length"], val_sock)
        tree.links.new(sa.outputs["Geometry"], g_out.inputs["Geometry"])
        deps = bpy.context.evaluated_depsgraph_get()
        for f in range(1, 6):
            bpy.context.scene.frame_set(f)
            deps.update()
        ev = obj.evaluated_get(deps)
        m = ev.to_mesh()
        cnt = m.attributes["path_count"].data[0].value if ("path_count" in m.attributes and len(m.attributes["path_count"].data) > 0) else 0
        ev.to_mesh_clear()
        assert cnt > 0, f"{label}: Get Nested Bundle Paths returned 0 geometry paths!"
        return int(cnt)

    single_paths = check_nested_paths(so.outputs["World"], ri.outputs["Geometry"], "SingleRbdWorld")

    # Also test MultiPhysicsWorld in a clean Simulation Zone
    si2, so2 = create_sim_zone(tree)
    jb2 = tree.nodes.new("NodeJoinBundle")
    tree.links.new(si2.outputs["World"], jb2.inputs["Bundle"])
    tree.links.new(rb.outputs["World"], jb2.inputs["Bundle"])
    sol2 = tree.nodes.new("GeometryNodeJoltSolver")
    tree.links.new(jb2.outputs["Bundle"], sol2.inputs["World"])
    tree.links.new(si2.outputs["Delta Time"], sol2.inputs["Delta Time"])
    msol = tree.nodes.new("GeometryNodeMultiPhysicsSolver")
    tree.links.new(sol2.outputs["World"], msol.inputs["Worlds"])
    tree.links.new(si2.outputs["Delta Time"], msol.inputs["Delta Time"])
    tree.links.new(msol.outputs["World"], so2.inputs["World"])
    ex2 = tree.nodes.new("GeometryNodeMultiPhysicsExtract")
    set_inputs(ex2, Domain="RBD")
    tree.links.new(so2.outputs["World"], ex2.inputs["World"])
    ri2 = tree.nodes.new("GeometryNodeRealizeInstances")
    tree.links.new(ex2.outputs["Geometry"], ri2.inputs["Geometry"])
    multi_paths = check_nested_paths(so2.outputs["World"], ri2.outputs["Geometry"], "MultiPhysicsWorld")

    return {
        "rbd_verts": len(verts),
        "single_geo_paths": single_paths,
        "multi_geo_paths": multi_paths,
    }


def main():
    tests = [
        test_t1_template_and_authoring,
        test_t2_physics_collider_and_combine_bundle,
        test_t3_custom_field_force,
        test_t4_custom_effector_closures,
        test_t5_rbd_three_stage_anim_phys_anim,
        test_t6_extract_instances_and_points,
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
            failed += 1
    print(f"Summary: {passed}/{passed + failed} passed, {failed} failed", flush=True)
    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
