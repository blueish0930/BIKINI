# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Headless numerical verification tests for the 14 new Houdini 22 / KineFX-grade Armature Geometry Nodes."""

import json
import math
import traceback
from pathlib import Path

import bpy
from mathutils import Euler, Matrix, Vector


def active_socket(sockets, name):
    return next(sock for sock in sockets if sock.name == name and sock.enabled)


def mesh_object(name, verts, faces=()):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


class Graph:
    def __init__(self, obj, name):
        self.obj = obj
        self.tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
        for direction in ("INPUT", "OUTPUT"):
            self.tree.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
        self.input = self.node("NodeGroupInput").outputs["Geometry"]
        self.output = self.node("NodeGroupOutput").inputs["Geometry"]
        self.mod = obj.modifiers.new(name, "NODES")
        self.mod.node_group = self.tree

    def node(self, type_id, **values):
        n = self.tree.nodes.new(type_id)
        self.set(n, **values)
        return n

    def geo(self, type_suffix, **values):
        return self.node("GeometryNode" + type_suffix, **values)

    def set(self, node, **values):
        for name, value in values.items():
            self.put(active_socket(node.inputs, name.replace("_", " ")), value)

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def eval(self, output):
        self.put(self.output, output)
        bpy.context.view_layer.update()
        return self.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())

    def eval_mesh(self, output):
        eo = self.eval(output)
        m = eo.to_mesh()
        coords = [Vector(v.co) for v in m.vertices]
        eo.to_mesh_clear()
        return coords

    def transform(self, translation=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)):
        n = self.node("FunctionNodeCombineTransform", Translation=translation, Scale=scale)
        if any(abs(a) > 1e-8 for a in euler):
            rot = self.node("FunctionNodeEulerToRotation", Euler=euler)
            self.put(n.inputs["Rotation"], rot.outputs[0])
        return n.outputs[0]

    def bone(self, name, head=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0), length=1.0):
        return self.geo("CreateBone", Name=name, Transform=self.transform(head, euler), Length=length).outputs[0]

    def join(self, *geoms):
        n = self.geo("JoinGeometry")
        for g in reversed(geoms):
            self.put(n.inputs[0], g)
        return n.outputs[0]

    def set_parent(self, arm, child_idx, parent_idx):
        n = self.geo("SetBoneParent", Armature=arm, Selection=self.index_is(child_idx))
        self.put(n.inputs["Parent Index"], parent_idx)
        return n.outputs[0]

    def index_is(self, idx):
        cmp = self.node("FunctionNodeCompare")
        cmp.data_type = "INT"
        cmp.operation = "EQUAL"
        self.set(cmp, A=self.geo("InputIndex").outputs[0], B=idx)
        return cmp.outputs["Result"]

    def bone_count(self, arm):
        n = self.geo("AttributeDomainSize", Geometry=arm)
        n.component = "ARMATURE"
        return n.outputs["Bone Count"]

    def sample_bone(self, arm, data_type, field, index):
        n = self.geo("SampleIndex")
        n.data_type = data_type
        n.domain = "BONE"
        self.set(n, Geometry=arm, Index=index)
        self.put(active_socket(n.inputs, "Value"), field)
        return n.outputs["Value"]

    def store(self, geom, name, data_type, value, domain="POINT"):
        n = self.geo("StoreNamedAttribute")
        n.data_type = data_type
        n.domain = domain
        self.set(n, Geometry=geom, Name=name, Value=value)
        return n.outputs[0]

    def probe(self, fields):
        data = self.input
        for name, data_type, output in fields:
            data = self.store(data, name, data_type, output)
        eo = self.eval(data)
        m = eo.to_mesh()
        try:
            assert len(m.vertices) > 0
            out = {}
            for name, data_type, _ in fields:
                attr = m.attributes[name].data[0]
                if data_type == "FLOAT_VECTOR":
                    out[name] = list(attr.vector)
                elif data_type == "FLOAT4X4":
                    out[name] = list(attr.value)
                else:
                    out[name] = attr.value
            return out
        finally:
            eo.to_mesh_clear()

    def build_2bone_arm(self, bend_z=0.0):
        b0 = self.bone("upper", (0.0, 0.0, 0.0), length=1.0)
        b1 = self.bone("lower", (0.0, 1.0, 0.0), length=1.0)
        arm = self.join(b0, b1)
        arm = self.set_parent(arm, 1, 0)
        if abs(bend_z) > 1e-8:
            arm = self.geo(
                "SetBoneTransform",
                Armature=arm,
                Selection=self.index_is(1),
                Transform=self.transform((0.0, 1.0, 0.0), (0.0, 0.0, bend_z)),
            ).outputs[0]
        return arm


def make_cylinder_mesh(g, radius=0.2, depth=2.0, center=(0.0, 1.0, 0.0)):
    cyl = g.geo("MeshCylinder", Vertices=16, Side_Segments=12, Radius=radius, Depth=depth)
    # Rotate cylinder from Z to Y axis so it aligns with bones along +Y
    return g.geo(
        "Transform",
        Geometry=cyl.outputs["Mesh"],
        Translation=center,
        Rotation=(-math.pi / 2.0, 0.0, 0.0),
    ).outputs[0]


def make_sim_zone(g):
    sim_in = g.node("GeometryNodeSimulationInput")
    sim_out = g.node("GeometryNodeSimulationOutput")
    sim_in.pair_with_output(sim_out)
    return sim_in, sim_out


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 40
    bpy.context.scene.render.fps = 24
    bpy.context.scene.frame_set(1)


# ---------------------------------------------------------------------------
# 1. Bone Capture: BIHARMONIC, PROXIMITY, RIGID_SHELL
# ---------------------------------------------------------------------------
def test_bone_capture_modes():
    reset_scene()
    results = {}

    for method in ("Biharmonic", "Proximity"):
        obj = mesh_object(f"cap_{method}", [(0, 0, 0)])
        g = Graph(obj, f"TestCapture_{method}")
        mesh = make_cylinder_mesh(g)
        arm = g.build_2bone_arm(bend_z=math.radians(45.0))
        cap = g.geo("BoneCapture", Mesh=mesh, Armature=arm, Method=method)
        deformed = g.geo("BoneDeform", Mesh=cap.outputs["Mesh"], Armature=arm, Method="Linear Blend (LBS)")
        rest_coords = g.eval_mesh(mesh)
        def_coords = g.eval_mesh(deformed.outputs["Mesh"])
        assert len(def_coords) == len(rest_coords) and len(def_coords) > 20
        assert all(all(math.isfinite(x) for x in v) for v in def_coords)
        max_disp = max((a - b).length for a, b in zip(rest_coords, def_coords))
        assert max_disp > 0.15, f"{method} did not deform mesh: max_disp={max_disp}"
        results[method.lower() + "_max_disp"] = round(max_disp, 4)

    # RIGID_SHELL: two disconnected cubes near bone 0 and bone 1 -> each shell moves rigidly!
    obj = mesh_object("cap_rigid", [(0, 0, 0)])
    g = Graph(obj, "TestCapture_RigidShell")
    c0 = g.geo("MeshCube", Size=(0.4, 0.4, 0.4))
    c0 = g.geo("Transform", Geometry=c0.outputs["Mesh"], Translation=(0.0, 0.4, 0.0)).outputs[0]
    c1 = g.geo("MeshCube", Size=(0.4, 0.4, 0.4))
    c1 = g.geo("Transform", Geometry=c1.outputs["Mesh"], Translation=(0.0, 1.5, 0.0)).outputs[0]
    shells = g.join(c0, c1)
    arm = g.build_2bone_arm(bend_z=math.radians(60.0))
    cap = g.geo("BoneCapture", Mesh=shells, Armature=arm, Method="Rigid Shell")
    deformed = g.geo("BoneDeform", Mesh=cap.outputs["Mesh"], Armature=arm, Method="Linear Blend (LBS)")
    rest_c = g.eval_mesh(shells)
    def_c = g.eval_mesh(deformed.outputs["Mesh"])
    assert len(rest_c) == 16 and len(def_c) == 16
    # Shell 0 (verts 0..7) is bound 100% to unmoved bone 0 -> zero displacement
    s0_disp = max((a - b).length for a, b in zip(rest_c[:8], def_c[:8]))
    # Shell 1 (verts 8..15) is bound 100% to rotated bone 1 -> rigid transform preserves all pairwise distances!
    s1_disp = max((a - b).length for a, b in zip(rest_c[8:], def_c[8:]))
    max_edge_err = 0.0
    for i in range(8, 16):
        for j in range(i + 1, 16):
            d0 = (rest_c[i] - rest_c[j]).length
            d1 = (def_c[i] - def_c[j]).length
            max_edge_err = max(max_edge_err, abs(d0 - d1))
    assert s0_disp < 1e-4, f"Shell 0 moved unexpectedly: {s0_disp}"
    assert s1_disp > 0.25, f"Shell 1 did not follow bone 1: {s1_disp}"
    assert max_edge_err < 1e-4, f"Shell 1 stretched (not rigid!): err={max_edge_err}"
    results["rigid_shell_s0_disp"] = round(s0_disp, 6)
    results["rigid_shell_s1_disp"] = round(s1_disp, 4)
    results["rigid_shell_rigidity_err"] = round(max_edge_err, 6)
    return results


# ---------------------------------------------------------------------------
# 2. Bone Capture Correct & Bone Capture Mirror
# ---------------------------------------------------------------------------
def test_capture_correct_and_mirror():
    reset_scene()
    # Capture Correct: smooth + prune + max influences + normalize on Proximity capture
    obj = mesh_object("cap_corr", [(0, 0, 0)])
    g = Graph(obj, "TestCaptureCorrect")
    mesh = make_cylinder_mesh(g)
    arm = g.build_2bone_arm(bend_z=math.radians(50.0))
    cap = g.geo("BoneCapture", Mesh=mesh, Armature=arm, Method="Proximity", Falloff_Radius=0.15)
    corr = g.geo(
        "BoneCaptureCorrect",
        Mesh=cap.outputs["Mesh"],
        Smooth_Iterations=4,
        Smooth_Factor=0.5,
        Prune_Threshold=0.01,
        Max_Influences=2,
        Normalize=True,
    )
    def_raw = g.eval_mesh(g.geo("BoneDeform", Mesh=cap.outputs["Mesh"], Armature=arm).outputs["Mesh"])
    def_cor = g.eval_mesh(g.geo("BoneDeform", Mesh=corr.outputs["Mesh"], Armature=arm).outputs["Mesh"])
    diff = max((a - b).length for a, b in zip(def_raw, def_cor))
    assert diff > 0.005, f"Capture Correct smoothing had no visible effect: diff={diff}"

    # Capture Mirror: create symmetric mesh, capture ONLY +X bone arm.L, mirror +X -> -X with Flip Bone Names
    obj2 = mesh_object("cap_mir", [(0, 0, 0)])
    g2 = Graph(obj2, "TestCaptureMirror")
    left_box = g2.geo("Transform", Geometry=g2.geo("MeshCube", Size=(0.4, 0.4, 0.4)).outputs["Mesh"], Translation=(1.0, 0.0, 0.0)).outputs[0]
    right_box = g2.geo("Transform", Geometry=g2.geo("MeshCube", Size=(0.4, 0.4, 0.4)).outputs["Mesh"], Translation=(-1.0, 0.0, 0.0)).outputs[0]
    sym_mesh = g2.join(left_box, right_box)
    arm_l = g2.bone("arm.L", (1.0, 0.0, 0.0), length=1.0)
    arm_r = g2.bone("arm.R", (-1.0, 0.0, 0.0), length=1.0)
    # Move ONLY arm.R in pose so if mirror flips arm.L -> arm.R, the -X box moves!
    arm_r_moved = g2.geo("SetBoneTransform", Armature=arm_r, Transform=g2.transform((-1.0, 0.0, 1.0))).outputs[0]
    arm_both = g2.join(arm_l, arm_r_moved)
    # Capture only against arm.L so all verts initially get arm.L
    cap_l = g2.geo("BoneCapture", Mesh=sym_mesh, Armature=arm_l, Method="Rigid Shell")
    mir = g2.geo(
        "BoneCaptureMirror",
        Mesh=cap_l.outputs["Mesh"],
        Axis="X",
        Direction="Positive to Negative",
        Search_Tolerance=0.05,
        Flip_Bone_Names=True,
    )
    rest_m = g2.eval_mesh(sym_mesh)
    def_m = g2.eval_mesh(g2.geo("BoneDeform", Mesh=mir.outputs["Mesh"], Armature=arm_both).outputs["Mesh"])
    # +X box vertices should stay at Z~0; -X box vertices should move by +1.0 in Z!
    pos_x_dz = max(abs(b.z - a.z) for a, b in zip(rest_m, def_m) if a.x > 0.0)
    neg_x_dz = min(b.z - a.z for a, b in zip(rest_m, def_m) if a.x < 0.0)
    assert pos_x_dz < 1e-4, f"+X side moved unexpectedly: {pos_x_dz}"
    assert neg_x_dz > 0.95, f"-X side did not receive mirrored arm.R weights: dz={neg_x_dz}"
    return {"correct_smooth_diff": round(diff, 4), "mirror_neg_x_dz": round(neg_x_dz, 4)}


# ---------------------------------------------------------------------------
# 3. Orient Bones, Mirror Armature (SKELETON & POSE), Rig Doctor
# ---------------------------------------------------------------------------
def test_skeleton_utilities():
    reset_scene()
    # 3a. Orient Bones
    obj = mesh_object("orient", [(0, 0, 0)])
    g = Graph(obj, "TestOrientBones")
    # Parent rotated badly by 45 deg Z, child sits at (0, 1, 0)
    b0 = g.bone("root", (0.0, 0.0, 0.0), euler=(0.0, 0.0, math.radians(45.0)), length=1.0)
    b1 = g.bone("child", (0.0, 1.0, 0.0), euler=(0.0, 0.0, 0.0), length=1.0)
    arm = g.set_parent(g.join(b0, b1), 1, 0)
    oriented = g.geo("OrientBones", Armature=arm, Aim_Mode="To Child", Up_Vector=(0.0, 0.0, 1.0)).outputs[0]
    m0 = g.sample_bone(oriented, "FLOAT4X4", g.geo("InputBoneWorldTransform").outputs[0], 0)
    # Transform local (0, 1, 0) by m0 -> should be (0, 1, 0) pointing straight at child!
    tip = g.node("FunctionNodeTransformPoint", Transform=m0, Vector=(0.0, 1.0, 0.0)).outputs[0]
    res = g.probe([("count", "INT", g.bone_count(oriented)), ("tip", "FLOAT_VECTOR", tip)])
    assert res["count"] == 2 and abs(res["tip"][0]) < 1e-3 and abs(res["tip"][1] - 1.0) < 1e-3 and abs(res["tip"][2]) < 1e-3, res

    # 3b. Mirror Armature (SKELETON + POSE)
    obj2 = mesh_object("mir_arm", [(0, 0, 0)])
    g2 = Graph(obj2, "TestMirrorArmature")
    u_l = g2.bone("upper_arm.L", (0.5, 0.0, 1.0), length=0.6)
    f_l = g2.bone("forearm.L", (0.5, 0.6, 1.0), length=0.5)
    left_arm = g2.set_parent(g2.join(u_l, f_l), 1, 0)
    skel = g2.geo("MirrorArmature", Armature=left_arm, Mode="Skeleton", Axis="X", Flip_Bone_Names=True, Keep_Original=True).outputs[0]
    # Pose upper_arm.L with translation (0.5, 0.0, 1.5), then mirror POSE across X!
    posed = g2.geo("SetBoneTransform", Armature=skel, Selection=g2.index_is(0), Transform=g2.transform((0.5, 0.2, 1.5))).outputs[0]
    mir_pose = g2.geo("MirrorArmature", Armature=posed, Selection=g2.index_is(0), Mode="Pose", Axis="X", Flip_Bone_Names=True).outputs[0]
    m2 = g2.sample_bone(mir_pose, "FLOAT4X4", g2.geo("InputBoneWorldTransform").outputs[0], 2)
    t2 = g2.node("FunctionNodeSeparateTransform", Transform=m2).outputs["Translation"]
    p3 = g2.sample_bone(skel, "INT", g2.geo("InputBoneParentIndex").outputs[0], 3)
    res2 = g2.probe([
        ("count", "INT", g2.bone_count(skel)),
        ("p3", "INT", p3),
        ("t2", "FLOAT_VECTOR", t2),
    ])
    assert res2["count"] == 4, f"Expected 4 mirrored bones, got {res2['count']}"
    assert res2["p3"] == 2, f"Expected forearm.R parent=2, got {res2['p3']}"
    assert abs(res2["t2"][0] - (-0.5)) < 1e-3 and abs(res2["t2"][2] - 1.5) < 1e-3, f"Mirrored pose wrong: {res2['t2']}"

    # 3c. Rig Doctor
    obj3 = mesh_object("rig_doc", [(0, 0, 0)])
    g3 = Graph(obj3, "TestRigDoctor")
    # Duplicate names, cycle (0 -> 1 -> 0), tiny bone length 0.0001
    d0 = g3.bone("dup", (0.0, 0.0, 0.0), length=0.0001)
    d1 = g3.bone("dup", (0.0, 1.0, 0.0), length=1.0)
    broken = g3.join(d0, d1)
    broken = g3.set_parent(broken, 0, 1)
    broken = g3.set_parent(broken, 1, 0)
    fixed = g3.geo("RigDoctor", Armature=broken, Min_Bone_Length=0.05).outputs[0]
    p0_fix = g3.sample_bone(fixed, "INT", g3.geo("InputBoneParentIndex").outputs[0], 0)
    p1_fix = g3.sample_bone(fixed, "INT", g3.geo("InputBoneParentIndex").outputs[0], 1)
    len0 = g3.sample_bone(fixed, "FLOAT", g3.geo("InputBoneLength").outputs[0], 0)
    res3 = g3.probe([("p0", "INT", p0_fix), ("p1", "INT", p1_fix), ("len0", "FLOAT", len0)])
    assert not (res3["p0"] == 1 and res3["p1"] == 0), f"Cycle not broken: {res3}"
    assert res3["len0"] >= 0.049, f"Degenerate bone length not clamped: {res3['len0']}"
    return {"orient_tip": [round(x, 4) for x in res["tip"]], "mirror_count": res2["count"], "doctor_len0": round(res3["len0"], 4)}


# ---------------------------------------------------------------------------
# 4. Reverse Foot, Stabilize Joint, Smooth Bone Motion
# ---------------------------------------------------------------------------
def test_rig_control_nodes():
    reset_scene()
    # 4a. Reverse Foot
    obj = mesh_object("rev_foot", [(0, 0, 0)])
    g = Graph(obj, "TestReverseFoot")
    thigh = g.bone("thigh", (0.0, 0.0, 1.6), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.8)
    shin = g.bone("shin", (0.0, 0.0, 0.8), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.7)
    foot = g.bone("foot", (0.0, 0.0, 0.1), euler=(0.0, 0.0, 0.0), length=0.22)
    toe = g.bone("toe", (0.0, 0.22, 0.1), euler=(0.0, 0.0, 0.0), length=0.10)
    leg = g.join(thigh, shin, foot, toe)
    leg = g.set_parent(leg, 1, 0)
    leg = g.set_parent(leg, 2, 1)
    leg = g.set_parent(leg, 3, 2)
    rolled = g.geo(
        "ReverseFoot",
        Armature=leg,
        Foot_Bone="foot",
        Toe_Bone="toe",
        Heel_Pivot=(0.0, -0.08, -0.1),
        Toe_Pivot=(0.0, 0.10, -0.1),
        Foot_Roll=math.radians(35.0),
        Toe_Break_Angle=math.radians(25.0),
        Solve_Leg_IK=True,
    ).outputs[0]
    m_foot_before = g.sample_bone(leg, "FLOAT4X4", g.geo("InputBoneWorldTransform").outputs[0], 2)
    m_foot_after = g.sample_bone(rolled, "FLOAT4X4", g.geo("InputBoneWorldTransform").outputs[0], 2)
    t_b = g.node("FunctionNodeSeparateTransform", Transform=m_foot_before).outputs["Translation"]
    t_a = g.node("FunctionNodeSeparateTransform", Transform=m_foot_after).outputs["Translation"]
    res_rf = g.probe([("before", "FLOAT_VECTOR", t_b), ("after", "FLOAT_VECTOR", t_a)])
    rf_disp = (Vector(res_rf["after"]) - Vector(res_rf["before"])).length
    assert rf_disp > 0.02 and all(math.isfinite(x) for x in res_rf["after"]), f"Reverse foot did not move: {res_rf}"

    # 4b. Stabilize Joint (Simulation Zone across frames 1..5 with slow near-floor foot slide)
    obj2 = mesh_object("stab", [(0, 0, 0)])
    g2 = Graph(obj2, "TestStabilizeJoint")
    sim_in, sim_out = make_sim_zone(g2)
    frame = g2.geo("InputSceneTime").outputs["Frame"]
    # Slow slide: X = (frame - 1) * 0.005 (speed = 0.005 < threshold 0.02), Z = 0.02 (< tolerance 0.08)
    slide_x = g2.node("ShaderNodeMath")
    slide_x.operation = "MULTIPLY"
    g2.put(slide_x.inputs[0], frame)
    g2.put(slide_x.inputs[1], 0.005)
    pos_vec = g2.node("ShaderNodeCombineXYZ", X=slide_x.outputs[0], Y=0.0, Z=0.02).outputs[0]
    base_arm = g2.bone("foot", (0.0, 0.0, 0.02), length=0.25)
    g2.put(sim_in.inputs["Geometry"], base_arm)
    driven = g2.geo("SetBoneTransform", Armature=sim_in.outputs["Geometry"], Transform=g2.transform(pos_vec)).outputs[0]
    stab = g2.geo(
        "StabilizeJoint",
        Armature=driven,
        Speed_Threshold=0.03,
        Release_Distance=0.2,
        Floor_Height=0.0,
        Lock_Height_Tolerance=0.08,
        Solve_Leg_IK=False,
    ).outputs[0]
    g2.put(sim_out.inputs["Geometry"], stab)
    m_f = g2.sample_bone(sim_out.outputs["Geometry"], "FLOAT4X4", g2.geo("InputBoneWorldTransform").outputs[0], 0)
    t_f = g2.node("FunctionNodeSeparateTransform", Transform=m_f).outputs["Translation"]
    out_geo = g2.store(g2.input, "pos", "FLOAT_VECTOR", t_f)
    g2.put(g2.output, out_geo)
    positions = []
    for f in range(1, 6):
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        eo = obj2.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = eo.to_mesh()
        positions.append(Vector(m.attributes["pos"].data[0].vector))
        eo.to_mesh_clear()
    # Between frames 2 and 5, locked foot should move far less than raw 0.015 slide
    stab_drift = (positions[-1] - positions[1]).length
    assert stab_drift < 0.008, f"Stabilize Joint did not pin slow foot: positions={positions}"

    # 4c. Smooth Bone Motion (Simulation Zone step response)
    obj3 = mesh_object("smooth", [(0, 0, 0)])
    g3 = Graph(obj3, "TestSmoothBoneMotion")
    sim_in3, sim_out3 = make_sim_zone(g3)
    frame3 = g3.geo("InputSceneTime").outputs["Frame"]
    gt1 = g3.node("FunctionNodeCompare")
    gt1.data_type = "FLOAT"
    gt1.operation = "GREATER_THAN"
    g3.set(gt1, A=frame3, B=1.5)
    # Jump X from 0.0 on frame 1 to 1.0 on frame >= 2
    sw = g3.geo("Switch", Switch=gt1.outputs["Result"])
    sw.input_type = "FLOAT"
    g3.put(active_socket(sw.inputs, "False"), 0.0)
    g3.put(active_socket(sw.inputs, "True"), 1.0)
    vec3 = g3.node("ShaderNodeCombineXYZ", X=sw.outputs[0], Y=0.0, Z=0.0).outputs[0]
    b_init = g3.bone("head", (0.0, 0.0, 0.0), length=0.5)
    g3.put(sim_in3.inputs["Geometry"], b_init)
    driven3 = g3.geo("SetBoneTransform", Armature=sim_in3.outputs["Geometry"], Transform=g3.transform(vec3)).outputs[0]
    smoothed = g3.geo("SmoothBoneMotion", Armature=driven3, Smooth_Factor=0.6).outputs[0]
    g3.put(sim_out3.inputs["Geometry"], smoothed)
    m3 = g3.sample_bone(sim_out3.outputs["Geometry"], "FLOAT4X4", g3.geo("InputBoneWorldTransform").outputs[0], 0)
    t3 = g3.node("FunctionNodeSeparateTransform", Transform=m3).outputs["Translation"]
    g3.put(g3.output, g3.store(g3.input, "pos", "FLOAT_VECTOR", t3))
    xs = []
    for f in range(1, 5):
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        eo = obj3.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = eo.to_mesh()
        xs.append(m.attributes["pos"].data[0].vector[0])
        eo.to_mesh_clear()
    # Frame 1 ~ 0.0, Frame 2 should be strictly between 0.1 and 0.9 (filtered!), monotonically increasing
    assert 0.05 < xs[1] < 0.95 and xs[1] < xs[2] < xs[3], f"Smooth Bone Motion did not filter step: xs={xs}"
    return {"reverse_foot_disp": round(rf_disp, 4), "stabilize_drift": round(stab_drift, 5), "smooth_xs": [round(x, 4) for x in xs]}


# ---------------------------------------------------------------------------
# 5. Bone Ragdoll Solver & Dem Bones Skinning Converter
# ---------------------------------------------------------------------------
def test_ragdoll_and_dembones():
    reset_scene()
    # 5a. Bone Ragdoll Solver: 3-bone chain dropped from Z=1.5 onto floor Z=0.0
    obj = mesh_object("ragdoll", [(0, 0, 0)])
    g = Graph(obj, "TestRagdoll")
    sim_in, sim_out = make_sim_zone(g)
    r0 = g.bone("spine0", (0.0, 0.0, 1.2), length=0.4)
    r1 = g.bone("spine1", (0.0, 0.4, 1.2), length=0.4)
    r2 = g.bone("spine2", (0.0, 0.8, 1.2), length=0.4)
    chain = g.set_parent(g.set_parent(g.join(r0, r1, r2), 1, 0), 2, 1)
    g.put(sim_in.inputs["Geometry"], chain)
    rag = g.geo(
        "BoneRagdollSolver",
        Armature=sim_in.outputs["Geometry"],
        Floor_Height=0.0,
        Use_Floor=True,
        Capsule_Radius=0.06,
        Delta_Time=1.0 / 24.0,
        Substeps=6,
        Gravity=(0.0, 0.0, -9.81),
    ).outputs[0]
    g.put(sim_out.inputs["Geometry"], rag)
    m0 = g.sample_bone(sim_out.outputs["Geometry"], "FLOAT4X4", g.geo("InputBoneWorldTransform").outputs[0], 0)
    t0 = g.node("FunctionNodeSeparateTransform", Transform=m0).outputs["Translation"]
    g.put(g.output, g.store(g.input, "zpos", "FLOAT_VECTOR", t0))
    zs = []
    for f in range(1, 20):
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        eo = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = eo.to_mesh()
        zs.append(m.attributes["zpos"].data[0].vector[2])
        eo.to_mesh_clear()
    assert zs[-1] < zs[0] - 0.3, f"Ragdoll did not fall under gravity: z0={zs[0]}, z_end={zs[-1]}"
    assert min(zs) >= -0.02, f"Ragdoll penetrated floor: min_z={min(zs)}"

    # 5c. Branching humanoid-like skeleton (disconnected hips/shoulders + spine/limbs + digits)
    # colliding against Floor + UV Sphere with tight 30deg joint limits over 120 frames.
    bpy.context.scene.frame_end = 125
    bpy.context.scene.frame_set(1)
    obj_h = mesh_object("ragdoll_humanoid", [(0, 0, 0)])
    gh = Graph(obj_h, "TestRagdollHumanoid")
    sim_in_h, sim_out_h = make_sim_zone(gh)
    bones_h = [
        gh.bone("pelvis", (0.0, 0.0, 1.10), euler=(math.pi / 2.0, 0.0, 0.0), length=0.14),
        gh.bone("spine0", (0.0, 0.0, 1.25), euler=(math.pi / 2.0, 0.0, 0.0), length=0.16),
        gh.bone("spine1", (0.0, 0.0, 1.41), euler=(math.pi / 2.0, 0.0, 0.0), length=0.18),
        gh.bone("head", (0.0, 0.0, 1.62), euler=(math.pi / 2.0, 0.0, 0.0), length=0.12),
        gh.bone("thigh_l", (0.12, 0.0, 1.08), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
        gh.bone("calf_l", (0.12, 0.0, 0.66), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
        gh.bone("thigh_r", (-0.12, 0.0, 1.08), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
        gh.bone("calf_r", (-0.12, 0.0, 0.66), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
        gh.bone("arm_l", (0.20, 0.0, 1.56), euler=(0.0, 0.0, -math.pi / 2.0), length=0.28),
        gh.bone("finger_l", (0.48, 0.0, 1.56), euler=(0.0, 0.0, -math.pi / 2.0), length=0.03),
        gh.bone("arm_r", (-0.20, 0.0, 1.56), euler=(0.0, 0.0, math.pi / 2.0), length=0.28),
        gh.bone("finger_r", (-0.48, 0.0, 1.56), euler=(0.0, 0.0, math.pi / 2.0), length=0.03),
    ]
    arm_h = gh.join(*bones_h)
    for child_i, parent_i in [(1, 0), (2, 1), (3, 2), (4, 0), (5, 4), (6, 0), (7, 6), (8, 2), (9, 8), (10, 2), (11, 10)]:
        arm_h = gh.set_parent(arm_h, child_i, parent_i)
    sph_c = gh.geo("MeshUVSphere", Segments=20, Rings=12, Radius=0.22).outputs["Mesh"]
    sph_col = gh.geo("Transform", Geometry=sph_c, Translation=(0.0, 0.0, 0.24)).outputs[0]
    gh.put(sim_in_h.inputs["Geometry"], arm_h)
    rag_h = gh.geo(
        "BoneRagdollSolver",
        Armature=sim_in_h.outputs["Geometry"],
        Collider_Geometry=sph_col,
        Floor_Height=0.0,
        Use_Floor=True,
        Capsule_Radius=0.05,
        Delta_Time=1.0 / 24.0,
        Substeps=6,
        Gravity=(0.0, 0.0, -9.81),
        Joint_Limit_Angle=math.radians(30.0),
    ).outputs[0]
    gh.put(sim_out_h.inputs["Geometry"], rag_h)

    line_h = gh.geo("MeshLine", Count=12).outputs["Mesh"]
    idx_h = gh.geo("InputIndex").outputs[0]
    out_h = line_h
    for attr_name, named_attr in [
        ("p_head", "ragdoll_prev_head"),
        ("p_tail", "ragdoll_prev_tail"),
        ("p_vel", "ragdoll_vel"),
        ("p_avel", "ragdoll_ang_vel"),
    ]:
        na = gh.geo("InputNamedAttribute", Name=named_attr)
        na.data_type = "FLOAT_VECTOR"
        samp = gh.sample_bone(sim_out_h.outputs["Geometry"], "FLOAT_VECTOR", na.outputs["Attribute"], idx_h)
        out_h = gh.store(out_h, attr_name, "FLOAT_VECTOR", samp, domain="POINT")
    gh.put(gh.output, out_h)

    rest_lens_h = [0.14, 0.16, 0.18, 0.12, 0.42, 0.42, 0.42, 0.42, 0.28, 0.03, 0.28, 0.03]
    max_v_h = 0.0
    max_z_h = -99.0
    min_z_h = 99.0
    max_len_err_h = 0.0
    for f in range(1, 121):
        bpy.context.scene.frame_set(f)
        bpy.context.view_layer.update()
        eo = obj_h.evaluated_get(bpy.context.evaluated_depsgraph_get())
        m = eo.to_mesh()
        hs = [Vector(d.vector) for d in m.attributes["p_head"].data]
        ts = [Vector(d.vector) for d in m.attributes["p_tail"].data]
        vs = [Vector(d.vector) for d in m.attributes["p_vel"].data]
        ws = [Vector(d.vector) for d in m.attributes["p_avel"].data]
        eo.to_mesh_clear()
        assert all(math.isfinite(c) for vec in hs + ts + vs + ws for c in vec), f"Non-finite ragdoll output at F{f}"
        max_v_h = max(max_v_h, max(v.length for v in vs))
        max_z_h = max(max_z_h, max(max(h.z, t.z) for h, t in zip(hs, ts)))
        min_z_h = min(min_z_h, min(min(h.z, t.z) for h, t in zip(hs, ts)))
        for bi in range(12):
            max_len_err_h = max(max_len_err_h, abs((ts[bi] - hs[bi]).length - rest_lens_h[bi]))
    end_v_h = max(v.length for v in vs)
    end_w_h = max(w.length for w in ws)
    assert max_v_h < 8.0 and end_v_h < 0.25 and end_w_h < 0.5, f"Humanoid ragdoll exploded or failed to settle: max_v={max_v_h}, end_v={end_v_h}, end_w={end_w_h}"
    assert max_z_h < 1.85 and min_z_h >= 0.045, f"Humanoid ragdoll out of vertical bounds: min_z={min_z_h}, max_z={max_z_h}"
    assert max_len_err_h < 1e-4, f"Bone length drifted: max_len_err={max_len_err_h}"

    # 5d. Adversarial cases: pre-penetrated sphere overlap, 0-deg rigid joint limit, and thin Grid mesh collider.
    def run_humanoid_variant(name, z_offset, col_mode, limit_deg, n_frames):
        bpy.context.scene.frame_end = n_frames + 5
        bpy.context.scene.frame_set(1)
        ov = mesh_object(name, [(0, 0, 0)])
        gv = Graph(ov, name)
        si, so = make_sim_zone(gv)
        bv = [
            gv.bone("pelvis", (0.0, 0.0, 0.90 + z_offset), euler=(math.pi / 2.0, 0.0, 0.0), length=0.14),
            gv.bone("spine0", (0.0, 0.0, 1.05 + z_offset), euler=(math.pi / 2.0, 0.0, 0.0), length=0.16),
            gv.bone("thigh_l", (0.12, 0.0, 0.88 + z_offset), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
            gv.bone("calf_l", (0.12, 0.0, 0.46 + z_offset), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
            gv.bone("thigh_r", (-0.12, 0.0, 0.88 + z_offset), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
            gv.bone("calf_r", (-0.12, 0.0, 0.46 + z_offset), euler=(-math.pi / 2.0, 0.0, 0.0), length=0.42),
        ]
        av = gv.join(*bv)
        for ci, pi in [(1, 0), (2, 0), (3, 2), (4, 0), (5, 4)]:
            av = gv.set_parent(av, ci, pi)
        if col_mode == "sphere":
            sc = gv.geo("MeshUVSphere", Segments=16, Rings=10, Radius=0.22).outputs["Mesh"]
            col_g = gv.geo("Transform", Geometry=sc, Translation=(0.0, 0.0, 0.24)).outputs[0]
            use_fl = True
        else:
            col_g = gv.geo("MeshGrid", Size_X=6.0, Size_Y=6.0, Vertices_X=8, Vertices_Y=8).outputs["Mesh"]
            use_fl = False
        gv.put(si.inputs["Geometry"], av)
        rv = gv.geo(
            "BoneRagdollSolver",
            Armature=si.outputs["Geometry"],
            Collider_Geometry=col_g,
            Floor_Height=0.0,
            Use_Floor=use_fl,
            Capsule_Radius=0.05,
            Delta_Time=1.0 / 24.0,
            Substeps=6,
            Gravity=(0.0, 0.0, -9.81),
            Joint_Limit_Angle=math.radians(limit_deg),
        ).outputs[0]
        gv.put(so.inputs["Geometry"], rv)
        lv = gv.geo("MeshLine", Count=6).outputs["Mesh"]
        iv = gv.geo("InputIndex").outputs[0]
        ov_out = lv
        for an, na_n in [("p_head", "ragdoll_prev_head"), ("p_tail", "ragdoll_prev_tail"), ("p_vel", "ragdoll_vel")]:
            na = gv.geo("InputNamedAttribute", Name=na_n)
            na.data_type = "FLOAT_VECTOR"
            sv = gv.sample_bone(so.outputs["Geometry"], "FLOAT_VECTOR", na.outputs["Attribute"], iv)
            ov_out = gv.store(ov_out, an, "FLOAT_VECTOR", sv, domain="POINT")
        gv.put(gv.output, ov_out)
        mv = 0.0
        mz_max = -99.0
        mz_min = 99.0
        for fr in range(1, n_frames + 1):
            bpy.context.scene.frame_set(fr)
            bpy.context.view_layer.update()
            eov = ov.evaluated_get(bpy.context.evaluated_depsgraph_get())
            m = eov.to_mesh()
            hs = [Vector(d.vector) for d in m.attributes["p_head"].data]
            ts = [Vector(d.vector) for d in m.attributes["p_tail"].data]
            vs = [Vector(d.vector) for d in m.attributes["p_vel"].data]
            eov.to_mesh_clear()
            mv = max(mv, max(v.length for v in vs))
            mz_max = max(mz_max, max(max(h.z, t.z) for h, t in zip(hs, ts)))
            mz_min = min(mz_min, min(min(h.z, t.z) for h, t in zip(hs, ts)))
        ev = max(v.length for v in vs)
        assert mv < 10.0 and ev < 0.25, f"{name} exploded or failed to settle: max_v={mv}, end_v={ev}"
        assert mz_max < 1.5 + z_offset and mz_min >= 0.045, f"{name} vertical bounds failed: z=[{mz_min},{mz_max}]"

    # Pre-penetrated calves inside sphere (z_offset=-0.10 -> calves at 0.04..0.36 overlap sphere at 0.24 R=0.22)
    run_humanoid_variant("TestRagdollOverlap0", -0.10, "sphere", 30.0, 90)
    # Rigid 0-deg joint lock
    run_humanoid_variant("TestRagdollLimit0", 0.20, "sphere", 0.0, 90)
    # High drop onto open Grid mesh without Use Floor (no tunneling)
    run_humanoid_variant("TestRagdollGridHigh", 1.20, "grid", 30.0, 90)

    # 5b. Dem Bones Skinning Converter: recover bone transforms + weights from deformed cylinder
    obj2 = mesh_object("dembones", [(0, 0, 0)])
    g2 = Graph(obj2, "TestDemBones")
    rest_mesh = make_cylinder_mesh(g2)
    rest_arm = g2.build_2bone_arm(bend_z=0.0)
    posed_arm = g2.build_2bone_arm(bend_z=math.radians(40.0))
    gt_cap = g2.geo("BoneCapture", Mesh=rest_mesh, Armature=rest_arm, Method="Proximity")
    target_mesh = g2.geo("BoneDeform", Mesh=gt_cap.outputs["Mesh"], Armature=posed_arm, Method="Linear Blend (LBS)").outputs["Mesh"]
    db = g2.geo(
        "DemBones",
        Rest_Mesh=rest_mesh,
        Deformed_Mesh=target_mesh,
        Armature=rest_arm,
        Iterations=12,
        Max_Influences=4,
        Weight_Smoothness=0.05,
        Optimize_Bones=True,
        Optimize_Weights=True,
    )
    rest_v = g2.eval_mesh(rest_mesh)
    tgt_v = g2.eval_mesh(target_mesh)
    rec_v = g2.eval_mesh(db.outputs["Skinned Mesh"])
    base_rms = math.sqrt(sum((a - b).length_squared for a, b in zip(rest_v, tgt_v)) / len(rest_v))
    rec_rms = math.sqrt(sum((a - b).length_squared for a, b in zip(rec_v, tgt_v)) / len(rec_v))
    assert rec_rms < base_rms * 0.25, f"Dem Bones failed to reduce RMS error: base={base_rms}, rec={rec_rms}"
    return {
        "ragdoll_z0": round(zs[0], 4),
        "ragdoll_z_end": round(zs[-1], 4),
        "ragdoll_min_z": round(min(zs), 4),
        "dembones_base_rms": round(base_rms, 4),
        "dembones_recovered_rms": round(rec_rms, 4),
    }


# ---------------------------------------------------------------------------
# 6. MotionClip Pack -> Evaluate -> Blend -> Extract Locomotion
# ---------------------------------------------------------------------------
def test_motionclip_system():
    reset_scene()
    obj = mesh_object("mclip", [(0, 0, 0)])
    g = Graph(obj, "TestMotionClip")
    # Build Clip A with 3 packed keyframes: frame 0 (X=0), frame 10 (X=2, rotZ=90deg), frame 20 (X=4)
    base = g.bone("pelvis", (0.0, 0.0, 1.0), length=0.5)
    f0_arm = g.geo("SetBoneTransform", Armature=base, Transform=g.transform((0.0, 0.0, 1.0), (0.0, 0.0, 0.0))).outputs[0]
    f10_arm = g.geo("SetBoneTransform", Armature=base, Transform=g.transform((2.0, 0.0, 1.0), (0.0, 0.0, math.radians(90.0)))).outputs[0]
    f20_arm = g.geo("SetBoneTransform", Armature=base, Transform=g.transform((4.0, 0.0, 1.0), (0.0, 0.0, 0.0))).outputs[0]

    clip_a = g.geo("MotionClipPack", Armature=f0_arm, Frame=0.0, FPS=24.0).outputs["MotionClip"]
    clip_a = g.geo("MotionClipPack", MotionClip=clip_a, Armature=f10_arm, Frame=10.0, FPS=24.0).outputs["MotionClip"]
    clip_a = g.geo("MotionClipPack", MotionClip=clip_a, Armature=f20_arm, Frame=20.0, FPS=24.0).outputs["MotionClip"]

    # Evaluate fractional frame 5.0 -> expect X ~ 1.0
    eval_f5 = g.geo("MotionClipEvaluate", MotionClip=clip_a, Frame=5.0, Cycle_Mode="Clamp").outputs["Armature"]
    # Evaluate LOOP at frame 25.0 -> wraps to frame 5.0 -> expect X ~ 1.0
    eval_loop = g.geo("MotionClipEvaluate", MotionClip=clip_a, Frame=25.0, Cycle_Mode="Loop").outputs["Armature"]

    # Build Clip B (constant X=0, Z=3.0) and BLEND (Factor=0.5) at frame 5.0 -> expect X~0.5, Z~2.0
    fb_arm = g.geo("SetBoneTransform", Armature=base, Transform=g.transform((0.0, 0.0, 3.0))).outputs[0]
    clip_b = g.geo("MotionClipPack", Armature=fb_arm, Frame=0.0, FPS=24.0).outputs["MotionClip"]
    clip_b = g.geo("MotionClipPack", MotionClip=clip_b, Armature=fb_arm, Frame=20.0, FPS=24.0).outputs["MotionClip"]
    blended = g.geo("MotionClipBlend", MotionClip_A=clip_a, MotionClip_B=clip_b, Mode="Blend", Factor=0.5).outputs["MotionClip"]
    eval_blend = g.geo("MotionClipEvaluate", MotionClip=blended, Frame=5.0).outputs["Armature"]

    # SEQUENCE: concatenate A (0..20) + B (0..20) with 4-frame transition -> evaluate at frame 30 -> should be near Clip B (Z~3.0)
    seq_clip = g.geo("MotionClipBlend", MotionClip_A=clip_a, MotionClip_B=clip_b, Mode="Sequence", Transition_Frames=4.0).outputs["MotionClip"]
    eval_seq = g.geo("MotionClipEvaluate", MotionClip=seq_clip, Frame=30.0).outputs["Armature"]

    # EXTRACT LOCOMOTION: remove XY + Yaw from clip_a -> evaluated at frame 10 should have X~0, Y~0!
    ext = g.geo("MotionClipExtractLocomotion", MotionClip=clip_a, Root_Bone="pelvis", Extract_XY=True, Extract_Z=False, Extract_Yaw=True)
    eval_inplace = g.geo("MotionClipEvaluate", MotionClip=ext.outputs["MotionClip"], Frame=10.0).outputs["Armature"]

    def get_t(arm_sock):
        m = g.sample_bone(arm_sock, "FLOAT4X4", g.geo("InputBoneWorldTransform").outputs[0], 0)
        return g.node("FunctionNodeSeparateTransform", Transform=m).outputs["Translation"]

    res = g.probe([
        ("f5", "FLOAT_VECTOR", get_t(eval_f5)),
        ("loop25", "FLOAT_VECTOR", get_t(eval_loop)),
        ("blend5", "FLOAT_VECTOR", get_t(eval_blend)),
        ("seq30", "FLOAT_VECTOR", get_t(eval_seq)),
        ("inplace10", "FLOAT_VECTOR", get_t(eval_inplace)),
    ])
    assert abs(res["f5"][0] - 1.0) < 1e-3, f"Fractional eval failed: {res['f5']}"
    assert abs(res["loop25"][0] - 1.0) < 1e-3, f"Loop eval failed: {res['loop25']}"
    assert abs(res["blend5"][0] - 0.5) < 1e-2 and abs(res["blend5"][2] - 2.0) < 1e-2, f"Blend failed: {res['blend5']}"
    assert abs(res["seq30"][2] - 3.0) < 1e-2, f"Sequence failed: {res['seq30']}"
    assert abs(res["inplace10"][0]) < 1e-3 and abs(res["inplace10"][1]) < 1e-3, f"Extract locomotion failed: {res['inplace10']}"
    return {k: [round(x, 4) for x in v] for k, v in res.items()}


def main():
    tests = [
        ("bone_capture_modes", test_bone_capture_modes),
        ("capture_correct_and_mirror", test_capture_correct_and_mirror),
        ("skeleton_utilities", test_skeleton_utilities),
        ("rig_control_nodes", test_rig_control_nodes),
        ("ragdoll_and_dembones", test_ragdoll_and_dembones),
        ("motionclip_system", test_motionclip_system),
    ]
    summary = {}
    failed = []
    for name, fn in tests:
        try:
            summary[name] = fn()
            print(f"[PASS] {name}: {json.dumps(summary[name])}", flush=True)
        except Exception as exc:
            failed.append(name)
            print(f"[FAIL] {name}: {exc}", flush=True)
            traceback.print_exc()
    if failed:
        raise SystemExit(f"FAILED TESTS: {failed}")
    print("ALL HOUDINI22 ARMATURE TESTS PASSED:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
