# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Headless integration tests for armature geometry and the advanced rig nodes."""

import json
import math
import os
import traceback
from numbers import Real
from pathlib import Path

import bpy
from mathutils import Vector

MESH = "NodeSocketGeometry"
PREFIX = "GeometryNode"

def close(actual, expected, tolerance=2e-4):
    actual = [actual] if isinstance(actual, Real) else list(actual)
    expected = [expected] if isinstance(expected, Real) else list(expected)
    assert len(actual) == len(expected), (actual, expected)
    assert all(math.isfinite(a) and abs(a - b) <= tolerance for a, b in zip(actual, expected)), (actual, expected)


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
            self.tree.interface.new_socket(name="Geometry", in_out=direction, socket_type=MESH)
        self.input = self.node("NodeGroupInput").outputs["Geometry"]
        self.output = self.node("NodeGroupOutput").inputs["Geometry"]
        self.mod = obj.modifiers.new(name, "NODES")
        self.mod.node_group = self.tree

    def node(self, type_id, **values):
        n = self.tree.nodes.new(type_id)
        self.set(n, **values)
        return n

    def geo(self, type_suffix, **values):
        return self.node(PREFIX + type_suffix, **values)

    def set(self, node, **values):
        for name, value in values.items():
            self.put(active_socket(node.inputs, name.replace("_", " ")), value)

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            if socket.bl_idname == "NodeSocketMenu" and isinstance(value, str):
                methods = {"LBS": "Linear Blend (LBS)", "DQS": "Dual Quaternion (DQS)",
                           "OCOR": "Optimized Centers (OCoR)"}
                value = methods.get(value, value.replace("_", " ").title())
            socket.default_value = value

    def eval(self, output):
        self.put(self.output, output)
        bpy.context.view_layer.update()
        return self.obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data

    def transform(self, translation=(0, 0, 0), z=0.0, scale=(1, 1, 1)):
        n = self.node("FunctionNodeCombineTransform", Translation=translation, Scale=scale)
        if z:
            euler = self.node("FunctionNodeEulerToRotation", Euler=(0, 0, z))
            self.put(n.inputs["Rotation"], euler.outputs[0])
        return n.outputs[0]

    def native(self, obj):
        return self.geo("ObjectInfo", Object=obj).outputs["Geometry"]

    def bone(self, name, head=(0, 0, 0), length=1.0):
        return self.geo("CreateBone", Name=name, Transform=self.transform(head), Length=length).outputs[0]

    def join(self, *geometry):
        node = self.geo("JoinGeometry")
        for output in geometry:
            self.put(node.inputs[0], output)
        return node.outputs[0]

    def sample(self, bones, data_type, field, index):
        node = self.geo("SampleIndex")
        node.data_type = data_type
        node.domain = "BONE"
        self.set(node, Geometry=bones, Index=index)
        self.put(active_socket(node.inputs, "Value"), field)
        return node.outputs["Value"]

    def bone_field(self, kind):
        return self.geo("InputBone" + kind).outputs[0]

    def split_transform(self, field):
        return self.node("FunctionNodeSeparateTransform", Transform=field).outputs

    def value_attr(self, name, data_type):
        node = self.geo("InputNamedAttribute", Name=name)
        node.data_type = data_type
        return node.outputs["Attribute"]

    def store(self, geometry, name, data_type, value, domain="POINT"):
        node = self.geo("StoreNamedAttribute")
        node.data_type = data_type
        node.domain = domain
        self.set(node, Geometry=geometry, Name=name, Value=value)
        return node.outputs[0]

    def bone_count(self, bones):
        n = self.geo("AttributeDomainSize", Geometry=bones)
        n.component = "ARMATURE"
        return n.outputs["Bone Count"]

    def compare(self, data_type, a, b):
        n = self.node("FunctionNodeCompare")
        n.data_type = data_type
        n.operation = "EQUAL"
        self.set(n, A=a, B=b)
        return n.outputs["Result"]

    def index_is(self, index):
        return self.compare("INT", self.geo("InputIndex").outputs[0], index)

    def apply_bone_transform(self, armature, transform, index=None, **values):
        node = self.geo("SetBoneTransform", Armature=armature, Transform=transform, **values)
        if index is not None:
            self.set(node, Selection=self.index_is(index))
        return node.outputs[0]

    def probe(self, fields):
        data = self.input
        for name, data_type, output in fields:
            data = self.store(data, name, data_type, output)
        mesh = self.eval(data)
        assert len(mesh.vertices) > 0, self.tree.name
        result = {}
        for name, data_type, _ in fields:
            attr = mesh.attributes[name].data[0]
            if data_type == "FLOAT_VECTOR":
                result[name] = list(attr.vector)
            elif data_type == "FLOAT_COLOR":
                result[name] = list(attr.color)
            else:
                result[name] = attr.value
        return result

    def transform_probe(self, bones, index, which="WorldTransform"):
        field = self.sample(bones, "FLOAT4X4", self.bone_field(which), index)
        return self.split_transform(field)

    def list_socket(self, data_type, values):
        node = self.geo("CombineList")
        node.data_type = data_type
        items = node.combine_list_items
        items.clear()
        for _ in values:
            items.new()
        for socket, value in zip((s for s in node.inputs if s.bl_idname != "NodeSocketVirtual"), values, strict=True):
            self.put(socket, value)
        return node.outputs[0]


def use_active(obj):
    for selected in bpy.context.selected_objects:
        selected.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def native_rig(name, bones):
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    use_active(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    for bone_name, head, tail, parent in bones:
        bone = data.edit_bones.new(bone_name)
        bone.head, bone.tail = head, tail
        if parent:
            bone.parent = data.edit_bones[parent]
            bone.use_connect = (bone.head - bone.parent.tail).length < 1e-6
    bpy.ops.object.mode_set(mode="OBJECT")
    return obj





def rig_item(graph, node, name, **values):
    identifiers_before = {socket.identifier for socket in node.inputs}
    item = node.rig_items.new("STRING", name)
    sockets = {s.identifier.rsplit("_", 1)[1]: s for s in node.inputs
               if s.identifier.startswith("Rig_") and s.identifier not in identifiers_before}
    for field, value in values.items():
        graph.put(sockets[field], value)
    return item


def compile_wrangle(node):
    area = next(a for a in bpy.context.screen.areas if a.type in {"NODE_EDITOR", "VIEW_3D"})
    original_type = area.type
    original_ui_type = area.ui_type
    area.type = "NODE_EDITOR"
    area.ui_type = "GeometryNodeTree"
    area.spaces.active.node_tree = node.id_data
    node.id_data.nodes.active = node
    try:
        with bpy.context.temp_override(area=area, space_data=area.spaces.active):
            assert bpy.ops.node.wrangle_compile() == {"FINISHED"}
    finally:
        area.type = original_type
        area.ui_type = original_ui_type


def tip(g, rig, index):
    matrix = g.sample(rig, "FLOAT4X4", g.bone_field("WorldTransform"), index)
    return g.node("FunctionNodeTransformPoint", Transform=matrix, Vector=(0, 1, 0)).outputs[0]


def make_probe(name):
    return Graph(mesh_object(name, [(0, 0, 0)]), name)


def limbs(name, branch=False, foot=False):
    bones = [
        ("Root", (0, 0, 0), (0, 1, 0), None),
        ("Lower", (0, 1, 0), (0, 2, 0), "Root"),
    ]
    if branch:
        bones.append(("Branch", (0, 1, 0), (0, 2, 0), "Root"))
    if foot:
        bones.append(("Foot", (0, 2, 0), (0, 2.35, 0), "Lower"))
    return native_rig(name, bones)


def test_registration_wrangle():
    g = make_probe("Bone Wrangle")
    try:
        g.geo("BoneConstraintArmature")
    except RuntimeError:
        pass
    else:
        raise AssertionError("The fixed-target Armature Constraint is still registered")
    node = g.geo("Wrangle")
    g.put(node.inputs[0], g.native(limbs("Wrangle Input")))
    node.domain = "BONE"
    node.code = '''
        i@original_index = findbone(0, s@name);
        i@bones_seen = numbones;
        i@parent_seen = boneparent(0, i@bonenum);
        f@length_seen = bonelength(0, i@bonenum);
        4@local_seen = bonelocal(0, i@bonenum);
        if (i@bonenum == 1) {
            s@name = "Lower renamed";
            v@P += set(0.5, 0.0, 0.0);
        }
        if (i@bonenum == 0) {
            4@world_transform = combine_transform({0, 0, 0.4}, quaternion({0, 0, 0}), {1, 1, 1});
            v@P += set(0.1, 0.0, 0.0);
            v@position_seen = translation(4@world_transform);
        }
    '''
    compile_wrangle(node)
    arm = node.outputs[0]
    probe = [
        ("renamed", "BOOLEAN", g.sample(arm, "BOOLEAN", g.compare("STRING", g.bone_field("Name"), "Lower renamed"), 1)),
        ("location", "FLOAT_VECTOR", g.transform_probe(arm, 1)["Translation"]),
        ("root_location", "FLOAT_VECTOR", g.transform_probe(arm, 0)["Translation"]),
        ("position_seen", "FLOAT_VECTOR", g.sample(arm, "FLOAT_VECTOR", g.value_attr("position_seen", "FLOAT_VECTOR"), 0)),
    ]
    for prop, kind in [("original_index", "INT"), ("bones_seen", "INT"), ("parent_seen", "INT"), ("length_seen", "FLOAT")]:
        probe.append((prop, kind, g.sample(arm, kind, g.value_attr(prop, kind), 1)))
    facts = g.probe(probe)
    assert (facts["renamed"], facts["original_index"], facts["bones_seen"], facts["parent_seen"]) == (True, 1, 2, 0), facts
    close(facts["location"], (.5, 1, 0))
    close(facts["length_seen"], 1)
    close(facts["root_location"], (.1, 0, .4))
    close(facts["position_seen"], (.1, 0, .4))
    return facts


def test_two_bone_fullbody():
    g = make_probe("IK Probe")
    source = g.native(limbs("IK Input", branch=True))
    analytical = g.geo("BoneAnalyticalIK", Armature=source, Tip_Bone="Lower", Target_Position=(.8, 1.2, 0))
    it = g.geo("BoneFullBodyIK", Armature=source, Iterations=96, Pin_Root=True)
    for name, co in [("Lower", (.8, 1.6, 0)), ("Branch", (-.6, 1.8, 0))]:
        rig_item(g, it, name, Bone=name, Target=g.transform(co))
    result = g.probe([
        ("analytical", "FLOAT_VECTOR", tip(g, analytical.outputs[0], 1)),
        ("lower", "FLOAT_VECTOR", tip(g, it.outputs[0], 1)),
        ("branch", "FLOAT_VECTOR", tip(g, it.outputs[0], 2)),
    ])
    close(result["analytical"], (.8, 1.2, 0))
    close(result["lower"], (.8, 1.6, 0), .035)
    close(result["branch"], (-.6, 1.8, 0), .035)
    g.set(analytical, Soft_IK_Distance=.4)
    names = [("reach", "FLOAT_VECTOR", tip(g, analytical.outputs[0], 1))]
    softened = []
    for distance in (1.59, 1.60, 1.61, 1.90, 2.20):
        g.set(analytical, Target_Position=(0, distance, 0))
        softened.append(g.probe(names)["reach"][1])
    assert all(a < b for a, b in zip(softened, softened[1:])) and softened[-1] < 2.0, softened
    close((softened[2] - softened[1]) / (softened[1] - softened[0]), 1, .05)
    g.set(analytical, Target_Position=(0, 2.5, 0), Auto_Stretch=True, Max_Stretch=1.5)
    close(g.probe(names)["reach"], (0, 2.5, 0), .002)
    result["soft_reach"] = softened
    return result


def test_ribbon_mapping_rbf():
    g = make_probe("Ribbon, Retarget and RBF Probe")
    src_native = limbs("Ribbon Input")
    source = g.native(src_native)
    ribbon = g.geo("BoneRibbon", Armature=source, Selection=g.index_is(0), Segments=4, Twist_Mode="MANUAL_ANGLE", Twist_Angle=math.pi / 2)
    arm = ribbon.outputs[0]
    target_native = native_rig("Retarget Input", [("Renamed", (0, 0, 0), (2, 0, 0), None)])
    mapping_source = limbs("Retarget Source")
    mapping_source.pose.bones["Root"].rotation_mode = "XYZ"
    mapping_source.pose.bones["Root"].rotation_euler.z = math.pi / 4
    mapping = g.geo("RetargetArmature", Source_Armature=g.native(mapping_source), Armature=g.native(target_native))
    rig_item(g, mapping, "Root mapping", Source="Root", Target="Renamed")

    drive = g.geo("RBFPoseDriver")
    pose_rotation = []
    for i, angle in enumerate((0.0, math.pi / 2)):
        rotation = g.node("FunctionNodeEulerToRotation", Euler=(0, angle, 0)).outputs[0]
        pose_rotation.append(rotation)
        rig_item(g, drive, "Pose " + str(i), Pose=rotation, Float=4.0 + i * 6, Vector=(0, 2 * i, 0))
    g.set(drive, Driver_Rotation=pose_rotation[1])
    result = g.probe([
        ("ribbon_count", "INT", g.bone_count(arm)),
        ("replacement", "BOOLEAN", g.sample(arm, "BOOLEAN", g.compare("STRING", g.bone_field("Name"), "Root.000"), 0)),
        ("mapped_tip", "FLOAT_VECTOR", tip(g, mapping.outputs[0], 0)),
        ("rbf_exact", "FLOAT", drive.outputs["Float"]),
        ("rbf_vector", "FLOAT_VECTOR", drive.outputs["Vector"]),
    ])
    assert result["ribbon_count"] == 5 and result["replacement"], result
    measured = []
    for index in (0, 2, 3, 4):
        rotation = g.transform_probe(arm, index)["Rotation"]
        direction = g.node("FunctionNodeRotateVector", Vector=(1, 0, 0), Rotation=rotation)
        axis = g.probe([("x_axis", "FLOAT_VECTOR", direction.outputs[0])])["x_axis"]
        measured.append(math.atan2(-axis[2], axis[0]))
    close(measured, [0, math.pi / 6, math.pi / 3, math.pi / 2], 1e-3)
    result["ribbon_twist_radians"] = measured
    close(result["rbf_exact"], 10)
    close(result["rbf_vector"], (0, 2, 0))
    close(Vector(result["mapped_tip"]).length, 2)
    close(result["mapped_tip"], (math.sqrt(2), math.sqrt(2), 0), .001)
    middle = g.node("FunctionNodeEulerToRotation", Euler=(0, math.pi / 4, 0)).outputs[0]
    g.set(drive, Driver_Rotation=middle)
    close(g.probe([("mid", "FLOAT", drive.outputs["Float"])])["mid"], 7, .001)
    return result


def test_grounding():
    g = make_probe("Terrain Probe")
    slope = .2
    terrain = mesh_object("Inclined floor", [(-4, -2, -.4), (4, -2, -.4), (4, 5, 1), (-4, 5, 1)], [(0, 1, 2, 3)])
    rig = native_rig("Grounding Input", [
        ("Root", (0, 0, 0), (0, .9, .436), None),
        ("Lower", (0, .9, .436), (0, 1.8, 0), "Root"),
        ("Foot", (0, 1.8, 0), (0, 2.15, 0), "Lower"),
    ])
    node = g.geo("FootGrounding", Armature=g.native(rig), Terrain_Mesh=g.native(terrain),
                 Soft_IK_Distance=0)
    rig_item(g, node, "Support leg", Foot="Foot")
    arm = node.outputs[0]
    sole = g.transform_probe(arm, 2)["Translation"]
    result = g.probe([("ankle", "FLOAT_VECTOR", sole), ("foot_tip", "FLOAT_VECTOR", tip(g, arm, 2))])
    close(result["ankle"][2], slope * result["ankle"][1], .002)
    close(Vector(result["foot_tip"]).z - slope * Vector(result["foot_tip"]).y, 0.0, .002)
    return result


def fixture_shells():
    vertices = []
    polygons = []
    for cx in (-.72, .72):
        base = len(vertices)
        vertices.extend((cx + x, y, z) for x, y, z in [
            (-.35, -.3, -.3), (.35, -.3, -.3), (.35, .3, -.3), (-.35, .3, -.3),
            (-.35, -.3, .3), (.35, -.3, .3), (.35, .3, .3), (-.35, .3, .3),
        ])
        polygons.extend(tuple(base + j for j in face) for face in
                        [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        if cx < 0:
            polygons.append(tuple(base + j for j in (4, 5, 6, 7)))
    return vertices, polygons


def test_capture():
    coords, polygons = fixture_shells()
    g = Graph(mesh_object("Open and closed shells", coords, polygons), "Voxel Capture")
    rig = native_rig("Shell Bones", [
        ("A", (-.72, -.28, 0), (-.72, .28, 0), None),
        ("B", (.72, -.28, 0), (.72, .28, 0), None),
    ])
    source = g.native(rig)
    capture = g.geo("BoneCapture", Mesh=g.input, Armature=source, Method="GEODESIC_VOXEL", Voxel_Resolution=32)
    weights = g.geo("Wrangle")
    g.put(weights.inputs[0], capture.outputs["Mesh"])
    weights.domain = "POINT"
    weights.code = '''
        f@sum_weights = 0.0;
        f@a_named_weight = 0.0;
        for (int i = 0; i < len(f[]@bone_weights); i += 1) {
            f@sum_weights += f[]@bone_weights[i];
            if (s[]@bone_names[i] == "A") f@a_named_weight += f[]@bone_weights[i];
        }
    '''
    compile_wrangle(weights)
    data = g.eval(weights.outputs[0])
    sums = [value.value for value in data.attributes["sum_weights"].data]
    close(sums, [1] * len(coords), 1e-5)
    names_a = [value.value for value in data.attributes["a_named_weight"].data]
    close(names_a, [1] * 8 + [0] * 8, .01)
    moved = g.apply_bone_transform(source, g.transform((1, 0, 0)), Mode="MULTIPLY", index=0)
    deform = g.geo("BoneDeform", Mesh=capture.outputs["Mesh"], Armature=moved, Method="LBS")
    deformed = g.eval(deform.outputs["Mesh"])
    influence_a = [v.co.x - p[0] for v, p in zip(deformed.vertices, coords, strict=True)]
    close(influence_a, [1] * 8 + [0] * 8, .01)
    return {"weight_sums": sums, "bone_a": influence_a}


def test_delta_mush():
    vertices = [(x, y, .14 if abs(x) == 1 and y == 0 else 0) for y in (-1, 0, 1) for x in (-2, -1, 0, 1, 2)]
    faces = [(k, k+1, k+6, k+5) for k in (*range(4), *range(5, 9))]
    g = Graph(mesh_object("Mush Probe", vertices, faces), "Mush Numerical Test")
    deformed = mesh_object("Fold", [(x, y, z + (1.1 if x == 0 and y == 0 else 0)) for x, y, z in vertices], faces)
    n = g.geo("DeltaMush", Geometry=g.input, Rest_Geometry=g.input, Factor=.45, Iterations=8)
    before = g.eval(n.outputs[0])
    rest_error = max((Vector(p) - v.co).length for p, v in zip(vertices, before.vertices))
    assert rest_error < 1e-5, rest_error
    g.set(n, Geometry=g.native(deformed))
    after = g.eval(n.outputs[0])
    assert 0 < after.vertices[7].co.z < .7, list(after.vertices[7].co)
    close(after.vertices[0].co, vertices[0])
    return {"rest_max_error": rest_error, "center_height": after.vertices[7].co.z}


def test_dynamics():
    g = make_probe("Dynamics Probe")
    source = g.native(limbs("Dynamics Input"))
    animated = g.apply_bone_transform(source, g.transform(z=math.pi / 7), index=0, Mode="MULTIPLY")
    reset = g.geo("SpringBone", Armature=source, Reset=True)
    previous = reset.outputs[0]
    spring_first = None
    for frame in range(55):
        n = g.geo("SpringBone", Armature=previous, Target_Armature=animated, Delta_Time=1/24,
                  Gravity=(0, 0, 0), Stiffness=48, Damping=10)
        previous = n.outputs[0]
        if frame == 0:
            spring_first = previous
    result = g.probe([("goal", "FLOAT_VECTOR", tip(g, animated, 1)),
                      ("first", "FLOAT_VECTOR", tip(g, spring_first, 1)),
                      ("last", "FLOAT_VECTOR", tip(g, previous, 1))])
    first_error = (Vector(result["first"]) - Vector(result["goal"])).length
    last_error = (Vector(result["last"]) - Vector(result["goal"])).length
    assert first_error > .01 and last_error < first_error * .05, (first_error, last_error)
    floor = mesh_object("PBD collider", [(-3, -1, -.27), (3, -1, -.27), (3, 4, -.27), (-3, 4, -.27)], [(0, 1, 2, 3)])
    state = source
    for _ in range(12):
        state = g.geo("BoneChainPBD", Armature=state, Target_Armature=source, Collider_Geometry=g.native(floor),
                      Gravity=(0, 0, -28), Collision_Margin=.06).outputs[0]
    pbd = g.probe([("first_tail", "FLOAT_VECTOR", tip(g, state, 0)),
                   ("second_head", "FLOAT_VECTOR", g.transform_probe(state, 1)["Translation"]),
                   ("second_tail", "FLOAT_VECTOR", tip(g, state, 1))])
    close(Vector(pbd["first_tail"]).length, 1, .001)
    close((Vector(pbd["second_tail"]) - Vector(pbd["second_head"])).length, 1, .001)
    assert pbd["second_tail"][2] >= -.211, pbd
    return {"spring_initial_error": first_error, "spring_final_error": last_error, **pbd}


def test_pbd_sphere():
    g = make_probe("PBD Sphere Probe")
    rest = g.bone("B", length=1)
    sphere_center = Vector((0, .70, -.37))
    radius = .31
    sphere = g.geo("MeshUVSphere", Segments=48, Rings=24, Radius=radius)
    collider = g.geo("Transform", Geometry=sphere.outputs["Mesh"], Translation=sphere_center)
    probes = []
    for use_collider in (False, True):
        previous = rest
        for frame in range(13):
            extra = {"Collider_Geometry": collider.outputs[0]} if use_collider else {}
            previous = g.geo("BoneChainPBD", Armature=previous, Target_Armature=rest,
                             Collision_Margin=.045, Gravity=(0, 0, -25), **extra).outputs[0]
            branch = "collision" if use_collider else "free"
            probes.append((f"{branch}_{frame}", "FLOAT_VECTOR", tip(g, previous, 0)))
    out = g.probe(probes)

    def min_clearance(tail_position):
        tail_position = Vector(tail_position)
        u = min(1, max(0, sphere_center.dot(tail_position) / tail_position.length_squared))
        return (tail_position * u - sphere_center).length - radius

    for name, position in out.items():
        if name.startswith("collision_"):
            close(Vector(position).length, 1, .001)
    free = min(min_clearance(position) for name, position in out.items() if name.startswith("free_"))
    constrained = min(min_clearance(position) for name, position in out.items() if name.startswith("collision_"))
    assert free < -.01 and constrained >= -1e-3, (out, free, constrained)
    return {"free_segment_clearance": free, "constrained_segment_clearance": constrained}


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    results = {}
    failures = {}
    for test in (test_registration_wrangle, test_two_bone_fullbody, test_ribbon_mapping_rbf,
                 test_grounding, test_capture, test_delta_mush, test_dynamics, test_pbd_sphere):
        name = test.__name__
        try:
            results[name] = test()
            print("ARMATURE_ADVANCED_PASS", name, results[name], flush=True)
        except Exception:
            failures[name] = traceback.format_exc()
            print("ARMATURE_ADVANCED_FAIL", name, failures[name], flush=True)
    if path := os.environ.get("BLENDER_ARMATURE_TEST_REPORT"):
        Path(path).write_text(json.dumps({"passed": results, "failed": failures}, indent=2), encoding="utf-8")
    assert not failures, list(failures)


if __name__ == "__main__":
    main()
