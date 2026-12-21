# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Run with a factory-startup Blender and --python-exit-code 1.
Pass -- <new.blend> to keep an editable viewport test scene.
"""

from pathlib import Path
import sys
import tempfile

import bpy


def make_scene():
    obj = bpy.context.active_object
    obj.name = "Gizmo Playground"
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            space = area.spaces.active
            space.show_region_toolbar = False
            space.show_region_tool_header = False
            space.overlay.show_text = False
            space.overlay.show_cursor = False
            space.overlay.show_floor = False
            space.overlay.show_axis_x = False
            space.overlay.show_axis_y = False
            space.overlay.show_extras = False
            space.overlay.show_outline_selected = False
            space.shading.color_type = 'SINGLE'
            space.shading.single_color = (0.24, 0.60, 0.94)
            space.region_3d.view_distance = 5.5
    tree = bpy.data.node_groups.new("Control Gizmos", 'GeometryNodeTree')
    tree.is_modifier = True
    interface = tree.interface
    interface.new_socket(name="Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    for name, kind in (("Geometry", "Geometry"), ("Scale", "Float"), ("Move", "Vector"),
                       ("Enable", "Bool"), ("Mode", "Menu"), ("Count", "Int")):
        socket = interface.new_socket(name=name, in_out='INPUT', socket_type="NodeSocket" + kind)
        if name == "Scale":
            socket.default_value = 1.0
        if name == "Count":
            socket.default_value = 32
        if name == "Enable":
            socket.default_value = True

    def add(kind, x, y):
        node = tree.nodes.new(kind)
        node.location = x, y
        node.width = 175
        return node

    link = tree.links.new
    source = add("NodeGroupInput", -980, 100)
    output = add("NodeGroupOutput", 850, 100)
    transform = add("GeometryNodeTransform", -350, 430)
    switch = add("GeometryNodeSwitch", 40, 430)
    switch.input_type = 'GEOMETRY'
    join = add("GeometryNodeJoinGeometry", 590, 100)
    menu = add("GeometryNodeMenuSwitch", -620, 650)
    menu.data_type = 'GEOMETRY'
    menu.enum_items[0].name = "Sphere"
    menu.enum_items[1].name = "Cube"
    sphere = add("GeometryNodeMeshUVSphere", -740, 1000)
    link(source.outputs["Count"], sphere.inputs["Segments"])
    link(source.outputs["Mode"], menu.inputs["Menu"])
    link(source.outputs["Geometry"], menu.inputs["Cube"])
    link(sphere.outputs[0], menu.inputs["Sphere"])
    link(menu.outputs[0], transform.inputs["Geometry"])
    link(source.outputs["Scale"], transform.inputs["Scale"])
    link(source.outputs["Move"], transform.inputs["Translation"])
    link(source.outputs["Enable"], switch.inputs["Switch"])
    link(source.outputs["Geometry"], switch.inputs["False"])
    link(transform.outputs[0], switch.inputs["True"])
    link(switch.outputs[0], join.inputs[0])
    link(join.outputs[0], output.inputs[0])

    controls = [
        ("Slider", "Scale", "FLOAT", 0.83),
        ("Number", "Scale", "FLOAT", 0.775),
        ("Slider", "Count", "INT", 0.69),
        ("Number", "Count", "INT", 0.635),
        ("Toggle", "Enable", "BOOLEAN", 0.56),
        ("Toggle", "Mode", "MENU", 0.50),
        ("Joystick", "Move", None, 0.25),
    ]
    for index, (kind, name, dtype, y) in enumerate(controls):
        family = "Slider" if kind == "Number" else kind
        node = add("GeometryNodeGizmo" + family, -820 + index * 215, -120)
        node.name = kind + name
        if dtype:
            node.data_type = dtype
        else:
            assert node.auto_reset
        if kind == "Number":
            node.display_mode = 'NUMBER'
            assert not next(s for s in node.inputs if s.identifier == "Min").enabled
        node.inputs["Label"].default_value = name
        x = 0.163 if family == "Joystick" else 0.06
        node.inputs["Screen Position"].default_value = (x, y, 0)
        pixels = next(s for s in node.inputs if s.identifier == "Pixels")
        if family == "Slider":
            pixels.default_value = 144
        elif family == "Joystick":
            pixels.default_value = 50
            node.color_id = 'Z'
        else:
            pixels.default_value = 20
        if name == "Scale" and kind == "Slider":
            node.inputs["Max"].default_value = 2
            node.inputs["Step"].default_value = 0.05
        if name == "Count" and kind == "Slider":
            node.inputs["Min"].default_value = 3
            node.inputs["Max"].default_value = 100
        assert node.inputs[0].is_multi_input
        node.inputs[0].pin_gizmo = True
        link(source.outputs[name], node.inputs[0])
        link(node.outputs["Transform"], join.inputs[0])
        node.space = 'WORLD'
        assert node.inputs["Position"].enabled
        assert next(s for s in node.inputs if s.identifier == "Distance").enabled
        node.space = 'SCREEN'
        assert abs(node.inputs["Screen Position"].default_value[1] - y) < 1e-5
        assert node.inputs[0].is_linked
    obj.modifiers.new("Controls", 'NODES').node_group = tree
    return tree


def check(tree):
    bpy.context.view_layer.update()
    controls = [n for n in tree.nodes if n.bl_idname.startswith("GeometryNodeGizmo")]
    assert len(controls) == 7
    assert tree.nodes["NumberScale"].display_mode == 'NUMBER'
    assert tree.nodes["SliderCount"].display_mode == 'SLIDER'
    assert set(tree.nodes["ToggleMode"].bl_rna.properties["data_type"].enum_items.keys()) == {"BOOLEAN", "MENU"}
    for node in controls:
        assert node.space == 'SCREEN' and node.inputs[0].pin_gizmo
        assert node.inputs[0].is_linked and node.outputs[0].is_linked
        assert node.inputs[0].links[0].is_valid
    assert tree.nodes["ToggleMode"].inputs[0].type == 'MENU'
    assert tree.nodes["JoystickMove"].auto_reset
    obj = bpy.context.active_object.evaluated_get(bpy.context.evaluated_depsgraph_get())
    assert len(obj.data.vertices) > 0


def run(path):
    assert not path.exists(), path
    tree = make_scene()
    check(tree)
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    bpy.ops.wm.open_mainfile(filepath=str(path))
    check(bpy.data.node_groups["Control Gizmos"])
    print("GIZMO_CONTROLS_REOPEN_PASS")


if __name__ == "__main__":
    if "--" in sys.argv:
        run(Path(sys.argv[sys.argv.index("--") + 1]).resolve())
    else:
        with tempfile.TemporaryDirectory() as directory:
            run(Path(directory) / "controls.blend")
