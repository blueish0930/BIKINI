# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Check native GPU Texture Editor simulations, including timeline-only cooks."""

import bpy
import numpy as np


def output(tree, socket, name):
    node = tree.nodes.new("ImageNodeFileOutput")
    node.inputs["Name"].default_value = name
    tree.links.new(socket, node.inputs["Image"])


def pixels(name):
    image = bpy.data.images[name]
    width, height = image.size
    values = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(values)
    return values.reshape(height, width, 4)


def evaluate(area, tree):
    area.spaces.active.selected_node_group = tree
    with bpy.context.temp_override(area=area):
        assert tree.evaluate() == (True, True)


def native_zone(name):
    tree = bpy.data.node_groups.new(name, "ImageNodeTree")
    tree.image_resolution = (64, 64)
    input_node = tree.nodes.new(f"ImageNode{name}Input")
    output_node = tree.nodes.new(f"ImageNode{name}Output")
    assert input_node.pair_with_output(output_node)
    return tree, input_node, output_node


def check_feedback_counter(scene, area, zone_name, field, vector=False):
    scene.frame_set(1)
    tree, zone_in, zone_out = native_zone(zone_name)
    zone_out.inputs["Advect"].default_value = False

    if field == "Velocity":
        zone_in.inputs[field].default_value = (0.25, 0.25)
        add = tree.nodes.new("ShaderNodeVectorMath")
        add.inputs[1].default_value = (0.125, 0.125, 0.125)
    elif vector:
        zone_in.inputs[field].default_value = (0.25, 0.25, 0.25, 1.0)
        add = tree.nodes.new("ShaderNodeVectorMath")
        add.inputs[1].default_value = (0.125, 0.125, 0.125)
    else:
        zone_in.inputs[field].default_value = 0.25
        add = tree.nodes.new("ShaderNodeMath")
        add.inputs[1].default_value = 0.125
    add.operation = "ADD"
    tree.links.new(zone_in.outputs[field], add.inputs[0])
    tree.links.new(add.outputs[0], zone_out.inputs[field])
    output(tree, zone_out.outputs[field], zone_name + " result")
    evaluate(area, tree)

    for frame, expected in ((1, 0.375), (2, 0.5), (3, 0.625), (4, 0.75), (1, 0.375)):
        if scene.frame_current != frame:
            scene.frame_set(frame)
        actual = float(pixels(zone_name + " result")[0, 0, 0])
        assert abs(actual - expected) < 1.0e-5, (zone_name, frame, actual, expected)


def check_spatial_zone(scene, area, zone_name):
    scene.frame_set(1)
    tree, zone_in, zone_out = native_zone(zone_name)
    # The z=0 slice of a sphere gives a circular mask in the default [-1, 1] domain.
    shape = tree.nodes.new("ImageNodeSDFShape")
    shape.shape_type = "SPHERE"
    shape.inputs["Radius"].default_value = 0.20
    seed = tree.nodes.new("ShaderNodeMath")
    seed.operation = "LESS_THAN"
    seed.inputs[1].default_value = 0.0
    tree.links.new(shape.outputs["Distance"], seed.inputs[0])

    if zone_name == "ReactionDiffusion":
        tree.links.new(seed.outputs[0], zone_in.inputs["Seed"])
        zone_out.inputs["Substeps"].default_value = 4
        state_sockets = ("State", "Feed Rate", "Kill Rate")
        field = "B"
    else:
        tree.links.new(seed.outputs[0], zone_in.inputs["Height"])
        state_sockets = ("Height", "Velocity", "Source", "Obstacle Mask")
        field = "Height"
    for name in state_sockets:
        tree.links.new(zone_in.outputs[name], zone_out.inputs[name])
    output(tree, zone_out.outputs[field], zone_name + " result")
    evaluate(area, tree)

    before = pixels(zone_name + " result")
    for frame in range(2, 6):
        scene.frame_set(frame)
    after = pixels(zone_name + " result")
    assert before.shape == after.shape == (64, 64, 4)
    assert np.isfinite(before).all() and np.isfinite(after).all()
    assert float(np.max(np.abs(after - before))) > 1.0e-3, zone_name


def check_independent_zones(scene, area):
    scene.frame_set(1)
    tree, zone_in, zone_out = native_zone("FlowSim")
    zone_out.inputs["Advect"].default_value = False
    zone_in.inputs["Velocity"].default_value = (0.25, 0.0)
    add = tree.nodes.new("ShaderNodeVectorMath")
    add.operation = "ADD"
    add.inputs[1].default_value = (0.0625, 0.0, 0.0)
    tree.links.new(zone_in.outputs["Velocity"], add.inputs[0])
    tree.links.new(add.outputs[0], zone_out.inputs["Velocity"])
    output(tree, zone_out.outputs["Velocity"], "Active zone counter")

    # The two zones share the editor, not a feedback path. The second one only has an
    # inactive Viewer. It must not trigger a replay of the active zone on every frame.
    idle_in = tree.nodes.new("ImageNodeFlowSimInput")
    idle_out = tree.nodes.new("ImageNodeFlowSimOutput")
    assert idle_in.pair_with_output(idle_out)
    idle_out.inputs["Advect"].default_value = False
    tree.links.new(idle_in.outputs["Velocity"], idle_out.inputs["Velocity"])
    idle_viewer = tree.nodes.new("ImageNodeViewer")
    tree.links.new(idle_out.outputs["Velocity"], idle_viewer.inputs["Image"])
    active_viewer = tree.nodes.new("ImageNodeViewer")
    tree.links.new(zone_out.outputs["Velocity"], active_viewer.inputs["Image"])
    tree.nodes.active = active_viewer
    evaluate(area, tree)

    for frame in range(2, 47):
        scene.frame_set(frame)
    actual = float(pixels("Active zone counter")[0, 0, 0])
    expected = 0.25 + 46 * 0.0625
    assert abs(actual - expected) < 1.0e-5, (actual, expected)


def check_pyro3d_zone(scene, area):
    scene.frame_set(1)
    tree = bpy.data.node_groups.new("Pyro3D Sim", "ImageNodeTree")
    tree.image_resolution = (64, 64)
    zin = tree.nodes.new("ImageNodePyroSimInput")
    zout = tree.nodes.new("ImageNodePyroSimOutput")
    assert zin.pair_with_output(zout)
    zout.inputs["Voxel Resolution"].default_value = 32
    zout.inputs["Iterations"].default_value = 2

    emit = tree.nodes.new("ImageNodePyroEmit")
    emit.inputs["Center"].default_value = (0.5, 0.2, 0.5)
    emit.inputs["Radius"].default_value = (0.14, 0.14, 0.14)
    emit.inputs["Density Scale"].default_value = 10.0
    emit.inputs["Temperature Scale"].default_value = 8.0
    emit.inputs["Fuel Scale"].default_value = 2.0

    comb = tree.nodes.new("ImageNodePyroCombustion")
    buoy = tree.nodes.new("ImageNodePyroBuoyancy")
    turb = tree.nodes.new("ImageNodePyroTurbulence")
    dist = tree.nodes.new("ImageNodePyroDisturbance")
    diss = tree.nodes.new("ImageNodePyroDissipate")
    light = tree.nodes.new("ImageNodePyroLight")
    light.inputs["Steps"].default_value = 32

    tree.links.new(zin.outputs["Volume"], emit.inputs["Volume"])
    tree.links.new(emit.outputs["Volume"], comb.inputs["Volume"])
    tree.links.new(comb.outputs["Volume"], buoy.inputs["Volume"])
    tree.links.new(buoy.outputs["Volume"], turb.inputs["Volume"])
    tree.links.new(turb.outputs["Volume"], dist.inputs["Volume"])
    tree.links.new(dist.outputs["Volume"], diss.inputs["Volume"])
    tree.links.new(diss.outputs["Volume"], zout.inputs["Volume"])
    tree.links.new(zout.outputs["Volume"], light.inputs["Volume"])
    output(tree, light.outputs["Color"], "Pyro3D color")
    output(tree, zout.outputs["Density"], "Pyro3D slice")

    evaluate(area, tree)
    f1 = pixels("Pyro3D color").copy()
    assert np.isfinite(f1).all() and float(f1[..., 3].max()) > 0.05

    for f in range(2, 6):
        scene.frame_set(f)
    f5 = pixels("Pyro3D color").copy()
    assert np.isfinite(f5).all() and float(f5[..., 3].max()) > 0.05
    assert float(np.max(np.abs(f5 - f1))) > 0.02

    # Rewind to frame 1 must reset back to frame 1 output identically.
    scene.frame_set(1)
    f1_rewind = pixels("Pyro3D color").copy()
    assert float(np.max(np.abs(f1_rewind - f1))) < 1e-4


def check_viewer_isolation(scene, area):
    scene.frame_set(1)
    active = bpy.data.node_groups.new("Static Viewer", "ImageNodeTree")
    active.image_resolution = (32, 32)
    still = active.nodes.new("CompositorNodeRGB")
    still.outputs[0].default_value = (0.125, 0.3, 0.55, 1.0)
    viewer = active.nodes.new("ImageNodeViewer")
    active.links.new(still.outputs[0], viewer.inputs["Image"])
    active.nodes.active = viewer

    animated = bpy.data.node_groups.new("Inactive Viewer", "ImageNodeTree")
    animated.image_resolution = (32, 32)
    time = animated.nodes.new("ImageNodeSceneTime")
    viewer = animated.nodes.new("ImageNodeViewer")
    animated.links.new(time.outputs["Frame"], viewer.inputs["Image"])
    animated.nodes.active = viewer
    output(animated, time.outputs["Frame"], "Background Frame")

    evaluate(area, active)
    reference = pixels("Viewer Node")
    scene.frame_set(2)
    np.testing.assert_array_equal(pixels("Viewer Node"), reference)
    assert float(pixels("Background Frame")[0, 0, 0]) == 2.0

    area.type = "VIEW_3D"
    scene.frame_set(3)
    np.testing.assert_array_equal(pixels("Viewer Node"), reference)
    assert float(pixels("Background Frame")[0, 0, 0]) == 3.0


def main():
    scene = bpy.context.scene
    scene.frame_start = 1
    area = bpy.context.screen.areas[0]
    area.type = "NODE_EDITOR"
    area.spaces.active.tree_type = "ImageNodeTree"

    check_feedback_counter(scene, area, "FlowSim", "Velocity", vector=True)
    check_feedback_counter(scene, area, "FlowSim", "Dye", vector=True)
    check_spatial_zone(scene, area, "ReactionDiffusion")
    check_spatial_zone(scene, area, "Ripple")
    check_independent_zones(scene, area)
    check_pyro3d_zone(scene, area)
    check_viewer_isolation(scene, area)
    print("GTE_NATIVE_SIMULATION_OK")


if __name__ == "__main__":
    main()

