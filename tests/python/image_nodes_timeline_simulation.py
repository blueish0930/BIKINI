# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""GPU texture simulation must advance without a visible node editor.

Run with --background --factory-startup --python-exit-code 1 --python <this file>.
Only the initial seed uses evaluate(); subsequent results must come from scene.frame_set().
"""

import bpy


def output(tree, socket, name):
    node = tree.nodes.new('ImageNodeFileOutput')
    node.inputs['Name'].default_value = name
    tree.links.new(socket, node.inputs['Image'])
    return node


def pixel(name):
    image = bpy.data.images[name]
    return float(image.pixels[0])


def close_editors():
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'NODE_EDITOR':
                area.type = 'VIEW_3D'
    assert all(area.type != 'NODE_EDITOR'
               for screen in bpy.data.screens for area in screen.areas)


def main():
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_set(1)
    tree = bpy.data.node_groups.new('TimelineSimulation', 'ImageNodeTree')
    sim_out = tree.nodes.new('GeometryNodeSimulationOutput')
    sim_in = tree.nodes.new('GeometryNodeSimulationInput')
    sim_in.pair_with_output(sim_out)
    sim_out.state_items.clear()
    sim_out.state_items.new('FLOAT', 'Value')
    add = tree.nodes.new('ShaderNodeMath')
    add.operation = 'ADD'
    add.inputs[1].default_value = 0.125
    tree.links.new(sim_in.outputs['Value'], add.inputs[0])
    tree.links.new(add.outputs[0], sim_out.inputs['Value'])
    # File Output stores uniform values as a single pixel. Give the scalar a raster
    # so the size assertion also checks that frame updates preserve its domain.
    raster = tree.nodes.new('ImageNodeSetResolution')
    raster.inputs['Width'].default_value = 8
    raster.inputs['Height'].default_value = 8
    tree.links.new(sim_out.outputs['Value'], raster.inputs['Image'])
    output(tree, raster.outputs['Image'], 'TimelineSimulationResult')

    # An independent static output must not be rewritten by frame-only evaluation.
    rgb = tree.nodes.new('CompositorNodeRGB')
    rgb.outputs[0].default_value = (0.25, 0.25, 0.25, 1.0)
    output(tree, rgb.outputs[0], 'TimelineStaticResult')

    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    space.selected_node_group = tree
    tree.image_resolution = (8, 8)
    with bpy.context.temp_override(area=area):
        result, used_gpu = tree.evaluate()
    assert result
    assert abs(pixel('TimelineSimulationResult') - 0.125) < 1e-6
    assert abs(pixel('TimelineStaticResult') - 0.25) < 1e-6
    bpy.data.images['TimelineStaticResult'].pixels[0] = 0.75
    close_editors()

    # This graph has never been displayed or explicitly evaluated. Its time input is
    # two groups deep, so the scene callback must discover nested time dependencies.
    inner = bpy.data.node_groups.new('TimelineTimeInner', 'ImageNodeTree')
    inner.interface.new_socket('Frame', in_out='OUTPUT', socket_type='NodeSocketFloat')
    time = inner.nodes.new('ImageNodeSceneTime')
    inner_out = inner.nodes.new('NodeGroupOutput')
    inner.links.new(time.outputs['Frame'], inner_out.inputs['Frame'])
    outer = bpy.data.node_groups.new('TimelineTimeOuter', 'ImageNodeTree')
    outer.interface.new_socket('Frame', in_out='OUTPUT', socket_type='NodeSocketFloat')
    inner_group = outer.nodes.new('ImageNodeGroup')
    inner_group.node_tree = inner
    outer_out = outer.nodes.new('NodeGroupOutput')
    outer.links.new(inner_group.outputs['Frame'], outer_out.inputs['Frame'])
    cold = bpy.data.node_groups.new('TimelineNeverOpened', 'ImageNodeTree')
    outer_group = cold.nodes.new('ImageNodeGroup')
    outer_group.node_tree = outer
    output(cold, outer_group.outputs['Frame'], 'TimelineNestedTimeResult')

    actual = []
    for frame in range(2, 6):
        scene.frame_set(frame)
        value = pixel('TimelineSimulationResult')
        expected = frame * 0.125
        assert abs(value - expected) < 1e-6, (frame, value, expected)
        assert tuple(bpy.data.images['TimelineSimulationResult'].size) == (8, 8)
        assert abs(pixel('TimelineStaticResult') - 0.75) < 1e-6
        assert abs(pixel('TimelineNestedTimeResult') - frame) < 1e-6
        actual.append(value)

    scene.frame_set(1)
    assert abs(pixel('TimelineSimulationResult') - 0.125) < 1e-6
    scene.frame_set(2)
    assert abs(pixel('TimelineSimulationResult') - 0.25) < 1e-6
    print('TIMELINE_SIMULATION_OK', {'used_gpu': used_gpu, 'values': actual})


if __name__ == '__main__':
    main()
