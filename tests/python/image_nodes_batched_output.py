# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Check current-frame publication of multiple signed float outputs with timings on and off."""

import bpy
import numpy as np


def main():
    scene = bpy.context.scene
    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    tree = bpy.data.node_groups.new('Output batch', 'ImageNodeTree')
    space.selected_node_group = tree
    space.overlay.show_overlays = True
    clock = tree.nodes.new('ImageNodeSceneTime')
    outputs = []
    for index in range(4):
        wrangle = tree.nodes.new('ImageNodeWrangle')
        wrangle.input_items.new('FLOAT', 'Frame')
        tree.links.new(clock.outputs['Frame'], wrangle.inputs['Frame'])
        wrangle.code = (
            f'float v = f@Frame + {index}.0;\n'
            'Output = set(v, -v, float(@ix), float(@iy));')
        tree.nodes.active = wrangle
        with bpy.context.temp_override(area=area):
            assert bpy.ops.node.image_wrangle_compile() == {'FINISHED'}
        sink = tree.nodes.new('ImageNodeFileOutput')
        sink.inputs['Name'].default_value = f'Batch {index}'
        tree.links.new(wrangle.outputs['Output'], sink.inputs['Image'])
        outputs.append(sink)

    for timing, width, height in [(False, 37, 21), (True, 17, 31)]:
        space.overlay.show_timing = timing
        space.image_resolution = (width, height)
        tree.image_resolution = (width, height)
        with bpy.context.temp_override(area=area):
            assert tree.evaluate() == (True, True)
        for frame in range(2, 7):
            scene.frame_set(frame)
            for index, sink in enumerate(outputs):
                image = bpy.data.images[sink.inputs['Name'].default_value]
                assert tuple(image.size) == (width, height)
                pixels = np.array(image.pixels[:]).reshape(height, width, 4)
                np.testing.assert_array_equal(pixels[:, :, 0], frame + index)
                np.testing.assert_array_equal(pixels[:, :, 1], -(frame + index))
                np.testing.assert_array_equal(pixels[0, :, 2], np.arange(width))
                np.testing.assert_array_equal(pixels[:, 0, 3], np.arange(height))
    print('GTE_BATCH_OUTPUT_OK')


if __name__ == '__main__':
    main()
