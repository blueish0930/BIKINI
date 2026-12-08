# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Viewer placement and independent Image Output/Bake raster dimensions."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np


def main():
    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    tree = bpy.data.node_groups.new('Viewer canvas test', 'ImageNodeTree')
    space.selected_node_group = tree

    width, height = 7, 5
    data = np.random.default_rng(10).random((height, width, 4), dtype=np.float32)
    data[:, :, 3] = 1
    image = bpy.data.images.new('Native raster', width, height, float_buffer=True, alpha=True)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(data.ravel())

    source = tree.nodes.new('CompositorNodeImage')
    source.image = image
    source.inputs['Native Resolution'].default_value = True
    viewer = tree.nodes.new('ImageNodeViewer')
    tree.links.new(source.outputs['Image'], viewer.inputs['Image'])
    out = tree.nodes.new('ImageNodeFileOutput')
    out.inputs['Name'].default_value = 'Native raster output'
    assert 'Native Resolution' not in out.inputs
    tree.links.new(source.outputs['Image'], out.inputs['Image'])
    constant = tree.nodes.new('ImageNodeFileOutput')
    constant.inputs['Name'].default_value = 'Constant output'
    constant.inputs['Image'].default_value = (0.25, 0.5, 0.75, 1)

    def read(name):
        image = bpy.data.images[name]
        w, h = image.size
        return np.asarray(image.pixels[:], dtype=np.float32).reshape(h, w, 4)

    for w, h in ((14, 9), (12, 10), (5, 3), (1, 257), (7, 5)):
        space.image_resolution = (w, h)
        with bpy.context.temp_override(area=area):
            assert tree.evaluate() == (True, True)
        expected = np.zeros((h, w, 4), dtype=np.float32)
        expected[:height, :width] = data[:h, :w]
        np.testing.assert_allclose(read('Viewer Node'), expected, atol=3e-6)
        np.testing.assert_array_equal(read('Native raster output'), data)
        assert tuple(bpy.data.images['Constant output'].size) == (1, 1)

    with TemporaryDirectory(prefix='gte_bake_raster_') as directory:
        bake = tree.nodes.new('ImageNodeBakeImage')
        bake.inputs['Path'].default_value = directory
        tree.links.new(source.outputs['Image'], bake.inputs['Image'])
        space.image_resolution = (32, 16)
        with bpy.context.temp_override(area=area):
            assert bpy.ops.node.image_process_bake() == {'FINISHED'}
        paths = list(Path(directory).glob('*.png'))
        assert len(paths) == 1, paths
        baked = bpy.data.images.load(str(paths[0]), check_existing=False)
        assert tuple(baked.size) == (width, height)
        bpy.data.images.remove(baked)

    print('VIEWER_CANVAS_AND_NATIVE_OUTPUTS_OK', flush=True)


if __name__ == '__main__':
    main()
