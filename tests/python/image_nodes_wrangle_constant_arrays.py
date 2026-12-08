# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Verify fixed-array lookups and mutable array semantics on the Image Wrangle GPU."""

import bpy
import gpu
import numpy as np


def main():
    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    tree = bpy.data.node_groups.new('GPU integer array lookup', 'ImageNodeTree')
    space.selected_node_group = tree
    tree.image_resolution = (21, 1)

    def output(name, code):
        wrangle = tree.nodes.new('ImageNodeWrangle')
        wrangle.code = code
        tree.nodes.active = wrangle
        with bpy.context.temp_override(area=area):
            assert bpy.ops.node.image_wrangle_compile() == {'FINISHED'}, name
        sink = tree.nodes.new('ImageNodeFileOutput')
        sink.inputs['Name'].default_value = name
        tree.links.new(wrangle.outputs['Output'], sink.inputs['Image'])

    output('Literal', '''
int offsets[] = array(3, -7, 10, 0, 1, 6, -2, 4);
int reversed[] = {4, -2, 6, 1, 0, 10, -7, 3};
int lookup_pos = @ix - 10;
int value = offsets[lookup_pos++];
Output = set(value, reversed[lookup_pos - 1], lookup_pos, 1);
''')
    output('Mutable', '''
int fixed_looking[] = array(10, 20, 30);
fixed_looking[1] = @ix;
Output = set(fixed_looking[1], fixed_looking[-1], fixed_looking[9], 1);
''')
    output('Array value', '''
int values[] = array(10, 20);
append(values, @ix + 30);
Output = set(values[-1], len(values), values[0], 1);
''')
    output('Dynamic expression', '''
int values[] = array(@ix * 2, 23, -1);
Output = set(values[0], values[1], values[-1], 1);
''')
    output('Scoped lookup', '''
int pick(int j) {
    int palette[] = array(9, 11, 13);
    return palette[j];
}
int result = 0;
{
    int local_values[] = {3, 1};
    result = local_values[@ix % 2];
}
int shadow[] = array(4, 6);
int shadow_value = 0;
{
    int shadow[] = array(35, 36);
    shadow_value = shadow[0];
}
Output = set(pick(@ix % 3), result, shadow_value + shadow[0], 1);
''')

    with bpy.context.temp_override(area=area):
        assert tree.evaluate() == (True, True)
    x = np.arange(21)
    idx = x - 10

    def lookup(values, i):
        values = np.asarray(values)
        valid = (i >= -len(values)) & (i < len(values))
        out = np.zeros(i.shape, dtype=np.int32)
        out[valid] = values[i[valid]]
        return out

    values = [3, -7, 10, 0, 1, 6, -2, 4]
    expected = {
        'Literal': (lookup(values, idx), lookup(values[::-1], idx), idx + 1),
        'Mutable': (x, 30, 0),
        'Array value': (x + 30, 3, 10),
        'Dynamic expression': (x * 2, 23, -1),
        'Scoped lookup': (np.take([9, 11, 13], x % 3), np.take([3, 1], x % 2), 39),
    }
    for name, rgb in expected.items():
        image = bpy.data.images[name]
        assert tuple(image.size) == (21, 1), (name, tuple(image.size))
        pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(-1, 4)
        target = np.column_stack([np.broadcast_to(v, x.shape) for v in (*rgb, 1)])
        np.testing.assert_array_equal(pixels, target, err_msg=name)

    print('IMAGE_WRANGLE_ARRAYS_OK', gpu.platform.backend_type_get(), flush=True)


if __name__ == '__main__':
    main()
