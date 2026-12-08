# SPDX-FileCopyrightText: 2026 Blender Authors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Check native integer reads, fractional sampling and scatter writes on the GPU."""

import bpy
import numpy as np


def main():
    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    width, height = 7, 5
    space.image_resolution = (width, height)
    tree = bpy.data.node_groups.new('Wrangle pixel functions', 'ImageNodeTree')
    space.selected_node_group = tree

    source_pixels = np.random.default_rng(31).uniform(-1, 2, (height, width, 4)).astype(np.float32)
    source_pixels[:, :, 3] = 1.0
    image = bpy.data.images.new('Sample input', width, height, alpha=True, float_buffer=True)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(source_pixels.ravel())
    source = tree.nodes.new('CompositorNodeImage')
    source.image = image
    source.inputs['Native Resolution'].default_value = True

    def wrangle(code, fields=(), outputs=()):
        node = tree.nodes.new('ImageNodeWrangle')
        for socket_type, name in outputs:
            node.output_items.new(socket_type, name)
        for socket_type, name, socket in fields:
            if socket is not None:
                tree.links.new(socket, node.inputs[-1], handle_dynamic_sockets=True)
                node.input_items[-1].name = name
            else:
                node.input_items.new(socket_type, name)
        node.code = code
        tree.nodes.active = node
        with bpy.context.temp_override(area=area):
            assert bpy.ops.node.image_wrangle_compile() == {'FINISHED'}
        return node

    def sink(socket, name):
        node = tree.nodes.new('ImageNodeFileOutput')
        node.inputs['Name'].default_value = name
        tree.links.new(socket, node.inputs['Image'])

    def read(name, w=width, h=height):
        return np.array(bpy.data.images[name].pixels[:], dtype=np.float32).reshape(h, w, 4)

    sampler = wrangle('''
Output = pixel(Image, @ix, @iy);
Exact = buffer(Image, float(@ix), float(@iy));
ExactInt = buffer(Image, @ix, @iy);
Bilinear = buffer("Image", float(@ix) * 0.6 - 0.35, float(@iy) * 0.8 + 1.1);
Repeat = buffer(Image, float(@ix) - 0.25, float(@iy) + 0.75, "repeat");
''', [('RGBA', 'Image', source.outputs['Image'])], [
        ('RGBA', 'Exact'), ('RGBA', 'ExactInt'), ('RGBA', 'Bilinear'), ('RGBA', 'Repeat'),
    ])
    for name in ('Output', 'Exact', 'ExactInt', 'Bilinear', 'Repeat'):
        sink(sampler.outputs[name], name)

    scatter = wrangle('''
void write_flipped(int x; int y; vector4 value) {
    setpixel(Output, x, y, value);
}
int dst = @resx - 1 - @ix;
if (@ix < 3) {
    write_flipped(dst, @iy, c@Image);
}
int outside = setpixel("Output", -1, @iy, set(9, 9, 9, 9));
int ignored = setpixel(Unused, dst, @iy, c@Image);
Status = set(outside, ignored, 0, 1);
''', [('RGBA', 'Image', source.outputs['Image'])], [('RGBA', 'Unused'), ('RGBA', 'Status')])
    sink(scatter.outputs['Output'], 'Scatter')
    sink(scatter.outputs['Status'], 'Scatter status')

    typed_out = wrangle('''
if ((@ix + @iy) % 2 == 0) {
    setpixel(IntImage, @ix, @iy, @ix - 4);
    setpixel(BoolImage, @ix, @iy, (@ix > @iy));
    setpixel(FloatImage, @ix, @iy, float(@ix * 10 + @iy));
    setpixel(VecImage, @ix, @iy, set(float(@ix) + 0.25, float(@iy) + 0.5, -1.5));
}
''', outputs=[('INT', 'IntImage'), ('BOOLEAN', 'BoolImage'), ('FLOAT', 'FloatImage'), ('VECTOR', 'VecImage')])

    typed_sampler = wrangle('''
int ival = pixel(Integer, @ix, @iy);
float ifilt = buffer(Integer, float(@ix) + 0.5, float(@iy));
bool bval = pixel(Flag, @ix, @iy);
float bfilt = buffer(Flag, float(@ix) + 0.5, float(@iy) + 0.5);
float fval = pixel(Scalar, @ix, @iy);
float ffilt = buffer(Scalar, float(@ix), float(@iy) + 0.5);
vector vval = pixel(Vec, @ix, @iy);
vector vfilt = buffer(Vec, float(@ix) + 0.5, float(@iy));
Output = set(ival, ifilt, bval ? 1.0 : 0.0, bfilt);
Second = set(fval, ffilt, vval.x, vfilt.y);
''', [
        ('INT', 'Integer', typed_out.outputs['IntImage']),
        ('BOOLEAN', 'Flag', typed_out.outputs['BoolImage']),
        ('FLOAT', 'Scalar', typed_out.outputs['FloatImage']),
        ('VECTOR', 'Vec', typed_out.outputs['VecImage']),
    ], outputs=[('RGBA', 'Second')])
    sink(typed_sampler.outputs['Output'], 'Typed samples 1')
    sink(typed_sampler.outputs['Second'], 'Typed samples 2')

    # Native input smaller than output + constant Field input.
    small_w, small_h = 4, 3
    small_pixels = np.random.default_rng(77).uniform(-1, 3, (small_h, small_w, 4)).astype(np.float32)
    small_image = bpy.data.images.new('Small input', small_w, small_h, alpha=True, float_buffer=True)
    small_image.colorspace_settings.name = 'Non-Color'
    small_image.pixels.foreach_set(small_pixels.ravel())
    small_source = tree.nodes.new('CompositorNodeImage')
    small_source.image = small_image
    small_source.inputs['Native Resolution'].default_value = True

    mixed = wrangle('''
vector4 cp = pixel(Const, 99, -5);
vector4 cb = buffer(Const, 2.5, -1.2);
vector4 sb = buffer(Small, float(@ix) * 0.5, float(@iy) * 0.5);
Output = set(cp.r + cb.g, float(image_width(Small) * 10 + image_height(Small)), sb.r, sb.a);
''', [
        ('RGBA', 'Full', source.outputs['Image']),
        ('RGBA', 'Small', small_source.outputs['Image']),
        ('RGBA', 'Const', None),
    ])
    mixed.inputs['Const'].default_value = (0.25, 0.5, 0.75, 1.0)
    sink(mixed.outputs['Output'], 'Native mixed')

    y, x = np.mgrid[:height, :width]
    u = np.clip(x * 0.6 - 0.35, 0, width - 1)
    v = np.clip(y * 0.8 + 1.1, 0, height - 1)
    x0, y0 = u.astype(int), v.astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    u, v = (u - x0)[..., None], (v - y0)[..., None]
    reference = (
        (source_pixels[y0, x0] * (1 - u) + source_pixels[y0, x1] * u) * (1 - v)
        + (source_pixels[y1, x0] * (1 - u) + source_pixels[y1, x1] * u) * v
    )
    wrapped_x = (x - 1) % width
    wrapped_y = (y + 1) % height
    repeat_reference = (
        (source_pixels[y, wrapped_x] * 0.25 + source_pixels[y, x] * 0.75) * 0.25
        + (source_pixels[wrapped_y, wrapped_x] * 0.25 + source_pixels[wrapped_y, x] * 0.75) * 0.75
    )
    expected_scatter = np.zeros_like(source_pixels)
    expected_scatter[:, -3:] = source_pixels[:, :3][:, ::-1]

    mask = ((x + y) % 2) == 0
    nx1 = np.minimum(x + 1, width - 1)
    ny1 = np.minimum(y + 1, height - 1)
    exp_int = np.where(mask, x - 4, 0).astype(np.float32)
    exp_ifilt = 0.5 * (exp_int[y, x] + exp_int[y, nx1])
    exp_bool = np.where(mask & (x > y), 1.0, 0.0).astype(np.float32)
    exp_bfilt = 0.25 * (exp_bool[y, x] + exp_bool[y, nx1] + exp_bool[ny1, x] + exp_bool[ny1, nx1])
    exp_float = np.where(mask, x * 10 + y, 0).astype(np.float32)
    exp_ffilt = 0.5 * (exp_float[y, x] + exp_float[ny1, x])
    exp_vec_x = np.where(mask, x + 0.25, 0.0).astype(np.float32)
    exp_vec_y = np.where(mask, y + 0.5, 0.0).astype(np.float32)
    exp_vfilt_y = 0.5 * (exp_vec_y[y, x] + exp_vec_y[y, nx1])

    sx0 = np.clip(np.floor(x * 0.5).astype(int), 0, small_w - 1)
    sx1 = np.minimum(sx0 + 1, small_w - 1)
    sy0 = np.clip(np.floor(y * 0.5).astype(int), 0, small_h - 1)
    sy1 = np.minimum(sy0 + 1, small_h - 1)
    tx = (np.clip(x * 0.5, 0, small_w - 1) - sx0)[..., None]
    ty = (np.clip(y * 0.5, 0, small_h - 1) - sy0)[..., None]
    exp_sb = (
        (small_pixels[sy0, sx0] * (1 - tx) + small_pixels[sy0, sx1] * tx) * (1 - ty)
        + (small_pixels[sy1, sx0] * (1 - tx) + small_pixels[sy1, sx1] * tx) * ty
    )

    for _ in range(2):
        with bpy.context.temp_override(area=area):
            assert tree.evaluate() == (True, True)
        np.testing.assert_array_equal(read('Output'), source_pixels)
        np.testing.assert_array_equal(read('Exact'), source_pixels)
        np.testing.assert_array_equal(read('ExactInt'), source_pixels)
        np.testing.assert_allclose(read('Bilinear'), reference, atol=1e-6)
        np.testing.assert_allclose(read('Repeat'), repeat_reference, atol=1e-6)
        np.testing.assert_array_equal(read('Scatter'), expected_scatter)
        np.testing.assert_array_equal(read('Scatter status')[:, :, :2], np.stack((x * 0, x * 0 + 1), axis=-1))
        ts1 = read('Typed samples 1')
        np.testing.assert_array_equal(ts1[:, :, 0], exp_int)
        np.testing.assert_allclose(ts1[:, :, 1], exp_ifilt, atol=1e-6)
        np.testing.assert_array_equal(ts1[:, :, 2], exp_bool)
        np.testing.assert_allclose(ts1[:, :, 3], exp_bfilt, atol=1e-6)
        ts2 = read('Typed samples 2')
        np.testing.assert_array_equal(ts2[:, :, 0], exp_float)
        np.testing.assert_allclose(ts2[:, :, 1], exp_ffilt, atol=1e-6)
        np.testing.assert_array_equal(ts2[:, :, 2], exp_vec_x)
        np.testing.assert_allclose(ts2[:, :, 3], exp_vfilt_y, atol=1e-6)
        nm = read('Native mixed')
        np.testing.assert_allclose(nm[:, :, 0], 0.75, atol=1e-6)
        np.testing.assert_allclose(nm[:, :, 1], float(small_w * 10 + small_h), atol=1e-6)
        np.testing.assert_allclose(nm[:, :, 2], exp_sb[:, :, 0], atol=1e-6)
        np.testing.assert_allclose(nm[:, :, 3], exp_sb[:, :, 3], atol=1e-6)

    # Invalid coordinate / target / mixed-write usages must fail evaluation (zero invalid output).
    for err_name, err_code in [
        ('float_pixel_coord', 'Output = pixel(Image, 1.5, 0);'),
        ('float_setpixel_coord', 'setpixel(Output, @X, 0, c@Image);'),
        ('setpixel_on_input', 'setpixel(Image, 0, 0, c@Image);'),
        ('pixel_on_output', 'Output = pixel(Output, 0, 0);'),
        ('mixed_write', 'setpixel(Output, @ix, @iy, c@Image);\nOutput = c@Image;'),
        ('string_setpixel', 'setpixel(Output, @ix, @iy, "bad");'),
        ('invalid_boundary_mode', 'Output = buffer(Image, 0.0, 0.0, "wrong");'),
    ]:
        et = bpy.data.node_groups.new('Err_' + err_name, 'ImageNodeTree')
        space.selected_node_group = et
        es = et.nodes.new('CompositorNodeImage')
        es.image = image
        es.inputs['Native Resolution'].default_value = True
        ew = et.nodes.new('ImageNodeWrangle')
        et.links.new(es.outputs['Image'], ew.inputs[-1], handle_dynamic_sockets=True)
        ew.input_items[-1].name = 'Image'
        ew.code = err_code
        et.nodes.active = ew
        with bpy.context.temp_override(area=area):
            assert bpy.ops.node.image_wrangle_compile() == {'FINISHED'}
        eout = et.nodes.new('ImageNodeFileOutput')
        eout.inputs['Name'].default_value = 'ErrOut_' + err_name
        et.links.new(ew.outputs['Output'], eout.inputs['Image'])
        with bpy.context.temp_override(area=area):
            assert et.evaluate() == (True, True)
        assert np.all(read('ErrOut_' + err_name, 1, 1) == 0.0), err_name
        bpy.data.node_groups.remove(et)

    print('WRANGLE_PIXELS_OK', flush=True)


if __name__ == '__main__':
    main()
