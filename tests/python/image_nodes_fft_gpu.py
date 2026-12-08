# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Compare native GTE GPU FFT and FFTW with independent complex NumPy transforms.

Run: blender --background --factory-startup --python-exit-code 1 --python <this file>
An active GPU context is required, provided by ImageNodeTree.evaluate().
"""

import json
import os
from pathlib import Path
import sys
import time

import bpy
import numpy as np


def main():
    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    rng = np.random.default_rng(55319)
    records = []

    def check(width, height, center, backend, constant=False):
        if backend == 'CPU':
            os.environ['BLENDER_GTE_FFT_BACKEND'] = 'CPU'
        else:
            os.environ.pop('BLENDER_GTE_FFT_BACKEND', None)
        tree = bpy.data.node_groups.new('FFT test', 'ImageNodeTree')
        space.selected_node_group = tree
        space.image_resolution = (width, height)
        rgba = rng.uniform(-4, 4, (height, width, 4)).astype(np.float32)
        rgba[:, :, 3] = 1
        image = None
        if constant:
            rgba[:] = (2, 3, 0, 1)
            source = tree.nodes.new('CompositorNodeRGB')
            source.outputs[0].default_value = (2, 3, 0, 1)
        else:
            image = bpy.data.images.new('FFT complex input', width=width, height=height,
                                        alpha=True, float_buffer=True)
            image.colorspace_settings.name = 'Non-Color'
            image.pixels.foreach_set(rgba.ravel())
            source = tree.nodes.new('CompositorNodeImage')
            source.image = image
        nodes = []
        for name, direction, socket in [('Forward', 'Forward', source.outputs[0]),
                                        ('Roundtrip', 'Inverse', None),
                                        ('Inverse', 'Inverse', source.outputs[0])]:
            fft = tree.nodes.new('ImageNodeFFT')
            fft.inputs['Direction'].default_value = direction
            fft.inputs['Center Spectrum'].default_value = center
            fft.use_output_cache = False
            tree.links.new(socket or nodes[0].outputs[0], fft.inputs['Image'])
            nodes.append(fft)
            out = tree.nodes.new('ImageNodeFileOutput')
            out.inputs['Name'].default_value = 'FFT test ' + name
            tree.links.new(fft.outputs[0], out.inputs['Image'])
        with bpy.context.temp_override(area=area):
            if os.environ.get('BLENDER_GTE_FFT_TRACE'):
                print(f'FFT_CASE {backend} {width} {height} {int(center)} {int(constant)}',
                      file=sys.stderr, flush=True)
            start = time.perf_counter()
            ok, gpu = tree.evaluate()
            elapsed = time.perf_counter() - start
        assert ok and gpu, (ok, gpu)
        z = rgba[:, :, 0].astype(np.float64) + 1j * rgba[:, :, 1].astype(np.float64)
        forward = np.fft.fft2(z) / (width * height)
        if center:
            forward = np.fft.fftshift(forward)
        inverse_input = np.fft.ifftshift(z) if center else z
        inverse = np.fft.ifft2(inverse_input) * (width * height)
        errors = {}
        for name, expected in [('Forward', forward), ('Roundtrip', z), ('Inverse', inverse)]:
            im = bpy.data.images['FFT test ' + name]
            actual = np.array(im.pixels[:], dtype=np.float32).reshape(height, width, 4)
            result = actual[:, :, 0] + 1j * actual[:, :, 1]
            error = float(np.max(np.abs(result - expected)))
            relative = error / max(1.0, float(np.max(np.abs(expected))))
            assert relative < 1e-5, (width, height, center, backend, name, error, relative)
            assert np.all(actual[:, :, 2] == 0), name
            assert np.all(actual[:, :, 3] == 1), name
            errors[name] = {'max_abs': error, 'max_relative_to_peak': relative}
        records.append({'size': [width, height], 'center': center, 'backend': backend,
                        'constant': constant, 'seconds': elapsed, 'errors': errors})
        bpy.data.node_groups.remove(tree)
        if image:
            bpy.data.images.remove(image)
        for im in list(bpy.data.images):
            if im.name.startswith('FFT test '):
                bpy.data.images.remove(im)

    for backend in ['GPU', 'CPU']:
        for width, height in [(1, 1), (1, 64), (64, 1), (2, 2), (32, 16), (128, 64),
                              (512, 256), (1024, 512), (2048, 1024), (4096, 8),
                              (8, 4096), (1, 5), (3, 5), (6, 10), (9, 25), (27, 32),
                              (72, 125), (256, 405), (1200, 800), (4000, 8),
                              (63, 45), (8192, 1), (1, 8192)]:
            for center in [False, True]:
                check(width, height, center, backend)
        check(64, 32, False, backend, constant=True)
        check(64, 32, True, backend, constant=True)
        check(45, 75, True, backend, constant=True)
    os.environ.pop('BLENDER_GTE_FFT_BACKEND', None)
    result = {'passed': len(records), 'cases': records, 'binary': bpy.app.binary_path}
    try:
        import gpu
        result['gpu_backend'] = gpu.platform.backend_type_get()
        result['gpu_renderer'] = gpu.platform.renderer_get()
    except RuntimeError:
        pass
    destination = os.environ.get('GTE_FFT_TEST_REPORT')
    if destination:
        Path(destination).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('IMAGE_FFT_GPU_OK', len(records))


if __name__ == '__main__':
    main()
