# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Check the GTE ripple stencil, circular propagation and diagonal barriers.

Run in background with factory settings. Set GTE_FORCE_CPU=1 to test the CPU path.
"""

import os

import bpy
import numpy as np


def run_case(area, name, height, obstacle=None, steps=1):
    size = height.shape[0]
    tree = bpy.data.node_groups.new(name, "ImageNodeTree")
    tree.image_resolution = (size, size)
    node = tree.nodes.new("ImageNodeRipple")
    node.inputs["Substeps"].default_value = steps
    node.inputs["Damping"].default_value = 0.0
    node.inputs["Wave Speed"].default_value = 0.5
    node.inputs["Time Step"].default_value = 0.5
    for key, data in (("Height", height), ("Obstacle Mask", obstacle)):
        if data is None:
            continue
        image = bpy.data.images.new(name + key, size, size, float_buffer=True)
        image.colorspace_settings.name = "Non-Color"
        rgba = np.ones((size, size, 4), dtype=np.float32)
        rgba[:, :, :3] = data[:, :, None]
        image.pixels.foreach_set(rgba.ravel())
        image.update()
        source = tree.nodes.new("CompositorNodeImage")
        source.image = image
        tree.links.new(source.outputs["Image"], node.inputs[key])

    output = tree.nodes.new("ImageNodeFileOutput")
    output.inputs["Name"].default_value = name
    tree.links.new(node.outputs["Height"], output.inputs["Image"])
    area.spaces.active.selected_node_group = tree
    with bpy.context.temp_override(area=area):
        used_gpu, success = tree.evaluate()
    assert success and used_gpu == (os.getenv("GTE_FORCE_CPU") != "1")
    values = np.empty((size, size, 4), dtype=np.float32)
    bpy.data.images[name].pixels.foreach_get(values.ravel())
    assert np.isfinite(values).all()
    return values[:, :, 0]


def main():
    area = bpy.context.screen.areas[0]
    area.type = "NODE_EDITOR"
    area.spaces.active.tree_type = "ImageNodeTree"
    y, x = np.mgrid[-32:33, -32:33]
    pulse = run_case(area, "Impulse", (x == 0) & (y == 0))
    expected = np.zeros_like(pulse)
    expected[31:34, 31:34] = np.array([[1, 4, 1], [4, -20, 4], [1, 4, 1]]) / 96.0
    expected[32, 32] += 1.0
    np.testing.assert_allclose(pulse, expected, atol=3e-4)

    # Compare points on the same circle without interpolating the grid.
    ring = run_case(area, "Ring", np.exp(-(x*x + y*y) / 2.0), steps=20)
    assert ring[32, 37] > 0.05
    assert abs(ring[32, 37] - ring[35, 36]) < 0.01

    barrier = run_case(area, "Barrier", (x == -1) & (y == 0), x == y, steps=24)
    assert np.max(np.abs(barrier[x < y])) > 0.01
    assert not barrier[x >= y].any()
    np.testing.assert_allclose(barrier.sum(), 1.0, atol=1e-4)
    print("RIPPLE_STENCIL_OK", ring[32, 37], ring[35, 36])


if __name__ == "__main__":
    main()
