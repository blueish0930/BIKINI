
# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Compare GTE mesh rasterization to an independent BVH from the evaluated mesh."""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def socket(sockets, name):
    return next(sock for sock in sockets if sock.name == name or sock.identifier == name)


def pixels(name):
    image = bpy.data.images[name]
    width, height = image.size
    rgba = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(rgba)
    return rgba.reshape(height, width, 4)


def main():
    size = 128
    plane_width = 3.2
    bpy.ops.mesh.primitive_monkey_add(size=2.0)
    monkey = bpy.context.object
    modifier = monkey.modifiers.new("Reference subdivision", "SUBSURF")
    modifier.levels = 2

    tree = bpy.data.node_groups.new("Rasterize Suzanne", "ImageNodeTree")
    tree.image_resolution = (size, size)
    source = tree.nodes.new("ImageNodeImportGeo")
    source.inputs["Source"].default_value = "Object"
    socket(source.inputs, "Object").default_value = monkey

    setup = tree.nodes.new("ImageNodeRasterizeSetup")
    setup.inputs["Space"].default_value = "World Space"
    setup.inputs["Fit Mode"].default_value = "Manual"
    setup.inputs["Ray Direction"].default_value = (0.0, 1.0, 0.0)
    setup.inputs["Size"].default_value = plane_width
    tree.links.new(source.outputs["Geometry"], setup.inputs["Geometry"])
    raster = tree.nodes.new("ImageNodeRasterizeGeometry")
    tree.links.new(setup.outputs["Geometry"], raster.inputs["Geometry"])

    for name in ("Alpha", "Position"):
        output = tree.nodes.new("ImageNodeFileOutput")
        output.inputs["Name"].default_value = "Reference raster " + name
        tree.links.new(raster.outputs[name], output.inputs["Image"])

    area = bpy.context.screen.areas[0]
    area.type = "NODE_EDITOR"
    area.spaces.active.tree_type = "ImageNodeTree"
    area.spaces.active.selected_node_group = tree
    with bpy.context.temp_override(area=area):
        assert tree.evaluate() == (True, True)

    gpu_mask = pixels("Reference raster Alpha")[:, :, 0] > 0.5
    gpu_points = pixels("Reference raster Position")[:, :, :3]

    evaluated = monkey.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert len(evaluated.vertices) > 8 * len(monkey.data.vertices)
    evaluated.calc_loop_triangles()
    bvh = BVHTree.FromPolygons(
        [vert.co.copy() for vert in evaluated.vertices],
        [tuple(triangle.vertices) for triangle in evaluated.loop_triangles],
        all_triangles=True,
    )
    cpu_points = np.full((size, size, 3), np.nan, dtype=np.float32)
    direction = Vector((0, 1, 0))
    for row in range(size):
        for col in range(size):
            x = ((col + 0.5) / size - 0.5) * plane_width
            z = ((row + 0.5) / size - 0.5) * plane_width
            hit, _normal, _index, _distance = bvh.ray_cast(Vector((x, -12, z)), direction)
            if hit is not None:
                cpu_points[row, col] = hit

    cpu_mask = np.isfinite(cpu_points[:, :, 0])
    common = gpu_mask & cpu_mask
    difference = int(np.count_nonzero(gpu_mask != cpu_mask))
    error = np.linalg.norm(gpu_points[common] - cpu_points[common], axis=1)
    assert common.sum() > size * size / 8
    assert difference <= 2, difference
    assert np.quantile(error, 0.99) < 0.002, np.quantile(error, 0.99)
    print("GTE_RASTERIZE_GEOMETRY_OK", difference, float(np.quantile(error, 0.99)))


if __name__ == "__main__":
    main()

