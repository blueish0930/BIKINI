# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Exercise GTE Normal Blend, connected regions and geometry flowing through a group."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np


def rgba_source(tree, name, rgba):
    height, width = rgba.shape[:2]
    image = bpy.data.images.new(name, width, height, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(np.asarray(rgba, dtype=np.float32).ravel())
    image.pack()
    source = tree.nodes.new("CompositorNodeImage")
    source.image = image
    source.inputs["Native Resolution"].default_value = True
    return source


def gray_source(tree, name, gray):
    rgba = np.ones((*gray.shape, 4), dtype=np.float32)
    rgba[:, :, :3] = gray[:, :, None]
    return rgba_source(tree, name, rgba)


def output(tree, socket, name):
    node = tree.nodes.new("ImageNodeFileOutput")
    node.inputs["Name"].default_value = name
    tree.links.new(socket, node.inputs["Image"])


def pixels(name):
    image = bpy.data.images[name]
    width, height = image.size
    data = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    return data.reshape(height, width, 4)


def evaluate(area, tree):
    area.spaces.active.selected_node_group = tree
    with bpy.context.temp_override(area=area):
        assert tree.evaluate() == (True, True)


def expected_normal(method, factor):
    base = np.array([0.6, 0.0, 0.8])
    detail = np.array([0.0, 0.6, 0.8])
    weighted = (1.0 - factor) * np.array([0.0, 0.0, 1.0]) + factor * detail
    weighted /= np.linalg.norm(weighted)
    if method == "Reoriented":
        # Independent reference: Rotate about Y to send +Z to the base normal.
        rotation = np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]])
        normal = rotation @ weighted
    elif method == "Whiteout":
        normal = np.r_[base[:2] + weighted[:2], base[2] * weighted[2]]
    else:
        normal = np.r_[base[:2] + weighted[:2], base[2]]
    return (normal / np.linalg.norm(normal) + 1.0) * 0.5


def check_normal_blend(area):
    tree = bpy.data.node_groups.new("Normal blend", "ImageNodeTree")
    texels = np.ones((3, 5, 4), dtype=np.float32)
    texels[:, :, :3] = (0.8, 0.5, 0.9)
    texture = rgba_source(tree, "Base normals", texels)
    blend = tree.nodes.new("ImageNodeNormalBlend")
    blend.inputs["Detail"].default_value = (0.5, 0.8, 0.9, 1.0)
    assert blend.inputs["Method"].default_value == "Reoriented"
    link = tree.links.new(texture.outputs["Image"], blend.inputs["Base"])
    output(tree, blend.outputs["Normal"], "Blended normals")
    for method in ("Reoriented", "Whiteout", "UDN"):
        blend.inputs["Method"].default_value = method
        for factor in (0.0, 0.25, 1.0):
            blend.inputs["Factor"].default_value = factor
            evaluate(area, tree)
            expected = np.broadcast_to(expected_normal(method, factor), (3, 5, 3))
            np.testing.assert_allclose(pixels("Blended normals")[:, :, :3], expected, atol=1e-3)
    tree.links.remove(link)
    blend.inputs["Base"].default_value = (0.8, 0.5, 0.9, 1.0)
    for method in ("Reoriented", "Whiteout", "UDN"):
        blend.inputs["Method"].default_value = method
        evaluate(area, tree)
        np.testing.assert_allclose(pixels("Blended normals")[0, 0, :3],
                                   expected_normal(method, 1.0), atol=1e-4)


def check_group_menu(area):
    for tree_type, group_type, consumer in (
            ("GeometryNodeTree", "GeometryNodeGroup", "GeometryNodeMenuSwitch"),
            ("CompositorNodeTree", "CompositorNodeGroup", "CompositorNodeKuwahara"),
            ("ImageNodeTree", "ImageNodeGroup", "ImageNodeNormalBlend")):
        sub = bpy.data.node_groups.new("Menu definition " + tree_type, tree_type)
        method = sub.interface.new_socket(name="Method", in_out="INPUT", socket_type="NodeSocketMenu")
        group_input = sub.nodes.new("NodeGroupInput")
        node = sub.nodes.new(consumer)
        socket = next(s for s in node.inputs if s.type == "MENU")
        sub.links.new(group_input.outputs["Method"], socket)
        host = bpy.data.node_groups.new("Menu consumer " + tree_type, tree_type)
        group = host.nodes.new(group_type)
        group.node_tree = sub
        assert method.default_value, tree_type
        assert group.inputs["Method"].default_value == method.default_value, tree_type
        if tree_type != "ImageNodeTree":
            continue

        result = sub.interface.new_socket(name="Normal", in_out="OUTPUT", socket_type="NodeSocketColor")
        group_output = sub.nodes.new("NodeGroupOutput")
        sub.links.new(node.outputs["Normal"], group_output.inputs[result.identifier])
        texels = np.empty((3, 5, 4), dtype=np.float32)
        texels[:] = (0.8, 0.5, 0.9, 1.0)
        source = rgba_source(sub, "Group base normals", texels)
        sub.links.new(source.outputs["Image"], node.inputs["Base"])
        node.inputs["Detail"].default_value = (0.5, 0.8, 0.9, 1.0)
        method.default_value = "UDN"
        group_new = host.nodes.new(group_type)
        group_new.node_tree = sub
        assert group_new.inputs["Method"].default_value == "UDN"
        assert group.inputs["Method"].default_value == "Reoriented"
        output(host, group.outputs["Normal"], "Group menu normals")
        for selection in ("Reoriented", "Whiteout", "UDN"):
            group.inputs["Method"].default_value = selection
            evaluate(area, host)
            assert group.inputs["Method"].default_value == selection
            expected = np.broadcast_to(expected_normal(selection, 1.0), (3, 5, 3))
            np.testing.assert_allclose(pixels("Group menu normals")[:, :, :3], expected, atol=1e-3)
        host.use_fake_user = True


def check_regions(area):
    tree = bpy.data.node_groups.new("Blob regions", "ImageNodeTree")
    mask = np.zeros((16, 24), dtype=np.float32)
    mask[3, 3:5] = 1.0
    mask[4, 5] = 1.0
    mask[10:12, 16:18] = 1.0
    values = np.arange(mask.size, dtype=np.float32).reshape(mask.shape) / 8.0
    source = gray_source(tree, "Region mask", mask)
    value = gray_source(tree, "Region signal", values)
    segment = tree.nodes.new("ImageNodeSegmentByConnectivity")
    stats = tree.nodes.new("ImageNodeStatisticsByID")
    blobs = tree.nodes.new("ImageNodePointsFromBlobs")
    tree.links.new(source.outputs["Image"], segment.inputs["Mask"])
    tree.links.new(source.outputs["Image"], blobs.inputs["Mask"])
    tree.links.new(segment.outputs["ID"], stats.inputs["ID"])
    tree.links.new(value.outputs["Image"], stats.inputs["Value"])
    island_uv = tree.nodes.new("ImageNodeIslandUV")
    tree.links.new(segment.outputs["ID"], island_uv.inputs["Integer ID"])
    output(tree, island_uv.outputs["UV"], "Integer island UV")
    output(tree, stats.outputs["Area"], "Region area")
    output(tree, stats.outputs["Minimum"], "Region min")
    output(tree, stats.outputs["Maximum"], "Region max")

    # Pass geometry through a group interface and a reroute before stamping.
    group = bpy.data.node_groups.new("Geometry pass-through", "ImageNodeTree")
    group.interface.new_socket(name="Points", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Points", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    group_in = group.nodes.new("NodeGroupInput")
    group_out = group.nodes.new("NodeGroupOutput")
    group.links.new(group_in.outputs["Points"], group_out.inputs["Points"])
    group_node = tree.nodes.new("ImageNodeGroup")
    group_node.node_tree = group
    tree.links.new(blobs.outputs["Points"], group_node.inputs["Points"])

    reroute = tree.nodes.new("NodeReroute")
    tree.links.new(group_node.outputs["Points"], reroute.inputs[0])
    stamp = tree.nodes.new("ImageNodePointStamp")
    tree.links.new(reroute.outputs[0], stamp.inputs["Points"])
    stamp_color = tree.nodes.new("CompositorNodeRGB")
    stamp_color.outputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    tree.links.new(stamp_color.outputs[0], stamp.inputs["Stamp"])
    output(tree, stamp.outputs["Color"], "Blob point stamps")

    evaluate(area, tree)
    area_pixels = pixels("Region area")[:, :, 0]
    assert area_pixels[3, 3] == 2 and area_pixels[4, 5] == 1 and area_pixels[10, 16] == 4
    assert area_pixels[0, 0] == 0
    assert np.any(np.abs(pixels("Integer island UV")[3, 3, :2]) > 0.0)
    assert pixels("Region min")[11, 17, 0] == values[10, 16]
    assert pixels("Region max")[10, 16, 0] == values[11, 17]
    assert np.any(pixels("Blob point stamps")[:, :, 3] > 0.0)
    segment.inputs["Diagonal"].default_value = True
    stats.inputs["Diagonal"].default_value = True
    evaluate(area, tree)
    area_pixels = pixels("Region area")[:, :, 0]
    assert area_pixels[3, 3] == 3 and area_pixels[4, 5] == 3
    np.testing.assert_equal(pixels("Region max")[3, 3, 0], values[4, 5])

    tree.use_fake_user = True


def check_menu_and_nodes(area):
    tree = bpy.data.node_groups.new("Node admission", "ImageNodeTree")
    compositor = bpy.data.node_groups.new("Standard compositor", "CompositorNodeTree")
    from bl_ui import node_add_menu_image
    assert not any("terrain" in name.lower() for name in dir(node_add_menu_image))
    for suffix in ("Primitive", "Erosion", "Simulate", "Modify", "Derive", "Color", "Combine"):
        assert not hasattr(bpy.types, "ImageNodeTerrain" + suffix), suffix
    for node_type in ("CompositorNodeRLayers", "CompositorNodeCryptomatte", "CompositorNodeCryptomatteV2"):
        compositor.nodes.new(node_type)
        try:
            tree.nodes.new(node_type)
        except RuntimeError:
            pass
        else:
            raise AssertionError(node_type)

    rgba = np.ones((7, 7, 4), dtype=np.float32)
    rgba[:, :3, :3] = 0.25
    rgba[:, 3:, :3] = 0.75
    rgba[3, 1, :3] = 1.0
    src = rgba_source(tree, "Kuwahara source", rgba)
    kuwahara = tree.nodes.new("CompositorNodeKuwahara")
    kuwahara.inputs["Type"].default_value = "Classic"
    kuwahara.inputs["Size"].default_value = 1.0
    tree.links.new(src.outputs["Image"], kuwahara.inputs["Image"])
    output(tree, kuwahara.outputs[0], "Kuwahara result")
    evaluate(area, tree)
    result = pixels("Kuwahara result")
    assert result.shape == rgba.shape and np.isfinite(result).all()
    assert result[3, 1, 0] < 0.95
    np.testing.assert_allclose(result[3, 5, :3], 0.75, atol=1e-3)


def check_legacy_geometry(area):
    tree = bpy.data.node_groups.new("Legacy geometry pipeline", "ImageNodeTree")
    old_geo = tree.nodes.new("ImageNodeImportGeo")
    nested = old_geo.node_tree
    group_output = next(node for node in nested.nodes if node.type == "GROUP_OUTPUT")
    geometry_input = group_output.inputs["Geometry"]
    geometry_source = geometry_input.links[0].from_socket
    attribute = nested.nodes.new("GeometryNodeStoreNamedAttribute")
    attribute.data_type = "FLOAT"
    attribute.domain = "POINT"
    attribute.inputs["Name"].default_value = "Signal"
    attribute.inputs["Value"].default_value = 0.625
    nested.links.new(geometry_source, attribute.inputs["Geometry"])
    nested.links.new(attribute.outputs["Geometry"], geometry_input)
    raster = tree.nodes.new("ImageNodeRasterizeGeometry")
    raster.inputs["Attributes"].default_value = "Signal"
    tree.links.new(old_geo.outputs["Geometry"], raster.inputs["Geometry"])
    output(tree, raster.outputs["Alpha"], "Legacy geometry alpha")
    separate = tree.nodes.new("NodeSeparateBundle")
    separate.bundle_items.new("FLOAT", "Signal")
    tree.links.new(raster.outputs["Attributes"], separate.inputs["Bundle"])
    output(tree, separate.outputs["Signal"], "Raster bundle signal")

    old_points = tree.nodes.new("ImageNodeImportPoints")
    stamp = tree.nodes.new("ImageNodePointStamp")
    tree.links.new(old_points.outputs["Points"], stamp.inputs["Points"])
    stamp_color = tree.nodes.new("CompositorNodeRGB")
    stamp_color.outputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    tree.links.new(stamp_color.outputs[0], stamp.inputs["Stamp"])
    output(tree, stamp.outputs["Color"], "Legacy point stamps")
    reroute = tree.nodes.new("NodeReroute")
    tree.links.new(stamp.outputs["Bundle"], reroute.inputs[0])
    get = tree.nodes.new("NodeGetBundleItem")
    get.inputs["Path"].default_value = "alpha"
    tree.links.new(reroute.outputs[0], get.inputs["Bundle"])
    output(tree, get.outputs["Item"], "Stamp bundle alpha")
    evaluate(area, tree)
    coverage = pixels("Legacy geometry alpha")[:, :, 0] > 0.0
    assert np.any(coverage)
    np.testing.assert_allclose(pixels("Raster bundle signal")[:, :, 0][coverage], 0.625, atol=1e-3)
    stamp_alpha = pixels("Legacy point stamps")[:, :, 3]
    assert np.any(stamp_alpha > 0.0)
    np.testing.assert_allclose(pixels("Stamp bundle alpha")[:, :, 0], stamp_alpha, atol=1e-3)


def check_native_bundles(area):
    group = bpy.data.node_groups.new("Pack layer", "ImageNodeTree")
    group.interface.new_socket(name="Layer", in_out="INPUT", socket_type="NodeSocketColor")
    group.interface.new_socket(name="ID", in_out="INPUT", socket_type="NodeSocketInt")
    group.interface.new_socket(name="Bundle", in_out="OUTPUT", socket_type="NodeSocketBundle")
    group_input = group.nodes.new("NodeGroupInput")
    group_output = group.nodes.new("NodeGroupOutput")
    combine = group.nodes.new("NodeCombineBundle")
    combine.bundle_items.new("RGBA", "Layer")
    combine.bundle_items.new("INT", "ID")
    group.links.new(group_input.outputs["Layer"], combine.inputs["Layer"])
    group.links.new(group_input.outputs["ID"], combine.inputs["ID"])
    group.links.new(combine.outputs["Bundle"], group_output.inputs["Bundle"])

    tree = bpy.data.node_groups.new("Native layer bundles", "ImageNodeTree")
    tree.use_fake_user = True
    switch = tree.nodes.new("GeometryNodeSwitch")
    switch.name = "Bundle branch"
    switch.input_type = "BUNDLE"
    for index in range(2):
        instance = tree.nodes.new("ImageNodeGroup")
        instance.node_tree = group
        instance.inputs["ID"].default_value = 23 + index
        data = np.empty((4, 6, 4), dtype=np.float32)
        data[:] = (0.25 + index * 0.5, 0.5, 0.0, 1.0)
        source = rgba_source(tree, f"Bundle source {index}", data)
        tree.links.new(source.outputs["Image"], instance.inputs["Layer"])
        reroute = tree.nodes.new("NodeReroute")
        tree.links.new(instance.outputs["Bundle"], reroute.inputs[0])
        tree.links.new(reroute.outputs[0], switch.inputs[("False", "True")[index]])

        separate = tree.nodes.new("NodeSeparateBundle")
        separate.bundle_items.new("RGBA", "Layer")
        separate.bundle_items.new("INT", "ID")
        tree.links.new(reroute.outputs[0], separate.inputs["Bundle"])
        output(tree, separate.outputs["Layer"], f"Bundle layer {index}")
        output(tree, separate.outputs["ID"], f"Bundle ID {index}")

        store = tree.nodes.new("NodeStoreBundleItem")
        store.inputs["Path"].default_value = "nested/Scalar"
        store.inputs["Item"].default_value = 0.25 + index
        tree.links.new(reroute.outputs[0], store.inputs["Bundle"])
        get = tree.nodes.new("NodeGetBundleItem")
        get.inputs["Path"].default_value = "nested/Scalar"
        get.inputs["Remove"].default_value = True
        tree.links.new(store.outputs["Bundle"], get.inputs["Bundle"])
        output(tree, get.outputs["Item"], f"Bundle nested value {index}")
        removed = tree.nodes.new("NodeGetBundleItem")
        removed.inputs["Path"].default_value = "nested/Scalar"
        tree.links.new(get.outputs["Bundle"], removed.inputs["Bundle"])
        output(tree, removed.outputs["Exists"], f"Bundle removed {index}")

    select = tree.nodes.new("NodeSeparateBundle")
    select.bundle_items.new("RGBA", "Layer")
    tree.links.new(switch.outputs[0], select.inputs["Bundle"])
    output(tree, select.outputs["Layer"], "Bundle selected branch")
    evaluate(area, tree)
    np.testing.assert_allclose(pixels("Bundle selected branch")[:, :, 0], 0.25, atol=1e-3)
    switch.inputs["Switch"].default_value = True
    evaluate(area, tree)
    assert_native_bundle_values()


def assert_native_bundle_values():
    np.testing.assert_allclose(pixels("Bundle selected branch")[:, :, 0], 0.75, atol=1e-3)
    for index in range(2):
        layer = pixels(f"Bundle layer {index}")
        assert layer.shape == (4, 6, 4)
        np.testing.assert_allclose(layer[:, :, 0], 0.25 + index * 0.5, atol=1e-3)
        assert pixels(f"Bundle ID {index}")[0, 0, 0] == 23 + index
        np.testing.assert_allclose(pixels(f"Bundle nested value {index}")[0, 0, 0], 0.25 + index)
        assert pixels(f"Bundle removed {index}")[0, 0, 0] == 0.0


def check_named_image_material(area):
    tree = bpy.data.node_groups.new("Named shader image", "ImageNodeTree")
    out = tree.nodes.new("ImageNodeFileOutput")
    out.inputs["Name"].default_value = "Named GTE map"
    out.inputs["Image"].default_value = (0.25, 0.0, 0.0, 1.0)
    evaluate(area, tree)
    material = bpy.data.materials.new("Uses named output")
    material.use_nodes = True
    texture = material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = bpy.data.images["Named GTE map"]
    first_image = texture.image
    out.inputs["Image"].default_value = (0.75, 0.0, 0.0, 1.0)
    evaluate(area, tree)
    assert texture.image == first_image == bpy.data.images["Named GTE map"]
    assert texture.image.pixels[0] == 0.75


def main():
    area = bpy.context.screen.areas[0]
    area.type = "NODE_EDITOR"
    area.spaces.active.tree_type = "ImageNodeTree"
    area.spaces.active.image_resolution = (64, 48)
    check_menu_and_nodes(area)
    check_normal_blend(area)
    check_group_menu(area)
    check_regions(area)
    check_legacy_geometry(area)
    check_native_bundles(area)
    check_named_image_material(area)
    with TemporaryDirectory(prefix="gte_cop_reopen_") as directory:
        path = str(Path(directory) / "gte_regions.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path)
        bpy.ops.wm.open_mainfile(filepath=path)
        window = bpy.context.window_manager.windows[0]
        area = next(area for area in window.screen.areas if area.type == "NODE_EDITOR")
        group_host = bpy.data.node_groups["Menu consumer ImageNodeTree"]
        assert group_host.nodes["Group"].inputs["Method"].default_value == "UDN"
        with bpy.context.temp_override(window=window):
            evaluate(area, bpy.data.node_groups["Blob regions"])
            evaluate(area, bpy.data.node_groups["Native layer bundles"])
            evaluate(area, group_host)
        assert_native_bundle_values()
        assert pixels("Region area")[3, 3, 0] == 3
        np.testing.assert_allclose(pixels("Group menu normals")[0, 0, :3],
                                   expected_normal("UDN", 1.0), atol=1e-3)
    print("GTE_COP_REGIONS_OK", flush=True)


if __name__ == "__main__":
    main()
