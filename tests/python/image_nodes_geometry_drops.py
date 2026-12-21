# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Check Outliner drop operators in the GPU Texture Editor and its embedded geometry editor."""

import bpy


def check_drops(space, tree, obj, collection):
    assert space.edit_tree == tree
    for op, value, socket in (
            (bpy.ops.node.add_object, obj, 'Object'),
            (bpy.ops.node.add_collection, collection, 'Collection'),
    ):
        before = len(tree.nodes)
        assert op.poll(), (tree.name, socket)
        assert op(session_uid=value.session_uid) == {'FINISHED'}
        assert len(tree.nodes) == before + 1
        node = tree.nodes.active
        assert node.select and node.inputs[socket].default_value == value
        assert node.inputs[socket].enabled
        if tree.bl_idname == 'ImageNodeTree':
            assert node.bl_idname == 'ImageNodeImportGeo'
            assert node.inputs['Source'].default_value == socket
            other = 'Collection' if socket == 'Object' else 'Object'
            assert not any(s.enabled and s.name == other for s in node.inputs)
            assert node.inputs['Apply Transform'].enabled
            assert node.inputs['Realize Instances'].enabled
        else:
            assert node.bl_idname == 'GeometryNode' + socket + 'Info'


def main():
    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    region = next(r for r in area.regions if r.type == 'WINDOW')
    groups = bpy.data.node_groups
    root = groups.new('Drop root', 'ImageNodeTree')
    child = groups.new('Drop child', 'ImageNodeTree')
    geo = groups.new('Drop geometry', 'GeometryNodeTree')
    obj = bpy.context.active_object
    collection = obj.users_collection[0]
    space.selected_node_group = root
    with bpy.context.temp_override(area=area, region=region):
        check_drops(space, root, obj, collection)
        nested = root.nodes.new('ImageNodeGroup')
        nested.node_tree = child
        root.nodes.active = nested
        assert bpy.ops.node.group_edit(exit=False) == {'FINISHED'}
        check_drops(space, child, obj, collection)
        host = child.nodes.new('ImageNodeImportGeo')
        host.node_tree = geo
        child.nodes.active = host
        assert bpy.ops.node.group_edit(exit=False) == {'FINISHED'}
        check_drops(space, geo, obj, collection)
        assert len(root.nodes) == len(child.nodes) == 3
        assert space.node_tree == root
    print('IMAGE_GEOMETRY_DROPS_OK')


if __name__ == '__main__':
    main()
