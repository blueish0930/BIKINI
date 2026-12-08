# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Exercise the operator used by Tab on native GPU Texture Editor groups."""

import bpy


def main():
    area = bpy.context.screen.areas[0]
    area.type = 'NODE_EDITOR'
    space = area.spaces.active
    space.tree_type = 'ImageNodeTree'
    region = next(r for r in area.regions if r.type == 'WINDOW')

    root, child, grandchild = [
        bpy.data.node_groups.new(name, 'ImageNodeTree')
        for name in ('Navigation root', 'Navigation child', 'Navigation grandchild')
    ]
    for parent, nested in ((root, child), (child, grandchild)):
        group = parent.nodes.new('ImageNodeGroup')
        group.node_tree = nested
        parent.nodes.active = group
        group.select = True

    space.selected_node_group = root
    with bpy.context.temp_override(area=area, region=region):
        assert bpy.ops.node.group_edit.poll()
        for expected, depth in ((child, 2), (grandchild, 3)):
            assert bpy.ops.node.group_edit(exit=False) == {'FINISHED'}
            assert space.edit_tree == expected
            assert len(space.path) == depth
            assert space.node_tree == root
            assert space.selected_node_group == root

        # Tab on an ordinary node exits one level; Ctrl-Tab explicitly exits.
        ordinary = grandchild.nodes.new('NodeReroute')
        grandchild.nodes.active = ordinary
        assert bpy.ops.node.group_edit(exit=False) == {'FINISHED'}
        assert space.edit_tree == child and len(space.path) == 2
        assert bpy.ops.node.group_edit(exit=True) == {'FINISHED'}
        assert space.edit_tree == root and len(space.path) == 1

        # Root exit is harmless, and changing the root still resets navigation.
        bpy.ops.node.group_edit(exit=True)
        assert space.edit_tree == root and len(space.path) == 1
        bpy.ops.node.group_edit(exit=False)
        assert space.edit_tree == child
        space.selected_node_group = grandchild
        assert space.edit_tree == grandchild and len(space.path) == 1

        # The same type lookup is used when Ctrl-G creates a group.
        make_root = bpy.data.node_groups.new('Group creation root', 'ImageNodeTree')
        space.selected_node_group = make_root
        reroute = make_root.nodes.new('NodeReroute')
        reroute.select = True
        make_root.nodes.active = reroute
        assert bpy.ops.node.group_make() == {'FINISHED'}
        created = next(n for n in make_root.nodes if n.bl_idname == 'ImageNodeGroup')
        assert space.edit_tree == created.node_tree and len(space.path) == 2
        assert bpy.ops.node.group_edit(exit=True) == {'FINISHED'}
        assert space.edit_tree == make_root
        assert bpy.ops.node.group_ungroup() == {'FINISHED'}
        assert not any(n.bl_idname == 'ImageNodeGroup' for n in make_root.nodes)
        assert any(n.bl_idname == 'NodeReroute' for n in make_root.nodes)

    print('IMAGE_GROUP_NAVIGATION_OK', flush=True)


if __name__ == '__main__':
    main()
