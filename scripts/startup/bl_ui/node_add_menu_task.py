# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

import bpy
from bpy.types import (
    Operator,
    Panel,
    UIList,
)
from bpy.props import (
    EnumProperty,
)
from bpy.app.translations import (
    pgettext_iface as iface_,
    contexts as i18n_contexts,
)
from bl_ui import node_add_menu


# Module-local UI filter state for Task Log panel.
_LOG_FILTER_LEVEL = 'ALL'
_LOG_FILTER_ACTIVE_ONLY = False
_LOG_FILTER_WORK_ITEM_ONLY = False

_TASK_LOOP_IDNAMES = {
    "TaskNodeForEach",
    "TaskNodeWedge",
    "TaskNodeRepeat",
    "TaskNodeWhile",
}


# ---------------------------------------------------------------------------
# Add / Swap Node Menus (TaskNodeTree)
# ---------------------------------------------------------------------------

class NODE_MT_task_node_flow_base(node_add_menu.NodeMenu):
    bl_label = "Flow"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TaskNodeEventTick")
        self.node_operator(layout, "TaskNodeEventHook")
        layout.separator()
        self.node_operator(layout, "TaskNodeSequence")
        self.node_operator(layout, "TaskNodeBranch")
        self.node_operator(layout, "TaskNodeSwitch")
        self.node_operator(layout, "TaskNodeTry")
        self.node_operator(layout, "TaskNodeWait")
        layout.separator()
        self.node_operator(layout, "TaskNodeForEach")
        self.node_operator(layout, "TaskNodeWedge")
        self.node_operator(layout, "TaskNodeRepeat")
        self.node_operator(layout, "TaskNodeWhile")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_bake_base(node_add_menu.NodeMenu):
    bl_label = 'Simulation & Bake'
    def draw(self, _context):
        for kind in ('BakeGeometryNodes','BakePhysics','BakeAnimation','BakeTexture'):
            self.node_operator(self.layout,'TaskNode'+kind)
        self.layout.separator()
        for kind in ('SetupRigidBody', 'SetupForceField'):
            self.node_operator(self.layout, 'TaskNode' + kind)
        self.draw_assets_for_catalog(self.layout,self.bl_label)

class NODE_MT_task_node_shading_base(node_add_menu.NodeMenu):
    bl_label = "Shading"

    def draw(self, _context):
        for kind in ("BuildPBRMaterial", "EditShaderNodes", "SetupWorld"):
            self.node_operator(self.layout, "TaskNode" + kind)
        self.layout.separator()
        for kind in ("SetupLight", "SetupCamera"):
            self.node_operator(self.layout, "TaskNode" + kind)
        self.draw_assets_for_catalog(self.layout, self.bl_label)

class NODE_MT_task_node_animation_base(node_add_menu.NodeMenu):
    bl_label = 'Animation'
    def draw(self, _context):
        for kind in ('SetTimeline','Keyframe','ActionNLA','ShapeKeys'):
            self.node_operator(self.layout,'TaskNode'+kind)
        self.layout.separator()
        for kind in ('ModifyConstraints','ArmaturePose','BindWeight'):
            self.node_operator(self.layout,'TaskNode'+kind)
        self.layout.separator()
        for kind in ("ManageDrivers", "CustomProperties", "EditFCurves", "EditArmature"):
            self.node_operator(self.layout, "TaskNode" + kind)
        self.draw_assets_for_catalog(self.layout,self.bl_label)

class NODE_MT_task_node_object_base(node_add_menu.NodeMenu):
    bl_label = "Object"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TaskNodeCreateObject")
        self.node_operator(layout, "TaskNodeSetupText")
        self.node_operator(layout, "TaskNodeViewportDisplay")
        self.node_operator(layout, "TaskNodeCreatePrimitive")
        self.node_operator(layout, "TaskNodeGetObjectData")
        self.node_operator(layout, "TaskNodeSetObjectData")
        self.node_operator(layout, "TaskNodeConvertObject")
        self.node_operator(layout, "TaskNodeDuplicateObject")
        self.node_operator(layout, "TaskNodeDeleteObject")
        layout.separator()
        self.node_operator(layout, "TaskNodeTransformObject")
        self.node_operator(layout, "TaskNodeSetParent")
        self.node_operator(layout, "TaskNodeModifyModifiers")
        self.node_operator(layout, "TaskNodeSetOrigin")
        layout.separator()
        self.node_operator(layout, "TaskNodeAssignMaterial")
        self.node_operator(layout, "TaskNodeManageCollection")
        self.node_operator(layout, "TaskNodeSceneViewLayer")
        self.node_operator(layout, "TaskNodeMeshDataLayers")
        self.node_operator(layout, "TaskNodeGreasePencil")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_bridges_base(node_add_menu.NodeMenu):
    bl_label = "Bridges"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TaskNodeRunGeometryNodes")
        self.node_operator(layout, "TaskNodeRunImageNodes")
        self.node_operator(layout, "TaskNodeRunCompositor")
        layout.separator()
        self.node_operator(layout, "TaskNodeRunOperator")
        self.node_operator(layout, "TaskNodeGetProperty")
        self.node_operator(layout, "TaskNodeSetProperty")
        layout.separator()
        self.node_operator(layout, "TaskNodePythonScript")
        self.node_operator(layout, "TaskNodeShellCommand")
        self.node_operator(layout, "TaskNodeHttpRequest")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_io_base(node_add_menu.NodeMenu):
    bl_label = "I/O"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TaskNodeImportAsset")
        self.node_operator(layout, "TaskNodeExportAsset")
        self.node_operator(layout, "TaskNodeManageLibrary")
        layout.separator()
        self.node_operator(layout, "TaskNodeRender")
        self.node_operator(layout, "TaskNodeViewportPlayblast")
        self.node_operator(layout, "TaskNodeColorRenderSetup")
        self.node_operator(layout, "TaskNodeEncodeVideo")
        self.node_operator(layout, "TaskNodeVSESequencer")
        self.node_operator(layout, "TaskNodeSaveBlend")
        layout.separator()
        self.node_operator(layout, "TaskNodeManageAsset")
        self.node_operator(layout, "TaskNodeManageImage")
        layout.separator()
        self.node_operator(layout, "TaskNodeWriteData")
        self.node_operator(layout, "TaskNodeFileOp")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_query_base(node_add_menu.NodeMenu):
    bl_label = "Query"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TaskNodeFindFiles")
        self.node_operator(layout, "TaskNodeQueryObjects")
        self.node_operator(layout, "TaskNodeReadData")
        layout.separator()
        self.node_operator(layout, "TaskNodeRange")
        self.node_operator(layout, "TaskNodeSceneInfo")
        self.node_operator(layout, "TaskNodeInspectObject")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_utilities_base(node_add_menu.NodeMenu):
    bl_label = "Utilities"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Utilities/Math")
        self.draw_menu(layout, path="Utilities/Text")
        self.draw_menu(layout, path="Utilities/Vector")
        self.draw_menu(layout, path="Utilities/Rotation")
        self.draw_menu(layout, path="Utilities/Matrix")
        self.draw_menu(layout, path="Utilities/Color")

        layout.separator()
        self.node_operator(layout, "TaskNodeSplitPath")
        self.node_operator(layout, "TaskNodeSceneCleanup")
        layout.separator()
        self.node_operator(layout, "TaskNodeListOp")
        self.node_operator(layout, "TaskNodeMakeBundle")
        self.node_operator(layout, "TaskNodeBreakBundle")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_utilities_math_base(node_add_menu.NodeMenu):
    bl_label = "Math"
    menu_path = "Utilities/Math"

    def draw(self, context):
        layout = self.layout
        self.node_operator_with_searchable_enum(
            context, layout, "FunctionNodeBitMath", "operation", search_weight=-1.0,
        )
        self.node_operator_with_searchable_enum(context, layout, "FunctionNodeBooleanMath", "operation")
        self.node_operator(layout, "ShaderNodeClamp")
        self.node_operator(layout, "FunctionNodeCompare")
        self.node_operator(layout, "ShaderNodeFloatCurve")
        self.node_operator(layout, "FunctionNodeFloatToInt")
        self.node_operator(layout, "FunctionNodeHashValue")
        self.node_operator_with_searchable_enum(
            context,
            layout,
            "FunctionNodeIntegerMath",
            "operation",
            defaults_callback=node_add_menu.set_int_math_node_default_props,
        )
        self.node_operator(layout, "ShaderNodeMapRange")
        self.node_operator_with_searchable_enum(
            context,
            layout,
            "ShaderNodeMath",
            "operation",
            defaults_callback=node_add_menu.set_math_node_default_props,
        )
        self.node_operator(layout, "ShaderNodeMix")
        self.node_operator(layout, "FunctionNodeRandomValue")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_task_node_utilities_text_base(node_add_menu.NodeMenu):
    bl_label = "Text"
    menu_path = "Utilities/Text"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeFormatString")
        self.node_operator(layout, "FunctionNodeMatchString")
        self.node_operator(layout, "FunctionNodeReplaceString")
        self.node_operator(layout, "FunctionNodeReverseString")
        self.node_operator_with_searchable_enum_socket(
            context, layout, "FunctionNodeSetStringCase", "Case", ["Uppercase", "Lowercase"],
        )
        self.node_operator(layout, "FunctionNodeSliceString")
        self.node_operator(layout, "FunctionNodeSplitString")
        self.node_operator(layout, "FunctionNodeTrimString")
        layout.separator()
        self.node_operator(layout, "FunctionNodeFindInString")
        self.node_operator(layout, "FunctionNodeStringLength")
        self.node_operator(layout, "FunctionNodeStringToValue")
        self.node_operator(layout, "FunctionNodeValueToString")
        layout.separator()
        self.node_operator(layout, "FunctionNodeInputSpecialCharacters")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_task_node_utilities_vector_base(node_add_menu.NodeMenu):
    bl_label = "Vector"
    menu_path = "Utilities/Vector"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "ShaderNodeCombineXYZ")
        self.node_operator(layout, "FunctionNodeGetVectorComponent")
        self.node_operator(layout, "FunctionNodeSetVectorComponent")
        props = self.node_operator(layout, "ShaderNodeMapRange", label="Map Range (Vector)")
        if props is not None:
            ops = props.settings.add()
            ops.name = "data_type"
            ops.value = "'FLOAT_VECTOR'"
        props = self.node_operator(layout, "ShaderNodeMix", label="Mix Vector")
        if props is not None:
            ops = props.settings.add()
            ops.name = "data_type"
            ops.value = "'VECTOR'"
        self.node_operator(layout, "ShaderNodeSeparateXYZ")
        layout.separator()
        self.node_operator(layout, "ShaderNodeVectorCurve")
        self.node_operator_with_searchable_enum(
            context,
            layout,
            "ShaderNodeVectorMath",
            "operation",
            defaults_callback=node_add_menu.set_vector_math_node_defaults,
        )
        self.node_operator(layout, "ShaderNodeVectorRotate")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_task_node_utilities_rotation_base(node_add_menu.NodeMenu):
    bl_label = "Rotation"
    menu_path = "Utilities/Rotation"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeAlignRotationToVector")
        self.node_operator(layout, "FunctionNodeAxesToRotation")
        self.node_operator(layout, "FunctionNodeAxisAngleToRotation")
        self.node_operator(layout, "FunctionNodeEulerToRotation")
        self.node_operator(layout, "FunctionNodeInvertRotation")
        props = self.node_operator(layout, "ShaderNodeMix", label="Mix Rotation")
        if props is not None:
            ops = props.settings.add()
            ops.name = "data_type"
            ops.value = "'ROTATION'"
        self.node_operator(layout, "FunctionNodeQuaternionToRotation")
        self.node_operator(layout, "FunctionNodeRotateRotation")
        self.node_operator(layout, "FunctionNodeRotateVector")
        self.node_operator(layout, "FunctionNodeRotationToAxisAngle")
        self.node_operator(layout, "FunctionNodeRotationToEuler")
        self.node_operator(layout, "FunctionNodeRotationToQuaternion")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_task_node_utilities_matrix_base(node_add_menu.NodeMenu):
    bl_label = "Matrix"
    menu_path = "Utilities/Matrix"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeCombineMatrix")
        self.node_operator(layout, "FunctionNodeCombineTransform")
        self.node_operator(layout, "FunctionNodeGetMatrixComponent")
        self.node_operator(layout, "FunctionNodeSetMatrixComponent")
        self.node_operator(layout, "FunctionNodeMatrixDeterminant", label="Determinant")
        self.node_operator(layout, "FunctionNodeInvertMatrix")
        self.node_operator(layout, "FunctionNodeMatrixSVD")
        self.node_operator(layout, "FunctionNodeMatrixMultiply")
        self.node_operator(layout, "FunctionNodeProjectPoint")
        self.node_operator(layout, "FunctionNodeSeparateMatrix")
        self.node_operator(layout, "FunctionNodeSeparateTransform")
        self.node_operator(layout, "FunctionNodeTransformDirection")
        self.node_operator(layout, "FunctionNodeTransformPoint")
        self.node_operator(layout, "FunctionNodeTransposeMatrix")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_task_node_utilities_color_base(node_add_menu.NodeMenu):
    bl_label = "Color"
    menu_path = "Utilities/Color"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "ShaderNodeBlackbody")
        self.node_operator(layout, "ShaderNodeValToRGB")
        self.node_operator(layout, "ShaderNodeGamma")
        self.color_mix_node(context, layout)
        self.node_operator(layout, "ShaderNodeRGBCurve")
        layout.separator()
        self.node_operator(layout, "FunctionNodeCombineColor")
        self.node_operator(layout, "FunctionNodeSeparateColor")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_task_node_utilities_constants_base(node_add_menu.NodeMenu):
    bl_label = "Constants"
    menu_path = "Input/Constants"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TaskNodeInputObject")
        self.node_operator(layout, "TaskNodeInputCollection")
        self.node_operator(layout, "TaskNodeInputMaterial")
        self.node_operator(layout, "TaskNodeInputImage")
        self.node_operator(layout, "TaskNodeInputText")
        self.node_operator(layout, "TaskNodeInputFilePath")
        self.node_operator(layout, "TaskNodeInputFolderPath")
        self.node_operator(layout, "TaskNodeMakeList")
        layout.separator()
        self.node_operator(layout, "FunctionNodeInputBool")
        self.node_operator(layout, "FunctionNodeInputColor")
        self.node_operator(layout, "FunctionNodeInputColorRamp")
        self.node_operator(layout, "FunctionNodeInputCurve")
        self.node_operator(layout, "FunctionNodeInputInt")
        self.node_operator(layout, "FunctionNodeInputIntVector")
        self.node_operator(layout, "FunctionNodeInputRotation")
        self.node_operator(layout, "FunctionNodeInputString")
        self.node_operator(layout, "ShaderNodeValue")
        self.node_operator(layout, "FunctionNodeInputVector")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_task_node_input_base(node_add_menu.NodeMenu):
    bl_label = "Input"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Input/Constants")
        layout.separator()
        self.node_operator(layout, "TaskNodeGetVariable")
        self.node_operator(layout, "TaskNodeSetVariable")
        layout.separator()
        self.node_operator(layout, "TaskNodeSettings")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_debug_base(node_add_menu.NodeMenu):
    bl_label = "Debug"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "TaskNodeLog")
        self.node_operator(layout, "TaskNodeAssert")
        self.node_operator(layout, "TaskNodeNotify")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_group_base(node_add_menu.NodeMenu):
    bl_label = "Group"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "NodeGroupInput")
        self.node_operator(layout, "NodeGroupOutput")

        snode = context.space_data
        edit_tree = getattr(snode, "edit_tree", None) if snode else None
        if edit_tree is not None:
            prefs = context.preferences
            show_hidden = prefs.show_hidden_ids
            local_groups = []
            for group in context.blend_data.node_groups:
                if group.bl_idname != 'TaskNodeTree':
                    continue
                if group == edit_tree or group.contains_tree(edit_tree):
                    continue
                if not show_hidden and group.name.startswith('.'):
                    continue
                local_groups.append(group)
            if local_groups:
                layout.separator()
                for group in local_groups:
                    props = self.node_operator(layout, "TaskNodeGroup", label=group.name)
                    if props is not None:
                        item = props.settings.add()
                        item.name = "node_tree"
                        item.value = "bpy.data.node_groups[{!r}]".format(group.name)
                        item = props.settings.add()
                        item.name = "name"
                        item.value = repr(group.name)

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_layout_base(node_add_menu.NodeMenu):
    bl_label = "Layout"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "NodeFrame")
        self.node_operator(layout, "NodeReroute")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_task_node_all_base(node_add_menu.NodeMenu):
    bl_label = ""
    menu_path = "Root"
    bl_translation_context = i18n_contexts.operator_default

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, "Input")
        self.draw_menu(layout, "Flow")
        self.draw_menu(layout, "Object")
        self.draw_menu(layout, "Shading")
        self.draw_menu(layout, "Simulation & Bake")
        self.draw_menu(layout, "Animation")
        self.draw_menu(layout, "Bridges")
        self.draw_menu(layout, "I/O")
        layout.separator()
        self.draw_menu(layout, "Query")
        self.draw_menu(layout, "Utilities")
        self.draw_menu(layout, "Debug")
        layout.separator()
        self.draw_menu(layout, "Group")
        self.draw_menu(layout, "Layout")
        self.draw_root_assets(layout)


add_menus = {
    "NODE_MT_category_task_input": NODE_MT_task_node_input_base,
    "NODE_MT_category_task_flow": NODE_MT_task_node_flow_base,
    "NODE_MT_category_task_bake": NODE_MT_task_node_bake_base,
    "NODE_MT_category_task_shading": NODE_MT_task_node_shading_base,
    "NODE_MT_category_task_animation": NODE_MT_task_node_animation_base,
    "NODE_MT_category_task_object": NODE_MT_task_node_object_base,
    "NODE_MT_category_task_bridges": NODE_MT_task_node_bridges_base,
    "NODE_MT_category_task_io": NODE_MT_task_node_io_base,
    "NODE_MT_category_task_query": NODE_MT_task_node_query_base,
    "NODE_MT_category_task_utilities": NODE_MT_task_node_utilities_base,
    "NODE_MT_category_task_utilities_math": NODE_MT_task_node_utilities_math_base,
    "NODE_MT_category_task_utilities_text": NODE_MT_task_node_utilities_text_base,
    "NODE_MT_category_task_utilities_vector": NODE_MT_task_node_utilities_vector_base,
    "NODE_MT_category_task_utilities_rotation": NODE_MT_task_node_utilities_rotation_base,
    "NODE_MT_category_task_utilities_matrix": NODE_MT_task_node_utilities_matrix_base,
    "NODE_MT_category_task_utilities_color": NODE_MT_task_node_utilities_color_base,
    "NODE_MT_category_task_utilities_constants": NODE_MT_task_node_utilities_constants_base,
    "NODE_MT_category_task_debug": NODE_MT_task_node_debug_base,
    "NODE_MT_category_task_group": NODE_MT_task_node_group_base,
    "NODE_MT_category_task_layout": NODE_MT_task_node_layout_base,
    "NODE_MT_task_node_add_all": NODE_MT_task_node_all_base,
}
# Use a fresh empty base_dict so Task Utilities/* paths never collide with Geometry Nodes' global pathing dict.
add_menus = node_add_menu.generate_menus(
    add_menus,
    template=node_add_menu.AddNodeMenu,
    base_dict={},
)


swap_menus = {
    "NODE_MT_task_node_input_swap": NODE_MT_task_node_input_base,
    "NODE_MT_task_node_flow_swap": NODE_MT_task_node_flow_base,
    "NODE_MT_task_node_bake_swap": NODE_MT_task_node_bake_base,
    "NODE_MT_task_node_shading_swap": NODE_MT_task_node_shading_base,
    "NODE_MT_task_node_animation_swap": NODE_MT_task_node_animation_base,
    "NODE_MT_task_node_object_swap": NODE_MT_task_node_object_base,
    "NODE_MT_task_node_bridges_swap": NODE_MT_task_node_bridges_base,
    "NODE_MT_task_node_io_swap": NODE_MT_task_node_io_base,
    "NODE_MT_task_node_query_swap": NODE_MT_task_node_query_base,
    "NODE_MT_task_node_utilities_swap": NODE_MT_task_node_utilities_base,
    "NODE_MT_task_node_utilities_math_swap": NODE_MT_task_node_utilities_math_base,
    "NODE_MT_task_node_utilities_text_swap": NODE_MT_task_node_utilities_text_base,
    "NODE_MT_task_node_utilities_vector_swap": NODE_MT_task_node_utilities_vector_base,
    "NODE_MT_task_node_utilities_rotation_swap": NODE_MT_task_node_utilities_rotation_base,
    "NODE_MT_task_node_utilities_matrix_swap": NODE_MT_task_node_utilities_matrix_base,
    "NODE_MT_task_node_utilities_color_swap": NODE_MT_task_node_utilities_color_base,
    "NODE_MT_task_node_utilities_constants_swap": NODE_MT_task_node_utilities_constants_base,
    "NODE_MT_task_node_debug_swap": NODE_MT_task_node_debug_base,
    "NODE_MT_task_node_group_swap": NODE_MT_task_node_group_base,
    "NODE_MT_task_node_layout_swap": NODE_MT_task_node_layout_base,
    "NODE_MT_task_node_swap_all": NODE_MT_task_node_all_base,
}
swap_menus = node_add_menu.generate_menus(
    swap_menus,
    template=node_add_menu.SwapNodeMenu,
    base_dict={},
)


# ---------------------------------------------------------------------------
# N-Panel UI: Task Inspector & Task Log
# ---------------------------------------------------------------------------

class NODE_OT_task_log_set_filter(Operator):
    """Set Task Log level filter"""
    bl_idname = "node.task_log_set_filter"
    bl_label = "Filter Task Log"
    bl_description = "Set Task Log level filter"
    bl_options = {'INTERNAL'}

    level: EnumProperty(
        name="Level",
        description="Log severity level to display",
        items=(
            ('ALL', "All", "Show all log messages"),
            ('INFO', "Info", "Show info messages only"),
            ('WARNING', "Warning", "Show warnings only"),
            ('ERROR', "Error", "Show errors only"),
        ),
        default='ALL',
    )

    def execute(self, context):
        global _LOG_FILTER_LEVEL
        _LOG_FILTER_LEVEL = self.level
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_task_log_toggle_active_filter(Operator):
    """Filter Task Log to the active node only"""
    bl_idname = "node.task_log_toggle_active_filter"
    bl_label = "Active Node Only"
    bl_description = "Filter Task Log to the active node only"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        global _LOG_FILTER_ACTIVE_ONLY
        _LOG_FILTER_ACTIVE_ONLY = not _LOG_FILTER_ACTIVE_ONLY
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class NODE_OT_task_log_toggle_work_item_filter(Operator):
    """Filter Task Log to the selected work item only"""
    bl_idname = "node.task_log_toggle_work_item_filter"
    bl_label = "Selected Work Item Only"
    bl_description = "Filter Task Log to the selected work item only"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        global _LOG_FILTER_WORK_ITEM_ONLY
        _LOG_FILTER_WORK_ITEM_ONLY = not _LOG_FILTER_WORK_ITEM_ONLY
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def _format_elapsed_ms(elapsed_ms):
    if elapsed_ms < 0.0:
        return "-"
    if elapsed_ms < 1000.0:
        return f"{elapsed_ms:.1f} ms"
    return f"{elapsed_ms / 1000.0:.2f} s"


def _status_icon(status):
    return {
        "IDLE": 'DOT',
        "QUEUED": 'TIME',
        "RUNNING": 'SORTTIME',
        "DONE": 'CHECKMARK',
        "CACHED": 'FREEZE',
        "FAILED": 'ERROR',
        "PAUSED": 'PAUSE',
    }.get(status, 'DOT')


def _log_level_icon(level):
    return {
        "INFO": 'INFO',
        "WARNING": 'ERROR',
        "ERROR": 'CANCEL',
    }.get(level, 'INFO')


_VARIABLE_DEFAULT_PROP = {
    'FLOAT': "default_float",
    'INT': "default_int",
    'BOOLEAN': "default_bool",
    'STRING': "default_string",
    'FILEPATH': "default_filepath",
    'VECTOR': "default_vector",
    'RGBA': "default_color",
    'OBJECT': "default_object",
    'COLLECTION': "default_collection",
    'MATERIAL': "default_material",
    'IMAGE': "default_image",
    'BUNDLE': "default_string",
}

_VARIABLE_TYPE_ICON = {
    'FLOAT': 'DOT',
    'INT': 'LINENUMBERS_ON',
    'BOOLEAN': 'CHECKBOX_HLT',
    'STRING': 'FONT_DATA',
    'FILEPATH': 'FILE_FOLDER',
    'VECTOR': 'EMPTY_AXIS',
    'RGBA': 'COLOR',
    'OBJECT': 'OBJECT_DATA',
    'COLLECTION': 'OUTLINER_COLLECTION',
    'MATERIAL': 'MATERIAL',
    'IMAGE': 'IMAGE_DATA',
    'BUNDLE': 'PACKAGE',
}

_VARIABLE_TYPE_LABEL = {
    'FLOAT': "Float",
    'INT': "Int",
    'BOOLEAN': "Bool",
    'STRING': "String",
    'FILEPATH': "File Path",
    'VECTOR': "Vector",
    'RGBA': "Color",
    'OBJECT': "Object",
    'COLLECTION': "Collection",
    'MATERIAL': "Material",
    'IMAGE': "Image",
    'BUNDLE': "Bundle",
}


class NODE_UL_task_variables(UIList):
    def draw_item(self, _context, layout, _data, item, _icon, _active_data, _active_propname, _index):
        vtype = getattr(item, "variable_type", 'FLOAT')
        icon = _VARIABLE_TYPE_ICON.get(vtype, 'DOT')
        type_label = _VARIABLE_TYPE_LABEL.get(vtype, vtype)
        if self.layout_type in {'DEFAULT', 'COMPACT'}:
            row = layout.row(align=True)
            row.label(text=item.name, icon=icon, translate=False)
            sub = row.row(align=True)
            sub.alignment = 'RIGHT'
            sub.label(text=type_label)
        elif self.layout_type == 'GRID':
            layout.alignment = 'CENTER'
            layout.label(text="", icon=icon)


class NODE_PT_task_variables(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Task"
    bl_label = "Local Variables"
    bl_order = -1

    @classmethod
    def poll(cls, context):
        snode = context.space_data
        return snode is not None and snode.tree_type == 'TaskNodeTree'

    def draw(self, context):
        layout = self.layout
        snode = context.space_data
        tree = snode.edit_tree if snode is not None else None

        if tree is None:
            layout.label(text="No active Task Node Tree", icon='INFO')
            return

        if not hasattr(tree, "task_variables"):
            layout.label(text="Tree variables unavailable", icon='INFO')
            return

        variables = tree.task_variables
        row = layout.row()
        row.template_list(
            "NODE_UL_task_variables",
            "",
            tree,
            "task_variables",
            tree,
            "active_task_variable_index",
            rows=3,
        )

        col = row.column(align=True)
        col.operator("node.task_variable_add", icon='ADD', text="")
        col.operator("node.task_variable_remove", icon='REMOVE', text="")
        col.separator()
        op_up = col.operator("node.task_variable_move", icon='TRIA_UP', text="")
        if hasattr(op_up, "direction"):
            op_up.direction = 'UP'
        op_down = col.operator("node.task_variable_move", icon='TRIA_DOWN', text="")
        if hasattr(op_down, "direction"):
            op_down.direction = 'DOWN'

        if len(variables) == 0:
            layout.label(text="No tree variables yet. Click + to add one.", icon='INFO')
            return

        idx = getattr(tree, "active_task_variable_index", -1)
        if 0 <= idx < len(variables):
            var = variables[idx]
            box = layout.box()
            props_col = box.column()
            props_col.use_property_split = True
            props_col.use_property_decorate = False
            props_col.prop(var, "name", text="Name")
            props_col.prop(var, "variable_type", text="Type")
            vtype = getattr(var, "variable_type", 'FLOAT')
            default_prop = _VARIABLE_DEFAULT_PROP.get(vtype)
            if default_prop and hasattr(var, default_prop):
                default_label = "Default JSON" if vtype == 'BUNDLE' else "Default"
                props_col.prop(var, default_prop, text=default_label)


class NODE_PT_task_inspector(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Task"
    bl_label = "Task Inspector"
    bl_order = 0

    @classmethod
    def poll(cls, context):
        snode = context.space_data
        return snode is not None and snode.tree_type == 'TaskNodeTree'

    def draw(self, context):
        layout = self.layout
        snode = context.space_data
        tree = snode.edit_tree
        node = context.active_node

        if tree is None:
            layout.label(text="No active Task Node Tree", icon='INFO')
            return

        # Query batch zone work items (if any zone has executed in this tree).
        work_items = []
        selected_wi = -1
        zone_node_name = node.name if (node is not None and node.bl_idname in _TASK_LOOP_IDNAMES) else ""
        try:
            import bl_task_nodes
            if hasattr(bl_task_nodes, "get_zone_work_items"):
                work_items = bl_task_nodes.get_zone_work_items(tree, zone_node_name) or []
                if not work_items and zone_node_name:
                    zone_node_name = ""
                    work_items = bl_task_nodes.get_zone_work_items(tree, "") or []
            if hasattr(bl_task_nodes, "get_selected_work_item"):
                selected_wi = bl_task_nodes.get_selected_work_item(tree)
        except Exception:
            work_items = []
            selected_wi = -1

        if work_items:
            wi_box = layout.box()
            done_cnt = sum(1 for w in work_items if w.get("status") == "DONE")
            cached_cnt = sum(1 for w in work_items if w.get("status") == "CACHED")
            fail_cnt = sum(1 for w in work_items if w.get("status") == "FAILED")

            hdr = wi_box.row(align=True)
            hdr.label(text=f"{iface_('Work Items')} ({len(work_items)})", icon='LINENUMBERS_ON', translate=False)
            summary_parts = [f"{done_cnt} {iface_('ok')}"]
            if cached_cnt:
                summary_parts.append(f"{cached_cnt} {iface_('cached')}")
            if fail_cnt:
                summary_parts.append(f"{fail_cnt} {iface_('fail')}")
            hdr.label(text=", ".join(summary_parts), translate=False)

            # Work item selection belongs to the canvas. Details only reports evaluation data.
            selected_entry = next(
                (wi for wi in work_items if int(wi.get("index", -1)) == selected_wi), None)

            if selected_entry is not None:
                wi_status = selected_entry.get("status", "IDLE")
                wi_label = selected_entry.get("label") or f"{iface_('Item')} #{selected_wi}"
                wi_elapsed = selected_entry.get("elapsed_ms", -1.0)
                wi_out = selected_entry.get("output_preview", "")
                wi_err = selected_entry.get("error", "")

                det = wi_box.box()
                r = det.row(align=True)
                r.label(text=f"#{selected_wi}: {wi_label}", icon=_status_icon(wi_status), translate=False)
                if wi_elapsed >= 0.0:
                    r.label(text=_format_elapsed_ms(wi_elapsed), translate=False)
                if wi_out:
                    sp = det.split(factor=0.30, align=True)
                    sp.label(text="Output")
                    sp.label(text=str(wi_out), translate=False)
                if wi_err:
                    eb = det.box()
                    eb.alert = True
                    for line in str(wi_err).splitlines()[:4]:
                        eb.label(text=line, icon='ERROR', translate=False)

        if node is None:
            layout.label(text="Select a node to inspect", icon='INFO')
            return

        # Read-only evaluation summary; execution controls live in Breakpoints & Debug.
        box = layout.box()
        row = box.row(align=True)
        status = getattr(node, "task_status", "IDLE")
        row.label(text=node.label or node.name, icon=_status_icon(status), translate=False)
        elapsed_ms = getattr(node, "task_elapsed_ms", -1.0)
        if elapsed_ms >= 0.0:
            row.label(text=_format_elapsed_ms(elapsed_ms), translate=False)

        # Snapshot from Python runtime (passing selected work item when inspecting a batch).
        snapshot = None
        try:
            import bl_task_nodes
            try:
                snapshot = bl_task_nodes.get_snapshot(tree, node.name, work_item=selected_wi)
            except TypeError:
                snapshot = bl_task_nodes.get_snapshot(tree, node.name)
        except Exception:
            snapshot = None

        err_msg = ""
        if snapshot and snapshot.get("error"):
            err_msg = snapshot["error"]
        elif getattr(node, "task_message", ""):
            err_msg = node.task_message

        if err_msg:
            err_box = layout.box()
            err_box.alert = True
            err_box.label(text="Error", icon='ERROR')
            for line in str(err_msg).splitlines()[:6]:
                err_box.label(text=line, translate=False)

        if snapshot is None:
            layout.label(text="Not executed yet. Click Run to inspect values.", icon='INFO')
            return

        inputs = snapshot.get("inputs") or []
        if inputs:
            in_box = layout.box()
            in_box.label(text=f"{iface_('Inputs')} ({len(inputs)})", icon='IMPORT', translate=False)
            col = in_box.column(align=True)
            for _ident, label, value_repr in inputs:
                split = col.split(factor=0.38, align=True)
                split.label(text=str(label))
                split.label(text=str(value_repr), translate=False)

        outputs = snapshot.get("outputs") or []
        if outputs:
            out_box = layout.box()
            out_box.label(text=f"{iface_('Outputs')} ({len(outputs)})", icon='EXPORT', translate=False)
            col = out_box.column(align=True)
            for _ident, label, value_repr in outputs:
                split = col.split(factor=0.38, align=True)
                split.label(text=str(label))
                split.label(text=str(value_repr), translate=False)


class NODE_PT_task_log(Panel):
    bl_space_type = 'NODE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "Task"
    bl_label = "Task Log"
    bl_order = 10

    @classmethod
    def poll(cls, context):
        snode = context.space_data
        return snode is not None and snode.tree_type == 'TaskNodeTree'

    def draw(self, context):
        layout = self.layout
        snode = context.space_data
        tree = snode.edit_tree
        active_node = context.active_node

        selected_wi = -1
        logs = []
        try:
            import bl_task_nodes
            logs = bl_task_nodes.get_logs(tree) or []
            if hasattr(bl_task_nodes, "get_selected_work_item"):
                selected_wi = bl_task_nodes.get_selected_work_item(tree)
        except Exception:
            logs = []
            selected_wi = -1

        # Filter bar.
        row = layout.row(align=True)
        for level_id, label in (('ALL', "All"), ('INFO', "Info"), ('WARNING', "Warn"), ('ERROR', "Error")):
            op = row.operator(
                "node.task_log_set_filter",
                text=label,
                depress=(_LOG_FILTER_LEVEL == level_id),
            )
            op.level = level_id

        row = layout.row(align=True)
        row.operator(
            "node.task_log_toggle_active_filter",
            text="Active Node",
            icon='FILTER',
            depress=_LOG_FILTER_ACTIVE_ONLY,
        )
        if selected_wi >= 0:
            row.operator(
                "node.task_log_toggle_work_item_filter",
                text=f"{iface_('Item')} #{selected_wi}",
                icon='LINENUMBERS_ON',
                depress=_LOG_FILTER_WORK_ITEM_ONLY,
                translate=False,
            )
        row.operator("node.task_clear_cache", text="Clear", icon='TRASH')

        filtered = []
        active_name = active_node.name if active_node else ""
        for entry in logs:
            level = entry.get("level", "INFO")
            if _LOG_FILTER_LEVEL != 'ALL' and level != _LOG_FILTER_LEVEL:
                continue
            if _LOG_FILTER_ACTIVE_ONLY and active_name and entry.get("node_name", "") != active_name:
                continue
            if _LOG_FILTER_WORK_ITEM_ONLY and selected_wi >= 0:
                if entry.get("work_item", -1) != selected_wi:
                    continue
            filtered.append(entry)

        if not filtered:
            layout.label(text="No log entries", icon='INFO')
            return

        # Show up to 100 most recent entries so the panel stays responsive.
        max_entries = 100
        if len(filtered) > max_entries:
            layout.label(
                text=iface_("Showing last {} of {} entries").format(max_entries, len(filtered)),
                translate=False,
            )
            filtered = filtered[-max_entries:]

        col = layout.column(align=True)
        for entry in filtered:
            level = entry.get("level", "INFO")
            node_name = entry.get("node_name", "")
            tree_name = entry.get("tree_name", tree.name if tree else "")
            message = entry.get("message", "")
            wi_idx = entry.get("work_item", -1)

            row = col.row(align=True)
            if level == "ERROR":
                row.alert = True
            if node_name and wi_idx >= 0:
                text = f"[{node_name} #{wi_idx}] {message}"
            elif node_name:
                text = f"[{node_name}] {message}"
            elif wi_idx >= 0:
                text = f"[#{wi_idx}] {message}"
            else:
                text = message
            op = row.operator(
                "node.task_focus_log_node",
                text=text,
                icon=_log_level_icon(level),
                emboss=False,
                translate=False,
            )
            op.tree_name = tree_name
            op.node_name = node_name


class VIEW3D_PT_task_runner(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Task"
    bl_label = "Task Runner"

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        if scene is None or not hasattr(scene, "task_runner_tree"):
            layout.label(text="Task Runner unavailable", icon='INFO')
            return

        layout.prop(scene, "task_runner_tree", text="Task Tree")
        tree = scene.task_runner_tree
        if tree is None or getattr(tree, "bl_idname", "") != 'TaskNodeTree':
            layout.label(text="Select a Task Node Tree to run", icon='INFO')
            return

        # Per-Scene overrides for Group Input sockets (Geometry Nodes modifier style).
        from bl_task_nodes import runner_inputs
        group_inputs = runner_inputs.get_tree_input_sockets(tree)
        if group_inputs:
            var_box = layout.box()
            hdr = var_box.row(align=True)
            hdr.label(text="Group Inputs", icon='PREFERENCES')
            op_reset = hdr.operator("node.task_runner_reset_inputs", text="", icon='LOOP_BACK')
            op_reset.tree_name = tree.name
            op_reset.identifier = ""
            col = var_box.column()
            col.use_property_split = True
            col.use_property_decorate = False
            missing_entries = False
            for sock_item in group_inputs:
                entry = runner_inputs.find_override_entry(scene, tree.name, sock_item.identifier)
                pname = runner_inputs._prop_name_for_socket(sock_item)
                if entry is not None and pname and hasattr(entry, pname):
                    row = col.row(align=True)
                    row.prop(entry, pname, text=sock_item.name, translate=False)
                    op_one = row.operator("node.task_runner_reset_inputs", text="", icon='LOOP_BACK', emboss=False)
                    op_one.tree_name = tree.name
                    op_one.identifier = sock_item.identifier
                else:
                    missing_entries = True
            if missing_entries:
                op_init = var_box.operator("node.task_runner_sync_inputs", text="Initialize Runner Inputs", icon='FILE_REFRESH')
                op_init.tree_name = tree.name
        else:
            layout.label(text="No Group Inputs on this tree", icon='INFO')

        # Run / Stop controls.
        row = layout.row(align=True)
        row.scale_y = 1.25
        import bl_task_nodes
        running = bl_task_nodes.get_state(tree).get("status") in {"RUNNING", "PAUSED"}
        run_row = row.row(align=True)
        run_row.enabled = not running
        op_run = run_row.operator("node.task_run", text="Run", icon='PLAY')
        if hasattr(op_run, "tree_name"):
            op_run.tree_name = tree.name
        stop_row = row.row(align=True)
        stop_row.enabled = running or tree.task_hooks_enabled or tree.task_tick_enabled
        op_stop = stop_row.operator("node.task_stop", text="Stop", icon='CANCEL')
        if hasattr(op_stop, "tree_name"):
            op_stop.tree_name = tree.name

        # Live status & recent log summary.
        state = None
        logs = []
        try:
            import bl_task_nodes
            state = bl_task_nodes.get_state(tree)
            logs = bl_task_nodes.get_logs(tree) or []
        except Exception:
            state = None
            logs = []

        if state:
            status = state.get("status", "IDLE")
            completed = state.get("completed", 0)
            total = state.get("total", 0)
            current_node = state.get("current_node", "")
            status_box = layout.box()
            srow = status_box.row(align=True)
            if status == "FAILED":
                srow.alert = True
            status_text = f"{iface_(status.title())} ({completed}/{total})" if total > 0 else iface_(status.title())
            srow.label(text=status_text, icon=_status_icon(status), translate=False)
            if current_node and status in ("RUNNING", "PAUSED"):
                status_box.label(text=current_node, icon='DOT', translate=False)

        if logs:
            log_box = layout.box()
            log_box.label(text="Recent Logs", icon='TEXT')
            col = log_box.column(align=True)
            for entry in logs[-5:]:
                level = entry.get("level", "INFO")
                node_name = entry.get("node_name", "")
                message = entry.get("message", "")
                line = f"[{node_name}] {message}" if node_name else message
                lrow = col.row(align=True)
                if level == "ERROR":
                    lrow.alert = True
                lrow.label(text=line, icon=_log_level_icon(level), translate=False)


classes = (
    *add_menus,
    *swap_menus,
    NODE_OT_task_log_set_filter,
    NODE_OT_task_log_toggle_active_filter,
    NODE_OT_task_log_toggle_work_item_filter,
    NODE_UL_task_variables,
    VIEW3D_PT_task_runner,
)


if __name__ == "__main__":  # only for live edit.
    from bpy.utils import register_class
    for cls in classes:
        register_class(cls)
