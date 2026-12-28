# SPDX-FileCopyrightText: 2022-2023 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

import bpy
from bl_ui import node_add_menu
from bpy.app.translations import (
    pgettext_n as n_,
    contexts as i18n_contexts,
)


class NODE_MT_gn_attribute_base(node_add_menu.NodeMenu):
    bl_label = "Attribute"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeAttributeStatistic")
        self.node_operator(layout, "GeometryNodeAttributeDomainSize")
        self.node_operator(layout, "GeometryNodeGetAttributeNames")
        layout.separator()
        self.node_operator(layout, "GeometryNodeBlurAttribute")
        self.node_operator(layout, "GeometryNodeCaptureAttribute")
        self.node_operator(layout, "GeometryNodeRemoveAttribute")
        self.node_operator(layout, "GeometryNodeRenameAttribute")
        self.node_operator(layout, "GeometryNodeStoreNamedAttribute", search_weight=1.0)
        self.node_operator(layout, "GeometryNodeTransferAttributes")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_color_base(node_add_menu.NodeMenu):
    bl_label = "Color"

    def draw(self, context):
        layout = self.layout

        self.node_operator(layout, "ShaderNodeBlackbody")
        self.node_operator(layout, "ShaderNodeValToRGB")
        self.node_operator(layout, "ShaderNodeGamma")
        self.color_mix_node(context, layout, search_weight=-1.0)
        self.node_operator(layout, "ShaderNodeRGBCurve")
        layout.separator()
        self.node_operator(layout, "FunctionNodeCombineColor")
        self.node_operator(layout, "FunctionNodeSeparateColor")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_curve_base(node_add_menu.NodeMenu):
    bl_label = "Curve"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Curve/Read")
        self.draw_menu(layout, path="Curve/Sample")
        self.draw_menu(layout, path="Curve/Write")
        layout.separator()
        self.draw_menu(layout, path="Curve/Operations")
        self.draw_menu(layout, path="Curve/Primitives")
        self.draw_menu(layout, path="Curve/Topology")
        layout.separator()
        self.node_operator(layout, "GeometryNodeConstructCurves")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_curve_read_base(node_add_menu.NodeMenu):
    bl_label = "Read"
    menu_path = "Curve/Read"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeInputCurveHandlePositions")
        self.node_operator(layout, "GeometryNodeCurveLength")
        self.node_operator(layout, "GeometryNodeInputTangent")
        self.node_operator(layout, "GeometryNodeInputCurveTilt")
        self.node_operator(layout, "GeometryNodeCurveEndpointSelection")
        self.node_operator(layout, "GeometryNodeCurveHandleTypeSelection")
        self.node_operator(layout, "GeometryNodeNURBSOrder")
        self.node_operator(layout, "GeometryNodeNURBSWeight")
        layout.separator()
        self.node_operator(layout, "GeometryNodeInputSplineCyclic")
        self.node_operator(layout, "GeometryNodeSplineLength")
        self.node_operator(layout, "GeometryNodeSplineParameter")
        self.node_operator(layout, "GeometryNodeInputSplineResolution")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_curve_sample_base(node_add_menu.NodeMenu):
    bl_label = "Sample"
    menu_path = "Curve/Sample"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSampleCurve")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_curve_write_base(node_add_menu.NodeMenu):
    bl_label = "Write"
    menu_path = "Curve/Write"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSetCurveNormal")
        self.node_operator(layout, "GeometryNodeSetCurveRadius")
        self.node_operator(layout, "GeometryNodeSetCurveTilt")
        self.node_operator(layout, "GeometryNodeSetCurveHandlePositions")
        self.node_operator(layout, "GeometryNodeCurveSetHandles")
        self.node_operator(layout, "GeometryNodeSetNURBSOrder")
        self.node_operator(layout, "GeometryNodeSetNURBSWeight")
        self.node_operator(layout, "GeometryNodeSetSplineCyclic")
        self.node_operator(layout, "GeometryNodeSetSplineResolution")
        self.node_operator(layout, "GeometryNodeCurveSplineType")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_curve_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Curve/Operations"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCurveToMesh")
        self.node_operator(layout, "GeometryNodeCurveToPoints")
        self.node_operator(layout, "GeometryNodeCurvesToGreasePencil")
        self.node_operator(layout, "GeometryNodeDeformCurvesOnSurface")
        self.node_operator(layout, "GeometryNodeFillCurve")
        self.node_operator(layout, "GeometryNodeFilletCurve")
        self.node_operator(layout, "GeometryNodeInterpolateCurves")
        self.node_operator(layout, "GeometryNodeResampleCurve")
        self.node_operator(layout, "GeometryNodeReverseCurve")
        self.node_operator(layout, "GeometryNodeSubdivideCurve")
        self.node_operator(layout, "GeometryNodeTrimCurve")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_curve_primitives_base(node_add_menu.NodeMenu):
    bl_label = "Primitives"
    menu_path = "Curve/Primitives"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCurveArc")
        self.node_operator(layout, "GeometryNodeCurvePrimitiveBezierSegment")
        self.node_operator(layout, "GeometryNodeCurvePrimitiveCircle")
        self.node_operator(layout, "GeometryNodeCurvePrimitiveLine")
        self.node_operator(layout, "GeometryNodeCurveQuadraticBezier")
        self.node_operator(layout, "GeometryNodeCurvePrimitiveQuadrilateral")
        self.node_operator(layout, "GeometryNodeCurveSpiral")
        self.node_operator(layout, "GeometryNodeCurveStar")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_curve_topology_base(node_add_menu.NodeMenu):
    bl_label = "Topology"
    menu_path = "Curve/Topology"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCurveOfPoint")
        self.node_operator(layout, "GeometryNodeOffsetPointInCurve")
        self.node_operator(layout, "GeometryNodePointsOfCurve")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_grease_pencil_read_base(node_add_menu.NodeMenu):
    bl_label = "Read"
    menu_path = "Grease Pencil/Read"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGreasePencilColor")
        self.node_operator(layout, "GeometryNodeGreasePencilDrawTime")
        self.node_operator(layout, "GeometryNodeGreasePencilFillID")
        self.node_operator(layout, "GeometryNodeGreasePencilOpacity")
        self.node_operator(layout, "GeometryNodeGreasePencilStrokeSoftness")
        self.node_operator(layout, "GeometryNodeGreasePencilStrokeVisibility")
        layout.separator()
        self.node_operator(layout, "GeometryNodeGreasePencilMaterialInfo")
        self.node_operator(layout, "GeometryNodeInputNamedLayerSelection")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_grease_pencil_write_base(node_add_menu.NodeMenu):
    bl_label = "Write"
    menu_path = "Grease Pencil/Write"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSetGreasePencilColor")
        self.node_operator(layout, "GeometryNodeSetGreasePencilDepth")
        self.node_operator(layout, "GeometryNodeSetGreasePencilSoftness")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_grease_pencil_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Grease Pencil/Operations"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGreasePencilToCurves")
        self.node_operator(layout, "GeometryNodeMergeLayers")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_grease_pencil_base(node_add_menu.NodeMenu):
    bl_label = "Grease Pencil"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Grease Pencil/Read")
        self.draw_menu(layout, path="Grease Pencil/Write")
        layout.separator()
        self.draw_menu(layout, path="Grease Pencil/Operations")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_armature_read_base(node_add_menu.NodeMenu):
    bl_label = "Read"
    menu_path = "Bikini/Armature/Read"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeInputBoneName")
        self.node_operator(layout, "GeometryNodeInputBoneLength")
        self.node_operator(layout, "GeometryNodeInputBoneParentIndex")
        self.node_operator(layout, "GeometryNodeInputBoneRestTransform")
        self.node_operator(layout, "GeometryNodeInputBoneWorldTransform")
        self.node_operator(layout, "GeometryNodeInputBoneLocalTransform")
        layout.separator()
        self.node_operator(layout, "GeometryNodeFindBone")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_write_base(node_add_menu.NodeMenu):
    bl_label = "Write"
    menu_path = "Bikini/Armature/Write"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSetBoneName")
        self.node_operator(layout, "GeometryNodeSetBoneParent")
        self.node_operator(layout, "GeometryNodeSetBoneTransform")
        self.node_operator(layout, "GeometryNodeSetBoneLength")
        self.node_operator(layout, "GeometryNodeSetBoneShape")
        self.node_operator(layout, "GeometryNodeResetArmaturePose")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Bikini/Armature/Operations"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCreateBone")
        self.node_operator(layout, "GeometryNodeEdgeToArmature")
        self.node_operator(layout, "GeometryNodeEditArmature")
        layout.separator()
        self.node_operator(layout, "GeometryNodeOrientBones")
        self.node_operator(layout, "GeometryNodeMirrorArmature")
        self.node_operator(layout, "GeometryNodeRigDoctor")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_skinning_base(node_add_menu.NodeMenu):
    bl_label = "Skinning"
    menu_path = "Bikini/Armature/Skinning"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBoneCapture")
        self.node_operator(layout, "GeometryNodeBoneCaptureCorrect")
        self.node_operator(layout, "GeometryNodeBoneCaptureMirror")
        self.node_operator(layout, "GeometryNodeBoneDeform")
        self.node_operator(layout, "GeometryNodeDeltaMush")
        self.node_operator(layout, "GeometryNodeDemBones")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_solvers_base(node_add_menu.NodeMenu):
    bl_label = "Solvers & Control"
    menu_path = "Bikini/Armature/Solvers & Control"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBoneAnalyticalIK")
        self.node_operator(layout, "GeometryNodeBoneFullBodyIK")
        self.node_operator(layout, "GeometryNodeBoneRibbon")
        self.node_operator(layout, "GeometryNodeRetargetArmature")
        self.node_operator(layout, "GeometryNodeFootGrounding")
        self.node_operator(layout, "GeometryNodeReverseFoot")
        self.node_operator(layout, "GeometryNodeStabilizeJoint")
        self.node_operator(layout, "GeometryNodeSmoothBoneMotion")
        self.node_operator(layout, "GeometryNodeRBFPoseDriver")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_dynamics_base(node_add_menu.NodeMenu):
    bl_label = "Dynamics"
    menu_path = "Bikini/Armature/Dynamics"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSpringBone")
        self.node_operator(layout, "GeometryNodeBoneChainPBD")
        self.node_operator(layout, "GeometryNodeBoneRagdollSolver")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_motionclip_base(node_add_menu.NodeMenu):
    bl_label = "MotionClip"
    menu_path = "Bikini/Armature/MotionClip"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeMotionClipCreate")
        self.node_operator(layout, "GeometryNodeMotionClipPack")
        self.node_operator(layout, "GeometryNodeMotionClipEvaluate")
        layout.separator()
        self.node_operator(layout, "GeometryNodeMotionClipRetime")
        self.node_operator(layout, "GeometryNodeMotionClipBlend")
        self.node_operator(layout, "GeometryNodeMotionClipExtractLocomotion")
        layout.separator()
        self.node_operator(layout, "GeometryNodeMotionClipExtract")
        self.node_operator(layout, "GeometryNodeMotionClipUpdate")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_constraints_transform_base(node_add_menu.NodeMenu):
    bl_label = "Transform"
    menu_path = "Bikini/Armature/Constraints/Transform"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBoneConstraintCopyLocation")
        self.node_operator(layout, "GeometryNodeBoneConstraintCopyRotation")
        self.node_operator(layout, "GeometryNodeBoneConstraintCopyScale")
        self.node_operator(layout, "GeometryNodeBoneConstraintCopyTransforms")
        layout.separator()
        self.node_operator(layout, "GeometryNodeBoneConstraintLimitLocation")
        self.node_operator(layout, "GeometryNodeBoneConstraintLimitRotation")
        self.node_operator(layout, "GeometryNodeBoneConstraintLimitScale")
        self.node_operator(layout, "GeometryNodeBoneConstraintLimitDistance")
        layout.separator()
        self.node_operator(layout, "GeometryNodeBoneConstraintMaintainVolume")
        self.node_operator(layout, "GeometryNodeBoneConstraintTransformation")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_constraints_tracking_base(node_add_menu.NodeMenu):
    bl_label = "Tracking"
    menu_path = "Bikini/Armature/Constraints/Tracking"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBoneConstraintDampedTrack")
        self.node_operator(layout, "GeometryNodeBoneConstraintLockedTrack")
        self.node_operator(layout, "GeometryNodeBoneConstraintTrackTo")
        self.node_operator(layout, "GeometryNodeBoneConstraintStretchTo")
        self.node_operator(layout, "GeometryNodeBoneConstraintClampTo")
        layout.separator()
        self.node_operator(layout, "GeometryNodeBoneConstraintInverseKinematics")
        self.node_operator(layout, "GeometryNodeBoneConstraintSplineIK")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_constraints_relationship_base(node_add_menu.NodeMenu):
    bl_label = "Relationship"
    menu_path = "Bikini/Armature/Constraints/Relationship"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBoneConstraintChildOf")
        self.node_operator(layout, "GeometryNodeBoneConstraintFloor")
        self.node_operator(layout, "GeometryNodeBoneConstraintFollowPath")
        self.node_operator(layout, "GeometryNodeBoneConstraintPivot")
        self.node_operator(layout, "GeometryNodeBoneConstraintShrinkwrap")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_constraints_base(node_add_menu.NodeMenu):
    bl_label = "Constraints"
    menu_path = "Bikini/Armature/Constraints"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Armature/Constraints/Transform")
        self.draw_menu(layout, path="Bikini/Armature/Constraints/Tracking")
        self.draw_menu(layout, path="Bikini/Armature/Constraints/Relationship")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_armature_base(node_add_menu.NodeMenu):
    bl_label = "Armature"
    menu_path = "Bikini/Armature"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Armature/Read")
        self.draw_menu(layout, path="Bikini/Armature/Write")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Armature/Operations")
        self.draw_menu(layout, path="Bikini/Armature/Skinning")
        self.draw_menu(layout, path="Bikini/Armature/Solvers & Control")
        self.draw_menu(layout, path="Bikini/Armature/Dynamics")
        self.draw_menu(layout, path="Bikini/Armature/MotionClip")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Armature/Constraints")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_geometry_base(node_add_menu.NodeMenu):
    bl_label = "Geometry"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Geometry/Read")
        self.draw_menu(layout, path="Geometry/Sample")
        self.draw_menu(layout, path="Geometry/Write")
        layout.separator()
        self.draw_menu(layout, path="Geometry/Material")
        self.draw_menu(layout, path="Geometry/Operations")
        layout.separator()
        self.node_operator(layout, "GeometryNodeGeometryToInstance")
        self.node_operator(layout, "GeometryNodeJoinGeometry", search_weight=1.0)

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_geometry_read_base(node_add_menu.NodeMenu):
    bl_label = "Read"
    menu_path = "Geometry/Read"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeInputID")
        self.node_operator(layout, "GeometryNodeInputIndex")
        self.node_operator(layout, "GeometryNodeInputNamedAttribute", search_weight=1.0)
        self.node_operator(layout, "GeometryNodeInputNormal")
        self.node_operator(layout, "GeometryNodeInputPosition", search_weight=1.0)
        self.node_operator(layout, "GeometryNodeInputRadius")
        if context.space_data.node_tree_sub_type == 'TOOL':
            layout.separator()
            self.node_operator(layout, "GeometryNodeToolActiveElement")
            self.node_operator(layout, "GeometryNodeToolSelection")
        layout.separator()
        self.node_operator(layout, "GeometryNodeGetGeometryBundle")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_geometry_write_base(node_add_menu.NodeMenu):
    bl_label = "Write"
    menu_path = "Geometry/Write"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSetGeometryBundle")
        self.node_operator(layout, "GeometryNodeSetGeometryName")
        self.node_operator(layout, "GeometryNodeSetID")
        self.node_operator(layout, "GeometryNodeSetPosition", search_weight=1.0)
        if context.space_data.node_tree_sub_type == 'TOOL':
            self.node_operator(layout, "GeometryNodeToolSetSelection")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_geometry_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Geometry/Operations"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBake")
        self.node_operator(layout, "GeometryNodeBoundBox")
        self.node_operator(layout, "GeometryNodeConvexHull")
        self.node_operator(layout, "GeometryNodeDeleteGeometry")
        self.node_operator(layout, "GeometryNodeDelaunayTriangulation")
        self.node_operator(layout, "GeometryNodeDuplicateElements")
        self.node_operator(layout, "GeometryNodeMergeByDistance")
        self.node_operator(layout, "GeometryNodeMergePoints")
        self.node_operator(layout, "GeometryNodeSortElements")
        self.node_operator(layout, "GeometryNodeTransform", search_weight=1.0)
        layout.separator()
        self.node_operator(layout, "GeometryNodeGetGeometryComponent")
        self.node_operator(layout, "GeometryNodeSeparateComponents")
        self.node_operator(layout, "GeometryNodeSeparateGeometry")
        self.node_operator(layout, "GeometryNodeSplitToInstances")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_geometry_sample_base(node_add_menu.NodeMenu):
    bl_label = "Sample"
    menu_path = "Geometry/Sample"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeProximity")
        self.node_operator(layout, "GeometryNodeIndexOfNearest")
        self.node_operator(layout, "GeometryNodeRaycast")
        self.node_operator(layout, "GeometryNodeSampleIndex")
        self.node_operator(layout, "GeometryNodeSampleNearest")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_input_base(node_add_menu.NodeMenu):
    bl_label = "Input"

    def draw(self, context):
        layout = self.layout
        self.draw_menu(layout, path="Input/Constant")
        if context.space_data.node_tree_sub_type != 'TOOL':
            self.draw_menu(layout, path="Input/Gizmo")
        self.draw_menu(layout, path="Input/Group")
        self.draw_menu(layout, path="Input/Import")
        self.draw_menu(layout, path="Input/Scene")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_input_constant_base(node_add_menu.NodeMenu):
    bl_label = "Constant"
    bl_translation_context = i18n_contexts.id_nodetree
    menu_path = "Input/Constant"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeInputBool")
        self.node_operator(layout, "GeometryNodeInputCollection")
        self.node_operator(layout, "FunctionNodeInputColor")
        self.node_operator(layout, "GeometryNodeInputFont")
        self.node_operator(layout, "GeometryNodeInputImage")
        self.node_operator(layout, "FunctionNodeInputInt")
        self.node_operator(layout, "GeometryNodeInputMaterial")
        self.node_operator(layout, "FunctionNodeInputMenu")
        self.node_operator(layout, "GeometryNodeInputObject")
        self.node_operator(layout, "FunctionNodeInputRotation")
        self.node_operator(layout, "GeometryNodeInputSound")
        self.node_operator(layout, "FunctionNodeInputString")
        self.node_operator(layout, "ShaderNodeValue")
        self.node_operator(layout, "FunctionNodeInputVector")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_input_group_base(node_add_menu.NodeMenu):
    bl_label = "Group"
    menu_path = "Input/Group"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "NodeGroupInput")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_input_scene_base(node_add_menu.NodeMenu):
    bl_label = "Scene"
    menu_path = "Input/Scene"

    def draw(self, context):
        layout = self.layout
        if context.space_data.node_tree_sub_type == 'TOOL':
            self.node_operator(layout, "GeometryNodeTool3DCursor")
        self.node_operator(layout, "GeometryNodeInputActiveCamera")
        self.node_operator(layout, "GeometryNodeBoneInfo")
        self.node_operator(layout, "GeometryNodeGetBoneNames")
        self.node_operator_with_outputs(
            context,
            layout,
            "GeometryNodeCameraInfo",
            [
                "Projection Matrix",
                "Focal Length",
                "Sensor",
                "Shift",
                "Clip Start",
                "Clip End",
                "Focus Distance",
                "Is Orthographic",
                "Orthographic Scale",
            ],
        )
        self.node_operator(layout, "GeometryNodeCollectionChildren")
        self.node_operator(layout, "GeometryNodeCollectionInfo")
        self.node_operator(layout, "GeometryNodeForceField")
        self.node_operator(layout, "GeometryNodeImageInfo")
        self.node_operator(layout, "GeometryNodeIsViewport")
        if context.space_data.node_tree_sub_type == 'TOOL':
            self.node_operator_with_outputs(
                context, layout, "GeometryNodeToolMousePosition",
                ["Mouse X", "Mouse Y", "Region Width", "Region Height"],
            )
        self.node_operator(layout, "GeometryNodeObjectInfo")
        self.node_operator_with_outputs(context, layout, "GeometryNodeInputSceneTime", ["Frame", "Seconds"])
        # Disabled: Viewport Camera node kept in source but not enabled in the Add menu.
        # self.node_operator(layout, "GeometryNodeInputViewportCamera")
        self.node_operator(layout, "GeometryNodeSelfObject")
        if context.space_data.node_tree_sub_type == 'TOOL':
            self.node_operator_with_outputs(
                context, layout, "GeometryNodeViewportTransform",
                ["Projection", "View", "Is Orthographic"],
            )

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_input_gizmo_base(node_add_menu.NodeMenu):
    bl_label = "Gizmo"
    menu_path = "Input/Gizmo"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGizmoDial")
        self.node_operator(layout, "GeometryNodeGizmoLinear")
        self.node_operator(layout, "GeometryNodeGizmoSlider")
        self.node_operator(layout, "GeometryNodeGizmoToggle")
        self.node_operator(layout, "GeometryNodeGizmoJoystick")
        self.node_operator(layout, "GeometryNodeGizmoTransform")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_instance_base(node_add_menu.NodeMenu):
    bl_label = "Instances"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeInstanceOnPoints", search_weight=2.0)
        self.node_operator(layout, "GeometryNodeInstancesToPoints")
        layout.separator()
        self.node_operator(layout, "GeometryNodeRealizeInstances", search_weight=1.0)
        self.node_operator(layout, "GeometryNodeRotateInstances")
        self.node_operator(layout, "GeometryNodeScaleInstances")
        self.node_operator(layout, "GeometryNodeSetInstanceTransform")
        self.node_operator(layout, "GeometryNodeTranslateInstances")
        layout.separator()
        self.node_operator(layout, "GeometryNodeInputInstanceBounds")
        self.node_operator(layout, "GeometryNodeInputInstanceReference")
        self.node_operator(layout, "GeometryNodeInputInstanceRotation")
        self.node_operator(layout, "GeometryNodeInputInstanceScale")
        self.node_operator(layout, "GeometryNodeInstanceTransform")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_material_base(node_add_menu.NodeMenu):
    bl_label = "Material"
    menu_path = "Geometry/Material"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGeometryMaterials")
        layout.separator()
        self.node_operator(layout, "GeometryNodeReplaceMaterial")
        layout.separator()
        self.node_operator(layout, "GeometryNodeInputMaterialIndex")
        self.node_operator(layout, "GeometryNodeMaterialSelection")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSetMaterial", search_weight=1.0)
        self.node_operator(layout, "GeometryNodeSetMaterialIndex")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_mesh_base(node_add_menu.NodeMenu):
    bl_label = "Mesh"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Mesh/Read")
        self.draw_menu(layout, path="Mesh/Sample")
        self.draw_menu(layout, path="Mesh/Write")
        layout.separator()
        self.draw_menu(layout, path="Mesh/Operations")
        self.draw_menu(layout, path="Mesh/Primitives")
        self.draw_menu(layout, path="Mesh/Topology")
        self.draw_menu(layout, path="Mesh/UV")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_mesh_read_base(node_add_menu.NodeMenu):
    bl_label = "Read"
    menu_path = "Mesh/Read"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeClusterByConnected")
        self.node_operator(layout, "GeometryNodeInputMeshEdgeAngle")
        self.node_operator(layout, "GeometryNodeInputMeshEdgeNeighbors")
        self.node_operator(layout, "GeometryNodeInputMeshEdgeVertices")
        self.node_operator(layout, "GeometryNodeEdgesToFaceGroups")
        self.node_operator(layout, "GeometryNodeInputMeshFaceArea")
        self.node_operator(layout, "GeometryNodeMeshFaceSetBoundaries")
        self.node_operator(layout, "GeometryNodeInputMeshFaceNeighbors")
        if context.space_data.node_tree_sub_type == 'TOOL':
            self.node_operator(layout, "GeometryNodeToolFaceSet")
        self.node_operator(layout, "GeometryNodeInputEdgeSmooth")
        self.node_operator(layout, "GeometryNodeInputMeshFaceIsPlanar")
        self.node_operator(layout, "GeometryNodeInputShadeSmooth")
        self.node_operator(layout, "GeometryNodeInputMeshIsland")
        self.node_operator(layout, "GeometryNodeInputShortestEdgePaths")
        self.node_operator(layout, "GeometryNodeInputMeshVertexNeighbors")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_mesh_sample_base(node_add_menu.NodeMenu):
    bl_label = "Sample"
    menu_path = "Mesh/Sample"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSampleNearestSurface")
        self.node_operator(layout, "GeometryNodeSampleUVSurface")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_mesh_write_base(node_add_menu.NodeMenu):
    bl_label = "Write"
    menu_path = "Mesh/Write"

    def draw(self, context):
        layout = self.layout
        if context.space_data.node_tree_sub_type == 'TOOL':
            self.node_operator(layout, "GeometryNodeToolSetFaceSet")
        self.node_operator(layout, "GeometryNodeSetMeshNormal")
        self.node_operator(layout, "GeometryNodeSetShadeSmooth")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_mesh_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Mesh/Operations"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "GeometryNodeDualMesh")
        self.node_operator(layout, "GeometryNodeEdgePathsToCurves")
        self.node_operator(layout, "GeometryNodeEdgePathsToSelection")
        self.node_operator(layout, "GeometryNodeExtrudeMesh")
        self.node_operator(layout, "GeometryNodeFlipFaces")
        self.node_operator(layout, "GeometryNodeMeshBevel")
        self.node_operator(layout, "GeometryNodeMeshBoolean")
        self.node_operator(layout, "GeometryNodeMeshToCurve")
        self.node_operator(layout, "GeometryNodeMeshToDensityGrid")
        self.node_operator(layout, "GeometryNodeMeshToPoints")
        self.node_operator(layout, "GeometryNodeMeshToSDFGrid")
        self.node_operator(layout, "GeometryNodeMeshToVolume")
        self.node_operator(layout, "GeometryNodeScaleElements")
        self.node_operator(layout, "GeometryNodeSplitEdges")
        self.node_operator(layout, "GeometryNodeSubdivideMesh")
        self.node_operator(layout, "GeometryNodeSubdivisionSurface")
        self.node_operator(layout, "GeometryNodeTriangulate")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_mesh_primitives_base(node_add_menu.NodeMenu):
    bl_label = "Primitives"
    menu_path = "Mesh/Primitives"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeMeshCone")
        self.node_operator(layout, "GeometryNodeMeshCube")
        self.node_operator(layout, "GeometryNodeMeshCylinder")
        self.node_operator(layout, "GeometryNodeMeshGrid")
        self.node_operator(layout, "GeometryNodeMeshIcoSphere")
        self.node_operator(layout, "GeometryNodeMeshCircle")
        self.node_operator(layout, "GeometryNodeMeshLine")
        self.node_operator(layout, "GeometryNodeMeshUVSphere")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_input_import_base(node_add_menu.NodeMenu):
    bl_label = "Import"
    menu_path = "Input/Import"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeImportCSV", label="CSV (.csv)")
        self.node_operator(layout, "GeometryNodeImportOBJ", label="Wavefront (.obj)")
        self.node_operator(layout, "GeometryNodeImportPLY", label="Stanford PLY (.ply)")
        self.node_operator(layout, "GeometryNodeImportSPZ", label="SPZ (.spz)")
        self.node_operator(layout, "GeometryNodeImportSTL", label="STL (.stl)")
        self.node_operator(layout, "GeometryNodeImportText", label="Text (.txt)")
        self.node_operator(layout, "GeometryNodeImportVDB", label="OpenVDB (.vdb)")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_mesh_topology_base(node_add_menu.NodeMenu):
    bl_label = "Topology"
    menu_path = "Mesh/Topology"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCornersOfEdge")
        self.node_operator(layout, "GeometryNodeCornersOfFace")
        self.node_operator(layout, "GeometryNodeCornersOfVertex")
        self.node_operator(layout, "GeometryNodeEdgesOfCorner")
        self.node_operator(layout, "GeometryNodeEdgesOfVertex")
        self.node_operator(layout, "GeometryNodeFaceOfCorner")
        self.node_operator(layout, "GeometryNodeOffsetCornerInFace")
        self.node_operator(layout, "GeometryNodeVertexOfCorner")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_output_base(node_add_menu.NodeMenu):
    bl_label = "Output"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "NodeEnableOutput")
        self.node_operator(layout, "NodeGroupOutput")
        self.node_operator(layout, "GeometryNodeViewer")
        self.node_operator_with_searchable_enum(context, layout, "GeometryNodeWarning", "warning_type")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_point_base(node_add_menu.NodeMenu):
    bl_label = "Point"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "GeometryNodeDistributePointsInGrid")
        self.node_operator(layout, "GeometryNodeDistributePointsInVolume")
        self.node_operator(layout, "GeometryNodeDistributePointsOnFaces")
        layout.separator()
        self.node_operator(layout, "GeometryNodePoints")
        self.node_operator(layout, "GeometryNodePointsToCurves")
        self.node_operator(layout, "GeometryNodePointsToSDFGrid")
        self.node_operator(layout, "GeometryNodePointsToVertices")
        self.node_operator(layout, "GeometryNodePointsToVolume")
        self.node_operator(layout, "GeometryNodeRasterizePoints")

        layout.separator()
        self.node_operator(layout, "GeometryNodeSetPointRadius")

        layout.separator()
        self.node_operator(layout, "GeometryNodePointsSetType")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_simulation_box_engine_base(node_add_menu.NodeMenu):
    bl_label = "Box Engine"
    menu_path = "Bikini/Lib/Box Solver"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBoxEngineSetRigidBody", label="Box Set Rigid Body")
        self.node_operator(layout, "GeometryNodeBoxEngineSetConstraint", label="Box Set Constraint")
        layout.separator()
        self.node_operator(layout, "GeometryNodeBoxEngineSolver", label="Box Solver")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_simulation_base(node_add_menu.NodeMenu):
    bl_label = "Simulation"

    def draw(self, context):
        layout = self.layout
        self.simulation_zone(layout, label="Simulation")

        self.node_operator(layout, "GeometryNodeXPBDSolver")
        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_utilities_text_base(node_add_menu.NodeMenu):
    bl_label = "Text"
    menu_path = "Utilities/Text"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeFormatString")
        self.node_operator(layout, "GeometryNodeStringJoin")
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
        self.node_operator(layout, "GeometryNodeStringToCurves")
        self.node_operator(layout, "FunctionNodeStringToValue")
        self.node_operator(layout, "FunctionNodeValueToString")
        layout.separator()
        self.node_operator(layout, "FunctionNodeInputSpecialCharacters")
        self.node_operator(layout, "GeometryNodeTagFilter")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_utilities_sound_base(node_add_menu.NodeMenu):
    bl_label = "Sound"
    menu_path = "Utilities/Sound"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSampleSoundFrequencies")
        self.node_operator(layout, "GeometryNodeSoundInfo")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_texture_base(node_add_menu.NodeMenu):
    bl_label = "Texture"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "ShaderNodeTexBrick")
        self.node_operator(layout, "ShaderNodeTexChecker")
        self.node_operator(layout, "ShaderNodeTexGabor")
        self.node_operator(layout, "ShaderNodeTexGradient")
        self.node_operator(layout, "GeometryNodeImageTexture")
        self.node_operator(layout, "ShaderNodeTexMagic")
        self.node_operator(layout, "ShaderNodeTexNoise")
        self.node_operator(layout, "ShaderNodeTexVoronoi")
        self.node_operator(layout, "ShaderNodeTexWave")
        self.node_operator(layout, "ShaderNodeTexWhiteNoise")
        layout.separator()

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_utilities_base(node_add_menu.NodeMenu):
    bl_label = "Utilities"

    def draw(self, context):
        layout = self.layout
        self.draw_menu(layout, path="Utilities/Math")
        self.draw_menu(layout, path="Utilities/Text")
        self.draw_menu(layout, path="Utilities/Vector")
        layout.separator()
        self.draw_menu(layout, path="Utilities/Bundle")
        self.draw_menu(layout, path="Utilities/Closure")
        self.draw_menu(layout, path="Utilities/Field")
        self.draw_menu(layout, path="Utilities/List")
        self.draw_menu(layout, path="Utilities/Matrix")
        self.draw_menu(layout, path="Utilities/Rotation")
        self.draw_menu(layout, path="Utilities/Sound")
        layout.separator()
        self.for_each_element_zone(layout, label="For Each Element")
        self.node_operator(layout, "NodeImplicitConversion")
        self.node_operator(layout, "FunctionNodeRandomValue")
        # Temporarily hidden: Geometry Python node kept in source/RNA; re-enable later.
        # self.node_operator(layout, "GeometryNodePython")
        self.repeat_zone(layout, label="Repeat")
        layout.separator()
        self.node_operator(layout, "GeometryNodeIndexSwitch")
        self.node_operator(layout, "GeometryNodeMenuSwitch")
        self.node_operator(layout, "GeometryNodeSwitch")
        layout.separator()
        self.draw_assets_for_catalog(layout, self.bl_label)
        layout.separator()
        self.draw_menu(layout, path="Utilities/Deprecated")


class NODE_MT_gn_utilities_deprecated_base(node_add_menu.NodeMenu):
    bl_label = "Deprecated"
    menu_path = "Utilities/Deprecated"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "FunctionNodeAlignEulerToVector")
        self.node_operator(layout, "FunctionNodeRotateEuler")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_utilities_field_base(node_add_menu.NodeMenu):
    bl_label = "Field"
    menu_path = "Utilities/Field"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeAccumulateField")
        self.node_operator(layout, "GeometryNodeClusterByDistance")
        self.node_operator(layout, "GeometryNodeFieldAtIndex")
        self.node_operator(layout, "GeometryNodeFieldOnDomain")
        self.node_operator(layout, "GeometryNodeFieldAverage")
        self.node_operator(layout, "GeometryNodeFieldMinAndMax")
        self.node_operator(layout, "GeometryNodeFieldVariance")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_utilities_rotation_base(node_add_menu.NodeMenu):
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


class NODE_MT_gn_utilities_matrix_base(node_add_menu.NodeMenu):
    bl_label = "Matrix"
    menu_path = "Utilities/Matrix"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeCombineMatrix")
        self.node_operator(layout, "FunctionNodeCombineTransform")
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


class NODE_MT_category_utilities_bundle_base(node_add_menu.NodeMenu):
    bl_label = "Bundle"
    menu_path = "Utilities/Bundle"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "NodeCombineBundle")
        self.node_operator(layout, "NodeJoinBundle")
        self.node_operator(layout, "NodeSeparateBundle")
        layout.separator()
        self.node_operator(layout, "NodeGetBundleItem")
        self.node_operator(layout, "NodeGetNestedBundlePaths")
        self.node_operator(layout, "NodeStoreBundleItem")
        layout.separator()
        self.typed_bundle(layout, label=n_("Typed Bundle"))

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_category_utilities_closure_base(node_add_menu.NodeMenu):
    bl_label = "Closure"
    menu_path = "Utilities/Closure"

    def draw(self, context):
        layout = self.layout
        self.closure_zone(layout, label="Closure")
        self.evaluate_closure_node(context, layout)

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_utilities_list_base(node_add_menu.NodeMenu):
    bl_label = "List"
    menu_path = "Utilities/List"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeClosureToList")
        self.node_operator(layout, "GeometryNodeCombineList")
        self.node_operator(layout, "GeometryNodeFieldToList")
        self.node_operator(layout, "GeometryNodeFilterList")
        self.node_operator(layout, "GeometryNodeListGetItem")
        self.node_operator(layout, "GeometryNodeListLength")
        self.node_operator(layout, "GeometryNodeSortList")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_utilities_math_base(node_add_menu.NodeMenu):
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
            defaults_callback=node_add_menu.set_int_math_node_default_props)
        self.node_operator(layout, "ShaderNodeMapRange")
        self.node_operator_with_searchable_enum(
            context,
            layout,
            "ShaderNodeMath",
            "operation",
            defaults_callback=node_add_menu.set_math_node_default_props)
        self.node_operator(layout, "ShaderNodeMix")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_mesh_uv_base(node_add_menu.NodeMenu):
    bl_label = "UV"
    menu_path = "Mesh/UV"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeUVPackIslands")
        self.node_operator(layout, "GeometryNodeUVTangent")
        self.node_operator(layout, "GeometryNodeUVUnwrap")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_utilities_vector_base(node_add_menu.NodeMenu):
    bl_label = "Vector"
    menu_path = "Utilities/Vector"

    def draw(self, context):
        layout = self.layout

        self.node_operator(layout, "ShaderNodeCombineXYZ")
        self.node_operator(layout, "FunctionNodeGetVectorComponent")
        props = self.node_operator(layout, "ShaderNodeMapRange")
        ops = props.settings.add()
        ops.name = "data_type"
        ops.value = "'FLOAT_VECTOR'"
        props = self.node_operator(layout, "ShaderNodeMix", label="Mix Vector")
        ops = props.settings.add()
        ops.name = "data_type"
        ops.value = "'VECTOR'"
        self.node_operator(layout, "ShaderNodeSeparateXYZ")
        layout.separator()
        self.node_operator(layout, "ShaderNodeRadialTiling")
        self.node_operator(layout, "ShaderNodeVectorCurve")
        self.node_operator_with_searchable_enum(
            context,
            layout,
            "ShaderNodeVectorMath",
            "operation",
            defaults_callback=node_add_menu.set_vector_math_node_defaults)
        self.node_operator(layout, "ShaderNodeVectorRotate")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_volume_base(node_add_menu.NodeMenu):
    bl_label = "Volume"
    bl_translation_context = i18n_contexts.id_id

    def draw(self, context):
        layout = self.layout
        self.draw_menu(layout, path="Volume/Read")
        self.draw_menu(layout, path="Volume/Sample")
        self.draw_menu(layout, path="Volume/Write")
        layout.separator()
        self.draw_menu(layout, path="Volume/Operations")
        self.draw_menu(layout, path="Volume/Primitives")

        self.draw_assets_for_catalog(layout, self.bl_label)


class NODE_MT_gn_volume_read_base(node_add_menu.NodeMenu):
    bl_label = "Read"
    menu_path = "Volume/Read"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGetGridNames")
        self.node_operator(layout, "GeometryNodeGetNamedGrid")
        self.node_operator(layout, "GeometryNodeGridInfo")
        self.node_operator(layout, "GeometryNodeInputVoxelIndex")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_volume_write_base(node_add_menu.NodeMenu):
    bl_label = "Write"
    menu_path = "Volume/Write"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSetGridBackground")
        self.node_operator(layout, "GeometryNodeSetGridTransform")
        self.node_operator(layout, "GeometryNodeStoreNamedGrid")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_volume_sample_base(node_add_menu.NodeMenu):
    bl_label = "Sample"
    menu_path = "Volume/Sample"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSampleGrid")
        self.node_operator(layout, "GeometryNodeSampleGridIndex")
        layout.separator()
        self.node_operator(layout, "GeometryNodeGridAdvect")
        self.node_operator(layout, "GeometryNodeGridCurl")
        self.node_operator(layout, "GeometryNodeGridDivergence")
        self.node_operator(layout, "GeometryNodeGridGradient")
        self.node_operator(layout, "GeometryNodeGridLaplacian")
        self.node_operator(layout, "GeometryNodeGridSolvePoisson")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_volume_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Volume/Operations"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGridToMesh")
        self.node_operator(layout, "GeometryNodeGridToPoints")
        self.node_operator(layout, "GeometryNodeVolumeToMesh")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSDFGridBoolean")
        self.node_operator(layout, "GeometryNodeSDFGridFillet")
        self.node_operator(layout, "GeometryNodeSDFGridLaplacian")
        self.node_operator(layout, "GeometryNodeSDFGridMean")
        self.node_operator(layout, "GeometryNodeSDFGridMeanCurvature")
        self.node_operator(layout, "GeometryNodeSDFGridMedian")
        self.node_operator(layout, "GeometryNodeSDFGridOffset")
        layout.separator()
        self.node_operator(layout, "GeometryNodeGridClip")
        self.node_operator(layout, "GeometryNodeGridDeactivateVoxels")
        self.node_operator(layout, "GeometryNodeFieldToGrid")
        self.node_operator(layout, "GeometryNodeGridDilateAndErode")
        self.node_operator(layout, "GeometryNodeGridMean")
        self.node_operator(layout, "GeometryNodeGridMedian")
        self.node_operator(layout, "GeometryNodeGridTopologyBoolean")
        self.node_operator(layout, "GeometryNodeGridPrune")
        self.node_operator(layout, "GeometryNodeGridVoxelize")

        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_volume_primitives_base(node_add_menu.NodeMenu):
    bl_label = "Primitives"
    menu_path = "Volume/Primitives"

    def draw(self, context):
        del context
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCubeGridTopology")
        self.node_operator(layout, "GeometryNodeVolumeCube")

        self.draw_assets_for_catalog(layout, self.menu_path)


# ---------------------------------------------------------------------------
# Bikini: user-added nodes. Official GN outline first, then Lib (CGAL / solvers).
# ---------------------------------------------------------------------------

class NODE_MT_gn_bikini_input_base(node_add_menu.NodeMenu):
    bl_label = "Input"
    menu_path = "Bikini/Input"

    def draw(self, context):
        layout = self.layout
        self.node_operator(layout, "NodeEnableInput")
        self.node_operator(layout, "GeometryNodeSetGroupInputDefault")
        if context.space_data.node_tree_sub_type == 'TOOL':
            layout.separator()
            self.node_operator(layout, "GeometryNodeModalEvent")
            self.node_operator(layout, "GeometryNodeModalTimer")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_output_base(node_add_menu.NodeMenu):
    bl_label = "Output"
    menu_path = "Bikini/Output"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGuideGeometry")
        self.node_operator(layout, "GeometryNodeDebug")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_geometry_read_base(node_add_menu.NodeMenu):
    bl_label = "Read"
    menu_path = "Bikini/Geometry/Read"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeNamedPortal")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_geometry_write_base(node_add_menu.NodeMenu):
    bl_label = "Write"
    menu_path = "Bikini/Geometry/Write"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeStoreNamedPortal")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_geometry_sample_base(node_add_menu.NodeMenu):
    bl_label = "Sample"
    menu_path = "Bikini/Geometry/Sample"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeKNearest")
        self.node_operator(layout, "GeometryNodeRBFInterpolate")
        self.node_operator(layout, "GeometryNodeAttributeTransfer")
        self.node_operator(layout, "GeometryNodeCgalOptimalTransport")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_geometry_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Bikini/Geometry/Operations"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeGeometryClip")
        self.node_operator(layout, "GeometryNodeSelectElements")
        self.node_operator(layout, "GeometryNodeEditElements")
        self.node_operator(layout, "GeometryNodeVoronoiFracture")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_geometry_base(node_add_menu.NodeMenu):
    bl_label = "Geometry"
    menu_path = "Bikini/Geometry"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeWrangle", search_weight=1.0)
        layout.separator()
        self.draw_menu(layout, path="Bikini/Geometry/Read")
        self.draw_menu(layout, path="Bikini/Geometry/Sample")
        self.draw_menu(layout, path="Bikini/Geometry/Write")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Geometry/Operations")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_curve_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Bikini/Curve/Operations"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCurveIntersections")
        self.node_operator(layout, "GeometryNodeCgalSimplifyPolyline3")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_curve_base(node_add_menu.NodeMenu):
    bl_label = "Curve"
    menu_path = "Bikini/Curve"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Curve/Operations")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_mesh_operations_base(node_add_menu.NodeMenu):
    bl_label = "Operations"
    menu_path = "Bikini/Mesh/Operations"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeLoopSubdivision")
        self.node_operator(layout, "GeometryNodeMeshLaplacian")
        self.node_operator(layout, "GeometryNodeMeshGradient")
        self.node_operator(layout, "GeometryNodeMeshDivergence")
        self.node_operator(layout, "GeometryNodeHeatGeodesic")
        layout.separator()
        self.node_operator(layout, "GeometryNodeInstantMeshes")
        self.node_operator(layout, "GeometryNodeTriangleRemesh")
        self.node_operator(layout, "GeometryNodeQuadWild")
        layout.separator()
        self.node_operator(layout, "GeometryNodeMeshGraphColoring")
        self.node_operator(layout, "GeometryNodeTangentField")
        self.node_operator(layout, "GeometryNodeInputMeshEdgeRings")
        self.node_operator(layout, "GeometryNodeDissolveEdges")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_mesh_base(node_add_menu.NodeMenu):
    bl_label = "Mesh"
    menu_path = "Bikini/Mesh"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Mesh/Operations")
        self.draw_menu(layout, path="Bikini/Mesh/Processing")
        self.draw_menu(layout, path="Bikini/Mesh/Deform")
        self.draw_menu(layout, path="Bikini/Mesh/Boolean")
        self.draw_menu(layout, path="Bikini/Mesh/Analyze")
        self.draw_menu(layout, path="Bikini/Mesh/UV")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_simulation_flip_base(node_add_menu.NodeMenu):
    bl_label = "FLIP"
    menu_path = "Bikini/Simulation/FLIP"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeFlipDomain")
        self.node_operator(layout, "GeometryNodeFlipSource")
        layout.separator()
        self.node_operator(layout, "GeometryNodeFlipViscosity")
        self.node_operator(layout, "GeometryNodeFlipSurfaceTension")
        self.node_operator(layout, "GeometryNodeFlipParticleControl")
        layout.separator()
        self.node_operator(layout, "GeometryNodeFlipSolver")
        layout.separator()
        self.node_operator(layout, "GeometryNodeFlipSurface")
        layout.separator()
        self.node_operator(layout, "GeometryNodeFlipBoundary")
        self.node_operator(layout, "NodeJoinBundle")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_simulation_pyro_base(node_add_menu.NodeMenu):
    bl_label = "Pyro"
    menu_path = "Bikini/Simulation/Pyro"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodePyroDomain")
        self.node_operator(layout, "GeometryNodePyroSolver")
        self.node_operator(layout, "GeometryNodePyroBakeVolume")
        layout.separator()
        self.node_operator(layout, "GeometryNodePyroSource")
        self.node_operator(layout, "GeometryNodePyroBurstSource")
        layout.separator()
        self.node_operator(layout, "GeometryNodePyroCombustion")
        self.node_operator(layout, "GeometryNodePyroBuoyancy")
        self.node_operator(layout, "GeometryNodePyroVorticity")
        self.node_operator(layout, "GeometryNodePyroTurbulence")
        self.node_operator(layout, "GeometryNodePyroDisturbance")
        self.node_operator(layout, "GeometryNodePyroDissipation")
        layout.separator()
        self.node_operator(layout, "NodeJoinBundle")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_simulation_vellum_base(node_add_menu.NodeMenu):
    bl_label = "Vellum"
    menu_path = "Bikini/Simulation/Vellum"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeVellumConstraints")
        layout.separator()
        self.node_operator(layout, "GeometryNodeVellumRestBlend")
        layout.separator()
        self.node_operator(layout, "GeometryNodeVellumSolver")
        self.node_operator(layout, "GeometryNodeVellumConstraintProperties")
        layout.separator()
        self.node_operator(layout, "GeometryNodeVellumReferenceFrame")
        self.node_operator(layout, "GeometryNodeVellumTransformPieces")
        self.node_operator(layout, "GeometryNodeVellumPostProcess")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_simulation_rbd_base(node_add_menu.NodeMenu):
    bl_label = "RBD"
    menu_path = "Bikini/Simulation/RBD"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeJoltSetRigidBody")
        self.node_operator(layout, "GeometryNodeJoltSetConstraint")
        layout.separator()
        self.node_operator(layout, "GeometryNodeJoltSolver")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_simulation_mpm_base(node_add_menu.NodeMenu):
    bl_label = "MPM"
    menu_path = "Bikini/Simulation/MPM"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeMpmContainer")
        self.node_operator(layout, "GeometryNodeMpmMaterial")
        self.node_operator(layout, "GeometryNodeMpmSource")
        layout.separator()
        self.node_operator(layout, "GeometryNodeMpmSolver")
        layout.separator()
        self.node_operator(layout, "NodeJoinBundle")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_simulation_multi_physics_base(node_add_menu.NodeMenu):
    bl_label = "Multi-Physics"
    menu_path = "Bikini/Simulation/Multi-Physics"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeMultiPhysicsSolver")
        self.node_operator(layout, "GeometryNodeMultiPhysicsForce")
        self.node_operator(layout, "GeometryNodePhysicsCollider")
        self.node_operator(layout, "GeometryNodePhysicsProperty")
        self.node_operator(layout, "GeometryNodePhysicsCustomEffector")
        self.node_operator(layout, "GeometryNodeMultiPhysicsExtract")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_simulation_base(node_add_menu.NodeMenu):
    bl_label = "Simulation"
    menu_path = "Bikini/Simulation"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeTimeShift")
        layout.separator()
        self.node_operator(layout, "GeometryNodeMultiPhysicsSolver")
        self.node_operator(layout, "GeometryNodeMultiPhysicsForce")
        self.node_operator(layout, "GeometryNodePhysicsCollider")
        self.node_operator(layout, "GeometryNodePhysicsProperty")
        self.node_operator(layout, "GeometryNodePhysicsCustomEffector")
        self.node_operator(layout, "GeometryNodeMultiPhysicsExtract")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Simulation/FLIP")
        self.draw_menu(layout, path="Bikini/Simulation/Pyro")
        self.draw_menu(layout, path="Bikini/Simulation/Vellum")
        self.draw_menu(layout, path="Bikini/Simulation/RBD")
        self.draw_menu(layout, path="Bikini/Simulation/MPM")
        layout.separator()
        self.node_operator(layout, "GeometryNodeRestingBodies")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_utilities_field_base(node_add_menu.NodeMenu):
    bl_label = "Field"
    menu_path = "Bikini/Utilities/Field"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeWriteAtIndex")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_utilities_vector_base(node_add_menu.NodeMenu):
    bl_label = "Vector"
    menu_path = "Bikini/Utilities/Vector"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeSetVectorComponent")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_utilities_matrix_base(node_add_menu.NodeMenu):
    bl_label = "Matrix"
    menu_path = "Bikini/Utilities/Matrix"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "FunctionNodeGetMatrixComponent")
        self.node_operator(layout, "FunctionNodeSetMatrixComponent")
        self.node_operator(layout, "GeometryNodeSparseMatrixMath")
        self.node_operator(layout, "GeometryNodeLinearSolver")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_utilities_closure_base(node_add_menu.NodeMenu):
    bl_label = "Closure"
    menu_path = "Bikini/Utilities/Closure"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSetClosureDefault")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_utilities_text_base(node_add_menu.NodeMenu):
    bl_label = "Text"
    menu_path = "Bikini/Utilities/Text"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "NodeExpression")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_utilities_base(node_add_menu.NodeMenu):
    bl_label = "Utilities"
    menu_path = "Bikini/Utilities"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Utilities/Field")
        self.draw_menu(layout, path="Bikini/Utilities/Vector")
        self.draw_menu(layout, path="Bikini/Utilities/Matrix")
        self.draw_menu(layout, path="Bikini/Utilities/Closure")
        self.draw_menu(layout, path="Bikini/Utilities/Text")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_mesh_processing_base(node_add_menu.NodeMenu):
    bl_label = "Processing"
    menu_path = "Bikini/Mesh/Processing"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalConstrainedSimplify")
        self.node_operator(layout, "GeometryNodeCgalCollapseShortEdges")
        self.node_operator(layout, "GeometryNodeCgalVsaApproximate")
        self.node_operator(layout, "GeometryNodeCgalSmoothShape")
        self.node_operator(layout, "GeometryNodeCgalFair")
        self.node_operator(layout, "GeometryNodeCgalFairHoleFill")
        self.node_operator(layout, "GeometryNodeCgalRepair")
        self.node_operator(layout, "GeometryNodeCgalOrientOutward")
        self.node_operator(layout, "GeometryNodeCgalRepairSelfIntersect")
        self.node_operator(layout, "GeometryNodeCgalSplitLongEdges")
        self.node_operator(layout, "GeometryNodeCgalAutorefine")
        self.node_operator(layout, "GeometryNodeCgalSnapBorders")
        self.node_operator(layout, "GeometryNodeCgalRemoveDegenerate")
        self.node_operator(layout, "GeometryNodeCgalRepairDegeneracies")
        self.node_operator(layout, "GeometryNodeCgalRefineIsolevel")
        self.node_operator(layout, "GeometryNodeCgalSurfaceDelaunayRemesh")
        self.node_operator(layout, "GeometryNodeCgalConvexDecomposition3")
        self.node_operator(layout, "GeometryNodeCgalApproxConvexDecomp")
        self.node_operator(layout, "GeometryNodeCgalFillPolyline")
        layout.separator()
        self.node_operator(layout, "GeometryNodeCgalStraightSkeleton2")
        self.node_operator(layout, "GeometryNodeCgalExteriorSkeleton2")
        self.node_operator(layout, "GeometryNodeCgalPolygonOffset2")
        self.node_operator(layout, "GeometryNodeCgalPolygonFill2")
        self.node_operator(layout, "GeometryNodeCgalPolygonRepair2")
        self.node_operator(layout, "GeometryNodeCgalRegularizeOpenContour2")
        self.node_operator(layout, "GeometryNodeCgalExtrudeSkeleton")
        self.node_operator(layout, "GeometryNodeCgalConvexPartition2")
        self.node_operator(layout, "GeometryNodeCgalSsabPartition2")
        self.node_operator(layout, "GeometryNodeCgalYMonotonePartition2")
        self.node_operator(layout, "GeometryNodeCgalPolylineSimplify2")
        self.node_operator(layout, "GeometryNodeCgalRefineMesh2")
        self.node_operator(layout, "GeometryNodeCgalConstrainedDelaunay2")
        self.node_operator(layout, "GeometryNodeCgalArrangement2")
        self.node_operator(layout, "GeometryNodeCgalVerticalDecomp2")
        layout.separator()
        self.node_operator(layout, "GeometryNodeCgalTetRemesh")
        self.node_operator(layout, "GeometryNodeCgalConstrainedDt3")
        self.node_operator(layout, "GeometryNodeCgalDualContour")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_mesh_deform_base(node_add_menu.NodeMenu):
    bl_label = "Deform"
    menu_path = "Bikini/Mesh/Deform"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalArapDeform")
        self.node_operator(layout, "GeometryNodeCgalLaplaceDeform")
        self.node_operator(layout, "GeometryNodeCgalCageDeform3")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_mesh_boolean_base(node_add_menu.NodeMenu):
    bl_label = "Boolean"
    menu_path = "Bikini/Mesh/Boolean"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalMeshBoolean")
        self.node_operator(layout, "GeometryNodeCgalCorefine")
        self.node_operator(layout, "GeometryNodeCgalMeshIntersection")
        self.node_operator(layout, "GeometryNodeCgalMinkowskiSum3")
        self.node_operator(layout, "GeometryNodeCgalDoIntersect3")
        layout.separator()
        self.node_operator(layout, "GeometryNodeCgalBooleanOps2")
        self.node_operator(layout, "GeometryNodeCgalDoIntersect2")
        self.node_operator(layout, "GeometryNodeCgalMinkowskiSum2")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_mesh_analyze_base(node_add_menu.NodeMenu):
    bl_label = "Analyze"
    menu_path = "Bikini/Mesh/Analyze"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalDoesSelfIntersect")
        self.node_operator(layout, "GeometryNodeCgalMarkSelfIntersect")
        self.node_operator(layout, "GeometryNodeCgalIsClosed")
        self.node_operator(layout, "GeometryNodeCgalMeshVolume")
        self.node_operator(layout, "GeometryNodeCgalCentroid")
        self.node_operator(layout, "GeometryNodeCgalSideOfMesh")
        self.node_operator(layout, "GeometryNodeWindingNumber")
        self.node_operator(layout, "GeometryNodeCgalSkeleton")
        self.node_operator(layout, "GeometryNodeCgalSegmentation")
        self.node_operator(layout, "GeometryNodeCgalCurvature")
        self.node_operator(layout, "GeometryNodeCgalPrincipalCurvature")
        self.node_operator(layout, "GeometryNodeCgalShapeDiameter")
        self.node_operator(layout, "GeometryNodeCgalRegionGrowing")
        self.node_operator(layout, "GeometryNodeCgalSurfaceShortestPath")
        self.node_operator(layout, "GeometryNodeCgalExactGeodesic")
        self.node_operator(layout, "GeometryNodeCgalGeodesicVoronoi")
        self.node_operator(layout, "GeometryNodeCgalSkeletonSpokes")
        self.node_operator(layout, "GeometryNodeCgalSelfIntersectionCurves")
        self.node_operator(layout, "GeometryNodeCgalMeshSlicer")
        self.node_operator(layout, "GeometryNodeCgalContourStack")
        self.node_operator(layout, "GeometryNodeCgalGeodesicIsolines")
        self.node_operator(layout, "GeometryNodeCgalInscribedSphere3")
        self.node_operator(layout, "GeometryNodeCgalGraphcutSegment")
        self.node_operator(layout, "GeometryNodeCgalSphereIntersect")
        self.node_operator(layout, "GeometryNodeCgalSphereArrangement")
        layout.separator()
        self.node_operator(layout, "GeometryNodeCgalVisibility2")
        self.node_operator(layout, "GeometryNodeCgalLargestInscribedCircle2")
        self.node_operator(layout, "GeometryNodeCgalMedialAxis2")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_mesh_uv_base(node_add_menu.NodeMenu):
    bl_label = "UV"
    menu_path = "Bikini/Mesh/UV"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalArapUV")
        self.node_operator(layout, "GeometryNodeCgalLscmUV")
        self.node_operator(layout, "GeometryNodeCgalUVDistortion")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_mesh_base(node_add_menu.NodeMenu):
    bl_label = "Mesh"
    menu_path = "Bikini/Lib/CGAL/Mesh"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Lib/CGAL/Mesh/Processing")
        self.draw_menu(layout, path="Bikini/Lib/CGAL/Mesh/Deform")
        self.draw_menu(layout, path="Bikini/Lib/CGAL/Mesh/Boolean")
        self.draw_menu(layout, path="Bikini/Lib/CGAL/Mesh/Analyze")
        self.draw_menu(layout, path="Bikini/Lib/CGAL/Mesh/UV")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_points_reconstruction_base(node_add_menu.NodeMenu):
    bl_label = "Reconstruction"
    menu_path = "Bikini/Points/Reconstruction"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalAlphaShape")
        self.node_operator(layout, "GeometryNodeCgalAlphaWrap")
        self.node_operator(layout, "GeometryNodeCgalAdvancingFront")
        self.node_operator(layout, "GeometryNodeCgalPoisson")
        self.node_operator(layout, "GeometryNodeCgalScaleSpace")
        self.node_operator(layout, "GeometryNodeCgalSkinSurface")
        self.node_operator(layout, "GeometryNodeCgalUnionOfBalls")
        self.node_operator(layout, "GeometryNodeCgalCrust2")
        self.node_operator(layout, "GeometryNodeCgalAlphaComplex3")
        self.node_operator(layout, "GeometryNodeCgalAlphaWrap2")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_points_processing_base(node_add_menu.NodeMenu):
    bl_label = "Processing"
    menu_path = "Bikini/Points/Processing"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalEstimateNormals")
        self.node_operator(layout, "GeometryNodeCgalVcmEstimateNormals")
        self.node_operator(layout, "GeometryNodeCgalJetSmooth")
        self.node_operator(layout, "GeometryNodeCgalBilateralSmooth")
        self.node_operator(layout, "GeometryNodeCgalRemoveOutliers")
        self.node_operator(layout, "GeometryNodeCgalWLOP")
        self.node_operator(layout, "GeometryNodeCgalHierarchySimplify")
        self.node_operator(layout, "GeometryNodeCgalEdgeAwareUpsample")
        self.node_operator(layout, "GeometryNodeCgalPcaEstimateNormals")
        self.node_operator(layout, "GeometryNodeCgalMstOrientNormals")
        self.node_operator(layout, "GeometryNodeCgalClusterPointSet")
        self.node_operator(layout, "GeometryNodeCgalVcmFeatureEdges")
        self.node_operator(layout, "GeometryNodeCgalPointShapeFitting")
        self.node_operator(layout, "GeometryNodeCgalNaturalNeighbor2")
        self.node_operator(layout, "GeometryNodeCgalNaturalNeighbor3")
        self.node_operator(layout, "GeometryNodeCgalKnnGraph3")
        self.node_operator(layout, "GeometryNodeCgalPointFeatures")
        self.node_operator(layout, "GeometryNodeCgalRegisterIcp")
        self.node_operator(layout, "GeometryNodeCgalSuper4pcs")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_points_shape_base(node_add_menu.NodeMenu):
    bl_label = "Shape"
    menu_path = "Bikini/Points/Shape"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCgalDelaunay3D")
        self.node_operator(layout, "GeometryNodeCgalMinSphere")
        self.node_operator(layout, "GeometryNodeCgalMinCircle2")
        self.node_operator(layout, "GeometryNodeCgalMinRectangle2")
        self.node_operator(layout, "GeometryNodeCgalMinEllipse2")
        self.node_operator(layout, "GeometryNodeCgalMinParallelogram2")
        self.node_operator(layout, "GeometryNodeCgalMinAnnulus2")
        self.node_operator(layout, "GeometryNodeCgalMaxAreaKGon2")
        self.node_operator(layout, "GeometryNodeCgalMaxPerimeterKGon2")
        self.node_operator(layout, "GeometryNodeCgalWidth3")
        self.node_operator(layout, "GeometryNodeCgalDelaunay2")
        self.node_operator(layout, "GeometryNodeCgalAlphaShape2")
        self.node_operator(layout, "GeometryNodeCgalVoronoi2")
        self.node_operator(layout, "GeometryNodeCgalVoronoi3")
        self.node_operator(layout, "GeometryNodeCgalDelaunayOnSphere")
        self.node_operator(layout, "GeometryNodeCgalVoronoiOnSphere")
        self.node_operator(layout, "GeometryNodeCgalPeriodicDelaunay2")
        self.node_operator(layout, "GeometryNodeCgalPeriodicDelaunay3")
        self.node_operator(layout, "GeometryNodeCgalPeriodicVoronoi2")
        self.node_operator(layout, "GeometryNodeCgalPeriodicVoronoi3")
        self.node_operator(layout, "GeometryNodeCgalLargestEmptyCircle2")
        self.node_operator(layout, "GeometryNodeCgalLargestEmptySphere3")
        self.node_operator(layout, "GeometryNodeCgalMinWidth2")
        self.node_operator(layout, "GeometryNodeCgalMinSphereOfSpheres")
        self.node_operator(layout, "GeometryNodeCgalOptimalBBox")
        self.node_operator(layout, "GeometryNodeCgalMinEllipsoid")
        self.node_operator(layout, "GeometryNodeCgalLargestEmptyIsoRectangle2")
        self.node_operator(layout, "GeometryNodeCgalMongeJetFit")
        self.node_operator(layout, "GeometryNodeCgalEuclideanMst3")
        self.node_operator(layout, "GeometryNodeCgalConvexLayers2")
        self.node_operator(layout, "GeometryNodeCgalConvexLayers3")
        self.node_operator(layout, "GeometryNodeCgalMinCylinder3")
        self.node_operator(layout, "GeometryNodeCgalMinAnnulus3")
        self.node_operator(layout, "GeometryNodeCgalSimplePolygon2")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_points_base(node_add_menu.NodeMenu):
    bl_label = "Points"
    menu_path = "Bikini/Points"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Points/Processing")
        self.draw_menu(layout, path="Bikini/Points/Reconstruction")
        self.draw_menu(layout, path="Bikini/Points/Shape")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_cgal_base(node_add_menu.NodeMenu):
    bl_label = "CGAL"
    menu_path = "Bikini/Lib/CGAL"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Lib/CGAL/Mesh")
        self.draw_menu(layout, path="Bikini/Lib/CGAL/Points")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_box_solver_base(node_add_menu.NodeMenu):
    bl_label = "Box Solver"
    menu_path = "Bikini/Lib/Box Solver"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBoxEngineSetRigidBody", label="Box Set Rigid Body")
        self.node_operator(layout, "GeometryNodeBoxEngineSetConstraint", label="Box Set Constraint")
        layout.separator()
        self.node_operator(layout, "GeometryNodeBoxEngineSolver", label="Box Solver")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_jolt_solver_base(node_add_menu.NodeMenu):
    bl_label = "Jolt Solver"
    menu_path = "Bikini/Lib/Jolt Solver"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeJoltSetRigidBody", label="Jolt Set Rigid Body")
        self.node_operator(layout, "GeometryNodeJoltSetConstraint", label="Jolt Set Constraint")
        layout.separator()
        self.node_operator(layout, "GeometryNodeJoltSolver", label="Jolt Solver")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_physics_base(node_add_menu.NodeMenu):
    bl_label = "Physics"
    menu_path = "Bikini/Lib/Physics"

    def draw(self, _context):
        layout = self.layout
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_deformable_base(node_add_menu.NodeMenu):
    bl_label = "Deformable"
    menu_path = "Bikini/Lib/Deformable"

    def draw(self, _context):
        layout = self.layout
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_lib_base(node_add_menu.NodeMenu):
    bl_label = "Lib"
    menu_path = "Bikini/Lib"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Lib/CGAL")
        self.draw_menu(layout, path="Bikini/Lib/Box Solver")
        self.draw_menu(layout, path="Bikini/Lib/Jolt Solver")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_texture_base(node_add_menu.NodeMenu):
    bl_label = "Texture"
    menu_path = "Bikini/Texture"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "ShaderNodeSDFShape")
        self.node_operator(layout, "ShaderNodeFractalPrimitive")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_base(node_add_menu.NodeMenu):
    bl_label = "Bikini"
    menu_path = "Bikini"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/Input")
        self.draw_menu(layout, path="Bikini/Output")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Geometry")
        self.draw_menu(layout, path="Bikini/NURBS")
        self.draw_menu(layout, path="Bikini/Armature")
        self.draw_menu(layout, path="Bikini/Texture")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Curve")
        self.draw_menu(layout, path="Bikini/Mesh")
        self.draw_menu(layout, path="Bikini/Points")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Simulation")
        layout.separator()
        self.draw_menu(layout, path="Bikini/Utilities")
        self.draw_assets_for_catalog(layout, self.menu_path)




class NODE_MT_gn_bikini_nurbs_base(node_add_menu.NodeMenu):
    bl_label = "NURBS"
    menu_path = "Bikini/NURBS"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/NURBS/Curves")
        self.draw_menu(layout, path="Bikini/NURBS/Primitives")
        self.draw_menu(layout, path="Bikini/NURBS/Create Surface")
        layout.separator()
        self.draw_menu(layout, path="Bikini/NURBS/Edit & Continuity")
        self.draw_menu(layout, path="Bikini/NURBS/Trim & Intersect")
        self.draw_menu(layout, path="Bikini/NURBS/B-Rep & Solid")
        self.draw_menu(layout, path="Bikini/NURBS/Morph")
        layout.separator()
        self.draw_menu(layout, path="Bikini/NURBS/Analyze")
        self.draw_menu(layout, path="Bikini/NURBS/Convert & CAD I/O")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_curves_base(node_add_menu.NodeMenu):
    bl_label = "Curves"
    menu_path = "Bikini/NURBS/Curves"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/NURBS/Curves/Create")
        self.draw_menu(layout, path="Bikini/NURBS/Curves/Edit")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_curves_create_base(node_add_menu.NodeMenu):
    bl_label = "Create"
    menu_path = "Bikini/NURBS/Curves/Create"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCurveInterpolate")
        self.node_operator(layout, "GeometryNodeCurveConic")
        self.node_operator(layout, "GeometryNodeCurveBlend")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_curves_edit_base(node_add_menu.NodeMenu):
    bl_label = "Edit"
    menu_path = "Bikini/NURBS/Curves/Edit"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeCurveMatch")
        self.node_operator(layout, "GeometryNodeCurveChangeDegree")
        self.node_operator(layout, "GeometryNodeCurveKnotEdit")
        self.node_operator(layout, "GeometryNodeCurveRebuild")
        self.node_operator(layout, "GeometryNodeCurveFair")
        layout.separator()
        self.node_operator(layout, "GeometryNodeCurveOffset")
        self.node_operator(layout, "GeometryNodeCurveExtend")
        self.node_operator(layout, "GeometryNodeCurveSubcurve")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_primitives_base(node_add_menu.NodeMenu):
    bl_label = "Primitives"
    menu_path = "Bikini/NURBS/Primitives"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceFromGrid")
        self.node_operator(layout, "GeometryNodeSurfacePlane")
        self.node_operator(layout, "GeometryNodeSurfaceSphere")
        self.node_operator(layout, "GeometryNodeSurfaceCylinder")
        self.node_operator(layout, "GeometryNodeSurfaceCone")
        self.node_operator(layout, "GeometryNodeSurfaceTorus")
        self.node_operator(layout, "GeometryNodeSurfaceBox")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_create_base(node_add_menu.NodeMenu):
    bl_label = "Create Surface"
    menu_path = "Bikini/NURBS/Create Surface"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/NURBS/Create Surface/Sweep & Loft")
        self.draw_menu(layout, path="Bikini/NURBS/Create Surface/Patch & Pipe")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_create_sweep_base(node_add_menu.NodeMenu):
    bl_label = "Sweep & Loft"
    menu_path = "Bikini/NURBS/Create Surface/Sweep & Loft"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceExtrude")
        self.node_operator(layout, "GeometryNodeSurfaceRevolve")
        self.node_operator(layout, "GeometryNodeSurfaceLoft")
        self.node_operator(layout, "GeometryNodeSurfaceSweep1")
        self.node_operator(layout, "GeometryNodeSurfaceSweep2")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_create_patch_base(node_add_menu.NodeMenu):
    bl_label = "Patch & Pipe"
    menu_path = "Bikini/NURBS/Create Surface/Patch & Pipe"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceNetwork")
        self.node_operator(layout, "GeometryNodeSurfacePatch")
        self.node_operator(layout, "GeometryNodeSurfacePlanar")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSurfacePipe")
        self.node_operator(layout, "GeometryNodeSurfaceMultiPipe")
        self.node_operator(layout, "GeometryNodeSurfaceTween")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_edit_cont_base(node_add_menu.NodeMenu):
    bl_label = "Edit & Continuity"
    menu_path = "Bikini/NURBS/Edit & Continuity"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/NURBS/Edit & Continuity/Parameterization")
        self.draw_menu(layout, path="Bikini/NURBS/Edit & Continuity/Continuity")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_edit_base(node_add_menu.NodeMenu):
    bl_label = "Parameterization"
    menu_path = "Bikini/NURBS/Edit & Continuity/Parameterization"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceRebuild")
        self.node_operator(layout, "GeometryNodeSurfaceChangeDegree")
        self.node_operator(layout, "GeometryNodeSurfaceInsertKnot")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSurfaceReparameterize")
        self.node_operator(layout, "GeometryNodeSurfaceFlipUV")
        self.node_operator(layout, "GeometryNodeSurfaceShiftSeam")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSurfaceFair")
        self.node_operator(layout, "GeometryNodeSurfaceExtend")
        self.node_operator(layout, "GeometryNodeSurfaceSubsurface")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_continuity_base(node_add_menu.NodeMenu):
    bl_label = "Continuity"
    menu_path = "Bikini/NURBS/Edit & Continuity/Continuity"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceMatch")
        self.node_operator(layout, "GeometryNodeSurfaceBlend")
        self.node_operator(layout, "GeometryNodeSurfaceMerge")
        self.node_operator(layout, "GeometryNodeSurfaceConnect")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSurfaceOffset")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_trim_intersect_base(node_add_menu.NodeMenu):
    bl_label = "Trim & Intersect"
    menu_path = "Bikini/NURBS/Trim & Intersect"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/NURBS/Trim & Intersect/Trim & Split")
        self.draw_menu(layout, path="Bikini/NURBS/Trim & Intersect/Intersect & Extract")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_trim_base(node_add_menu.NodeMenu):
    bl_label = "Trim & Split"
    menu_path = "Bikini/NURBS/Trim & Intersect/Trim & Split"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceTrimCurve")
        self.node_operator(layout, "GeometryNodeSurfaceSplitCurve")
        self.node_operator(layout, "GeometryNodeSurfaceSplitIso")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSurfaceUntrim")
        self.node_operator(layout, "GeometryNodeSurfaceShrinkTrimmed")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_intersect_base(node_add_menu.NodeMenu):
    bl_label = "Intersect & Extract"
    menu_path = "Bikini/NURBS/Trim & Intersect/Intersect & Extract"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceSSI")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSurfaceProjectCurve")
        self.node_operator(layout, "GeometryNodeSurfacePullCurve")
        self.node_operator(layout, "GeometryNodeSurfaceContour")
        self.node_operator(layout, "GeometryNodeSurfaceSilhouette")
        self.node_operator(layout, "GeometryNodeSurfaceGeodesic")
        self.node_operator(layout, "GeometryNodeSurfaceUVCurves")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_brep_base(node_add_menu.NodeMenu):
    bl_label = "B-Rep & Solid"
    menu_path = "Bikini/NURBS/B-Rep & Solid"

    def draw(self, _context):
        layout = self.layout
        self.draw_menu(layout, path="Bikini/NURBS/B-Rep & Solid/Topology & Boolean")
        self.draw_menu(layout, path="Bikini/NURBS/B-Rep & Solid/Fillet & Shell")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_brep_topo_base(node_add_menu.NodeMenu):
    bl_label = "Topology & Boolean"
    menu_path = "Bikini/NURBS/B-Rep & Solid/Topology & Boolean"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeBRepJoin")
        self.node_operator(layout, "GeometryNodeBRepCap")
        self.node_operator(layout, "GeometryNodeBRepUnifyNormals")
        self.node_operator(layout, "GeometryNodeBRepBoolean")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_brep_fillet_base(node_add_menu.NodeMenu):
    bl_label = "Fillet & Shell"
    menu_path = "Bikini/NURBS/B-Rep & Solid/Fillet & Shell"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceFillet")
        self.node_operator(layout, "GeometryNodeSurfaceChamfer")
        self.node_operator(layout, "GeometryNodeBRepEdgeFillet")
        self.node_operator(layout, "GeometryNodeBRepEdgeChamfer")
        layout.separator()
        self.node_operator(layout, "GeometryNodeBRepShell")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_morph_base(node_add_menu.NodeMenu):
    bl_label = "Morph"
    menu_path = "Bikini/NURBS/Morph"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceFlowAlongSurface")
        self.node_operator(layout, "GeometryNodeSurfaceFlowAlongCurve")
        self.node_operator(layout, "GeometryNodeSurfaceCageEdit")
        self.node_operator(layout, "GeometryNodeSurfaceUnroll")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_analyze_base(node_add_menu.NodeMenu):
    bl_label = "Analyze"
    menu_path = "Bikini/NURBS/Analyze"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceEvaluate")
        self.node_operator(layout, "GeometryNodeSurfaceInfo")
        layout.separator()
        self.node_operator(layout, "GeometryNodeSurfaceContinuityCheck")
        self.node_operator(layout, "GeometryNodeSurfaceMassProperties")
        self.node_operator(layout, "GeometryNodeSurfacePointInSolid")
        self.node_operator(layout, "GeometryNodeSurfaceAnalysisOverlay")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_bikini_nurbs_convert_base(node_add_menu.NodeMenu):
    bl_label = "Convert & CAD I/O"
    menu_path = "Bikini/NURBS/Convert & CAD I/O"

    def draw(self, _context):
        layout = self.layout
        self.node_operator(layout, "GeometryNodeSurfaceToMesh")
        self.node_operator(layout, "GeometryNodeMeshToSurface")
        self.node_operator(layout, "GeometryNodeSubDToSurface")
        self.node_operator(layout, "GeometryNodeSurfaceToCurves")
        layout.separator()
        self.node_operator(layout, "GeometryNodeImportCAD")
        self.draw_assets_for_catalog(layout, self.menu_path)


class NODE_MT_gn_all_base(node_add_menu.NodeMenu):
    bl_label = ""
    menu_path = "Root"

    # NOTE: Menus are looked up via their label, this is so that both the Add
    # & Swap menus can share the same layout while each using their
    # corresponding menus
    def draw(self, context):
        del context
        layout = self.layout
        self.draw_menu(layout, "Input")
        self.draw_menu(layout, "Output")
        layout.separator()
        self.draw_menu(layout, "Attribute")
        self.draw_menu(layout, "Geometry")
        layout.separator()
        self.draw_menu(layout, "Curve")
        self.draw_menu(layout, "Grease Pencil")
        self.draw_menu(layout, "Instances")
        self.draw_menu(layout, "Mesh")
        self.draw_menu(layout, "Point")
        self.draw_menu(layout, "Volume")
        layout.separator()
        self.draw_menu(layout, "Bikini")
        layout.separator()
        self.draw_menu(layout, "Simulation")
        layout.separator()
        self.draw_menu(layout, "Color")
        self.draw_menu(layout, "Texture")
        self.draw_menu(layout, "Utilities")
        layout.separator()
        self.draw_root_assets(layout)
        layout.separator()
        self.draw_menu(layout, "Group")
        self.draw_menu(layout, "Layout")


add_menus = {
    # menu `bl_idname`: base-class.
    "NODE_MT_geometry_node_GEO_ATTRIBUTE": NODE_MT_gn_attribute_base,
    "NODE_MT_geometry_node_GEO_INPUT": NODE_MT_gn_input_base,
    "NODE_MT_geometry_node_GEO_INPUT_CONSTANT": NODE_MT_gn_input_constant_base,
    "NODE_MT_geometry_node_GEO_INPUT_GIZMO": NODE_MT_gn_input_gizmo_base,
    "NODE_MT_geometry_node_GEO_INPUT_GROUP": NODE_MT_gn_input_group_base,
    "NODE_MT_category_import": NODE_MT_gn_input_import_base,
    "NODE_MT_geometry_node_GEO_INPUT_SCENE": NODE_MT_gn_input_scene_base,
    "NODE_MT_category_GEO_OUTPUT": NODE_MT_gn_output_base,
    "NODE_MT_geometry_node_GEO_CURVE": NODE_MT_gn_curve_base,
    "NODE_MT_geometry_node_GEO_CURVE_READ": NODE_MT_gn_curve_read_base,
    "NODE_MT_geometry_node_GEO_CURVE_SAMPLE": NODE_MT_gn_curve_sample_base,
    "NODE_MT_geometry_node_GEO_CURVE_WRITE": NODE_MT_gn_curve_write_base,
    "NODE_MT_geometry_node_GEO_CURVE_OPERATIONS": NODE_MT_gn_curve_operations_base,
    "NODE_MT_geometry_node_GEO_PRIMITIVES_CURVE": NODE_MT_gn_curve_primitives_base,
    "NODE_MT_geometry_node_curve_topology": NODE_MT_gn_curve_topology_base,
    "NODE_MT_geometry_node_bikini_nurbs": NODE_MT_gn_bikini_nurbs_base,
    "NODE_MT_geometry_node_bikini_nurbs_curves": NODE_MT_gn_bikini_nurbs_curves_base,
    "NODE_MT_geometry_node_bikini_nurbs_curves_create": NODE_MT_gn_bikini_nurbs_curves_create_base,
    "NODE_MT_geometry_node_bikini_nurbs_curves_edit": NODE_MT_gn_bikini_nurbs_curves_edit_base,
    "NODE_MT_geometry_node_bikini_nurbs_primitives": NODE_MT_gn_bikini_nurbs_primitives_base,
    "NODE_MT_geometry_node_bikini_nurbs_create": NODE_MT_gn_bikini_nurbs_create_base,
    "NODE_MT_geometry_node_bikini_nurbs_create_sweep": NODE_MT_gn_bikini_nurbs_create_sweep_base,
    "NODE_MT_geometry_node_bikini_nurbs_create_patch": NODE_MT_gn_bikini_nurbs_create_patch_base,
    "NODE_MT_geometry_node_bikini_nurbs_edit_cont": NODE_MT_gn_bikini_nurbs_edit_cont_base,
    "NODE_MT_geometry_node_bikini_nurbs_edit": NODE_MT_gn_bikini_nurbs_edit_base,
    "NODE_MT_geometry_node_bikini_nurbs_continuity": NODE_MT_gn_bikini_nurbs_continuity_base,
    "NODE_MT_geometry_node_bikini_nurbs_trim_intersect": NODE_MT_gn_bikini_nurbs_trim_intersect_base,
    "NODE_MT_geometry_node_bikini_nurbs_trim": NODE_MT_gn_bikini_nurbs_trim_base,
    "NODE_MT_geometry_node_bikini_nurbs_intersect": NODE_MT_gn_bikini_nurbs_intersect_base,
    "NODE_MT_geometry_node_bikini_nurbs_brep": NODE_MT_gn_bikini_nurbs_brep_base,
    "NODE_MT_geometry_node_bikini_nurbs_brep_topo": NODE_MT_gn_bikini_nurbs_brep_topo_base,
    "NODE_MT_geometry_node_bikini_nurbs_brep_fillet": NODE_MT_gn_bikini_nurbs_brep_fillet_base,
    "NODE_MT_geometry_node_bikini_nurbs_morph": NODE_MT_gn_bikini_nurbs_morph_base,
    "NODE_MT_geometry_node_bikini_nurbs_analyze": NODE_MT_gn_bikini_nurbs_analyze_base,
    "NODE_MT_geometry_node_bikini_nurbs_convert": NODE_MT_gn_bikini_nurbs_convert_base,
    "NODE_MT_geometry_node_grease_pencil": NODE_MT_gn_grease_pencil_base,
    "NODE_MT_geometry_node_grease_pencil_read": NODE_MT_gn_grease_pencil_read_base,
    "NODE_MT_geometry_node_grease_pencil_write": NODE_MT_gn_grease_pencil_write_base,
    "NODE_MT_geometry_node_grease_pencil_operations": NODE_MT_gn_grease_pencil_operations_base,
    "NODE_MT_geometry_node_armature": NODE_MT_gn_armature_base,
    "NODE_MT_geometry_node_armature_read": NODE_MT_gn_armature_read_base,
    "NODE_MT_geometry_node_armature_write": NODE_MT_gn_armature_write_base,
    "NODE_MT_geometry_node_armature_operations": NODE_MT_gn_armature_operations_base,
    "NODE_MT_geometry_node_armature_skinning": NODE_MT_gn_armature_skinning_base,
    "NODE_MT_geometry_node_armature_solvers": NODE_MT_gn_armature_solvers_base,
    "NODE_MT_geometry_node_armature_dynamics": NODE_MT_gn_armature_dynamics_base,
    "NODE_MT_geometry_node_armature_motionclip": NODE_MT_gn_armature_motionclip_base,
    "NODE_MT_geometry_node_armature_constraints": NODE_MT_gn_armature_constraints_base,
    "NODE_MT_geometry_node_armature_constraints_transform": NODE_MT_gn_armature_constraints_transform_base,
    "NODE_MT_geometry_node_armature_constraints_tracking": NODE_MT_gn_armature_constraints_tracking_base,
    "NODE_MT_geometry_node_armature_constraints_relationship": NODE_MT_gn_armature_constraints_relationship_base,
    "NODE_MT_geometry_node_GEO_GEOMETRY": NODE_MT_gn_geometry_base,
    "NODE_MT_geometry_node_GEO_GEOMETRY_READ": NODE_MT_gn_geometry_read_base,
    "NODE_MT_geometry_node_GEO_GEOMETRY_WRITE": NODE_MT_gn_geometry_write_base,
    "NODE_MT_geometry_node_GEO_GEOMETRY_OPERATIONS": NODE_MT_gn_geometry_operations_base,
    "NODE_MT_geometry_node_GEO_GEOMETRY_SAMPLE": NODE_MT_gn_geometry_sample_base,
    "NODE_MT_geometry_node_GEO_INSTANCE": NODE_MT_gn_instance_base,
    "NODE_MT_geometry_node_GEO_MESH": NODE_MT_gn_mesh_base,
    "NODE_MT_geometry_node_GEO_MESH_READ": NODE_MT_gn_mesh_read_base,
    "NODE_MT_geometry_node_GEO_MESH_SAMPLE": NODE_MT_gn_mesh_sample_base,
    "NODE_MT_geometry_node_GEO_MESH_WRITE": NODE_MT_gn_mesh_write_base,
    "NODE_MT_geometry_node_GEO_MESH_OPERATIONS": NODE_MT_gn_mesh_operations_base,
    "NODE_MT_category_PRIMITIVES_MESH": NODE_MT_gn_mesh_uv_base,
    "NODE_MT_geometry_node_mesh_topology": NODE_MT_gn_mesh_topology_base,
    "NODE_MT_category_GEO_UV": NODE_MT_gn_mesh_primitives_base,
    "NODE_MT_category_GEO_POINT": NODE_MT_gn_point_base,
    "NODE_MT_category_simulation": NODE_MT_gn_simulation_base,
    "NODE_MT_geometry_node_bikini": NODE_MT_gn_bikini_base,
    "NODE_MT_geometry_node_bikini_texture": NODE_MT_gn_bikini_texture_base,
    "NODE_MT_geometry_node_bikini_input": NODE_MT_gn_bikini_input_base,
    "NODE_MT_geometry_node_bikini_output": NODE_MT_gn_bikini_output_base,
    "NODE_MT_geometry_node_bikini_geometry": NODE_MT_gn_bikini_geometry_base,
    "NODE_MT_geometry_node_bikini_geometry_read": NODE_MT_gn_bikini_geometry_read_base,
    "NODE_MT_geometry_node_bikini_geometry_write": NODE_MT_gn_bikini_geometry_write_base,
    "NODE_MT_geometry_node_bikini_geometry_operations": NODE_MT_gn_bikini_geometry_operations_base,
    "NODE_MT_geometry_node_bikini_geometry_sample": NODE_MT_gn_bikini_geometry_sample_base,
    "NODE_MT_geometry_node_bikini_curve": NODE_MT_gn_bikini_curve_base,
    "NODE_MT_geometry_node_bikini_curve_operations": NODE_MT_gn_bikini_curve_operations_base,
    "NODE_MT_geometry_node_bikini_mesh": NODE_MT_gn_bikini_mesh_base,
    "NODE_MT_geometry_node_bikini_mesh_operations": NODE_MT_gn_bikini_mesh_operations_base,
    "NODE_MT_geometry_node_bikini_simulation": NODE_MT_gn_bikini_simulation_base,
    "NODE_MT_geometry_node_bikini_simulation_multi_physics": NODE_MT_gn_bikini_simulation_multi_physics_base,
    "NODE_MT_geometry_node_bikini_simulation_flip": NODE_MT_gn_bikini_simulation_flip_base,
    "NODE_MT_geometry_node_bikini_simulation_pyro": NODE_MT_gn_bikini_simulation_pyro_base,
    "NODE_MT_geometry_node_bikini_simulation_vellum": NODE_MT_gn_bikini_simulation_vellum_base,
    "NODE_MT_geometry_node_bikini_simulation_rbd": NODE_MT_gn_bikini_simulation_rbd_base,
    "NODE_MT_geometry_node_bikini_simulation_mpm": NODE_MT_gn_bikini_simulation_mpm_base,
    "NODE_MT_geometry_node_bikini_utilities": NODE_MT_gn_bikini_utilities_base,
    "NODE_MT_geometry_node_bikini_utilities_field": NODE_MT_gn_bikini_utilities_field_base,
    "NODE_MT_geometry_node_bikini_utilities_vector": NODE_MT_gn_bikini_utilities_vector_base,
    "NODE_MT_geometry_node_bikini_utilities_matrix": NODE_MT_gn_bikini_utilities_matrix_base,
    "NODE_MT_geometry_node_bikini_utilities_closure": NODE_MT_gn_bikini_utilities_closure_base,
    "NODE_MT_geometry_node_bikini_utilities_text": NODE_MT_gn_bikini_utilities_text_base,
    "NODE_MT_geometry_node_bikini_mesh_processing": NODE_MT_gn_lib_cgal_mesh_processing_base,
    "NODE_MT_geometry_node_bikini_mesh_deform": NODE_MT_gn_lib_cgal_mesh_deform_base,
    "NODE_MT_geometry_node_bikini_mesh_boolean": NODE_MT_gn_lib_cgal_mesh_boolean_base,
    "NODE_MT_geometry_node_bikini_mesh_analyze": NODE_MT_gn_lib_cgal_mesh_analyze_base,
    "NODE_MT_geometry_node_bikini_mesh_uv": NODE_MT_gn_lib_cgal_mesh_uv_base,
    "NODE_MT_geometry_node_bikini_points": NODE_MT_gn_lib_cgal_points_base,
    "NODE_MT_geometry_node_bikini_points_reconstruction": NODE_MT_gn_lib_cgal_points_reconstruction_base,
    "NODE_MT_geometry_node_bikini_points_processing": NODE_MT_gn_lib_cgal_points_processing_base,
    "NODE_MT_geometry_node_bikini_points_shape": NODE_MT_gn_lib_cgal_points_shape_base,
    "NODE_MT_category_GEO_VOLUME": NODE_MT_gn_volume_base,
    "NODE_MT_geometry_node_GEO_VOLUME_READ": NODE_MT_gn_volume_read_base,
    "NODE_MT_geometry_node_volume_sample": NODE_MT_gn_volume_sample_base,
    "NODE_MT_geometry_node_GEO_VOLUME_WRITE": NODE_MT_gn_volume_write_base,
    "NODE_MT_geometry_node_GEO_VOLUME_OPERATIONS": NODE_MT_gn_volume_operations_base,
    "NODE_MT_geometry_node_GEO_VOLUME_PRIMITIVES": NODE_MT_gn_volume_primitives_base,
    "NODE_MT_geometry_node_GEO_COLOR": NODE_MT_gn_color_base,
    "NODE_MT_geometry_node_GEO_MATERIAL": NODE_MT_gn_material_base,
    "NODE_MT_category_GEO_TEXTURE": NODE_MT_gn_texture_base,
    "NODE_MT_category_GEO_UTILITIES": NODE_MT_gn_utilities_base,
    "NODE_MT_category_GEO_TEXT": NODE_MT_gn_utilities_text_base,
    "NODE_MT_category_GEO_VECTOR": NODE_MT_gn_utilities_vector_base,
    "NODE_MT_category_utilities_bundle": NODE_MT_category_utilities_bundle_base,
    "NODE_MT_category_utilities_closure": NODE_MT_category_utilities_closure_base,
    "NODE_MT_category_GEO_UTILITIES_FIELD": NODE_MT_gn_utilities_field_base,
    "NODE_MT_category_GEO_UTILITIES_MATH": NODE_MT_gn_utilities_math_base,
    "NODE_MT_category_GEO_UTILITIES_ROTATION": NODE_MT_gn_utilities_rotation_base,
    "NODE_MT_category_utilities_list": NODE_MT_gn_utilities_list_base,
    "NODE_MT_category_utilities_matrix": NODE_MT_gn_utilities_matrix_base,
    "NODE_MT_category_GEO_UTILITIES_DEPRECATED": NODE_MT_gn_utilities_deprecated_base,
    "NODE_MT_category_utilities_sound": NODE_MT_gn_utilities_sound_base,
    "NODE_MT_geometry_node_add_all": NODE_MT_gn_all_base,
}
add_menus = node_add_menu.generate_menus(
    add_menus,
    template=node_add_menu.AddNodeMenu,
    base_dict=node_add_menu.add_base_pathing_dict
)


swap_menus = {
    # menu `bl_idname`: base-class.
    "NODE_MT_gn_attribute_swap": NODE_MT_gn_attribute_base,
    "NODE_MT_gn_input_swap": NODE_MT_gn_input_base,
    "NODE_MT_gn_input_constant_swap": NODE_MT_gn_input_constant_base,
    "NODE_MT_gn_input_gizmo_swap": NODE_MT_gn_input_gizmo_base,
    "NODE_MT_gn_input_group_swap": NODE_MT_gn_input_group_base,
    "NODE_MT_gn_input_import_swap": NODE_MT_gn_input_import_base,
    "NODE_MT_gn_input_scene_swap": NODE_MT_gn_input_scene_base,
    "NODE_MT_gn_output_swap": NODE_MT_gn_output_base,
    "NODE_MT_gn_curve_swap": NODE_MT_gn_curve_base,
    "NODE_MT_gn_curve_read_swap": NODE_MT_gn_curve_read_base,
    "NODE_MT_gn_curve_sample_swap": NODE_MT_gn_curve_sample_base,
    "NODE_MT_gn_curve_write_swap": NODE_MT_gn_curve_write_base,
    "NODE_MT_gn_curve_operations_swap": NODE_MT_gn_curve_operations_base,
    "NODE_MT_gn_curve_primitives_swap": NODE_MT_gn_curve_primitives_base,
    "NODE_MT_gn_curve_topology_swap": NODE_MT_gn_curve_topology_base,
    "NODE_MT_gn_grease_pencil_swap": NODE_MT_gn_grease_pencil_base,
    "NODE_MT_gn_grease_pencil_read_swap": NODE_MT_gn_grease_pencil_read_base,
    "NODE_MT_gn_grease_pencil_write_swap": NODE_MT_gn_grease_pencil_write_base,
    "NODE_MT_gn_grease_pencil_operations_swap": NODE_MT_gn_grease_pencil_operations_base,
    "NODE_MT_gn_armature_swap": NODE_MT_gn_armature_base,
    "NODE_MT_gn_armature_read_swap": NODE_MT_gn_armature_read_base,
    "NODE_MT_gn_armature_write_swap": NODE_MT_gn_armature_write_base,
    "NODE_MT_gn_armature_operations_swap": NODE_MT_gn_armature_operations_base,
    "NODE_MT_gn_armature_skinning_swap": NODE_MT_gn_armature_skinning_base,
    "NODE_MT_gn_armature_solvers_swap": NODE_MT_gn_armature_solvers_base,
    "NODE_MT_gn_armature_dynamics_swap": NODE_MT_gn_armature_dynamics_base,
    "NODE_MT_gn_armature_motionclip_swap": NODE_MT_gn_armature_motionclip_base,
    "NODE_MT_gn_armature_constraints_swap": NODE_MT_gn_armature_constraints_base,
    "NODE_MT_gn_armature_constraints_transform_swap": NODE_MT_gn_armature_constraints_transform_base,
    "NODE_MT_gn_armature_constraints_tracking_swap": NODE_MT_gn_armature_constraints_tracking_base,
    "NODE_MT_gn_armature_constraints_relationship_swap": NODE_MT_gn_armature_constraints_relationship_base,
    "NODE_MT_gn_geometry_swap": NODE_MT_gn_geometry_base,
    "NODE_MT_gn_geometry_read_swap": NODE_MT_gn_geometry_read_base,
    "NODE_MT_gn_geometry_write_swap": NODE_MT_gn_geometry_write_base,
    "NODE_MT_gn_geometry_operations_swap": NODE_MT_gn_geometry_operations_base,
    "NODE_MT_gn_geometry_sample_swap": NODE_MT_gn_geometry_sample_base,
    "NODE_MT_gn_instance_swap": NODE_MT_gn_instance_base,
    "NODE_MT_gn_mesh_swap": NODE_MT_gn_mesh_base,
    "NODE_MT_gn_mesh_read_swap": NODE_MT_gn_mesh_read_base,
    "NODE_MT_gn_mesh_sample_swap": NODE_MT_gn_mesh_sample_base,
    "NODE_MT_gn_mesh_write_swap": NODE_MT_gn_mesh_write_base,
    "NODE_MT_gn_mesh_operations_swap": NODE_MT_gn_mesh_operations_base,
    "NODE_MT_gn_mesh_uv_swap": NODE_MT_gn_mesh_uv_base,
    "NODE_MT_gn_mesh_topology_swap": NODE_MT_gn_mesh_topology_base,
    "NODE_MT_gn_mesh_primitives_swap": NODE_MT_gn_mesh_primitives_base,
    "NODE_MT_gn_point_swap": NODE_MT_gn_point_base,
    "NODE_MT_gn_simulation_swap": NODE_MT_gn_simulation_base,
    "NODE_MT_gn_simulation_box_engine_swap": NODE_MT_gn_lib_box_solver_base,
    "NODE_MT_geometry_node_bikini_swap": NODE_MT_gn_bikini_base,
    "NODE_MT_geometry_node_bikini_texture_swap": NODE_MT_gn_bikini_texture_base,
    "NODE_MT_geometry_node_bikini_input_swap": NODE_MT_gn_bikini_input_base,
    "NODE_MT_geometry_node_bikini_output_swap": NODE_MT_gn_bikini_output_base,
    "NODE_MT_geometry_node_bikini_geometry_swap": NODE_MT_gn_bikini_geometry_base,
    "NODE_MT_geometry_node_bikini_geometry_read_swap": NODE_MT_gn_bikini_geometry_read_base,
    "NODE_MT_geometry_node_bikini_geometry_write_swap": NODE_MT_gn_bikini_geometry_write_base,
    "NODE_MT_geometry_node_bikini_geometry_operations_swap": NODE_MT_gn_bikini_geometry_operations_base,
    "NODE_MT_geometry_node_bikini_geometry_sample_swap": NODE_MT_gn_bikini_geometry_sample_base,
    "NODE_MT_geometry_node_bikini_nurbs_swap": NODE_MT_gn_bikini_nurbs_base,
    "NODE_MT_geometry_node_bikini_nurbs_curves_swap": NODE_MT_gn_bikini_nurbs_curves_base,
    "NODE_MT_geometry_node_bikini_nurbs_curves_create_swap": NODE_MT_gn_bikini_nurbs_curves_create_base,
    "NODE_MT_geometry_node_bikini_nurbs_curves_edit_swap": NODE_MT_gn_bikini_nurbs_curves_edit_base,
    "NODE_MT_geometry_node_bikini_nurbs_primitives_swap": NODE_MT_gn_bikini_nurbs_primitives_base,
    "NODE_MT_geometry_node_bikini_nurbs_create_swap": NODE_MT_gn_bikini_nurbs_create_base,
    "NODE_MT_geometry_node_bikini_nurbs_create_sweep_swap": NODE_MT_gn_bikini_nurbs_create_sweep_base,
    "NODE_MT_geometry_node_bikini_nurbs_create_patch_swap": NODE_MT_gn_bikini_nurbs_create_patch_base,
    "NODE_MT_geometry_node_bikini_nurbs_edit_cont_swap": NODE_MT_gn_bikini_nurbs_edit_cont_base,
    "NODE_MT_geometry_node_bikini_nurbs_edit_swap": NODE_MT_gn_bikini_nurbs_edit_base,
    "NODE_MT_geometry_node_bikini_nurbs_continuity_swap": NODE_MT_gn_bikini_nurbs_continuity_base,
    "NODE_MT_geometry_node_bikini_nurbs_trim_intersect_swap": NODE_MT_gn_bikini_nurbs_trim_intersect_base,
    "NODE_MT_geometry_node_bikini_nurbs_trim_swap": NODE_MT_gn_bikini_nurbs_trim_base,
    "NODE_MT_geometry_node_bikini_nurbs_intersect_swap": NODE_MT_gn_bikini_nurbs_intersect_base,
    "NODE_MT_geometry_node_bikini_nurbs_brep_swap": NODE_MT_gn_bikini_nurbs_brep_base,
    "NODE_MT_geometry_node_bikini_nurbs_brep_topo_swap": NODE_MT_gn_bikini_nurbs_brep_topo_base,
    "NODE_MT_geometry_node_bikini_nurbs_brep_fillet_swap": NODE_MT_gn_bikini_nurbs_brep_fillet_base,
    "NODE_MT_geometry_node_bikini_nurbs_morph_swap": NODE_MT_gn_bikini_nurbs_morph_base,
    "NODE_MT_geometry_node_bikini_nurbs_analyze_swap": NODE_MT_gn_bikini_nurbs_analyze_base,
    "NODE_MT_geometry_node_bikini_nurbs_convert_swap": NODE_MT_gn_bikini_nurbs_convert_base,
    "NODE_MT_geometry_node_bikini_curve_swap": NODE_MT_gn_bikini_curve_base,
    "NODE_MT_geometry_node_bikini_curve_operations_swap": NODE_MT_gn_bikini_curve_operations_base,
    "NODE_MT_geometry_node_bikini_mesh_swap": NODE_MT_gn_bikini_mesh_base,
    "NODE_MT_geometry_node_bikini_mesh_operations_swap": NODE_MT_gn_bikini_mesh_operations_base,
    "NODE_MT_geometry_node_bikini_simulation_swap": NODE_MT_gn_bikini_simulation_base,
    "NODE_MT_geometry_node_bikini_simulation_multi_physics_swap": NODE_MT_gn_bikini_simulation_multi_physics_base,
    "NODE_MT_geometry_node_bikini_simulation_flip_swap": NODE_MT_gn_bikini_simulation_flip_base,
    "NODE_MT_geometry_node_bikini_simulation_pyro_swap": NODE_MT_gn_bikini_simulation_pyro_base,
    "NODE_MT_geometry_node_bikini_simulation_vellum_swap": NODE_MT_gn_bikini_simulation_vellum_base,
    "NODE_MT_geometry_node_bikini_simulation_rbd_swap": NODE_MT_gn_bikini_simulation_rbd_base,
    "NODE_MT_geometry_node_bikini_simulation_mpm_swap": NODE_MT_gn_bikini_simulation_mpm_base,
    "NODE_MT_geometry_node_bikini_utilities_swap": NODE_MT_gn_bikini_utilities_base,
    "NODE_MT_geometry_node_bikini_utilities_field_swap": NODE_MT_gn_bikini_utilities_field_base,
    "NODE_MT_geometry_node_bikini_utilities_vector_swap": NODE_MT_gn_bikini_utilities_vector_base,
    "NODE_MT_geometry_node_bikini_utilities_matrix_swap": NODE_MT_gn_bikini_utilities_matrix_base,
    "NODE_MT_geometry_node_bikini_utilities_closure_swap": NODE_MT_gn_bikini_utilities_closure_base,
    "NODE_MT_geometry_node_bikini_utilities_text_swap": NODE_MT_gn_bikini_utilities_text_base,
    "NODE_MT_geometry_node_bikini_mesh_processing_swap": NODE_MT_gn_lib_cgal_mesh_processing_base,
    "NODE_MT_geometry_node_bikini_mesh_deform_swap": NODE_MT_gn_lib_cgal_mesh_deform_base,
    "NODE_MT_geometry_node_bikini_mesh_boolean_swap": NODE_MT_gn_lib_cgal_mesh_boolean_base,
    "NODE_MT_geometry_node_bikini_mesh_analyze_swap": NODE_MT_gn_lib_cgal_mesh_analyze_base,
    "NODE_MT_geometry_node_bikini_mesh_uv_swap": NODE_MT_gn_lib_cgal_mesh_uv_base,
    "NODE_MT_geometry_node_bikini_points_swap": NODE_MT_gn_lib_cgal_points_base,
    "NODE_MT_geometry_node_bikini_points_reconstruction_swap": NODE_MT_gn_lib_cgal_points_reconstruction_base,
    "NODE_MT_geometry_node_bikini_points_processing_swap": NODE_MT_gn_lib_cgal_points_processing_base,
    "NODE_MT_geometry_node_bikini_points_shape_swap": NODE_MT_gn_lib_cgal_points_shape_base,
    "NODE_MT_gn_volume_swap": NODE_MT_gn_volume_base,
    "NODE_MT_gn_volume_read_swap": NODE_MT_gn_volume_read_base,
    "NODE_MT_gn_volume_sample_swap": NODE_MT_gn_volume_sample_base,
    "NODE_MT_gn_volume_write_swap": NODE_MT_gn_volume_write_base,
    "NODE_MT_gn_volume_operations_swap": NODE_MT_gn_volume_operations_base,
    "NODE_MT_gn_volume_primitives_swap": NODE_MT_gn_volume_primitives_base,
    "NODE_MT_gn_color_swap": NODE_MT_gn_color_base,
    "NODE_MT_gn_material_swap": NODE_MT_gn_material_base,
    "NODE_MT_gn_texture_swap": NODE_MT_gn_texture_base,
    "NODE_MT_gn_utilities_swap": NODE_MT_gn_utilities_base,
    "NODE_MT_gn_utilities_text_swap": NODE_MT_gn_utilities_text_base,
    "NODE_MT_gn_utilities_vector_swap": NODE_MT_gn_utilities_vector_base,
    "NODE_MT_gn_utilities_bundle_swap": NODE_MT_category_utilities_bundle_base,
    "NODE_MT_gn_utilities_closure_swap": NODE_MT_category_utilities_closure_base,
    "NODE_MT_gn_utilities_field_swap": NODE_MT_gn_utilities_field_base,
    "NODE_MT_gn_utilities_math_swap": NODE_MT_gn_utilities_math_base,
    "NODE_MT_gn_utilities_rotation_swap": NODE_MT_gn_utilities_rotation_base,
    "NODE_MT_gn_utilities_list_swap": NODE_MT_gn_utilities_list_base,
    "NODE_MT_gn_utilities_matrix_swap": NODE_MT_gn_utilities_matrix_base,
    "NODE_MT_gn_utilities_sound_swap": NODE_MT_gn_utilities_sound_base,
    "NODE_MT_gn_utilities_deprecated_swap": NODE_MT_gn_utilities_deprecated_base,
    "NODE_MT_geometry_node_swap_all": NODE_MT_gn_all_base,
}
swap_menus = node_add_menu.generate_menus(
    swap_menus,
    template=node_add_menu.SwapNodeMenu,
    base_dict=node_add_menu.swap_base_pathing_dict
)


classes = (
    *add_menus,
    *swap_menus,
)


if __name__ == "__main__":  # only for live edit.
    from bpy.utils import register_class
    for cls in classes:
        register_class(cls)
