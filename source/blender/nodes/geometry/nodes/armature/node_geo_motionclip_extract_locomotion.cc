/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <string>

#include "BLI_string.hh"

#include "BKE_armature_geometry.hh"

#include "BLT_translation.hh"

#include "GEO_armature_motionclip.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_motionclip_extract_locomotion_cc {

namespace mc = blender::geometry::motionclip;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("MotionClip"_ustr)
      .description("Input MotionClip from which root locomotion will be extracted");
  b.add_input<decl::String>("Root Bone"_ustr)
      .default_value("pelvis")
      .optional_label()
      .description("Exact name of the root/pelvis bone (empty uses the primary root bone)");
  b.add_input<decl::Bool>("Extract XY"_ustr)
      .default_value(true)
      .description("Extract horizontal XY root translation into the Locomotion Path");
  b.add_input<decl::Bool>("Extract Z"_ustr)
      .default_value(false)
      .description("Extract vertical Z root translation into the Locomotion Path");
  b.add_input<decl::Bool>("Extract Yaw"_ustr)
      .default_value(true)
      .description("Extract world-Z root yaw rotation into the Locomotion Path");

  b.add_output<decl::Geometry>("MotionClip"_ustr)
      .description("In-place stabilized MotionClip with extracted root locomotion removed");
  b.add_output<decl::Geometry>("Locomotion Path"_ustr)
      .description("Poly curve storing per-frame extracted root positions and locomotion "
                   "transforms");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet clip_geo = params.extract_input<GeometrySet>("MotionClip"_ustr);
  const std::string root_bone = params.extract_input<std::string>("Root Bone"_ustr);
  const bool extract_xy = params.extract_input<bool>("Extract XY"_ustr);
  const bool extract_z = params.extract_input<bool>("Extract Z"_ustr);
  const bool extract_yaw = params.extract_input<bool>("Extract Yaw"_ustr);

  if (const bke::ArmatureGeometry *arm = clip_geo.get_armature();
      arm != nullptr && !root_bone.empty() && arm->find_bone_index(root_bone) < 0)
  {
    params.error_message_add(NodeWarningType::Error,
                             TIP_("Root Bone not found in armature (bone names are case-sensitive)"));
  }

  mc::LocomotionExtractResult result = mc::extract_motionclip_locomotion(
      clip_geo, root_bone, extract_xy, extract_z, extract_yaw);

  params.set_output("MotionClip"_ustr, std::move(result.stabilized_clip));
  params.set_output("Locomotion Path"_ustr, std::move(result.locomotion_path));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMotionClipExtractLocomotion"_ustr);
  ntype.ui_name = "MotionClip Extract Locomotion";
  ntype.ui_description = "Extract root translation and yaw from a MotionClip into an in-place "
                         "clip and a locomotion trajectory curve";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_motionclip_extract_locomotion_cc
