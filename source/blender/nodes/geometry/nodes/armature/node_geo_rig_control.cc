/* SPDX-FileCopyrightText: 2026 Blender Authors
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cmath>
#include <limits>

#include "BLI_kdopbvh.hh"
#include "RNA_types.hh"

#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_bvhutils.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_mesh.hh"
#include "FN_field_evaluation.hh"
#include "GEO_armature_constraints.hh"
#include "GEO_rig_surface.hh"
#include "NOD_geo_bundle.hh"
#include "NOD_geometry_nodes_list.hh"
#include "NOD_socket_items_blend.hh"
#include "NOD_socket_items_ops.hh"
#include "NOD_socket_items_ui.hh"
#include "UI_interface_layout.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_rig_control {

namespace ac = geometry::armature_constraints;

static float3 head(const float4x4 &m) { return m.location(); }
static float3 tail(const float4x4 &m) {
  return m.location() + float3(m.y_axis());
}

static float3 direction(const float3 v, const float3 fallback) {
  const float length = math::length(v);
  return length > 1e-7f && std::isfinite(length) ? v / length : fallback;
}

static math::Quaternion between(const float3 a, const float3 b) {
  math::Quaternion q = math::Quaternion::identity();
  rotation_between_vecs_to_quat(q, direction(a, float3(0, 1, 0)),
                                direction(b, float3(0, 1, 0)));
  return q;
}

static math::Quaternion orientation(const float4x4 &m) {
  return math::to_quaternion(math::normalize(float3x3(m)));
}

static float4x4 aim(const float4x4 &original, const float3 h, const float3 t) {
  float4x4 result =
      math::from_rotation<float4x4>(between(float3(original.y_axis()), t - h)) *
      original;
  result.location() = h;
  const float old_length = bke::bone_length_from_transform(original);
  const float length = math::distance(h, t);
  if (old_length > 1e-7f) {
    const float ratio = length / old_length;
    result.x_axis() = float3(result.x_axis()) * ratio;
    result.z_axis() = float3(result.z_axis()) * ratio;
  }
  result.y_axis() = t - h;
  return result;
}

static void set_pose(bke::ArmatureGeometry &rig, const int index,
                     const float4x4 &transform, const float strength,
                     const bool propagate) {
  const float4x4 old = rig.world_transforms()[index];
  const float4x4 result = ac::blend_transforms(old, transform, strength);
  rig.world_transforms_for_write()[index] = result;
  if (propagate) {
    bool valid;
    const auto inv = math::invert(old, valid);
    if (valid) {
      rig.propagate_world_delta_to_children(index, result * inv);
    }
  }
}

static void armature_io(NodeDeclarationBuilder &b) {
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  const auto &arm = b.add_input<decl::Geometry>("Armature"_ustr)
                        .supported_type(bke::GeometryComponent::Type::Armature)
                        .description("Armature with the input pose");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all({arm.index()})
      .align_with_previous()
      .description("Armature containing the resulting pose");
}

static const EnumPropertyItem input_source_items[] = {
    {0, "ITEMS", 0, N_("Items"), N_("Manually add and configure items on the node")},
    {1, "LISTS", 0, N_("Lists"), N_("Provide inputs procedurally via lists")},
    {0, nullptr, 0, nullptr, nullptr},
};

static bool is_list_source_mode(const bNode *node) {
  if (!node) {
    return false;
  }
  const bNodeSocket *sock = node->input_by_identifier("Input Mode"_ustr);
  if (sock && sock->type == SOCK_MENU && !sock->is_logically_linked() && sock->default_value) {
    return sock->default_value_typed<bNodeSocketValueMenu>()->value == 1;
  }
  return false;
}

static void influence_input(NodeDeclarationBuilder &b) {
  b.add_input<decl::Float>("Influence"_ustr)
      .default_value(1.0f)
      .min(0)
      .max(1)
      .subtype(PROP_FACTOR)
      .description("Blend weight of this operation");
}

template <class T>
static Vector<T> read_list(GeoNodeExecParams &params,
                           const StringRef identifier) {
  const GListPtr list = params.extract_input<GListPtr>(UString(identifier));
  if (!list || !list->cpp_type().is<T>()) {
    return {};
  }
  const VArraySpan<T> values(list->typed<T>().varray());
  return Vector<T>(Span<T>(values));
}

struct EffectorItems : CombineBundleItemsAccessor {
  static constexpr StringRefNull node_idname = "GeometryNodeBoneFullBodyIK";
  static constexpr StringRefNull panel_name = N_("Effector Items");
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_rig_effector_add";
    static constexpr StringRefNull remove_item = "NODE_OT_rig_effector_remove";
    static constexpr StringRefNull move_item = "NODE_OT_rig_effector_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_rig_effector_items";
  };
};

struct MappingItems : CombineBundleItemsAccessor {
  static constexpr StringRefNull node_idname = "GeometryNodeRetargetArmature";
  static constexpr StringRefNull panel_name = N_("Mapping Items");
  static constexpr const char *panel_description =
      "Manual bone name mappings between source and target armatures";
  static constexpr const char *item_description =
      "Individual source-to-target bone mapping entry";
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_rig_mapping_add";
    static constexpr StringRefNull remove_item = "NODE_OT_rig_mapping_remove";
    static constexpr StringRefNull move_item = "NODE_OT_rig_mapping_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_rig_mapping_items";
  };
};

struct FootItems : CombineBundleItemsAccessor {
  static constexpr StringRefNull node_idname = "GeometryNodeFootGrounding";
  static constexpr StringRefNull panel_name = N_("Foot Items");
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_rig_foot_add";
    static constexpr StringRefNull remove_item = "NODE_OT_rig_foot_remove";
    static constexpr StringRefNull move_item = "NODE_OT_rig_foot_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_rig_foot_items";
  };
};

struct PoseItems : CombineBundleItemsAccessor {
  static constexpr StringRefNull node_idname = "GeometryNodeRBFPoseDriver";
  static constexpr StringRefNull panel_name = N_("Pose Samples");
  static constexpr const char *panel_description =
      "Reference pose samples for radial basis function interpolation";
  static constexpr const char *item_description =
      "Individual reference pose sample and associated output values";
  struct operator_idnames {
    static constexpr StringRefNull add_item = "NODE_OT_rig_pose_add";
    static constexpr StringRefNull remove_item = "NODE_OT_rig_pose_remove";
    static constexpr StringRefNull move_item = "NODE_OT_rig_pose_move";
  };
  struct ui_idnames {
    static constexpr StringRefNull list = "DATA_UL_rig_pose_items";
  };
};

template <typename Kind> struct RigItems : Kind {
  static constexpr bool has_type = false;
  struct rna_names {
    static constexpr StringRefNull items = "rig_items";
    static constexpr StringRefNull active_index = "rig_active_index";
  };
  static void init_with_name(bNode &node, NodeCombineBundleItem &item,
                             const char *name) {
    CombineBundleItemsAccessor::init_with_socket_type_and_name(
        node, item, SOCK_STRING, name);
  }
};

static Span<NodeCombineBundleItem> rig_items(const bNode &node) {
  if (!node.storage) {
    return {};
  }
  const auto &storage = *static_cast<const NodeCombineBundle *>(node.storage);
  return {storage.items, storage.items_num};
}

static UString item_socket(const NodeCombineBundleItem &item,
                           const StringRef field) {
  return UString("Rig_" + std::to_string(item.identifier) + "_" + field);
}

template <typename Kind, typename Fn>
static void declare_items(NodeDeclarationBuilder &b, Fn fn) {
  using Accessor = RigItems<Kind>;
  const bNode *node = b.node_or_null();
  if (!node) {
    return;
  }
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  auto &items = b.add_panel(UString(Kind::panel_name), 1000)
                    .description(Kind::panel_description);
  for (const NodeCombineBundleItem &item : rig_items(*node)) {
    auto &panel = items.add_panel(UString(item.name), item.identifier + 1001)
                      .description(Kind::item_description);
    fn(panel, item);
  }
  items.add_layout([](ui::Layout &layout, bContext *, PointerRNA *node_ptr) {
    auto *node = static_cast<bNode *>(node_ptr->data);
    PointerRNA op = layout.op(Accessor::operator_idnames::add_item,
                              IFACE_("Add Item"), ICON_ADD);
    RNA_int_set(&op, "node_identifier", node->identifier);
    RNA_boolean_set(&op, "show_dialog", true);
    RNA_boolean_set(&op, "init_from_active", false);
  });
}

template <typename Kind> static void setup_items(bke::bNodeType &type) {
  using Accessor = RigItems<Kind>;
  type.initfunc = [](bNodeTree *, bNode *node) {
    node->storage = MEM_new<NodeCombineBundle>(__func__);
  };
  type.draw_buttons_ex = [](ui::Layout &layout, bContext *C,
                            PointerRNA *node_ptr) {
    auto &tree = *reinterpret_cast<bNodeTree *>(node_ptr->owner_id);
    auto &node = *static_cast<bNode *>(node_ptr->data);
    socket_items::ui::draw_items_list_with_operators<Accessor>(C, &layout, tree,
                                                               node);
  };
  type.register_operators = socket_items::ops::make_common_operators<Accessor>;
  type.blend_write_storage_content = [](const bNodeTree &, const bNode &node,
                                        BlendWriter &writer) {
    socket_items::blend_write<Accessor>(&writer, node);
  };
  type.blend_data_read_storage_content = [](bNodeTree &, bNode &node,
                                            BlendDataReader &reader) {
    socket_items::blend_read_data<Accessor>(&reader, node);
  };
  bke::node_type_storage(
      type, "NodeCombineBundle",
      [](bNode *node) {
        socket_items::destruct_array<Accessor>(*node);
        MEM_delete(static_cast<NodeCombineBundle *>(node->storage));
      },
      [](bNodeTree *, bNode *dst, const bNode *src) {
        dst->storage = MEM_new<NodeCombineBundle>(
            __func__, dna::shallow_copy(*static_cast<const NodeCombineBundle *>(
                          src->storage)));
        socket_items::copy_array<Accessor>(*src, *dst);
      });
}

static float optional_weight(const Span<float> weights, const int i,
                             const float fallback) {
  return i < weights.size() ? std::clamp(weights[i], 0.0f, 1.0f) : fallback;
}

static void field_selection(NodeDeclarationBuilder &b) {
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Bones affected by this operation");
}

namespace two_bone {
struct Settings {
  float3 target;
  float3 pole;
  float3 pin;
  math::Quaternion rotation = math::Quaternion::identity();
  float pole_angle = 0.0f;
  float soft = 0.0f;
  float max_stretch = 1.5f;
  float influence = 1.0f;
  bool use_pole = false;
  bool auto_stretch = false;
  bool pin_mid = false;
  bool match_rotation = false;
  bool propagate = true;
};

static bool solve(bke::ArmatureGeometry &rig, const int tip,
                  const Settings &p) {
  if (tip < 0 || tip >= rig.bones_num()) {
    return false;
  }
  const int root = rig.parent_indices()[tip];
  if (root < 0 || root >= rig.bones_num() || root == tip) {
    return false;
  }
  const float4x4 root_before = rig.world_transforms()[root],
                 tip_before = rig.world_transforms()[tip];
  const float3 origin = head(root_before);
  float a = bke::bone_length_from_transform(root_before);
  float b = bke::bone_length_from_transform(tip_before);
  if (std::min(a, b) < 1e-6f || !std::isfinite(a + b)) {
    return false;
  }
  const float3 ray = p.target - origin;
  const float distance = math::length(ray);
  const float3 axis =
      direction(ray, direction(tail(root_before) - origin, float3(0, 1, 0)));
  const float reach = a + b;
  const float soft = std::clamp(p.soft, 0.0f, reach);
  float effective = distance;
  if (soft > 1e-6f && distance > reach - soft) {
    effective =
        reach - soft - soft * std::expm1(-(distance - (reach - soft)) / soft);
  }
  if (p.auto_stretch) {
    const float scaling = std::clamp(distance / std::max(effective, 1e-6f),
                                     1.0f, std::max(1.0f, p.max_stretch));
    a *= scaling;
    b *= scaling;
    effective *= scaling;
  }
  const float d =
      std::clamp(effective, std::min(a + b, std::abs(a - b) + 1e-6f), a + b);
  const float projection = (a * a + d * d - b * b) / (2.0f * d);
  float3 bend = (p.use_pole ? p.pole : head(tip_before)) - origin;
  bend -= axis * math::dot(axis, bend);
  float3 hint = std::abs(axis.z) < 0.9f ? float3(0, 0, 1) : float3(1, 0, 0);
  hint -= axis * math::dot(hint, axis);
  bend = direction(bend, direction(hint, float3(0, 1, 0)));
  if (p.pole_angle != 0.0f) {
    bend = math::transform_point(math::Quaternion::expmap(axis * p.pole_angle),
                                 bend);
  }
  const float3 mid =
      p.pin_mid
          ? p.pin
          : origin + axis * projection +
                bend *
                    std::sqrt(std::max(0.0f, a * a - projection * projection));
  float3 end = origin + axis * d;
  if (p.pin_mid && !p.auto_stretch) {
    end = mid + direction(p.target - mid, axis) * b;
  }
  const float4x4 upper = aim(root_before, origin, mid);
  float4x4 lower = aim(tip_before, mid, end);
  if (p.match_rotation) {
    /* Preserve the solved joint locations. Match the free twist about the
     * solved bone axis. */
    const auto q = orientation(lower);
    const auto diff = math::conjugate(q) * p.rotation;
    const auto twist = math::normalize(math::Quaternion(diff.w, 0, diff.y, 0));
    const float3 position = head(lower);
    lower = lower * math::from_rotation<float4x4>(twist);
    lower.location() = position;
  }
  set_pose(rig, root, upper, p.influence, p.propagate);
  /* The lower bone's previous frame may already have moved with its parent.
   * Blend from the original pose exactly once, then propagate the correction
   * from the current lower pose. */
  const auto desired = ac::blend_transforms(tip_before, lower, p.influence);
  set_pose(rig, tip, desired, 1.0f, p.propagate);
  return true;
}

static void declare(NodeDeclarationBuilder &b) {
  armature_io(b);
  b.add_input<decl::String>("Tip Bone"_ustr)
      .description("Name of the second bone in the chain");
  b.add_input<decl::Vector>("Target Position"_ustr)
      .description("Desired tail position in armature space");
  b.add_input<decl::Bool>("Use Pole Target"_ustr)
      .default_value(false)
      .description("Choose the bend plane with a pole position");
  b.add_input<decl::Vector>("Pole Target"_ustr)
      .default_value(float3(0, 0, 1))
      .description("Point selecting the bend plane");
  b.add_input<decl::Float>("Pole Angle"_ustr)
      .subtype(PROP_ANGLE)
      .description("Rotate the bend plane about the reach axis");
  b.add_input<decl::Float>("Soft IK Distance"_ustr)
      .min(0)
      .subtype(PROP_DISTANCE)
      .description("Ease into the full extension of the chain");
  b.add_input<decl::Bool>("Auto Stretch"_ustr)
      .description("Lengthen the two bones beyond the soft reach");
  b.add_input<decl::Float>("Max Stretch"_ustr)
      .default_value(1.5f)
      .min(1)
      .description("Maximum ratio of stretched to original length");
  b.add_input<decl::Bool>("Pin Mid Joint"_ustr)
      .description("Drive the elbow or knee position explicitly");
  b.add_input<decl::Vector>("Mid Joint Position"_ustr)
      .description("Explicit elbow or knee position");
  b.add_input<decl::Bool>("Match Target Rotation"_ustr)
      .description(
          "Match the target twist while retaining the solved bone direction");
  b.add_input<decl::Rotation>("Target Rotation"_ustr)
      .description("Rotation supplying the lower-bone twist");
  b.add_input<decl::Bool>("Propagate to Children"_ustr)
      .default_value(true)
      .description("Move downstream bones with the solved chain");
  influence_input(b);
}

static void exec(GeoNodeExecParams p) {
  GeometrySet geo = p.extract_input<GeometrySet>("Armature"_ustr);
  if (auto *rig = geo.get_armature_for_write()) {
    const int tip =
        rig->find_bone_index(p.extract_input<std::string>("Tip Bone"_ustr));
    Settings s;
    s.target = p.extract_input<float3>("Target Position"_ustr);
    s.pole = p.extract_input<float3>("Pole Target"_ustr);
    s.pin = p.extract_input<float3>("Mid Joint Position"_ustr);
    s.rotation = p.extract_input<math::Quaternion>("Target Rotation"_ustr);
    s.pole_angle = p.extract_input<float>("Pole Angle"_ustr);
    s.soft = p.extract_input<float>("Soft IK Distance"_ustr);
    s.max_stretch = p.extract_input<float>("Max Stretch"_ustr);
    s.influence = p.extract_input<float>("Influence"_ustr);
    s.use_pole = p.extract_input<bool>("Use Pole Target"_ustr);
    s.auto_stretch = p.extract_input<bool>("Auto Stretch"_ustr);
    s.pin_mid = p.extract_input<bool>("Pin Mid Joint"_ustr);
    s.match_rotation = p.extract_input<bool>("Match Target Rotation"_ustr);
    s.propagate = p.extract_input<bool>("Propagate to Children"_ustr);
    if (!solve(*rig, tip, s)) {
      p.error_message_add(NodeWarningType::Info,
                          TIP_("The tip must name a bone with a parent"));
    }
  }
  p.set_output("Armature"_ustr, std::move(geo));
}
}  // namespace two_bone

namespace full_body {
static void declare(NodeDeclarationBuilder &b) {
  armature_io(b);
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(16)
      .min(1)
      .max(256)
      .description("Maximum number of forward and backward passes");
  b.add_input<decl::Float>("Tolerance"_ustr)
      .default_value(0.0001f)
      .min(0)
      .description("Stop when all target residuals are below this distance");
  b.add_input<decl::Float>("Stiffness"_ustr)
      .min(0)
      .max(1)
      .evaluated_geometry_field()
      .description("Per-bone preference for its rest direction");
  b.add_input<decl::Float>("Max Angle"_ustr)
      .default_value(float(M_PI))
      .min(0)
      .max(float(M_PI))
      .subtype(PROP_ANGLE)
      .evaluated_geometry_field()
      .description("Per-bone swing cone around the rest direction");
  b.add_input<decl::Bool>("Pin Root"_ustr)
      .description("Keep the chain roots in their original positions");
  b.add_input<decl::Float>("Root Pull Weight"_ustr)
      .default_value(.5f)
      .min(0)
      .max(1)
      .description("Allow unpinned roots to follow the effectors");
  influence_input(b);

  auto &items = b.add_panel(UString(EffectorItems::panel_name), 1000)
                    .description("IK effector targets and weights");
  items.add_input<decl::Menu>("Input Mode"_ustr)
      .static_items(input_source_items)
      .default_value(MenuValue(0))
      .description("Choose between manual effector items or procedural lists");
  items.add_input<decl::String>("Bone Names"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description("Effector bone names. Order matches the target list");
  items.add_input<decl::Matrix>("Target Transforms"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description("Effector targets in armature space");
  items.add_input<decl::Float>("Position Weights"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description(
          "Per-effector position weight. Missing weights default to one");
  items.add_input<decl::Float>("Rotation Weights"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description(
          "Per-effector twist weight. Missing weights default to zero");

  const bNode *node = b.node_or_null();
  if (node) {
    for (const NodeCombineBundleItem &item : rig_items(*node)) {
      auto &panel = items.add_panel(UString(item.name), item.identifier + 1001)
                        .description("Individual IK effector bone and target settings");
      panel
          .template add_input<decl::String>("Bone Name"_ustr,
                                            item_socket(item, "Bone"))
          .usage_by_single_menu(0)
          .description("Bone whose tail follows this effector");
      panel
          .template add_input<decl::Matrix>("Target Transform"_ustr,
                                            item_socket(item, "Target"))
          .usage_by_single_menu(0)
          .description("Effector target in armature space");
      panel
          .template add_input<decl::Float>("Position Weight"_ustr,
                                           item_socket(item, "Position"))
          .default_value(1)
          .min(0)
          .max(1)
          .usage_by_single_menu(0)
          .description("Influence on the effector position");
      panel
          .template add_input<decl::Float>("Rotation Weight"_ustr,
                                           item_socket(item, "Rotation"))
          .min(0)
          .max(1)
          .usage_by_single_menu(0)
          .description("Influence on the effector twist");
    }
    if (!is_list_source_mode(node)) {
      items.add_layout([](ui::Layout &layout, bContext *, PointerRNA *node_ptr) {
        auto *n = static_cast<bNode *>(node_ptr->data);
        if (is_list_source_mode(n)) {
          return;
        }
        PointerRNA op = layout.op(RigItems<EffectorItems>::operator_idnames::add_item,
                                  IFACE_("Add Item"), ICON_ADD);
        RNA_int_set(&op, "node_identifier", n->identifier);
        RNA_boolean_set(&op, "show_dialog", true);
        RNA_boolean_set(&op, "init_from_active", false);
      });
    }
  }
}

static void exec(GeoNodeExecParams p) {
  GeometrySet geo = p.extract_input<GeometrySet>("Armature"_ustr);
  auto *rig = geo.get_armature_for_write();
  const int input_mode = p.extract_input<MenuValue>("Input Mode"_ustr).value;
  Vector<std::string> names;
  Vector<float4x4> targets;
  Vector<float> pw;
  Vector<float> rw;
  if (input_mode == 1) {
    names = read_list<std::string>(p, "Bone Names");
    targets = read_list<float4x4>(p, "Target Transforms");
    pw = read_list<float>(p, "Position Weights");
    rw = read_list<float>(p, "Rotation Weights");
    if (names.size() != targets.size()) {
      p.error_message_add(
          NodeWarningType::Warning,
          TIP_("Effector names and target transforms must have equal lengths"));
      names.clear();
      targets.clear();
    }
    pw.resize(names.size(), 1.0f);
    rw.resize(names.size(), 0.0f);
  }
  else {
    for (const auto &item : rig_items(p.node())) {
      names.append(p.extract_input<std::string>(item_socket(item, "Bone")));
      targets.append(p.extract_input<float4x4>(item_socket(item, "Target")));
      pw.append(p.extract_input<float>(item_socket(item, "Position")));
      rw.append(p.extract_input<float>(item_socket(item, "Rotation")));
    }
  }
  if (!rig || names.is_empty()) {
    p.set_output("Armature"_ustr, std::move(geo));
    return;
  }
  const auto parents = rig->parent_indices();
  const auto order = rig->topological_order();
  const int count = rig->bones_num();
  const Array<float4x4> original(rig->world_transforms());
  Array<float3> joints(count), tips(count), rest_direction(count);
  Array<float3> parent_offset(count, float3(0));
  Array<float> lengths(count), weight(count, 0), direct_weight(count, 0),
      angle_weight(count, 0);
  Array<int> target_slot(count, -1);
  for (int i : order) {
    joints[i] = head(original[i]);
    tips[i] = tail(original[i]);
    lengths[i] = math::distance(joints[i], tips[i]);
    rest_direction[i] =
        direction(float3(rig->rest_transforms()[i].y_axis()), float3(0, 1, 0));
    if (const int parent = parents[i];
        parent >= 0 && parent < count && parent != i) {
      parent_offset[i] = joints[i] - tail(original[parent]);
    }
  }
  const auto joint_offset = [&](const int child, const int parent) {
    return math::transform_point(between(float3(original[parent].y_axis()),
                                         tips[parent] - joints[parent]),
                                 parent_offset[child]);
  };
  for (int i : names.index_range()) {
    const int bone = rig->find_bone_index(names[i]);
    if (bone >= 0) {
      target_slot[bone] = i;
      direct_weight[bone] = optional_weight(pw, i, 1.0f);
      angle_weight[bone] = optional_weight(rw, i, 0.0f);
      weight[bone] = direct_weight[bone];
    }
  }
  for (int r = int(order.size()) - 1; r >= 0; r--) {
    const int i = order[r];
    const int parent = parents[i];
    if (parent >= 0 && parent < count && parent != i) {
      weight[parent] += weight[i];
    }
  }
  const bke::ArmatureFieldContext context(*rig);
  fn::FieldEvaluator eval(context, count);
  eval.add(p.extract_input<Field<float>>("Stiffness"_ustr));
  eval.add(p.extract_input<Field<float>>("Max Angle"_ustr));
  eval.evaluate();
  const auto stiffness = eval.get_evaluated<float>(0),
             angle = eval.get_evaluated<float>(1);
  const int iterations =
      std::clamp(p.extract_input<int>("Iterations"_ustr), 1, 256);
  const float tolerance =
      std::max(0.0f, p.extract_input<float>("Tolerance"_ustr));
  const float pull =
      p.extract_input<bool>("Pin Root"_ustr)
          ? 0.0f
          : std::clamp(p.extract_input<float>("Root Pull Weight"_ustr), 0.0f,
                       1.0f);
  const float strength = p.extract_input<float>("Influence"_ustr);
  Array<float3> sums(count, float3(0));
  Array<float> votes(count, 0.0f);
  for (int it = 0; it < iterations; it++) {
    sums.fill(float3(0));
    votes.fill(0.0f);
    for (int r = int(order.size()) - 1; r >= 0; r--) {
      const int i = order[r];
      if (weight[i] <= 0.0f) {
        continue;
      }
      if (target_slot[i] >= 0 && direct_weight[i] > 0.0f) {
        const float3 target = math::interpolate(
            tips[i], head(targets[target_slot[i]]), direct_weight[i]);
        sums[i] += target * direct_weight[i];
        votes[i] += direct_weight[i];
      }
      if (votes[i] > 0.0f) {
        tips[i] = sums[i] / votes[i];
      }
      joints[i] = tips[i] - direction(tips[i] - joints[i], rest_direction[i]) *
                                lengths[i];
      const int parent = parents[i];
      if (parent >= 0 && parent < count && parent != i) {
        sums[parent] += (joints[i] - joint_offset(i, parent)) * weight[i];
        votes[parent] += weight[i];
      }
    }
    float error = 0.0f;
    for (int i : order) {
      if (weight[i] <= 0.0f) {
        continue;
      }
      const int parent = parents[i];
      if (parent >= 0 && parent < count && parent != i && weight[parent] > 0) {
        joints[i] = tips[parent] + joint_offset(i, parent);
      } else {
        joints[i] = math::interpolate(head(original[i]), joints[i], pull);
      }
      float3 d = direction(tips[i] - joints[i], rest_direction[i]);
      float3 preferred = rest_direction[i];
      if (parent >= 0 && parent < count && parent != i && weight[parent] > 0) {
        preferred = math::transform_point(
            between(rest_direction[parent],
                    direction(tips[parent] - joints[parent],
                              rest_direction[parent])),
            preferred);
      }
      d = direction(
          math::interpolate(d, preferred, std::clamp(stiffness[i], 0.0f, 1.0f)),
          preferred);
      const float radians =
          std::acos(std::clamp(math::dot(d, preferred), -1.0f, 1.0f));
      const float limit = std::clamp(angle[i], 0.0f, float(M_PI));
      if (radians > limit && radians > 1e-7f) {
        const auto turn =
            math::interpolate(math::Quaternion::identity(),
                              between(preferred, d), limit / radians);
        d = math::transform_point(turn, preferred);
      }
      tips[i] = joints[i] + d * lengths[i];
      if (target_slot[i] >= 0 && direct_weight[i] > 0) {
        error = std::max(
            error, direct_weight[i] *
                       math::distance(tips[i], head(targets[target_slot[i]])));
      }
    }
    if (error <= tolerance) {
      break;
    }
  }
  for (int i : order) {
    if (weight[i] > 0.0f || (target_slot[i] >= 0 && angle_weight[i] > 0.0f)) {
      float4x4 transform = weight[i] > 0.0f
                               ? aim(original[i], joints[i], tips[i])
                               : rig->world_transforms()[i];
      if (target_slot[i] >= 0 && angle_weight[i] > 0.0f) {
        const auto q = orientation(transform);
        const auto delta =
            math::conjugate(q) * orientation(targets[target_slot[i]]);
        const auto twist =
            math::normalize(math::Quaternion(delta.w, 0, delta.y, 0));
        transform = transform *
                    math::from_rotation<float4x4>(math::interpolate(
                        math::Quaternion::identity(), twist, angle_weight[i]));
      }
      set_pose(*rig, i, ac::blend_transforms(original[i], transform, strength),
               1.0f, true);
    }
  }
  p.set_output("Armature"_ustr, std::move(geo));
}
}  // namespace full_body

static float4x4 inverse(const float4x4 &m) {
  bool valid;
  const auto inv = math::invert(m, valid);
  return valid ? inv : float4x4::identity();
}

namespace ribbon {
static const EnumPropertyItem modes[] = {
    {0, "CHILD", 0, N_("From Child Bone"),
     N_("Use the first child's posed rotation")},
    {1, "TARGET", 0, N_("From Target Matrix"),
     N_("Use the target transform's rotation and tangent")},
    {2, "MANUAL", 0, N_("Manual Angle"), N_("Twist by the supplied angle")},
    {0, nullptr, 0, nullptr, nullptr}};
static void declare(NodeDeclarationBuilder &b) {
  armature_io(b);
  field_selection(b);
  b.add_input<decl::Int>("Segments"_ustr)
      .default_value(4)
      .min(2)
      .max(32)
      .description("Number of generated bones per selected bone");
  b.add_input<decl::Menu>("Twist Mode"_ustr)
      .static_items(modes)
      .default_value(MenuValue(0))
      .description("Source of the progressive axial twist");
  b.add_input<decl::Matrix>("Target Transform"_ustr)
      .evaluated_geometry_field()
      .usage_by_single_menu(1)
      .description("Target rotation and tangent in armature space");
  b.add_input<decl::Float>("Twist Angle"_ustr)
      .subtype(PROP_ANGLE)
      .evaluated_geometry_field()
      .usage_by_single_menu(2)
      .description("Total twist around the local positive Y axis");
  b.add_input<decl::Float>("Bend Strength"_ustr)
      .min(0)
      .max(2)
      .description("Blend from a straight axis to Hermite bending");
  b.add_input<decl::Float>("Squash and Stretch"_ustr)
      .min(0)
      .max(2)
      .description("Preserve cross-sectional volume as segment length changes");
  b.add_input<decl::Bool>("Preserve Original Bone"_ustr)
      .description("Keep the original control bone above the generated chain");
}
static float3 hermite(const float3 a, const float3 b, const float3 tang_a,
                      const float3 tang_b, const float t) {
  const float t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * a + (-2 * t3 + 3 * t2) * b +
         (t3 - 2 * t2 + t) * tang_a + (t3 - t2) * tang_b;
}
static void exec(GeoNodeExecParams p) {
  GeometrySet geo = p.extract_input<GeometrySet>("Armature"_ustr);
  const auto *src = geo.get_armature();
  if (!src || src->is_empty()) {
    p.set_output("Armature"_ustr, std::move(geo));
    return;
  }
  const int n = src->bones_num();
  const int segments = std::clamp(p.extract_input<int>("Segments"_ustr), 2, 32);
  const int mode = p.extract_input<MenuValue>("Twist Mode"_ustr).value;
  const float bend =
      std::clamp(p.extract_input<float>("Bend Strength"_ustr), 0.0f, 2.0f);
  const float squash =
      std::clamp(p.extract_input<float>("Squash and Stretch"_ustr), 0.0f, 2.0f);
  const bool preserve = p.extract_input<bool>("Preserve Original Bone"_ustr);
  const bke::ArmatureFieldContext context(*src);
  fn::FieldEvaluator eval(context, n);
  eval.set_selection(p.extract_input<Field<bool>>("Selection"_ustr));
  if (mode == 1) {
    eval.add(p.extract_input<Field<float4x4>>("Target Transform"_ustr));
  } else if (mode == 2) {
    eval.add(p.extract_input<Field<float>>("Twist Angle"_ustr));
  }
  eval.evaluate();
  const auto mask = eval.get_evaluated_selection_as_mask();
  if (mask.is_empty()) {
    p.set_output("Armature"_ustr, std::move(geo));
    return;
  }
  const VArray<float4x4> targets =
      mode == 1 ? eval.get_evaluated<float4x4>(0) : VArray<float4x4>{};
  const VArray<float> angles =
      mode == 2 ? eval.get_evaluated<float>(0) : VArray<float>{};
  auto rig = std::make_unique<bke::ArmatureGeometry>(*src);
  rig->resize(n + mask.size() * (preserve ? segments : segments - 1));
  Array<int> last(n), child(n, -1);
  for (int i : IndexRange(n)) {
    last[i] = i;
    const int parent = src->parent_indices()[i];
    if (parent >= 0 && parent < n && child[parent] < 0) {
      child[parent] = i;
    }
  }
  int next = n;
  mask.foreach_index([&](const int i) {
    next += preserve ? segments : segments - 1;
    last[i] = next - 1;
  });
  auto parent = rig->parent_indices_for_write();
  auto rest = rig->rest_transforms_for_write();
  auto world = rig->world_transforms_for_write();
  auto names = rig->names_for_write();
  for (int i : IndexRange(n)) {
    if (parent[i] >= 0 && parent[i] < n) {
      parent[i] = last[parent[i]];
    }
  }

  next = n;
  mask.foreach_index([&](const int i) {
    const float4x4 r = src->rest_transforms()[i],
                   w = src->world_transforms()[i];
    const float3 a = head(w), z = tail(w), tangent = z - a;
    const float bone_len = std::max(1e-6f, math::length(tangent));
    const float rest_len = std::max(1e-6f, bke::bone_length_from_transform(r));
    const float3 chord_dir = direction(tangent, float3(0, 1, 0));
    const math::Quaternion q = orientation(w);
    const float bend_blend = std::clamp(bend, 0.0f, 1.0f);
    const float handle_scale = 1.0f + 0.5f * bend;
    float3 start_tangent = tangent;
    const int src_parent = src->parent_indices()[i];
    if (src_parent >= 0 && src_parent < n && src_parent != i && bend > 0.0f) {
      const float3 parent_dir = direction(
          float3(src->world_transforms()[src_parent].y_axis()), chord_dir);
      start_tangent =
          direction(math::interpolate(chord_dir, parent_dir, bend_blend), chord_dir) *
          (bone_len * handle_scale);
    }
    float3 end_tangent = tangent;
    float twist = 0;
    if (mode == 2) {
      twist = angles[i];
      if (bend > 0.0f && child[i] >= 0) {
        const float3 child_dir = direction(
            float3(src->world_transforms()[child[i]].y_axis()), chord_dir);
        end_tangent =
            direction(math::interpolate(chord_dir, child_dir, bend_blend), chord_dir) *
            (bone_len * handle_scale);
      }
    } else if (mode == 1 || child[i] >= 0) {
      const auto &end =
          mode == 1 ? targets[i] : src->world_transforms()[child[i]];
      const auto d = math::conjugate(q) * orientation(end);
      twist = std::remainder(2.0f * std::atan2(d.y, d.w), float(2 * M_PI));
      const float3 end_dir = direction(float3(end.y_axis()), chord_dir);
      end_tangent =
          direction(math::interpolate(chord_dir, end_dir, bend_blend), chord_dir) *
          (bone_len * handle_scale);
    }
    int previous = preserve ? i : parent[i];
    for (int k = 0; k < segments; k++) {
      const int index = k == 0 && !preserve ? i : next++;
      const float from = float(k) / segments, to = float(k + 1) / segments;
      const float3 h = hermite(a, z, start_tangent, end_tangent, from);
      const float3 t = hermite(a, z, start_tangent, end_tangent, to);
      parent[index] = previous;
      previous = index;
      names[index] = src->names()[i] + "." + std::string(k < 10 ? "00" : "0") +
                     std::to_string(k);
      rest[index] = aim(r, math::interpolate(head(r), tail(r), from),
                        math::interpolate(head(r), tail(r), to));
      const auto roll = math::Quaternion::expmap(
          float3(0, twist * float(k) / (segments - 1), 0));
      const float4x4 aligned = aim(w, h, t);
      const float seg_len = std::max(1e-6f, math::distance(h, t));
      const float rest_seg_len = rest_len / segments;
      const float volume_ratio = std::clamp(std::sqrt(rest_seg_len / seg_len), 0.2f, 5.0f);
      const float ratio = std::max(0.1f, 1.0f + (volume_ratio - 1.0f) * squash);
      const float3 axes(math::length(float3(rest[index].x_axis())) * ratio,
                        seg_len,
                        math::length(float3(rest[index].z_axis())) * ratio);
      world[index] = math::from_loc_rot_scale<float4x4>(h, orientation(aligned) * roll, axes);
    }
  });
  rig->tag_topology_changed();
  geo.replace_armature(rig.release());
  p.set_output("Armature"_ustr, std::move(geo));
}
}  // namespace ribbon

namespace retarget {
static const EnumPropertyItem modes[] = {
    {0, "NAME", 0, N_("By Name"), N_("Match identical bone names")},
    {1, "STRIP", 0, N_("Strip Prefix and Match"),
     N_("Compare names after removing the chosen prefixes")},
    {2, "MAP", 0, N_("Custom Mapping"),
     N_("Use the supplied name mapping before automatic name matching")},
    {0, nullptr, 0, nullptr, nullptr}};
static void declare(NodeDeclarationBuilder &b) {
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  const auto &target =
      b.add_input<decl::Geometry>("Armature"_ustr)
          .supported_type(bke::GeometryComponent::Type::Armature)
          .description("Target armature that receives motion");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all({target.index()})
      .align_with_previous()
      .description("Target armature with transferred pose");
  b.add_input<decl::Geometry>("Source Armature"_ustr)
      .supported_type(bke::GeometryComponent::Type::Armature)
      .description("Armature supplying the animated pose");
  b.add_input<decl::Menu>("Match Mode"_ustr)
      .static_items(modes)
      .default_value(MenuValue(0))
      .description("How source bones are paired with target bones");
  b.add_input<decl::String>("Source Prefix"_ustr)
      .usage_by_single_menu(1)
      .description("Remove this prefix from source names before matching");
  b.add_input<decl::String>("Target Prefix"_ustr)
      .usage_by_single_menu(1)
      .description("Remove this prefix from target names before matching");
  b.add_input<decl::String>("Source Bones"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(2)
      .description("Source names in the custom mapping");
  b.add_input<decl::String>("Target Bones"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(2)
      .description("Corresponding target names in the custom mapping");
  b.add_input<decl::String>("Root Bone"_ustr)
      .description(
          "Target bone receiving root motion. Empty uses hierarchy roots");
  b.add_input<decl::Bool>("Match Root Translation"_ustr)
      .default_value(true)
      .description("Transfer root displacement from the rest pose");
  b.add_input<decl::Float>("Translation Scale"_ustr)
      .default_value(1)
      .description("Additional factor for transferred root motion");
  b.add_input<decl::Bool>("Preserve Rest Lengths"_ustr)
      .default_value(true)
      .description("Keep the target's rest bone lengths");
  influence_input(b);
  declare_items<MappingItems>(b, [](auto &panel, const auto &item) {
    panel
        .template add_input<decl::String>("Source Bone"_ustr,
                                          item_socket(item, "Source"))
        .description("Source bone that supplies motion for this mapping");
    panel
        .template add_input<decl::String>("Target Bone"_ustr,
                                          item_socket(item, "Target"))
        .description("Target bone receiving motion from this mapping");
  });
}
static float4x4 local(const Span<float4x4> transforms, const int parent,
                      const int bone) {
  return parent >= 0 && parent < transforms.size() && parent != bone
             ? inverse(transforms[parent]) * transforms[bone]
             : transforms[bone];
}

static Array<float2> rest_heights(const bke::ArmatureGeometry &rig) {
  const Span<float4x4> rest = rig.rest_transforms();
  const Span<int> parents = rig.parent_indices();
  const Span<int> order = rig.topological_order();
  Array<float2> bounds(rig.bones_num());
  for (const int i : order) {
    const float h = head(rest[i]).z;
    const float t = tail(rest[i]).z;
    bounds[i] = float2(std::min(h, t), std::max(h, t));
  }
  for (int i = int(order.size()) - 1; i >= 0; i--) {
    const int child = order[i];
    const int parent = parents[child];
    if (parent >= 0 && parent < bounds.size() && parent != child) {
      bounds[parent].x = std::min(bounds[parent].x, bounds[child].x);
      bounds[parent].y = std::max(bounds[parent].y, bounds[child].y);
    }
  }
  return bounds;
}
static void exec(GeoNodeExecParams p) {
  auto geo = p.extract_input<GeometrySet>("Armature"_ustr);
  const auto input = p.extract_input<GeometrySet>("Source Armature"_ustr);
  const auto *src = input.get_armature();
  auto *dst = geo.get_armature_for_write();
  if (!src || !dst) {
    p.set_output("Armature"_ustr, std::move(geo));
    return;
  }
  const int mode = p.extract_input<MenuValue>("Match Mode"_ustr).value;
  const auto sp = mode == 1 ? p.extract_input<std::string>("Source Prefix"_ustr)
                            : std::string{};
  const auto dp = mode == 1 ? p.extract_input<std::string>("Target Prefix"_ustr)
                            : std::string{};
  Map<std::string, int> clean;
  if (mode == 1) {
    for (int i : IndexRange(src->bones_num())) {
      std::string name = src->names()[i];
      if (name.starts_with(sp)) {
        name.erase(0, sp.size());
      }
      clean.lookup_or_add(name, i);
    }
  }
  Map<int, int> manual;
  const auto map_bones = [&](const StringRef source, const StringRef target) {
    const int from = src->find_bone_index(source);
    const int to = dst->find_bone_index(target);
    if (from >= 0 && to >= 0) {
      manual.add_overwrite(to, from);
    }
  };
  if (mode == 2) {
    auto s = read_list<std::string>(p, "Source Bones"),
         t = read_list<std::string>(p, "Target Bones");
    if (s.size() != t.size()) {
      p.error_message_add(
          NodeWarningType::Warning,
          TIP_("Source and target mapping lists must have equal lengths"));
    }
    for (int i : IndexRange(std::min(s.size(), t.size()))) {
      map_bones(s[i], t[i]);
    }
  }
  for (const auto &item : rig_items(p.node())) {
    map_bones(p.extract_input<std::string>(item_socket(item, "Source")),
              p.extract_input<std::string>(item_socket(item, "Target")));
  }
  const auto root = p.extract_input<std::string>("Root Bone"_ustr);
  const bool match_translation =
      p.extract_input<bool>("Match Root Translation"_ustr);
  const bool preserve = p.extract_input<bool>("Preserve Rest Lengths"_ustr);
  const float translation_scale =
      p.extract_input<float>("Translation Scale"_ustr);
  const float strength = p.extract_input<float>("Influence"_ustr);
  const auto sr = src->rest_transforms(), sw = src->world_transforms(),
             dr = dst->rest_transforms();
  const Array<float4x4> original(dst->world_transforms());
  const auto sn = src->parent_indices(), dn = dst->parent_indices();
  const Array<float2> source_heights =
      match_translation ? rest_heights(*src) : Array<float2>();
  const Array<float2> target_heights =
      match_translation ? rest_heights(*dst) : Array<float2>();
  auto dw = dst->world_transforms_for_write();
  for (const int i : dst->topological_order()) {
    const int parent = dn[i];
    const std::string &name = dst->names()[i];
    int auto_index;
    if (mode == 1) {
      auto_index = clean.lookup_default(
          name.starts_with(dp) ? name.substr(dp.size()) : name, -1);
    } else {
      auto_index = src->find_bone_index(name);
    }
    const int src_index = manual.lookup_default(i, auto_index);
    float4x4 output = local(original, parent, i);
    if (src_index >= 0) {
      const int parent_src = sn[src_index];
      const auto from_rest = local(sr, parent_src, src_index);
      const auto from_pose = local(sw, parent_src, src_index);
      const auto to_rest = local(dr, parent, i);
      const auto delta =
          math::conjugate(orientation(from_rest)) * orientation(from_pose);
      const auto basis =
          math::conjugate(orientation(dr[i])) * orientation(sr[src_index]);
      const auto rotation =
          orientation(to_rest) * basis * delta * math::conjugate(basis);
      float3 size(math::length(float3(to_rest.x_axis())),
                  math::length(float3(to_rest.y_axis())),
                  math::length(float3(to_rest.z_axis())));
      if (!preserve) {
        size *= std::clamp(
            bke::bone_length_from_transform(sw[src_index]) /
                std::max(1e-6f, bke::bone_length_from_transform(sr[src_index])),
            0.01f, 100.0f);
      }
      float3 location = head(to_rest);
      if (match_translation && (root.empty() ? parent < 0 : name == root)) {
        const float src_height =
            source_heights[src_index].y - source_heights[src_index].x;
        const float dst_height = target_heights[i].y - target_heights[i].x;
        const float ratio =
            src_height > 1e-6f && dst_height > 1e-6f
                ? dst_height / src_height
                : bke::bone_length_from_transform(dr[i]) /
                      std::max(1e-6f,
                               bke::bone_length_from_transform(sr[src_index]));
        float3 delta_position = head(from_pose) - head(from_rest);
        if (parent_src >= 0 && parent_src < sr.size() &&
            parent_src != src_index) {
          delta_position =
              math::transform_direction(sr[parent_src], delta_position);
        }
        if (parent >= 0 && parent < dr.size() && parent != i) {
          delta_position =
              math::transform_direction(inverse(dr[parent]), delta_position);
        }
        location += translation_scale * ratio * delta_position;
      }
      output = ac::blend_transforms(
          output, math::from_loc_rot_scale<float4x4>(location, rotation, size),
          strength);
    }
    dw[i] = parent >= 0 && parent < dw.size() && parent != i
                ? dw[parent] * output
                : output;
  }
  p.set_output("Armature"_ustr, std::move(geo));
}
}  // namespace retarget

namespace grounding {
static void declare(NodeDeclarationBuilder &b) {
  armature_io(b);
  b.add_input<decl::Geometry>("Terrain Mesh"_ustr)
      .supported_type(bke::GeometryComponent::Type::Mesh)
      .description("Terrain mesh in armature space");
  b.add_input<decl::String>("Pelvis Bone"_ustr)
      .description("Bone adjusted to keep the grounded legs in reach");
  b.add_input<decl::Float>("Ray Distance Up"_ustr)
      .default_value(.5f)
      .min(0)
      .description("Start the ray above the foot by this distance");
  b.add_input<decl::Float>("Ray Distance Down"_ustr)
      .default_value(1.0f)
      .min(0)
      .description("Maximum ray distance below the foot");
  b.add_input<decl::Bool>("Align Foot to Normal"_ustr)
      .default_value(true)
      .description("Orient the foot to the terrain normal");
  b.add_input<decl::Float>("Max Slope Angle"_ustr)
      .default_value(float(M_PI_4))
      .min(0)
      .max(float(M_PI_2))
      .subtype(PROP_ANGLE)
      .description("Limit rotation toward steep terrain");
  b.add_input<decl::Float>("Pelvis Adjust Weight"_ustr)
      .default_value(1)
      .min(0)
      .max(1)
      .description("How much pelvis follows the lowest foot");
  b.add_input<decl::Float>("Soft IK Distance"_ustr)
      .default_value(.05f)
      .min(0)
      .description("Soft reach distance of the leg solver");
  influence_input(b);

  auto &items = b.add_panel(UString(FootItems::panel_name), 1000)
                    .description("Foot and toe bones to ground onto the terrain");
  items.add_input<decl::Menu>("Input Mode"_ustr)
      .static_items(input_source_items)
      .default_value(MenuValue(0))
      .description("Choose between manual foot items or procedural lists");
  items.add_input<decl::String>("Foot Bones"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description("Leg tip bone names");
  items.add_input<decl::String>("Toe Bones"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description("Optional toe bone for each foot");
  items.add_input<decl::Float>("Foot Height Offsets"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description("Sole height above the terrain for each foot");
  items.add_input<decl::Float>("Pole Angles"_ustr)
      .structure_type(StructureType::List)
      .usage_by_single_menu(1)
      .description("Per-leg bend-plane adjustment");

  const bNode *node = b.node_or_null();
  if (node) {
    for (const NodeCombineBundleItem &item : rig_items(*node)) {
      auto &panel = items.add_panel(UString(item.name), item.identifier + 1001)
                        .description("Individual foot grounding bone and offset settings");
      panel
          .template add_input<decl::String>("Foot Bone"_ustr,
                                            item_socket(item, "Foot"))
          .usage_by_single_menu(0)
          .description("Foot whose parent chain bends toward the terrain");
      panel
          .template add_input<decl::String>("Toe Bone"_ustr,
                                            item_socket(item, "Toe"))
          .usage_by_single_menu(0)
          .description("Optional separate toe bone to also align to the surface");
      panel
          .template add_input<decl::Float>("Foot Height Offset"_ustr,
                                           item_socket(item, "Offset"))
          .subtype(PROP_DISTANCE)
          .usage_by_single_menu(0)
          .description("Ground clearance of this foot");
      panel
          .template add_input<decl::Float>("Pole Angle"_ustr,
                                           item_socket(item, "Pole"))
          .subtype(PROP_ANGLE)
          .usage_by_single_menu(0)
          .description("Rotate the knee bend plane of this foot");
    }
    if (!is_list_source_mode(node)) {
      items.add_layout([](ui::Layout &layout, bContext *, PointerRNA *node_ptr) {
        auto *n = static_cast<bNode *>(node_ptr->data);
        if (is_list_source_mode(n)) {
          return;
        }
        PointerRNA op = layout.op(RigItems<FootItems>::operator_idnames::add_item,
                                  IFACE_("Add Item"), ICON_ADD);
        RNA_int_set(&op, "node_identifier", n->identifier);
        RNA_boolean_set(&op, "show_dialog", true);
        RNA_boolean_set(&op, "init_from_active", false);
      });
    }
  }
}
static void exec(GeoNodeExecParams p) {
  GeometrySet geo = p.extract_input<GeometrySet>("Armature"_ustr);
  const auto terrain = p.extract_input<GeometrySet>("Terrain Mesh"_ustr);
  auto *rig = geo.get_armature_for_write();
  const auto *mesh = terrain.get_mesh();
  if (!rig || !mesh || mesh->faces_num == 0) {
    p.set_output("Armature"_ustr, std::move(geo));
    return;
  }
  const int input_mode = p.extract_input<MenuValue>("Input Mode"_ustr).value;
  Vector<std::string> feet;
  Vector<std::string> toes;
  Vector<float> offsets;
  Vector<float> angles;
  if (input_mode == 1) {
    feet = read_list<std::string>(p, "Foot Bones");
    toes = read_list<std::string>(p, "Toe Bones");
    offsets = read_list<float>(p, "Foot Height Offsets");
    angles = read_list<float>(p, "Pole Angles");
    toes.resize(feet.size());
    offsets.resize(feet.size(), 0.0f);
    angles.resize(feet.size(), 0.0f);
  }
  else {
    for (const auto &item : rig_items(p.node())) {
      feet.append(p.extract_input<std::string>(item_socket(item, "Foot")));
      toes.append(p.extract_input<std::string>(item_socket(item, "Toe")));
      offsets.append(p.extract_input<float>(item_socket(item, "Offset")));
      angles.append(p.extract_input<float>(item_socket(item, "Pole")));
    }
  }
  const int pelvis =
      rig->find_bone_index(p.extract_input<std::string>("Pelvis Bone"_ustr));
  const float up =
      std::max(0.0f, p.extract_input<float>("Ray Distance Up"_ustr));
  const float down =
      std::max(0.0f, p.extract_input<float>("Ray Distance Down"_ustr));
  const bool align = p.extract_input<bool>("Align Foot to Normal"_ustr);
  const float max_slope = p.extract_input<float>("Max Slope Angle"_ustr);
  const float strength = p.extract_input<float>("Influence"_ustr);
  const float pelvis_adjust =
      p.extract_input<float>("Pelvis Adjust Weight"_ustr);
  const float softness = p.extract_input<float>("Soft IK Distance"_ustr);
  const bke::BVHTreeFromMesh bvh = mesh->bvh_corner_tris();
  if (!bvh.tree) {
    p.set_output("Armature"_ustr, std::move(geo));
    return;
  }
  struct Grounded {
    int shin;
    int foot;
    int toe;
    float3 target;
    float3 normal;
    float angle;
  };
  Vector<Grounded> contacts;
  float lowest = 0;
  for (int i : feet.index_range()) {
    const int foot = rig->find_bone_index(feet[i]);
    if (foot < 0) {
      continue;
    }
    const int toe = i < toes.size() ? rig->find_bone_index(toes[i]) : -1;
    const int parent = rig->parent_indices()[foot];
    const bool has_ankle = parent >= 0 && rig->parent_indices()[parent] >= 0;
    const float3 pos = has_ankle ? head(rig->world_transforms()[foot])
                                 : tail(rig->world_transforms()[foot]);
    BVHTreeRayHit hit{};
    hit.index = -1;
    hit.dist = up + down;
    const float3 start = pos + float3(0, 0, up);
    BLI_bvhtree_ray_cast(bvh.tree, start, float3(0, 0, -1), 0, &hit,
                         bvh.raycast_callback,
                         const_cast<bke::BVHTreeFromMesh *>(&bvh));
    if (hit.index < 0) {
      continue;
    }
    const float3 target =
        float3(hit.co) + float3(0, 0, i < offsets.size() ? offsets[i] : 0.0f);
    float3 no = direction(float3(hit.no), float3(0, 0, 1));
    if (no.z < 0) {
      no = -no;
    }
    lowest = std::min(lowest, target.z - pos.z);
    contacts.append({has_ankle ? parent : foot, has_ankle ? foot : -1, toe,
                     target, no, angles[i]});
  }
  if (pelvis >= 0 && !contacts.is_empty()) {
    auto transform = rig->world_transforms()[pelvis];
    transform.location().z += lowest * pelvis_adjust;
    set_pose(*rig, pelvis, transform, strength, true);
  }
  for (const Grounded &foot : contacts) {
    two_bone::Settings s;
    s.target = foot.target;
    s.soft = softness;
    s.pole_angle = foot.angle;
    s.influence = strength;
    if (two_bone::solve(*rig, foot.shin, s) && align) {
      const float3 z(0, 0, 1);
      const float angle = std::acos(std::clamp(foot.normal.z, -1.0f, 1.0f));
      const auto turn = math::interpolate(
          math::Quaternion::identity(), between(z, foot.normal),
          angle > 1e-6f ? std::clamp(max_slope / angle, 0.0f, 1.0f) : 1.0f);
      const float3 normal = math::transform_point(turn, z);
      const int toe = foot.toe == foot.foot ? -1 : foot.toe;
      for (const int index : {foot.foot, toe}) {
        if (index < 0) {
          continue;
        }
        float4x4 m = rig->world_transforms()[index];
        const float3 forward = m.y_axis();
        const float3 tangent =
            direction(forward - math::dot(forward, normal) * normal,
                      math::transform_point(turn, float3(0, 1, 0)));
        m.x_axis() =
            math::cross(tangent, normal) * math::length(float3(m.x_axis()));
        m.y_axis() = tangent * math::length(forward);
        m.z_axis() = normal * math::length(float3(m.z_axis()));
        set_pose(*rig, index, m, strength, true);
      }
    }
  }
  p.set_output("Armature"_ustr, std::move(geo));
}
}  // namespace grounding

namespace dynamics {
static void declare_common(NodeDeclarationBuilder &b) {
  armature_io(b);
  b.add_input<decl::Geometry>("Target Armature"_ustr)
      .supported_type(bke::GeometryComponent::Type::Armature)
      .description("Optional animated FK pose, matched by name. Supply it "
                   "separately from the simulation state");
  field_selection(b);
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24)
      .min(0)
      .max(1)
      .description("Time step in seconds");
  b.add_input<decl::Float>("Stiffness"_ustr)
      .default_value(18)
      .min(0)
      .evaluated_geometry_field()
      .description("Per-bone restoring acceleration toward the FK pose");
  b.add_input<decl::Float>("Damping"_ustr)
      .default_value(4)
      .min(0)
      .evaluated_geometry_field()
      .description("Per-bone velocity damping in inverse seconds");
  b.add_input<decl::Vector>("Gravity"_ustr)
      .default_value(float3(0, 0, -9.81f))
      .description("Acceleration from gravity in armature space");
  b.add_input<decl::Vector>("Wind"_ustr)
      .description("Additional acceleration in armature space");
  b.add_input<decl::Bool>("Reset"_ustr)
      .description(
          "Clear the stored integration state and start from the FK pose");
  influence_input(b);
}
static void spring_declare(NodeDeclarationBuilder &b) {
  declare_common(b);
  b.add_input<decl::Float>("Angle Limit"_ustr)
      .default_value(float(M_PI))
      .min(0)
      .max(float(M_PI))
      .subtype(PROP_ANGLE)
      .evaluated_geometry_field()
      .description("Maximum angle away from the desired bone axis");
  b.add_input<decl::Float>("Stretchiness"_ustr)
      .min(0)
      .max(1)
      .evaluated_geometry_field()
      .description(
          "Interpolate between fixed length and unconstrained tail distance");
}

static void pbd_declare(NodeDeclarationBuilder &b) {
  declare_common(b);
  b.add_input<decl::Geometry>("Collider Geometry"_ustr)
      .supported_type(bke::GeometryComponent::Type::Mesh)
      .description(
          "Surface mesh for projecting penetrating bones out of the collider");
  b.add_input<decl::Float>("Collision Margin"_ustr)
      .default_value(.035f)
      .min(0)
      .evaluated_geometry_field()
      .description("Desired clearance of the bone from a collider");
  b.add_input<decl::Int>("Substeps"_ustr)
      .default_value(4)
      .min(1)
      .max(32)
      .description(
          "Integration and constraint projection steps per evaluation");
}

static void store(bke::MutableAttributeAccessor &attrs, const StringRef name,
                  const Span<float3> data) {
  auto dst =
      attrs.lookup_or_add_for_write_span<float3>(name, bke::AttrDomain::Bone);
  if (dst) {
    dst.span.copy_from(data);
    dst.finish();
  }
}

static float3 collide(const bke::BVHTreeFromMesh &bvh, const float3 p,
                      const float margin) {
  if (!bvh.tree) {
    return p;
  }
  BVHTreeNearest nearest{};
  nearest.index = -1;
  nearest.dist_sq = std::numeric_limits<float>::max();
  BLI_bvhtree_find_nearest(bvh.tree, p, &nearest, bvh.nearest_callback,
                           const_cast<bke::BVHTreeFromMesh *>(&bvh));
  if (nearest.index < 0) {
    return p;
  }
  const float3 n = direction(float3(nearest.no), float3(0, 0, 1));
  const float distance = math::dot(p - float3(nearest.co), n);
  return distance < margin ? p + (margin - distance) * n : p;
}

static void exec(GeoNodeExecParams p, const bool pbd) {
  auto geo = p.extract_input<GeometrySet>("Armature"_ustr);
  const auto target = p.extract_input<GeometrySet>("Target Armature"_ustr);
  const auto *fk = target.get_armature();
  auto *rig = geo.get_armature_for_write();
  if (!rig) {
    p.set_output("Armature"_ustr, std::move(geo));
    return;
  }
  const bool reset = p.extract_input<bool>("Reset"_ustr);
  const float dt =
      std::clamp(p.extract_input<float>("Delta Time"_ustr), 0.0f, 0.1f);
  const float3 acceleration = p.extract_input<float3>("Gravity"_ustr) +
                              p.extract_input<float3>("Wind"_ustr);
  const float strength = p.extract_input<float>("Influence"_ustr);
  const GeometrySet collider =
      pbd ? p.extract_input<GeometrySet>("Collider Geometry"_ustr)
          : GeometrySet{};
  const Mesh *mesh = collider.get_mesh();
  const bke::BVHTreeFromMesh bvh =
      mesh ? mesh->bvh_corner_tris() : bke::BVHTreeFromMesh{};
  const int substeps =
      pbd ? std::clamp(p.extract_input<int>("Substeps"_ustr), 1, 32)
          : std::max(1, int(std::ceil(dt * 120.0f)));
  const float step = dt / substeps;
  const int n = rig->bones_num();
  const auto pose = Array<float4x4>(rig->world_transforms());
  const auto parents = rig->parent_indices(), order = rig->topological_order();
  const bke::ArmatureFieldContext context(*rig);
  fn::FieldEvaluator eval(context, n);
  eval.add(p.extract_input<Field<bool>>("Selection"_ustr));
  eval.add(p.extract_input<Field<float>>("Stiffness"_ustr));
  eval.add(p.extract_input<Field<float>>("Damping"_ustr));
  eval.add(p.extract_input<Field<float>>(pbd ? "Collision Margin"_ustr
                                             : "Angle Limit"_ustr));
  if (!pbd) {
    eval.add(p.extract_input<Field<float>>("Stretchiness"_ustr));
  }
  eval.evaluate();
  const auto mask = eval.get_evaluated<bool>(0);
  const auto stiffness = eval.get_evaluated<float>(1),
             damping = eval.get_evaluated<float>(2),
             limit = eval.get_evaluated<float>(3);
  const auto stretch = pbd ? VArray<float>{} : eval.get_evaluated<float>(4);
  auto attrs = rig->attributes_for_write();
  const char *pos_name = pbd ? "pbd_prev_pos" : "spring_prev_pos";
  const char *vel_name = pbd ? "pbd_velocity" : "spring_velocity";
  const char *goal_name = pbd ? "pbd_target_pos" : "spring_target_pos";
  const auto prev = attrs.lookup<float3>(pos_name, bke::AttrDomain::Bone);
  const auto velocities = attrs.lookup<float3>(vel_name, bke::AttrDomain::Bone);
  const auto saved_goal =
      attrs.lookup<float3>(goal_name, bke::AttrDomain::Bone);
  Array<float3> points(n), speeds(n, float3(0)), goals(n), heads(n);
  Array<float4x4> target_frames(pose);
  for (int i : order) {
    const int fk_index = fk ? fk->find_bone_index(rig->names()[i]) : -1;
    if (fk_index >= 0) {
      target_frames[i] = fk->world_transforms()[fk_index];
    }
    goals[i] = !fk && !reset && saved_goal ? saved_goal.varray[i]
                                           : tail(target_frames[i]);
    heads[i] = head(target_frames[i]);
    points[i] = !reset && prev ? prev.varray[i] : goals[i];
    if (!reset && velocities) {
      speeds[i] = velocities.varray[i];
    }
  }
  if (!reset && dt > 0) {
    for (int iter = 0; iter < substeps; iter++) {
      for (int i : order) {
        const int parent = parents[i];
        const bool linked = parent >= 0 && parent < n && parent != i &&
                            math::distance_squared(
                                head(rig->rest_transforms()[i]),
                                tail(rig->rest_transforms()[parent])) < 1e-8f;
        const float3 start = linked ? points[parent] : heads[i];
        const float3 shift = start - heads[i];
        const float3 goal = goals[i] + shift;
        if (!mask[i]) {
          points[i] = goal;
          speeds[i] = float3(0);
          continue;
        }
        const float len = bke::bone_length_from_transform(target_frames[i]);
        const float3 axis = direction(goals[i] - heads[i], float3(0, 1, 0));
        const float3 old = points[i];
        speeds[i] =
            (speeds[i] + step * (acceleration +
                                 std::max(0.0f, stiffness[i]) * (goal - old))) *
            std::exp(-step * std::max(0.0f, damping[i]));
        points[i] += step * speeds[i];
        float3 d = direction(points[i] - start, axis);
        if (!pbd) {
          const float radians =
              std::acos(std::clamp(math::dot(axis, d), -1.0f, 1.0f));
          if (radians > limit[i] && radians > 1e-8f) {
            const auto q = math::interpolate(
                math::Quaternion::identity(), between(axis, d),
                std::clamp(limit[i] / radians, 0.0f, 1.0f));
            d = math::transform_point(q, axis);
          }
          const float elastic = std::lerp(len, math::distance(points[i], start),
                                          std::clamp(stretch[i], 0.0f, 1.0f));
          points[i] = start + d * elastic;
        } else {
          const float margin = std::max(0.0f, limit[i]);
          points[i] = start + d * len;
          /* Alternate the fixed-length and non-penetration constraints. Testing
           * intermediate points prevents a contact in the middle of a long bone
           * being missed. */
          for (int pass = 0; pass < 12; pass++) {
            float3 correction(0);
            for (int sample = 1; sample <= 5; sample++) {
              const float f = float(sample) / 5;
              const float3 q = math::interpolate(start, points[i], f);
              const float3 delta = (collide(bvh, q, margin) - q) / f;
              if (math::length_squared(delta) >
                  math::length_squared(correction)) {
                correction = delta;
              }
            }
            if (math::length_squared(correction) < 1e-12f) {
              break;
            }
            d = direction(points[i] + correction - start, d);
            points[i] = start + d * len;
          }
        }
        speeds[i] = (points[i] - old) / step;
      }
    }
  }
  for (int i : order) {
    if (mask[i]) {
      const int parent = parents[i];
      const bool linked =
          parent >= 0 && parent < n && parent != i &&
          math::distance_squared(head(rig->rest_transforms()[i]),
                                 tail(rig->rest_transforms()[parent])) < 1e-8f;
      const float3 start = linked ? points[parent] : heads[i];
      set_pose(*rig, i,
               ac::blend_transforms(
                   pose[i], aim(target_frames[i], start, points[i]), strength),
               1.0f, true);
    }
  }
  store(attrs, pos_name, points);
  store(attrs, vel_name, speeds);
  store(attrs, goal_name, goals);
  p.set_output("Armature"_ustr, std::move(geo));
}
static void spring_exec(GeoNodeExecParams p) { exec(std::move(p), false); }
static void pbd_exec(GeoNodeExecParams p) { exec(std::move(p), true); }
}  // namespace dynamics

namespace mush {
static void declare(NodeDeclarationBuilder &b) {
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  const auto &mesh = b.add_input<decl::Geometry>("Geometry"_ustr)
                         .supported_type(bke::GeometryComponent::Type::Mesh)
                         .description("Deformed mesh");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .propagate_all({mesh.index()})
      .align_with_previous()
      .description("Smoothed deformation carrying rest-space details");
  b.add_input<decl::Geometry>("Rest Geometry"_ustr)
      .supported_type(bke::GeometryComponent::Type::Mesh)
      .description("Before-deformation mesh with exactly matching topology");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field({mesh.index()})
      .description("Points receiving the Delta Mush result");
  b.add_input<decl::Int>("Iterations"_ustr)
      .default_value(10)
      .min(0)
      .max(200)
      .description("Number of Laplacian smoothing passes");
  b.add_input<decl::Float>("Factor"_ustr)
      .default_value(.5f)
      .min(0)
      .max(1)
      .description("Smoothing step size");
  b.add_input<decl::Bool>("Pin Borders"_ustr)
      .default_value(true)
      .description("Keep boundary vertices fixed");
  b.add_input<decl::Float>("Blend"_ustr)
      .default_value(1)
      .min(0)
      .max(1)
      .evaluated_geometry_field({mesh.index()})
      .description(
          "Mix the reconstructed surface with the original deformation");
}
static void exec(GeoNodeExecParams p) {
  auto geo = p.extract_input<GeometrySet>("Geometry"_ustr);
  const auto rest = p.extract_input<GeometrySet>("Rest Geometry"_ustr);
  Mesh *mesh = geo.get_mesh_for_write();
  if (mesh && rest.has_mesh()) {
    const bke::MeshFieldContext context(*mesh, bke::AttrDomain::Point);
    fn::FieldEvaluator eval(context, mesh->verts_num);
    eval.set_selection(p.extract_input<Field<bool>>("Selection"_ustr));
    eval.add(p.extract_input<Field<float>>("Blend"_ustr));
    eval.evaluate();
    if (!geometry::apply_delta_mush(
            *mesh, *rest.get_mesh(), eval.get_evaluated_selection_as_mask(),
            eval.get_evaluated<float>(0),
            p.extract_input<int>("Iterations"_ustr),
            p.extract_input<float>("Factor"_ustr),
            p.extract_input<bool>("Pin Borders"_ustr))) {
      p.error_message_add(
          NodeWarningType::Warning,
          TIP_("Delta Mush requires identical rest and deformed topology"));
    }
  }
  p.set_output("Geometry"_ustr, std::move(geo));
}
}  // namespace mush

namespace rbf {
static const EnumPropertyItem kernels[] = {
    {0, "GAUSSIAN", 0, N_("Gaussian"), N_("Smooth localized falloff")},
    {1, "MULTIQUADRIC", 0, N_("Multiquadric"),
     N_("Smooth global interpolation")},
    {2, "THIN_PLATE", 0, N_("Thin Plate"), N_("Thin plate radial kernel")},
    {3, "LINEAR", 0, N_("Linear"), N_("Linear angular distance kernel")},
    {0, nullptr, 0, nullptr, nullptr}};
static void declare(NodeDeclarationBuilder &b) {
  b.add_input<decl::Rotation>("Driver Rotation"_ustr)
      .description(
          "Current rotation whose angular distance drives the samples");
  b.add_input<decl::Menu>("Kernel"_ustr)
      .static_items(kernels)
      .default_value(MenuValue(0))
      .description("Radial basis function");
  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(1.0f)
      .min(.001f)
      .subtype(PROP_ANGLE)
      .description("Angular width of the radial basis");
  b.add_input<decl::Rotation>("Pose Rotations"_ustr)
      .structure_type(StructureType::List)
      .description("Reference sample rotations");
  b.add_input<decl::Float>("Float Values"_ustr)
      .structure_type(StructureType::List)
      .description("Optional float value for each reference pose");
  b.add_input<decl::Vector>("Vector Values"_ustr)
      .structure_type(StructureType::List)
      .description("Optional vector value for each reference pose");
  b.add_input<decl::Matrix>("Transform Values"_ustr)
      .structure_type(StructureType::List)
      .description("Optional transform for each reference pose");
  b.add_output<decl::Float>("Weights"_ustr)
      .structure_type(StructureType::List)
      .description("Cardinal interpolation weight per input pose");
  b.add_output<decl::Float>("Float"_ustr).description("Weighted sample float");
  b.add_output<decl::Vector>("Vector"_ustr)
      .description("Weighted sample vector");
  b.add_output<decl::Matrix>("Transform"_ustr)
      .description("Weighted location, rotation and axis scales");
  declare_items<PoseItems>(b, [](auto &panel, const auto &item) {
    panel
        .template add_input<decl::Rotation>("Pose Rotation"_ustr,
                                            item_socket(item, "Pose"))
        .description("Reference quaternion for this pose sample");
    panel
        .template add_input<decl::Float>("Float Value"_ustr,
                                         item_socket(item, "Float"))
        .description("Scalar associated with this reference pose");
    panel
        .template add_input<decl::Vector>("Vector Value"_ustr,
                                          item_socket(item, "Vector"))
        .description("Vector associated with this reference pose");
    panel
        .template add_input<decl::Matrix>("Transform Value"_ustr,
                                          item_socket(item, "Transform"))
        .description("Transform associated with this reference pose");
  });
}

static double kernel(const double d, const int mode) {
  switch (mode) {
  case 1:
    return std::sqrt(1 + d * d);
  case 2:
    return d > 1e-14 ? d * d * std::log(d) : 0.0;
  case 3:
    return d;
  default:
    return std::exp(-d * d);
  }
}
static double angle(const math::Quaternion a, const math::Quaternion b) {
  return 2 * std::acos(std::clamp(double(std::abs(math::dot(a, b))), 0.0, 1.0));
}
static bool solve(MutableSpan<double> matrix, MutableSpan<double> rhs) {
  const int n = rhs.size();
  for (int i = 0; i < n; i++) {
    int j = i;
    for (int k = i + 1; k < n; k++) {
      if (std::abs(matrix[k * n + i]) > std::abs(matrix[j * n + i])) {
        j = k;
      }
    }
    if (std::abs(matrix[j * n + i]) < 1e-10) {
      return false;
    }
    if (j != i) {
      for (int k = i; k < n; k++) {
        std::swap(matrix[j * n + k], matrix[i * n + k]);
      }
      std::swap(rhs[j], rhs[i]);
    }
    for (int k = i + 1; k < n; k++) {
      const double f = matrix[k * n + i] / matrix[i * n + i];
      for (int j = i + 1; j < n; j++) {
        matrix[k * n + j] -= f * matrix[i * n + j];
      }
      rhs[k] -= f * rhs[i];
    }
  }
  for (int i = n - 1; i >= 0; i--) {
    for (int j = i + 1; j < n; j++) {
      rhs[i] -= matrix[i * n + j] * rhs[j];
    }
    rhs[i] /= matrix[i * n + i];
  }
  return true;
}
static void exec(GeoNodeExecParams p) {
  const auto rotation = math::normalize(
      p.extract_input<math::Quaternion>("Driver Rotation"_ustr));
  const int mode = p.extract_input<MenuValue>("Kernel"_ustr).value;
  const float radius = std::max(.001f, p.extract_input<float>("Radius"_ustr));
  auto samples = read_list<math::Quaternion>(p, "Pose Rotations");
  auto fs = read_list<float>(p, "Float Values");
  auto vs = read_list<float3>(p, "Vector Values");
  auto ms = read_list<float4x4>(p, "Transform Values");
  if ((!fs.is_empty() && fs.size() != samples.size()) ||
      (!vs.is_empty() && vs.size() != samples.size()) ||
      (!ms.is_empty() && ms.size() != samples.size())) {
    p.error_message_add(
        NodeWarningType::Warning,
        TIP_("Optional value lists must match the number of pose rotations"));
  }
  const auto items = rig_items(p.node());
  if (!items.is_empty()) {
    fs.resize(samples.size(), 0.0f);
    vs.resize(samples.size(), float3(0));
    ms.resize(samples.size(), float4x4::identity());
  }
  for (const auto &item : items) {
    samples.append(
        p.extract_input<math::Quaternion>(item_socket(item, "Pose")));
    fs.append(p.extract_input<float>(item_socket(item, "Float")));
    vs.append(p.extract_input<float3>(item_socket(item, "Vector")));
    ms.append(p.extract_input<float4x4>(item_socket(item, "Transform")));
  }
  const int n = samples.size();
  if (n == 0) {
    p.set_default_remaining_outputs();
    return;
  }
  if (n > 512) {
    p.error_message_add(
        NodeWarningType::Warning,
        TIP_("Pose Driver supports at most 512 reference poses"));
    p.set_default_remaining_outputs();
    return;
  }
  Array<double> system((n + 1) * (n + 1), 1.0), rhs(n + 1, 1.0);
  const int stride = n + 1;
  system.last() = 0.0;
  int exact = -1;
  for (auto &q : samples) {
    q = math::normalize(q);
  }
  for (int i : IndexRange(n)) {
    const double d = angle(rotation, samples[i]);
    if (d < 1e-6 && exact < 0) {
      exact = i;
    }
    rhs[i] = kernel(d / radius, mode);
    for (int j : IndexRange(n)) {
      system[i * stride + j] =
          kernel(i == j ? 0.0 : angle(samples[i], samples[j]) / radius, mode);
    }
    system[i * stride + i] += 1e-8;
  }
  if (exact >= 0) {
    rhs.fill(0.0);
    rhs[exact] = 1.0;
  } else if (!solve(system, rhs)) {
    double sum = 0.0;
    for (int i : IndexRange(n)) {
      const double r = angle(rotation, samples[i]) / radius;
      rhs[i] = std::exp(-r * r);
      sum += rhs[i];
    }
    for (int i : IndexRange(n)) {
      rhs[i] = sum > 0.0 ? rhs[i] / sum : 1.0 / n;
    }
    p.error_message_add(
        NodeWarningType::Info,
        TIP_("Singular pose samples used normalized Gaussian weights"));
  }
  Array<float> weights(n);
  float scalar = 0.0f;
  float3 vec(0), loc(0), scale(0);
  float4 qsum(0);
  const auto reference =
      ms.is_empty() ? math::Quaternion::identity() : orientation(ms.first());
  for (int i : IndexRange(n)) {
    const float w = float(rhs[i]);
    weights[i] = w;
    if (i < fs.size()) {
      scalar += w * fs[i];
    }
    if (i < vs.size()) {
      vec += w * vs[i];
    }
    if (i < ms.size()) {
      const auto q = orientation(ms[i]);
      qsum += float4(q) * (math::dot(q, reference) < 0 ? -w : w);
      loc += w * head(ms[i]);
      scale += w * float3(math::length(float3(ms[i].x_axis())),
                          math::length(float3(ms[i].y_axis())),
                          math::length(float3(ms[i].z_axis())));
    }
  }
  p.set_output("Weights"_ustr, GList::from_container(std::move(weights)));
  p.set_output("Float"_ustr, scalar);
  p.set_output("Vector"_ustr, vec);
  const auto q = math::length_squared(qsum) > 1e-12f
                     ? math::normalize(math::Quaternion(qsum))
                     : reference;
  p.set_output("Transform"_ustr,
               ms.is_empty()
                   ? float4x4::identity()
                   : math::from_loc_rot_scale<float4x4>(loc, q, scale));
}
}  // namespace rbf

static void setup_type(bke::bNodeType &type, const UString id, const char *name,
                       const char *description,
                       void (*declare)(NodeDeclarationBuilder &),
                       void (*exec)(GeoNodeExecParams),
                       void (*items)(bke::bNodeType &) = nullptr) {
  geo_node_type_base(&type, id);
  type.ui_name = name;
  type.ui_description = description;
  type.nclass = NODE_CLASS_GEOMETRY;
  type.declare = declare;
  type.geometry_node_execute = exec;
  if (items) {
    items(type);
  }
  bke::node_register_type(type);
}
static void node_register() {
  static bke::bNodeType analytical, fbik, twist, transfer, terrain, spring, pbd,
      delta, driver;
  setup_type(
      analytical, "GeometryNodeBoneAnalyticalIK"_ustr, "Analytical 2-Bone IK",
      "Solve a two-bone chain analytically with a soft reach and pole control",
      two_bone::declare, two_bone::exec);
  setup_type(fbik, "GeometryNodeBoneFullBodyIK"_ustr, "Full-Body IK",
             "Solve a branching skeleton with multiple weighted targets",
             full_body::declare, full_body::exec, setup_items<EffectorItems>);
  setup_type(
      twist, "GeometryNodeBoneRibbon"_ustr, "Bendy Bone Chain",
      "Subdivide selected bones into a bendy bone chain with progressive twist, Hermite bending, and squash-and-stretch",
      ribbon::declare, ribbon::exec);
  setup_type(
      transfer, "GeometryNodeRetargetArmature"_ustr, "Retarget Armature",
      "Transfer pose motion between armatures with different rest frames",
      retarget::declare, retarget::exec, setup_items<MappingItems>);
  setup_type(terrain, "GeometryNodeFootGrounding"_ustr, "Foot Grounding",
             "Ground multiple feet on a terrain mesh and adjust the pelvis",
             grounding::declare, grounding::exec, setup_items<FootItems>);
  setup_type(spring, "GeometryNodeSpringBone"_ustr, "Spring Bone",
             "Integrate a damped spring state on the bone domain",
             dynamics::spring_declare, dynamics::spring_exec);
  setup_type(pbd, "GeometryNodeBoneChainPBD"_ustr, "Bone Chain PBD Collision",
             "Project dynamic bone chains onto fixed lengths and mesh "
             "collision constraints",
             dynamics::pbd_declare, dynamics::pbd_exec);
  setup_type(delta, "GeometryNodeDeltaMush"_ustr, "Delta Mush",
             "Smooth a deformation while reconstructing surface details from a "
             "rest mesh",
             mush::declare, mush::exec);
  setup_type(driver, "GeometryNodeRBFPoseDriver"_ustr, "RBF Pose Driver",
             "Interpolate pose samples by quaternion angular distance",
             rbf::declare, rbf::exec, setup_items<PoseItems>);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rig_control
