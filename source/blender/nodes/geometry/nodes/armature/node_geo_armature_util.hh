/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup nodes
 *
 * Shared declarations, menu items, and topological evaluation helpers for Armature & Bone
 * Constraint Geometry Nodes.
 */

#include "BLI_array.hh"
#include "BLI_math_matrix.hh"
#include "BLI_set.hh"
#include "BLI_vector.hh"

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_geometry_set.hh"

#include "GEO_armature_constraints.hh"

#include "FN_field.hh"
#include "FN_field_evaluation.hh"

#include "BLT_translation.hh"

#include "RNA_types.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::armature_node_util {

namespace ac = blender::geometry::armature_constraints;

/* -------------------------------------------------------------------- */
/** \name Shared Menu Enum Items
 * \{ */

inline const EnumPropertyItem constraint_space_items[] = {
    {int(ac::ConstraintSpace::World), "WORLD", 0, N_("World"), N_("Armature/Object world space")},
    {int(ac::ConstraintSpace::Local),
     "LOCAL",
     0,
     N_("Local"),
     N_("Local pose space relative to parent and rest pose")},
    {int(ac::ConstraintSpace::LocalWithParent),
     "LOCAL_WITH_PARENT",
     0,
     N_("Local With Parent"),
     N_("Transform relative to parent bone world transform")},
    {int(ac::ConstraintSpace::Custom),
     "CUSTOM",
     0,
     N_("Custom"),
     N_("Relative to a custom space matrix")},
    {0, nullptr, 0, nullptr, nullptr},
};

inline const EnumPropertyItem constraint_axis_items[] = {
    {int(ac::ConstraintAxis::PosX), "POS_X", 0, N_("+X"), N_("Positive X axis")},
    {int(ac::ConstraintAxis::PosY), "POS_Y", 0, N_("+Y"), N_("Positive Y axis")},
    {int(ac::ConstraintAxis::PosZ), "POS_Z", 0, N_("+Z"), N_("Positive Z axis")},
    {int(ac::ConstraintAxis::NegX), "NEG_X", 0, N_("-X"), N_("Negative X axis")},
    {int(ac::ConstraintAxis::NegY), "NEG_Y", 0, N_("-Y"), N_("Negative Y axis")},
    {int(ac::ConstraintAxis::NegZ), "NEG_Z", 0, N_("-Z"), N_("Negative Z axis")},
    {0, nullptr, 0, nullptr, nullptr},
};

inline const EnumPropertyItem constraint_axis3_items[] = {
    {int(ac::ConstraintAxis3::X), "X", 0, N_("X"), N_("X axis")},
    {int(ac::ConstraintAxis3::Y), "Y", 0, N_("Y"), N_("Y axis")},
    {int(ac::ConstraintAxis3::Z), "Z", 0, N_("Z"), N_("Z axis")},
    {0, nullptr, 0, nullptr, nullptr},
};

inline const EnumPropertyItem constraint_euler_order_items[] = {
    {int(ac::ConstraintEulerOrder::XYZ), "XYZ", 0, N_("XYZ"), N_("XYZ Euler rotation order")},
    {int(ac::ConstraintEulerOrder::XZY), "XZY", 0, N_("XZY"), N_("XZY Euler rotation order")},
    {int(ac::ConstraintEulerOrder::YXZ), "YXZ", 0, N_("YXZ"), N_("YXZ Euler rotation order")},
    {int(ac::ConstraintEulerOrder::YZX), "YZX", 0, N_("YZX"), N_("YZX Euler rotation order")},
    {int(ac::ConstraintEulerOrder::ZXY), "ZXY", 0, N_("ZXY"), N_("ZXY Euler rotation order")},
    {int(ac::ConstraintEulerOrder::ZYX), "ZYX", 0, N_("ZYX"), N_("ZYX Euler rotation order")},
    {0, nullptr, 0, nullptr, nullptr},
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Shared Socket Declaration Helpers
 * \{ */

inline void add_constraint_base_sockets(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Armature"_ustr)
      .supported_type(GeometryComponent::Type::Armature)
      .description("Armature geometry whose bones will be constrained");
  b.add_output<decl::Geometry>("Armature"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("Armature geometry with the bone constraint applied");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Boolean selection mask of bones to constrain");
  b.add_input<decl::Float>("Influence"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .evaluated_geometry_field()
      .description("Amount of influence the constraint has on the bone transform");
}

inline void add_constraint_propagate_socket(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Bool>("Propagate to Children"_ustr)
      .default_value(true)
      .description("Propagate world transform delta to child bones");
}

inline void add_owner_space_sockets(NodeDeclarationBuilder &b,
                                    const ac::ConstraintSpace default_space =
                                        ac::ConstraintSpace::World)
{
  b.add_input<decl::Menu>("Owner Space"_ustr)
      .static_items(constraint_space_items)
      .default_value(MenuValue(int(default_space)))
      .description("Coordinate space in which the constrained bone transform is evaluated");
  b.add_input<decl::Matrix>("Owner Custom Space"_ustr)
      .evaluated_geometry_field()
      .description("Custom space transform matrix used when Owner Space is set to Custom");
}

inline void add_target_space_sockets(NodeDeclarationBuilder &b,
                                     const ac::ConstraintSpace default_space =
                                         ac::ConstraintSpace::World)
{
  b.add_input<decl::Menu>("Target Space"_ustr)
      .static_items(constraint_space_items)
      .default_value(MenuValue(int(default_space)))
      .description("Coordinate space in which the target transform is evaluated");
  b.add_input<decl::Matrix>("Target Custom Space"_ustr)
      .evaluated_geometry_field()
      .description("Custom space transform matrix used when Target Space is set to Custom");
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Shared Evaluation Helpers
 * \{ */

inline float4x4 safe_invert(const float4x4 &m)
{
  bool ok = false;
  const float4x4 inv = math::invert(m, ok);
  return ok ? inv : float4x4::identity();
}

inline ac::BoneEvalContext build_bone_eval_context(const bke::ArmatureGeometry &armature,
                                                   const int bone_index,
                                                   const float4x4 &custom_space =
                                                       float4x4::identity())
{
  const Span<int> parents = armature.parent_indices();
  const Span<float4x4> worlds = armature.world_transforms();
  const Span<float4x4> rests = armature.rest_transforms();

  ac::BoneEvalContext ctx;
  ctx.owner_world = worlds[bone_index];
  ctx.owner_rest = rests[bone_index];
  ctx.custom_space = custom_space;

  const int parent_idx = parents[bone_index];
  if (parent_idx >= 0 && parent_idx < armature.bones_num() && parent_idx != bone_index) {
    ctx.has_parent = true;
    ctx.parent_world = worlds[parent_idx];
    ctx.parent_rest = rests[parent_idx];
  }
  return ctx;
}

inline ac::TargetEvalContext build_target_eval_context(const float4x4 &target_world,
                                                       const float4x4 &custom_space =
                                                           float4x4::identity())
{
  ac::TargetEvalContext ctx;
  ctx.target_world = target_world;
  ctx.target_rest = float4x4::identity();
  ctx.custom_space = custom_space;
  ctx.has_parent = false;
  return ctx;
}

/**
 * Evaluate a per-bone constraint across `armature` in topological order.
 * `eval_fn` has signature `float4x4(int bone_index, const ac::BoneEvalContext &owner, float inf)`.
 */
template<typename EvalFn>
inline void apply_per_bone_constraint(bke::ArmatureGeometry &armature,
                                      const Field<bool> &selection_field,
                                      const Field<float> &influence_field,
                                      const Field<float4x4> *owner_custom_space_field,
                                      const bool propagate_to_children,
                                      EvalFn &&eval_fn)
{
  const int bones_num = armature.bones_num();
  if (bones_num == 0) {
    return;
  }

  Array<bool> selection(bones_num);
  Array<float> influence(bones_num);
  Array<float4x4> custom_spaces;

  {
    const bke::ArmatureFieldContext context(armature);
    fn::FieldEvaluator evaluator(context, bones_num);
    evaluator.add_with_destination(selection_field, selection.as_mutable_span());
    evaluator.add_with_destination(influence_field, influence.as_mutable_span());
    if (owner_custom_space_field != nullptr) {
      custom_spaces.reinitialize(bones_num);
      evaluator.add_with_destination(*owner_custom_space_field, custom_spaces.as_mutable_span());
    }
    evaluator.evaluate();
  }

  const Span<int> topo = armature.topological_order();
  for (const int bone_i : topo) {
    if (!selection[bone_i] || influence[bone_i] <= 0.0f) {
      continue;
    }
    const float4x4 custom_space = custom_spaces.is_empty() ? float4x4::identity() :
                                                             custom_spaces[bone_i];
    const ac::BoneEvalContext owner = build_bone_eval_context(armature, bone_i, custom_space);
    const float4x4 old_world = owner.owner_world;
    const float4x4 new_world = eval_fn(bone_i, owner, influence[bone_i]);

    armature.world_transforms_for_write()[bone_i] = new_world;
    if (propagate_to_children) {
      const float4x4 delta = new_world * safe_invert(old_world);
      armature.propagate_world_delta_to_children(bone_i, delta);
    }
  }
}

/**
 * Collect bone chain ordered from root-most bone [0] to `tip_bone_index` [N-1].
 */
inline Vector<int> collect_bone_chain(const bke::ArmatureGeometry &armature,
                                      const int tip_bone_index,
                                      const int chain_length)
{
  Vector<int> rev_chain;
  const int bones_num = armature.bones_num();
  if (tip_bone_index < 0 || tip_bone_index >= bones_num) {
    return rev_chain;
  }
  const Span<int> parents = armature.parent_indices();
  Set<int> visited;

  int curr = tip_bone_index;
  while (curr >= 0 && curr < bones_num && !visited.contains(curr)) {
    visited.add(curr);
    rev_chain.append(curr);
    if (chain_length > 0 && int(rev_chain.size()) >= chain_length) {
      break;
    }
    curr = parents[curr];
  }

  std::reverse(rev_chain.begin(), rev_chain.end());
  return rev_chain;
}

/**
 * Apply solved chain world transforms back to `armature`, propagating deltas to any children
 * branching off the chain (without double-transforming bones inside the chain).
 */
inline void apply_solved_chain_to_armature(bke::ArmatureGeometry &armature,
                                           const Span<int> chain,
                                           const Span<float4x4> old_chain_world,
                                           const Span<float4x4> new_chain_world,
                                           const bool propagate_to_children)
{
  const int n = int(chain.size());
  MutableSpan<float4x4> worlds = armature.world_transforms_for_write();
  for (int i = 0; i < n; i++) {
    worlds[chain[i]] = new_chain_world[i];
  }

  if (!propagate_to_children) {
    return;
  }

  Set<int> chain_set;
  for (const int idx : chain) {
    chain_set.add(idx);
  }

  for (int i = 0; i < n; i++) {
    const int bone_idx = chain[i];
    const float4x4 delta = new_chain_world[i] * safe_invert(old_chain_world[i]);
    const Span<int> direct_children = armature.children_of(bone_idx);
    for (const int child_idx : direct_children) {
      if (chain_set.contains(child_idx)) {
        continue;
      }
      /* Apply delta to child and all its descendants. */
      armature.world_transforms_for_write()[child_idx] =
          delta * armature.world_transforms()[child_idx];
      armature.propagate_world_delta_to_children(child_idx, delta);
    }
  }
}

/** \} */

}  // namespace blender::nodes::armature_node_util
