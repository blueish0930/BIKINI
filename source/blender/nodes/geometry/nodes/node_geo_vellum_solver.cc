/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <fmt/format.h>

#include "BKE_attribute.hh"
#include "BKE_curves.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_main.hh"
#include "BKE_mesh.hh"
#include "BKE_node_runtime.hh"
#include "BKE_pointcloud.hh"
#include "BLI_path_utils.hh"
#include "BLI_string.hh"
#include "BLT_translation.hh"

#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "FN_field_evaluation.hh"

#include "NOD_socket_usage_inference.hh"

#include "RNA_enum_types.hh"

#include "node_geo_multi_physics_world.hh"
#include "node_geo_solver_stepping.hh"
#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_solver_cc {

static const EnumPropertyItem engine_items[] = {
    {int(geometry::DeformableEngineMode::VBD_XPBD),
     "AVBD",
     0,
     N_("AVBD (Real-Time GPU)"),
     N_("Real-time Vertex-Block Descent (3x3 local Newton-Hessian FEM) on CUDA GPU with compact "
        "PT+EE self-collision and Layer Shock (60-200+ FPS)")},
    {int(geometry::DeformableEngineMode::XPBD_VELLUM),
     "XPBD",
     0,
     N_("XPBD (Houdini Vellum)"),
     N_("Houdini 22-faithful GPU CUDA Graph XPBD solver (BDF2 + colored GS + Jacobi smoothing + "
        "compact PT+EE self-collision)")},
    {int(geometry::DeformableEngineMode::NEDO),
     "NEDO",
     0,
     N_("NeDO (Neural GPU)"),
     N_("Neural Deformable Optimizer (pretrained GNN + analytical Neo-Hookean FEM + "
        "Divide-and-Truncate collision) on CUDA GPU or CPU")},
};

static const EnumPropertyItem integration_items[] = {
    {1,
     "BDF2",
     0,
     N_("Second Order (BDF2)"),
     N_("Houdini Vellum 2nd-order BDF2 integration with automatic 1st-order collision fallback")},
    {0,
     "BDF1",
     0,
     N_("First Order (BDF1)"),
     N_("Classic 1st-order Symplectic/BDF1 integration")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(vellum_bundles::vellum_world_bundle_type())
      .description(
          "Vellum World bundle carrying configured bodies, constraints, colliders, forces, and "
          "persistent simulation state");
  b.add_output<decl::Bundle>("World"_ustr)
      .bundle_type(vellum_bundles::vellum_world_bundle_type())
      .pass_through_input_index(0)
      .align_with_previous()
      .description("Updated Vellum World bundle containing advanced simulation state");

  b.add_input<decl::Bundle>("Effectors"_ustr)
      .multi_input()
      .description(
          "Optional per-frame effectors evaluated inside the Simulation Zone (Physics Force, "
          "Physics Collider, Physics Property, Physics Custom Effector, animated Vellum "
          "Constraints, or live VellumBody spawners)");

  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE)
      .description("Simulation time step duration, typically connected from Simulation Input");

  b.add_input<decl::Float>("Time Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Multiplier applied to Delta Time to speed up or slow down simulation");

  {
    auto &solver = b.add_panel("Solver"_ustr)
                       .default_closed(true)
                       .description(
                           "Solver algorithm (Real-Time GPU AVBD, Houdini XPBD, or Neural NeDO), "
                           "substeps, iterations, and damping");
    solver.add_input<decl::Menu>("Engine"_ustr)
        .static_items(engine_items)
        .default_value(MenuValue(geometry::DeformableEngineMode::XPBD_VELLUM))
        .optional_label()
        .description("Solver engine: Real-Time AVBD, Houdini 22-faithful XPBD, "
                     "or Neural NeDO");
    solver.add_input<decl::Int>("Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(64)
        .description(
            "Number of physics substeps per frame (default: 1 for real-time GPU; raise to 2-4 "
            "for high-speed impacts or complex multi-layer stacking)");
    solver.add_input<decl::Int>("Constraint Iterations"_ustr)
        .default_value(60)
        .min(1)
        .max(500)
        .usage_by_menu(
            "Engine"_ustr,
            Array<int>{int(geometry::DeformableEngineMode::XPBD_VELLUM),
                       int(geometry::DeformableEngineMode::VBD_XPBD)})
        .description("Solver iterations per substep (60 default for real-time "
                     "CUDA Graph XPBD; 12-20 "
                     "recommended for AVBD)");
    solver.add_input<decl::Bool>("Enforce Minimum Rate"_ustr)
        .default_value(false)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description("Raise the base substep count to reach NeDO Minimum Rate. "
                     "When off, use Substeps as the base count");
    solver.add_input<decl::Int>("NeDO Minimum Rate"_ustr)
        .default_value(300)
        .min(0)
        .max(1000)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description("Minimum physics steps per simulated second when Enforce "
                     "Minimum Rate is enabled. Zero disables the lower bound");
    solver.add_input<decl::Float>("NeDO Contact Stiffness"_ustr)
        .default_value(1000.0f)
        .min(0.0f)
        .max(FLT_MAX)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description("Stiffness of the cubic contact potential for surfaces "
                     "and colliders. Zero disables the penalty force while "
                     "keeping geometric projections");
    solver.add_input<decl::Bool>("Stabilize Updates"_ustr)
        .default_value(true)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description("Limit neural steps by mass and stiffness. CUDA "
                     "distributes cloth tension and resolves contact "
                     "thickness. For elements without cloth stabilization it "
                     "can add steps based on acceleration and contact size");
    solver.add_input<decl::Int>("NeDO Iterations"_ustr)
        .default_value(8)
        .min(1)
        .max(64)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description("Maximum neural updates per base substep. Stabilized CUDA "
                     "cloth with DAT stops early when all vertex updates "
                     "converge. More iterations can improve contact at a higher "
                     "cost");
    solver.add_input<decl::Bool>("Divide & Truncate (DAT)"_ustr)
        .default_value(true)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description(
            "With Self Collision enabled, limit vertex-face and edge-edge "
            "motion using separating planes before accepting each update");
    solver.add_input<decl::Float>("DAT Query Radius"_ustr)
        .default_value(0.02f)
        .min(0.004f)
        .max(0.2f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description("Distance used to find potential self-contacts and bound "
                     "the motion between collision searches. The search "
                     "expands to cover material thickness");
    solver.add_input<decl::String>("Weights Path"_ustr)
        .default_value("")
        .subtype(PROP_FILEPATH)
        .path_filter("*.bin")
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::NEDO))
        .description(
            "NeDO binary weights file. Leave empty for the bundled checkpoint. "
            "An invalid custom path stops the step and reports a warning");
    solver.add_input<decl::Int>("Smoothing Iterations"_ustr)
        .default_value(6)
        .min(0)
        .max(200)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM))
        .description(
            "Post-constraint Jacobi averaging iterations removing stretch artifacts in XPBD mode");
    solver.add_input<decl::Menu>("Integration"_ustr)
        .static_items(integration_items)
        .default_value(MenuValue(1))
        .optional_label()
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM))
        .description(
            "Time integration order for XPBD (2nd-order BDF2 with automatic 1st-order collision "
            "fallback)");
    solver.add_input<decl::Float>("Warm Start"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::VBD_XPBD))
        .description("AVBD inertial acceleration warm-start factor for faster Newton convergence");
    solver.add_input<decl::Float>("Velocity Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Global velocity damping applied every substep");
    solver.add_input<decl::Float>("Air Resistance"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .description(
            "Ambient quadratic air resistance applied to particle velocities (Houdini default: 0.1)");
    solver.add_input<decl::Float>("Max Acceleration"_ustr)
        .default_value(30.0f)
        .min(0.1f)
        .usage_by_menu("Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM))
        .description(
            "Acceleration threshold triggering 1st-order fallback during collisions/grains");
    solver.add_input<decl::Float>("Max Velocity"_ustr)
        .default_value(100.0f)
        .min(0.1f)
        .description("Safety clamp on maximum particle speed in m/s");
  }

  {
    auto &col = b.add_panel("Collision"_ustr)
                    .default_closed(true)
                    .description(
                        "Compact GPU Point-Triangle & Edge-Edge self-collision, Layer Shock "
                        "stacking, Coulomb friction, and contact margin");
    auto xpbd_self_col_usage =
        [](const socket_usage_inference::SocketUsageParams &params) -> std::optional<bool> {
      if (const std::optional<bool> any_out = params.any_output_is_used()) {
        if (!*any_out) {
          return false;
        }
      }
      else {
        return std::nullopt;
      }
      const bool eng_ok = params.menu_input_may_be(
                              "Engine"_ustr, int(geometry::DeformableEngineMode::XPBD_VELLUM)) ||
                          params.menu_input_may_be(
                              "Engine"_ustr, int(geometry::DeformableEngineMode::VBD_XPBD));
      return eng_ok && params.bool_input_may_be("Self Collision"_ustr, true);
    };
    col.add_input<decl::Bool>("Self Collision"_ustr)
        .default_value(true)
        .panel_toggle()
        .description(
            "Enable GPU Point-Triangle and Edge-Edge self-collision and cross-body coupling");
    col.add_input<decl::Int>("Collision Passes"_ustr)
        .default_value(4)
        .min(0)
        .max(100)
        .usage_by_panel_toggle()
        .usage_inference(xpbd_self_col_usage)
        .description("Self-collision passes interleaved inside the solver loop");
    col.add_input<decl::Int>("Post Collision Passes"_ustr)
        .default_value(2)
        .min(0)
        .max(50)
        .usage_by_panel_toggle()
        .usage_inference(xpbd_self_col_usage)
        .description("Post-solve self-collision polish passes preventing residual clipping");
    col.add_input<decl::Float>("Layer Shock"_ustr)
        .default_value(4.0f)
        .min(0.0f)
        .max(20.0f)
        .usage_by_panel_toggle()
        .usage_inference(xpbd_self_col_usage)
        .description(
            "Supported vertical mass shock propagation factor for multi-layer cloth stacking "
            "(Houdini layershock default: 4.0)");
    col.add_input<decl::Float>("Static Threshold"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(5.0f)
        .description("Global static Coulomb friction threshold (Houdini Vellum default: 0.5)");
    col.add_input<decl::Float>("Dynamic Scale"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .max(5.0f)
        .description("Global dynamic sliding friction scale (Houdini Vellum default: 0.1)");
    col.add_input<decl::Float>("Collision Margin"_ustr)
        .default_value(0.001f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Extra separation margin added to all contact pairs");
  }

  {
    auto &gnd = b.add_panel("Ground Plane"_ustr)
                    .default_closed(true)
                    .description("Infinite horizontal floor collision plane");
    gnd.add_input<decl::Bool>("Ground Plane"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Enable an infinite horizontal ground collision plane");
    gnd.add_input<decl::Float>("Ground Height"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_panel_toggle()
        .description("World Z elevation of the ground plane");
    gnd.add_input<decl::Float>("Ground Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(5.0f)
        .usage_by_panel_toggle()
        .description("Static friction coefficient of the ground plane");
  }
}

namespace {

static bool extract_const_string_from_socket(const bNodeSocket &sock,
                                             std::string &r_out,
                                             const int depth = 0)
{
  if (depth >= 8) {
    return false;
  }
  if (!sock.is_logically_linked()) {
    if (sock.type == SOCK_STRING) {
      if (const auto *sv = sock.default_value_typed<bNodeSocketValueString>()) {
        r_out = sv->value;
        return true;
      }
    }
    return false;
  }
  const Span<const bNodeSocket *> links = sock.logically_linked_sockets();
  if (links.size() != 1) {
    return false;
  }
  const bNode &src_node = links[0]->owner_node();
  if (StringRef(src_node.idname) == "FunctionNodeInputString") {
    if (const bNodeSocket *in_s = src_node.input_by_identifier("String"_ustr)) {
      if (in_s->is_logically_linked()) {
        return extract_const_string_from_socket(*in_s, r_out, depth + 1);
      }
    }
    if (const auto *ns = static_cast<const NodeInputString *>(src_node.storage)) {
      r_out = ns->string ? ns->string : "";
      return true;
    }
  }
  return false;
}

static bool extract_const_int_from_socket(const bNodeSocket &sock,
                                          int &r_out,
                                          const int depth = 0)
{
  if (depth >= 8) {
    return false;
  }
  if (!sock.is_logically_linked()) {
    if (sock.type == SOCK_INT) {
      if (const auto *iv = sock.default_value_typed<bNodeSocketValueInt>()) {
        r_out = iv->value;
        return true;
      }
    }
    return false;
  }
  const Span<const bNodeSocket *> links = sock.logically_linked_sockets();
  if (links.size() != 1) {
    return false;
  }
  const bNode &src_node = links[0]->owner_node();
  if (StringRef(src_node.idname) == "FunctionNodeInputInt") {
    if (const bNodeSocket *in_s = src_node.input_by_identifier("Integer"_ustr)) {
      if (in_s->is_logically_linked()) {
        return extract_const_int_from_socket(*in_s, r_out, depth + 1);
      }
    }
    if (const auto *ni = static_cast<const NodeInputInt *>(src_node.storage)) {
      r_out = ni->integer;
      return true;
    }
  }
  return false;
}

static bool is_named_attr_socket(const bNodeSocket &sock, std::string &r_attr_name)
{
  const Span<const bNodeSocket *> links = sock.logically_linked_sockets();
  if (links.size() != 1) {
    return false;
  }
  const bNodeSocket *src = links[0];
  const bNode &src_node = src->owner_node();
  if (StringRef(src_node.idname) == "GeometryNodeInputNamedAttribute" &&
      StringRef(src->name) == "Attribute")
  {
    if (const bNodeSocket *name_s = src_node.input_by_identifier("Name"_ustr)) {
      return extract_const_string_from_socket(*name_s, r_attr_name);
    }
  }
  return false;
}

static bool selection_provably_const_on_structural(const bNodeSocket &sock,
                                                   const bool expect_true,
                                                   const int depth = 0)
{
  if (depth >= 16) {
    return false;
  }
  if (!sock.is_logically_linked()) {
    if (sock.type == SOCK_BOOLEAN) {
      if (const auto *bv = sock.default_value_typed<bNodeSocketValueBoolean>()) {
        return expect_true ? (bv->value != 0) : (bv->value == 0);
      }
    }
    return false;
  }
  const Span<const bNodeSocket *> links = sock.logically_linked_sockets();
  if (links.size() != 1) {
    return false;
  }
  const bNode &node = links[0]->owner_node();
  const StringRef nid(node.idname);

  if (nid == "FunctionNodeBooleanMath") {
    const auto op = NodeBooleanMathOperation(node.custom1);
    const Span<const bNodeSocket *> ins = node.input_sockets();
    if (op == NODE_BOOLEAN_MATH_NOT && ins.size() >= 1) {
      return selection_provably_const_on_structural(*ins[0], !expect_true, depth + 1);
    }
    if (op == NODE_BOOLEAN_MATH_AND && ins.size() >= 2) {
      if (!expect_true) {
        return selection_provably_const_on_structural(*ins[0], false, depth + 1) ||
               selection_provably_const_on_structural(*ins[1], false, depth + 1);
      }
      return selection_provably_const_on_structural(*ins[0], true, depth + 1) &&
             selection_provably_const_on_structural(*ins[1], true, depth + 1);
    }
    if (op == NODE_BOOLEAN_MATH_OR && ins.size() >= 2) {
      if (!expect_true) {
        return selection_provably_const_on_structural(*ins[0], false, depth + 1) &&
               selection_provably_const_on_structural(*ins[1], false, depth + 1);
      }
      return selection_provably_const_on_structural(*ins[0], true, depth + 1) ||
             selection_provably_const_on_structural(*ins[1], true, depth + 1);
    }
    return false;
  }

  if (nid == "FunctionNodeCompare" && node.storage != nullptr) {
    const auto &st = *static_cast<const NodeFunctionCompare *>(node.storage);
    const bNodeSocket *a_s = nullptr;
    const bNodeSocket *b_s = nullptr;
    for (const bNodeSocket *s : node.input_sockets()) {
      if (s->is_available() && s->type == st.data_type) {
        if (!a_s) {
          a_s = s;
        }
        else {
          b_s = s;
          break;
        }
      }
    }
    if (!a_s || !b_s) {
      return false;
    }
    if (st.data_type == SOCK_STRING &&
        ELEM(st.operation, NODE_COMPARE_EQUAL, NODE_COMPARE_NOT_EQUAL))
    {
      std::string attr_name, lit;
      bool matched = (is_named_attr_socket(*a_s, attr_name) &&
                      extract_const_string_from_socket(*b_s, lit)) ||
                     (is_named_attr_socket(*b_s, attr_name) &&
                      extract_const_string_from_socket(*a_s, lit));
      if (matched && (attr_name == "constraint_name" || attr_name == "constraint_type") &&
          lit != "stretch" && lit != "bend")
      {
        /* Structural edges always have constraint_name/type in {"stretch", "bend"}. */
        return (st.operation == NODE_COMPARE_EQUAL) ? (!expect_true) : expect_true;
      }
    }
    if (st.data_type == SOCK_INT) {
      /* Structural edges always have vellum_cid >= (1 << 28) + 1 > kStructuralCidMin. */
      constexpr int kStructuralCidMin = (1 << 28);
      std::string attr_name;
      int lit = 0;
      if (is_named_attr_socket(*a_s, attr_name) && attr_name == "vellum_cid" &&
          extract_const_int_from_socket(*b_s, lit))
      {
        if ((st.operation == NODE_COMPARE_LESS_THAN && lit <= kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_LESS_EQUAL && lit < kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_EQUAL && lit < kStructuralCidMin))
        {
          return !expect_true;
        }
        if ((st.operation == NODE_COMPARE_GREATER_EQUAL && lit <= kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_GREATER_THAN && lit < kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_NOT_EQUAL && lit < kStructuralCidMin))
        {
          return expect_true;
        }
      }
      if (is_named_attr_socket(*b_s, attr_name) && attr_name == "vellum_cid" &&
          extract_const_int_from_socket(*a_s, lit))
      {
        if ((st.operation == NODE_COMPARE_GREATER_THAN && lit <= kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_GREATER_EQUAL && lit < kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_EQUAL && lit < kStructuralCidMin))
        {
          return !expect_true;
        }
        if ((st.operation == NODE_COMPARE_LESS_EQUAL && lit <= kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_LESS_THAN && lit < kStructuralCidMin) ||
            (st.operation == NODE_COMPARE_NOT_EQUAL && lit < kStructuralCidMin))
        {
          return expect_true;
        }
      }
    }
    return false;
  }

  if (nid == "GeometryNodeSwitch") {
    const bNodeSocket *f_s = node.input_by_identifier("False"_ustr);
    const bNodeSocket *t_s = node.input_by_identifier("True"_ustr);
    if (f_s && t_s) {
      return selection_provably_const_on_structural(*f_s, expect_true, depth + 1) &&
             selection_provably_const_on_structural(*t_s, expect_true, depth + 1);
    }
    return false;
  }

  return false;
}

static bool closure_uses_constraints(const nodes::Closure &closure)
{
  const ClosureSignature &sig = closure.signature();
  return sig.find_input_index("Constraints").has_value() ||
         sig.find_output_index("Constraints").has_value();
}

/**
 * Sound static proof that a Geometry Nodes Custom Effector closure never inspects, deletes, or
 * mutates structural ("stretch"/"bend") edges in its `Constraints` geometry. When true, passing
 * a lightweight bilateral-only Constraints mesh is mathematically bit-identical to passing all
 * 17k+ structural edges, avoiding multi-megabyte MStringProperty copies in Delete/Join Geometry.
 */
static bool closure_only_touches_bilateral_constraints(const nodes::Closure &closure)
{
  const std::optional<ClosureSourceLocation> &loc = closure.source_location();
  if (!loc.has_value() || loc->tree == nullptr) {
    return false;
  }
  const bNodeTree &tree = *loc->tree;
  tree.ensure_topology_cache();
  const bNode *out_node = tree.node_by_id(loc->closure_output_node_id);
  if (out_node == nullptr) {
    return false;
  }
  const bNode *in_node = nullptr;
  for (const bNode *n : tree.nodes_by_type("NodeClosureInput"_ustr)) {
    if (n->storage != nullptr &&
        static_cast<const NodeClosureInput *>(n->storage)->output_node_id == out_node->identifier)
    {
      in_node = n;
      break;
    }
  }
  if (in_node == nullptr) {
    return false;
  }
  const bNodeSocket *cons_in_sock = nullptr;
  for (const bNodeSocket *s : in_node->output_sockets()) {
    if (StringRef(s->name) == "Constraints") {
      cons_in_sock = s;
      break;
    }
  }
  if (cons_in_sock == nullptr) {
    return false;
  }

  Vector<const bNodeSocket *> queue;
  Set<const bNodeSocket *> visited;
  auto enqueue = [&](const bNodeSocket *s) {
    if (s != nullptr && visited.add(s)) {
      queue.append(s);
    }
  };
  enqueue(cons_in_sock);

  bool reached_cons_output = false;
  while (!queue.is_empty()) {
    const bNodeSocket *cur = queue.pop_last();
    for (const bNodeSocket *dst_sock : cur->logically_linked_sockets()) {
      const bNode &dst_node = dst_sock->owner_node();
      const StringRef nid(dst_node.idname);
      if (&dst_node == out_node) {
        if (StringRef(dst_sock->name) != "Constraints") {
          return false;
        }
        reached_cons_output = true;
        continue;
      }
      if (nid == "GeometryNodeJoinGeometry") {
        enqueue(dst_node.output_by_identifier("Geometry"_ustr));
        continue;
      }
      if (nid == "GeometryNodeSwitch" && dst_sock->type == SOCK_GEOMETRY) {
        enqueue(dst_node.output_by_identifier("Output"_ustr));
        continue;
      }
      if (nid == "GeometryNodeDeleteGeometry" && dst_node.storage != nullptr &&
          StringRef(dst_sock->name) == "Geometry")
      {
        const auto &ds = *static_cast<const NodeGeometryDeleteGeometry *>(dst_node.storage);
        const bNodeSocket *sel_s = dst_node.input_by_identifier("Selection"_ustr);
        if (bke::AttrDomain(ds.domain) != bke::AttrDomain::Edge || sel_s == nullptr ||
            !selection_provably_const_on_structural(*sel_s, false))
        {
          return false;
        }
        enqueue(dst_node.output_by_identifier("Geometry"_ustr));
        continue;
      }
      if (nid == "GeometryNodeSeparateGeometry" && dst_node.storage != nullptr &&
          StringRef(dst_sock->name) == "Geometry")
      {
        const auto &ss = *static_cast<const NodeGeometrySeparateGeometry *>(dst_node.storage);
        const bNodeSocket *sel_s = dst_node.input_by_identifier("Selection"_ustr);
        if (bke::AttrDomain(ss.domain) != bke::AttrDomain::Edge || sel_s == nullptr ||
            !selection_provably_const_on_structural(*sel_s, false))
        {
          return false;
        }
        /* "Selection" contains 0 structural edges; "Inverted" preserves all structural edges. */
        enqueue(dst_node.output_by_identifier("Inverted"_ustr));
        continue;
      }
      if (nid == "GeometryNodeStoreNamedAttribute" && dst_node.storage != nullptr &&
          StringRef(dst_sock->name) == "Geometry")
      {
        const auto &ss = *static_cast<const NodeGeometryStoreNamedAttribute *>(dst_node.storage);
        const bNodeSocket *sel_s = dst_node.input_by_identifier("Selection"_ustr);
        if (bke::AttrDomain(ss.domain) != bke::AttrDomain::Edge || sel_s == nullptr ||
            !selection_provably_const_on_structural(*sel_s, false))
        {
          return false;
        }
        enqueue(dst_node.output_by_identifier("Geometry"_ustr));
        continue;
      }
      if (nid == "GeometryNodeVellumConstraintProperties" &&
          (StringRef(dst_sock->name) == "Constraints" || StringRef(dst_sock->name) == "Geometry"))
      {
        const bNodeSocket *sel_s = dst_node.input_by_identifier("Selection"_ustr);
        if (sel_s == nullptr || !selection_provably_const_on_structural(*sel_s, false)) {
          return false;
        }
        for (const bNodeSocket *os : dst_node.output_sockets()) {
          if (os->type == SOCK_GEOMETRY) {
            enqueue(os);
          }
        }
        continue;
      }
      /* Any other consumer (Proximity, Sample, DomainSize, etc.) requires full structural mesh. */
      return false;
    }
  }
  return reached_cons_output;
}

}  // namespace

static vellum_world::VellumDomainStepResult step_vellum_domain_impl(
    GeoNodeExecParams &params,
    BundlePtr world_in,
    Span<BundlePtr> effector_bundles,
    const vellum_world::VellumDomainStepOptions &opts,
    const Span<SharedColliderProxy> extra_colliders,
    const geometry::DeformableCouplingInputs *coupling_in,
    geometry::DeformableCouplingOutputs *coupling_out)
{
  float dt = std::max(opts.dt, 0.0f);
  geometry::DeformableSolverSettings settings = opts.settings;

  /* Run Pre-Solve World-level Physics Custom Effectors before extracting world state so
   * closures of Type = World can inject or edit bodies, forces, colliders, or constraints. */
  {
    multi_physics_world::UnifiedEffectors pre_world_ueff;
    multi_physics_world::collect_unified_effectors(
        effector_bundles, multi_physics_world::MULTI_DOMAIN_VELLUM, pre_world_ueff);
    bool has_pre_world_custom = false;
    for (const multi_physics_world::PhysicsCustomEffectorData &ce :
         pre_world_ueff.custom_effectors)
    {
      if (ce.enable && ce.type == 1 && ce.stage == 0 && ce.closure) {
        has_pre_world_custom = true;
        break;
      }
    }
    if (has_pre_world_custom) {
      float pre_time = 0.0f;
      if (world_in) {
        if (const std::optional<BundlePtr> st_b = world_in->lookup_path<BundlePtr>(
                vellum_world::key_state);
            st_b && *st_b)
        {
          pre_time = vellum_world::bundle_get_val<float>(**st_b, "Sim Time", 0.0f);
        }
      }
      multi_physics_world::evaluate_physics_world_custom_effectors(
          params, pre_world_ueff.custom_effectors.as_span(), 0, world_in, pre_time, dt);
    }
  }

  /* Unified effectors (MultiPhysicsForce, Blender.Collider.Mesh, etc.) are parsed exclusively
   * via `collect_unified_effectors` below so forces/colliders are never double-counted. */
  vellum_world::VellumWorldExtracted ext = vellum_world::extract_vellum_world(world_in.get(),
                                                                              false);

  /* Consume one-shot Post-Solve Custom Effector edits carried from the previous step. */
  if (world_in) {
    const bke::GeometrySet post_geo = vellum_world::bundle_get_val<GeometrySet>(
        *world_in, "__post_custom_geo", GeometrySet());
    const bke::GeometrySet post_cons = vellum_world::bundle_get_val<GeometrySet>(
        *world_in, "__post_custom_cons", GeometrySet());
    const bool post_cons_bilateral_only = vellum_world::bundle_get_val<bool>(
        *world_in, "__post_custom_cons_bilateral_only", false);
    if (!post_geo.is_empty()) {
      geometry::DeformablePropertyOverrideDesc po_geo;
      po_geo.enable = true;
      po_geo.attr_geometry = post_geo;
      ext.property_overrides.append(std::move(po_geo));
    }
    if (!post_cons.is_empty()) {
      geometry::DeformablePropertyOverrideDesc po_cons;
      po_cons.enable = true;
      if (post_cons_bilateral_only) {
        po_cons.body_tag = "__bilateral_only__";
      }
      po_cons.has_constraints_override = true;
      po_cons.constraints_geometry = post_cons;
      ext.property_overrides.append(std::move(po_cons));
    }
  }

  /* Collect unified effectors from Effectors multi-input (including domain passthrough
   * spawners) and universal effectors embedded in world_in (excluding world_in's initial
   * VellumBody passthroughs so Frame-1 setup bundles never re-spawn). */
  multi_physics_world::UnifiedEffectors ueff;
  multi_physics_world::collect_unified_effectors(
      effector_bundles, multi_physics_world::MULTI_DOMAIN_VELLUM, ueff);
  if (world_in) {
    /* Collect universal effectors from world_in's top level (skipping prev_colliders and
     * carried_world) plus non-overridden entries from vellum_carried_world, mirroring
     * extract_vellum_world so live per-frame effectors joined to World inside a Simulation Zone
     * are never collected twice (once live, once carried). */
    Set<UString> live_top_keys;
    Vector<BundlePtr> world_eff_bundles;
    BundlePtr carried_b;
    for (const auto &item : world_in->items()) {
      const StringRef key = item.key.ustr().ref();
      if (key == vellum_world::key_combined || key == vellum_world::key_cloth ||
          key == vellum_world::key_softbody || key == vellum_world::key_hair ||
          key == vellum_world::key_grains || key == vellum_world::key_constraints_geo ||
          key == vellum_world::key_state || key == vellum_world::key_prev_colliders)
      {
        continue;
      }
      if (key == vellum_world::key_carried_world) {
        if (const std::optional<BundlePtr> cb = item.value.as<BundlePtr>()) {
          carried_b = *cb;
        }
        continue;
      }
      live_top_keys.add(item.key.ustr());
      if (const std::optional<BundlePtr> child = item.value.as<BundlePtr>()) {
        if (*child) {
          world_eff_bundles.append(*child);
        }
      }
    }
    if (carried_b) {
      for (const auto &item : carried_b->items()) {
        if (live_top_keys.contains(item.key.ustr())) {
          continue;
        }
        if (const std::optional<BundlePtr> child = item.value.as<BundlePtr>()) {
          if (*child) {
            world_eff_bundles.append(*child);
          }
        }
      }
    }
    if (!world_eff_bundles.is_empty()) {
      multi_physics_world::UnifiedEffectors ueff_world;
      multi_physics_world::collect_unified_effectors(
          world_eff_bundles.as_span(), multi_physics_world::MULTI_DOMAIN_VELLUM, ueff_world);
      ueff.colliders.extend(ueff_world.colliders);
      ueff.forces.extend(ueff_world.forces);
      ueff.properties.extend(ueff_world.properties);
      ueff.custom_effectors.extend(ueff_world.custom_effectors);
    }
  }

  /* Merge per-frame Simulation Zone Effectors (Forces, Animated Colliders, Constraints, Property
   * Overrides, Live Body Spawners, and passthrough Vellum bundles) into the extracted world. */
  Vector<geometry::DeformableBodyDesc> spawn_bodies;
  for (geometry::DeformableBodyDesc &sb : ext.live_bodies) {
    if (!sb.geometry.is_empty()) {
      spawn_bodies.append(std::move(sb));
    }
  }
  Set<const Bundle *> merged_effector_bundles;
  auto merge_vellum_bundle = [&](const Bundle *b) {
    if (b == nullptr || !merged_effector_bundles.add(b)) {
      return;
    }
    vellum_world::VellumWorldExtracted eff = vellum_world::extract_vellum_world(b, false);
    for (geometry::DeformableBodyDesc &sb : eff.bodies) {
      if (!sb.geometry.is_empty()) {
        spawn_bodies.append(std::move(sb));
      }
    }
    for (geometry::DeformableColliderDesc &col : eff.colliders) {
      if (col.previous_geometry.is_empty()) {
        if (const bke::GeometrySet *prev = ext.prev_colliders.lookup_ptr(col.collider_key)) {
          col.previous_geometry = *prev;
        }
      }
      bool replaced = false;
      for (geometry::DeformableColliderDesc &dst : ext.colliders) {
        if (!col.collider_key.empty() && dst.collider_key == col.collider_key) {
          dst = col;
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        ext.colliders.append(std::move(col));
      }
    }
    for (geometry::DeformableConstraintDesc &cd : eff.constraints) {
      bool replaced = false;
      for (geometry::DeformableConstraintDesc &dst : ext.constraints) {
        if (!cd.constraint_key.empty() && dst.constraint_key == cd.constraint_key) {
          dst = cd;
          replaced = true;
          break;
        }
      }
      if (!replaced) {
        ext.constraints.append(std::move(cd));
      }
    }
    for (geometry::DeformableForceDesc &fd : eff.forces) {
      ext.forces.append(std::move(fd));
    }
    for (geometry::DeformablePropertyOverrideDesc &pd : eff.property_overrides) {
      ext.property_overrides.append(std::move(pd));
    }
  };
  for (const BundlePtr &eb : effector_bundles) {
    merge_vellum_bundle(eb.get());
  }
  for (const BundlePtr &pt : ueff.domain_passthrough_bundles) {
    merge_vellum_bundle(pt.get());
  }
  int official_col_idx = 0;
  for (const multi_physics_world::PhysicsColliderData &pc : ueff.colliders) {
    if (!pc.enable || pc.geometry.is_empty()) {
      continue;
    }
    geometry::DeformableColliderDesc col;
    col.collider_key = (pc.collider_key == "blender_collider") ?
                           fmt::format("blender_collider_{}", official_col_idx++) :
                           pc.collider_key;
    col.enable = true;
    col.geometry = vellum_world::realize_geometry_for_vellum(pc.geometry);
    if (col.geometry.is_empty()) {
      continue;
    }
    if (const bke::GeometrySet *prev = ext.prev_colliders.lookup_ptr(col.collider_key)) {
      col.previous_geometry = *prev;
    }
    col.motion_mode = pc.motion_mode;
    col.friction_static = pc.friction;
    col.friction_dynamic = pc.friction * 0.5f;
    col.bounce = pc.bounce;
    col.sticky = pc.sticky;
    col.thickness = std::max(pc.thickness, 0.0f);
    col.double_sided = pc.double_sided;
    ext.colliders.append(std::move(col));
  }
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (!pf.enable || pf.mode >= 6) {
      continue;
    }
    geometry::DeformableForceDesc fd;
    fd.enable = true;
    fd.body_tag = pf.filter;
    if (pf.mode == 0) {
      fd.kind = geometry::DeformableForceKind::GravityWind;
      fd.gravity = pf.vector * pf.strength;
      fd.air_drag = 0.0f;
      fd.air_lift = 0.0f;
    }
    else if (pf.mode == 1) {
      fd.kind = geometry::DeformableForceKind::GravityWind;
      fd.gravity = float3(0.0f);
      fd.wind_velocity = pf.vector * pf.strength;
      fd.air_drag = 0.05f;
      fd.air_lift = 0.02f;
    }
    else if (pf.mode == 2) {
      fd.kind = geometry::DeformableForceKind::Drag;
      fd.strength = std::max(pf.strength, 0.0f);
    }
    else if (pf.mode == 3) {
      fd.kind = geometry::DeformableForceKind::Turbulence;
      fd.turbulence_strength = pf.strength;
      fd.turbulence_scale = pf.frequency;
      fd.turbulence_speed = 1.0f;
    }
    else if (pf.mode == 4) {
      fd.kind = geometry::DeformableForceKind::Vortex;
      fd.center = pf.position;
      fd.axis = math::length_squared(pf.vector) > 1.0e-8f ? math::normalize(pf.vector) :
                                                            float3(0.0f, 0.0f, 1.0f);
      fd.strength = pf.strength;
      fd.falloff_radius = pf.radius;
    }
    else {
      fd.kind = geometry::DeformableForceKind::Radial;
      fd.center = pf.position;
      fd.strength = pf.strength;
      fd.falloff_radius = pf.radius;
    }
    ext.forces.append(std::move(fd));
  }
  for (const multi_physics_world::PhysicsPropertyData &prop : ueff.properties) {
    if (!prop.enable) {
      continue;
    }
    if (prop.set_velocity_damping && prop.filter.empty()) {
      settings.global_damping = std::clamp(prop.velocity_damping, 0.0f, 1.0f);
    }
    if (prop.set_freeze && prop.freeze) {
      dt = 0.0f;
    }
    if (prop.set_gravity_scale) {
      for (geometry::DeformableForceDesc &fd : ext.forces) {
        if (fd.kind == geometry::DeformableForceKind::GravityWind &&
            (prop.filter.empty() || fd.body_tag == prop.filter))
        {
          fd.gravity *= prop.gravity_scale;
        }
      }
    }
    geometry::DeformablePropertyOverrideDesc po;
    po.enable = true;
    po.body_tag = prop.filter;
    po.set_friction = prop.set_friction;
    po.friction_static = prop.friction;
    po.friction_dynamic = prop.friction * 0.5f;
    po.set_rest_length_scale = prop.set_rest_length_scale;
    po.rest_length_scale = prop.rest_length_scale;
    po.set_stretch_stiffness = prop.set_stretch_stiffness;
    po.stretch_stiffness = prop.stretch_stiffness;
    po.set_bend_stiffness = prop.set_bend_stiffness;
    po.bend_stiffness = prop.bend_stiffness;
    po.set_overpressure = prop.set_overpressure;
    po.overpressure = prop.overpressure;
    po.set_damping = prop.set_vellum_damping || (prop.set_velocity_damping && !prop.filter.empty());
    po.damping = prop.set_vellum_damping ? prop.vellum_damping :
                                           std::clamp(prop.velocity_damping, 0.0f, 1.0f);
    po.set_tear_threshold = prop.set_tear_threshold;
    po.tear_threshold = prop.tear_threshold;
    if (po.set_friction || po.set_rest_length_scale || po.set_stretch_stiffness ||
        po.set_bend_stiffness || po.set_overpressure || po.set_damping || po.set_tear_threshold)
    {
      ext.property_overrides.append(std::move(po));
    }
  }

  /* Ingest coupled extra_colliders (e.g., RBD SharedColliderProxy) and build merged
   * collider_rbd_ids / collider_coms mapping for 2-way GPU/CPU wrench reduction. */
  const int base_collider_count = int(ext.colliders.size());
  Vector<int32_t> merged_col_rbd_ids;
  Vector<geometry::coupling::CouplingVec3> merged_col_coms;
  geometry::DeformableCouplingInputs merged_coupling_in;
  const geometry::DeformableCouplingInputs *effective_coupling_in = coupling_in;
  if (!extra_colliders.is_empty()) {
    if (coupling_in != nullptr) {
      merged_coupling_in = *coupling_in;
    }
    merged_col_rbd_ids.resize(base_collider_count, -1);
    merged_col_coms.resize(base_collider_count, geometry::coupling::CouplingVec3{});
    if (coupling_in != nullptr) {
      const int copy_n = std::min(base_collider_count, int(coupling_in->num_colliders));
      if (coupling_in->collider_rbd_ids != nullptr) {
        for (int i = 0; i < copy_n; ++i) {
          merged_col_rbd_ids[i] = coupling_in->collider_rbd_ids[i];
        }
      }
      if (coupling_in->collider_coms != nullptr) {
        for (int i = 0; i < copy_n; ++i) {
          merged_col_coms[i] = coupling_in->collider_coms[i];
        }
      }
    }
    for (const SharedColliderProxy &proxy : extra_colliders) {
      if (proxy.curr_geo.is_empty()) {
        continue;
      }
      geometry::DeformableColliderDesc col;
      col.collider_key = "coupled_rbd_" + proxy.key;
      col.enable = true;
      col.geometry = proxy.curr_geo;
      col.previous_geometry = proxy.prev_geo.is_empty() ? proxy.curr_geo : proxy.prev_geo;
      col.motion_mode = proxy.prev_geo.is_empty() ? 1 : 2;
      col.thickness = 0.004f;
      col.friction_static = 0.5f;
      col.friction_dynamic = 0.35f;
      col.double_sided = true;
      ext.colliders.append(std::move(col));
      merged_col_rbd_ids.append(proxy.rbd_body_id);
      merged_col_coms.append(
          geometry::coupling::CouplingVec3{proxy.com.x, proxy.com.y, proxy.com.z});
    }
    merged_coupling_in.collider_rbd_ids = merged_col_rbd_ids.data();
    merged_coupling_in.collider_coms = merged_col_coms.data();
    merged_coupling_in.num_colliders = int32_t(merged_col_rbd_ids.size());
    effective_coupling_in = &merged_coupling_in;
  }

  /* No built-in default gravity: forces (including Gravity) are explicitly supplied via Effectors. */

  std::string world_token = ext.state.world_token;
  if (world_token.empty()) {
    const std::string obj_prefix = (params.self_object() != nullptr) ?
                                       std::string(params.self_object()->id.name) + "_" :
                                       std::string();
    world_token = obj_prefix + vellum_world::make_unique_vellum_key("vellum_world_", params);
  }

  const bool reset = opts.reset || !ext.state.present;
  const int next_step = reset ? 0 : (ext.state.step_index + 1);
  const float prev_time = reset ? 0.0f : ext.state.sim_time;

  bool has_pre_custom = false;
  bool pre_custom_uses_constraints = false;
  bool pre_custom_bilateral_only = true;
  bool has_post_custom = false;
  bool post_custom_uses_constraints = false;
  bool post_custom_bilateral_only = true;
  bool has_post_world_custom = false;
  for (const multi_physics_world::PhysicsCustomEffectorData &ce : ueff.custom_effectors) {
    if (ce.enable && ce.closure) {
      if (ce.type == 0) {
        if (ce.stage == 0) {
          has_pre_custom = true;
          if (closure_uses_constraints(*ce.closure)) {
            pre_custom_uses_constraints = true;
            if (!closure_only_touches_bilateral_constraints(*ce.closure)) {
              pre_custom_bilateral_only = false;
            }
          }
        }
        else if (ce.stage == 1) {
          has_post_custom = true;
          if (closure_uses_constraints(*ce.closure)) {
            post_custom_uses_constraints = true;
            if (!closure_only_touches_bilateral_constraints(*ce.closure)) {
              post_custom_bilateral_only = false;
            }
          }
        }
      }
      else if (ce.type == 1 && ce.stage == 1) {
        has_post_world_custom = true;
      }
    }
  }
  bool has_custom_field_force = false;
  for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
    if (pf.enable && pf.mode == 6 && (pf.custom_field.is_field() || pf.custom_field.is_single())) {
      has_custom_field_force = true;
      break;
    }
  }

  if ((has_pre_custom || has_custom_field_force) && !reset && !ext.combined_geo.is_empty()) {
    bke::GeometrySet pre_geo = ext.combined_geo;
    bke::GeometrySet pre_cons;
    const bool use_pre_bilat = pre_custom_uses_constraints && pre_custom_bilateral_only;
    if (pre_custom_uses_constraints) {
      if (use_pre_bilat) {
        pre_cons = geometry::build_deformable_constraints_geometry_for_world(world_token, -2);
      }
      else {
        pre_cons = ext.constraints_geo;
        if (pre_cons.is_empty()) {
          pre_cons = geometry::build_deformable_constraints_geometry_for_world(world_token, -1);
        }
      }
    }

    if (has_pre_custom) {
      multi_physics_world::evaluate_physics_custom_effectors(
          params,
          ueff.custom_effectors.as_span(),
          0,
          pre_geo,
          pre_custom_uses_constraints ? &pre_cons : nullptr,
          prev_time,
          dt);
    }

    if (has_custom_field_force) {
      auto apply_field_on_component = [&](GeometryComponent &comp, const int n) {
        if (n <= 0) {
          return;
        }
        const bke::GeometryFieldContext ctx{comp, bke::AttrDomain::Point};
        std::optional<bke::MutableAttributeAccessor> attrs_opt = comp.attributes_for_write();
        if (!attrs_opt.has_value()) {
          return;
        }
        bke::MutableAttributeAccessor attrs = *attrs_opt;
        bke::SpanAttributeWriter<float3> vel_w = attrs.lookup_or_add_for_write_span<float3>(
            "velocity", bke::AttrDomain::Point);
        const VArray<float> mass_va = *attrs.lookup_or_default<float>(
            "mass", bke::AttrDomain::Point, 1.0f);
        if (!vel_w) {
          return;
        }
        for (const multi_physics_world::PhysicsForceData &pf : ueff.forces) {
          if (!pf.enable || pf.mode != 6 ||
              (!pf.custom_field.is_field() && !pf.custom_field.is_single()))
          {
            continue;
          }
          bke::SocketValueVariant fc = pf.custom_field;
          const fn::Field<float3> vec_field = fc.ensure_type<fn::Field<float3>>();
          Array<float3> vecs(n, float3(0.0f));
          Array<bool> sel(n, true);
          fn::FieldEvaluator eval{ctx, n};
          eval.add_with_destination(vec_field, vecs.as_mutable_span());
          if (pf.selection_field.is_field() || pf.selection_field.is_single()) {
            bke::SocketValueVariant sc = pf.selection_field;
            const fn::Field<bool> sel_field = sc.ensure_type<fn::Field<bool>>();
            eval.add_with_destination(sel_field, sel.as_mutable_span());
          }
          eval.evaluate();
          for (int i = 0; i < n; ++i) {
            if (!sel[i]) {
              continue;
            }
            const float3 fval = vecs[i] * pf.strength;
            if (pf.apply_mode == 0) {
              vel_w.span[i] += fval * dt;
            }
            else if (pf.apply_mode == 1) {
              const float m = std::max(mass_va[i], 1.0e-6f);
              vel_w.span[i] += (fval / m) * dt;
            }
            else if (pf.apply_mode == 2) {
              vel_w.span[i] = fval;
            }
            else {
              vel_w.span[i] = math::interpolate(
                  vel_w.span[i], fval, std::clamp(pf.blend_factor, 0.0f, 1.0f));
            }
          }
        }
        vel_w.finish();
      };
      if (pre_geo.has_mesh()) {
        if (const Mesh *m = pre_geo.get_mesh()) {
          const int n = m->verts_num;
          apply_field_on_component(pre_geo.get_component_for_write<bke::MeshComponent>(), n);
        }
      }
      if (pre_geo.has_curves()) {
        if (const Curves *c = pre_geo.get_curves()) {
          const int n = c->geometry.wrap().points_num();
          apply_field_on_component(pre_geo.get_component_for_write<bke::CurveComponent>(), n);
        }
      }
      if (pre_geo.has_pointcloud()) {
        if (const PointCloud *pc = pre_geo.get_pointcloud()) {
          const int n = pc->totpoint;
          apply_field_on_component(pre_geo.get_component_for_write<bke::PointCloudComponent>(), n);
        }
      }
    }

    geometry::DeformablePropertyOverrideDesc po_geo;
    po_geo.enable = true;
    po_geo.attr_geometry = std::move(pre_geo);
    ext.property_overrides.append(std::move(po_geo));
    if (pre_custom_uses_constraints && !pre_cons.is_empty()) {
      geometry::DeformablePropertyOverrideDesc po_cons;
      po_cons.enable = true;
      if (use_pre_bilat) {
        po_cons.body_tag = "__bilateral_only__";
      }
      po_cons.has_constraints_override = true;
      po_cons.constraints_geometry = std::move(pre_cons);
      ext.property_overrides.append(std::move(po_cons));
    }
  }

  geometry::DeformableSimResult sim = geometry::step_deformable_world(
      world_token,
      next_step,
      prev_time,
      dt,
      reset,
      settings,
      ext.bodies,
      ext.constraints,
      ext.colliders,
      ext.forces,
      ext.property_overrides,
      spawn_bodies,
      effective_coupling_in,
      coupling_out);

  if (!sim.status_message.empty()) {
    if (sim.status_message.starts_with("NeDO error: ")) {
      params.error_message_add(
          NodeWarningType::Warning,
          fmt::format("{} - {}", RPT_("NeDO could not complete this step"),
                      sim.status_message.substr(12)));
    } else if (sim.status_message.starts_with("NeDO CUDA fallback to CPU: ")) {
      params.error_message_add(
          NodeWarningType::Warning,
          fmt::format("{} - {}",
                      RPT_("NeDO switched to the CPU after a CUDA error"),
                      sim.status_message.substr(27)));
    } else {
      params.error_message_add(NodeWarningType::Info, sim.status_message);
    }
  }

  bool post_custom_applied = false;
  bool post_custom_cons_bilat = false;
  bke::GeometrySet post_custom_cons_geo;
  if (has_post_custom) {
    if (post_custom_uses_constraints) {
      if (post_custom_bilateral_only) {
        post_custom_cons_geo = geometry::build_deformable_constraints_geometry_for_world(
            world_token, -2);
        post_custom_cons_bilat = true;
      }
      else {
        if (sim.constraints_geometry.is_empty()) {
          sim.constraints_geometry = geometry::build_deformable_constraints_geometry_for_world(
              world_token, -1);
        }
        post_custom_cons_geo = sim.constraints_geometry;
      }
    }
    multi_physics_world::evaluate_physics_custom_effectors(
        params,
        ueff.custom_effectors.as_span(),
        1,
        sim.combined_geometry,
        post_custom_uses_constraints ? &post_custom_cons_geo : nullptr,
        prev_time + dt,
        dt);
    if (post_custom_uses_constraints && !post_custom_cons_bilat) {
      sim.constraints_geometry = post_custom_cons_geo;
    }
    /* Mirror Post-Solve edits to single-category outputs so filtered Extract Physics Geometry
     * sees Post-Solve modifications consistently. */
    const int non_empty_kinds = int(!sim.cloth_geometry.is_empty()) +
                                int(!sim.softbody_geometry.is_empty()) +
                                int(!sim.hair_geometry.is_empty()) +
                                int(!sim.grains_geometry.is_empty());
    if (non_empty_kinds == 1) {
      if (!sim.cloth_geometry.is_empty()) {
        sim.cloth_geometry = sim.combined_geometry;
      }
      else if (!sim.softbody_geometry.is_empty()) {
        sim.softbody_geometry = sim.combined_geometry;
      }
      else if (!sim.hair_geometry.is_empty()) {
        sim.hair_geometry = sim.combined_geometry;
      }
      else if (!sim.grains_geometry.is_empty()) {
        sim.grains_geometry = sim.combined_geometry;
      }
    }
    post_custom_applied = true;
  }

  /* Store only persistent simulation state at the top level of World output so live per-frame
   * nodes (Colliders, Forces, Properties, Constraints, Sources) joined inside a Simulation Zone
   * via Join Bundle never emit Duplicate keys warnings or get shadowed by stale Frame-1 keys.
   * Carry forward initial setup config under `vellum_carried_world` as fallback. */
  BundlePtr carried_ptr = Bundle::create();
  Bundle &carried = carried_ptr.ensure_mutable_inplace();
  if (world_in) {
    if (const std::optional<BundleKey> kcw = BundleKey::from_str(vellum_world::key_carried_world))
    {
      if (const std::optional<BundlePtr> prev_carried = world_in->lookup<BundlePtr>(*kcw)) {
        if (*prev_carried) {
          for (const auto &item : (*prev_carried)->items()) {
            carried.add_override(item.key, item.value);
          }
        }
      }
    }
    for (const auto &item : world_in->items()) {
      const StringRef k = item.key.ustr().ref();
      if (k == vellum_world::key_combined || k == vellum_world::key_cloth ||
          k == vellum_world::key_softbody || k == vellum_world::key_hair ||
          k == vellum_world::key_grains || k == vellum_world::key_constraints_geo ||
          k == vellum_world::key_state || k == vellum_world::key_prev_colliders ||
          k == vellum_world::key_carried_world || k == "__post_custom_geo" ||
          k == "__post_custom_cons" || k == "__post_custom_cons_bilateral_only")
      {
        continue;
      }
      /* On Frame 2+, top-level VellumBody entries were consumed as one-shot spawns; do not copy
       * them into vellum_carried_world where they would alter initial topology or re-spawn. */
      if (ext.state.present) {
        if (const std::optional<BundlePtr> nested = item.value.as<BundlePtr>()) {
          if (*nested && (*nested)->type() == std::optional<StringRef>("VellumBody")) {
            continue;
          }
        }
      }
      carried.add_override(item.key, item.value);
    }
  }
  carried.ensure_owns_direct_data();

  BundlePtr out_ptr = Bundle::create();
  Bundle &out = out_ptr.ensure_mutable_inplace();
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_combined, SOCK_GEOMETRY, sim.combined_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_cloth, SOCK_GEOMETRY, sim.cloth_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_softbody, SOCK_GEOMETRY, sim.softbody_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_hair, SOCK_GEOMETRY, sim.hair_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_grains, SOCK_GEOMETRY, sim.grains_geometry);
  vellum_world::bundle_set_val<GeometrySet>(
      out, vellum_world::key_constraints_geo, SOCK_GEOMETRY, sim.constraints_geometry);

  /* Store updated VellumState diagnostics inside World bundle. */
  BundlePtr state_ptr = Bundle::create();
  Bundle &st = state_ptr.ensure_mutable_inplace();
  vellum_world::bundle_set_type(st, "VellumState");
  vellum_world::bundle_set_val<int>(st, "Step Index", SOCK_INT, next_step);
  vellum_world::bundle_set_val<float>(st, "Sim Time", SOCK_FLOAT, prev_time + dt);
  vellum_world::bundle_set_val<std::string>(st, "World Token", SOCK_STRING, world_token);
  vellum_world::bundle_set_val<int>(st, "Total Particles", SOCK_INT, sim.stats.total_particles);
  vellum_world::bundle_set_val<int>(st, "Active Contacts", SOCK_INT, sim.stats.active_contacts);
  vellum_world::bundle_set_val<int>(st, "Torn Elements", SOCK_INT, sim.stats.torn_elements);
  vellum_world::bundle_set_val<float>(st, "Step MS", SOCK_FLOAT, sim.stats.step_ms);
  vellum_world::bundle_set_val<bool>(st, "Used CUDA", SOCK_BOOLEAN, sim.stats.used_cuda);
  vellum_world::bundle_set_val<bool>(st, "Used IPC", SOCK_BOOLEAN, false);
  st.ensure_owns_direct_data();
  vellum_world::bundle_set_nested(out, vellum_world::key_state, std::move(state_ptr));

  /* Save current native collider geometries as history for next frame (skip transient RBD proxies). */
  BundlePtr prev_col_ptr = Bundle::create();
  Bundle &prev_col = prev_col_ptr.ensure_mutable_inplace();
  for (int ci = 0; ci < base_collider_count; ++ci) {
    const geometry::DeformableColliderDesc &col = ext.colliders[ci];
    if (!col.collider_key.empty() && !col.geometry.is_empty()) {
      vellum_world::bundle_set_val<GeometrySet>(
          prev_col, col.collider_key, SOCK_GEOMETRY, col.geometry);
    }
  }
  prev_col.ensure_owns_direct_data();
  vellum_world::bundle_set_nested(out, vellum_world::key_prev_colliders, std::move(prev_col_ptr));
  vellum_world::bundle_set_nested(out, vellum_world::key_carried_world, std::move(carried_ptr));
  if (post_custom_applied) {
    vellum_world::bundle_set_val<GeometrySet>(
        out, "__post_custom_geo", SOCK_GEOMETRY, sim.combined_geometry);
    if (post_custom_uses_constraints) {
      vellum_world::bundle_set_val<GeometrySet>(
          out, "__post_custom_cons", SOCK_GEOMETRY, post_custom_cons_geo);
      if (post_custom_cons_bilat) {
        vellum_world::bundle_set_val<bool>(
            out, "__post_custom_cons_bilateral_only", SOCK_BOOLEAN, true);
      }
    }
  }

  out.ensure_owns_direct_data();

  if (has_post_world_custom) {
    multi_physics_world::evaluate_physics_world_custom_effectors(
        params, ueff.custom_effectors.as_span(), 1, out_ptr, prev_time + dt, dt);
  }

  vellum_world::VellumDomainStepResult result;
  result.world_out = std::move(out_ptr);
  result.combined_geo = sim.combined_geometry;
  result.step_ms = sim.stats.step_ms;
  return result;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);
  List<BundlePtr> eff_list = params.extract_input<List<BundlePtr>>("Effectors"_ustr);
  Vector<BundlePtr> effector_bundles;
  if (!eff_list.is_empty()) {
    for (const BundlePtr &eb : eff_list.ensure_span_for_write()) {
      if (eb) {
        effector_bundles.append(eb);
      }
    }
  }
  const float raw_dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  const float time_scale = std::max(params.extract_input<float>("Time Scale"_ustr), 0.0f);

  vellum_world::VellumDomainStepOptions opts;
  opts.dt = raw_dt * time_scale;
  opts.reset = false;
  geometry::DeformableSolverSettings &settings = opts.settings;
  settings.engine = geometry::DeformableEngineMode(
      params.extract_input<MenuValue>("Engine"_ustr).value);
  settings.device = geometry::DeformableDeviceMode::Auto;
  settings.substeps = std::max(params.extract_input<int>("Substeps"_ustr), 1);
  settings.iterations = std::max(params.extract_input<int>("Constraint Iterations"_ustr), 1);
  settings.nedo_iterations = std::clamp(params.extract_input<int>("NeDO Iterations"_ustr), 1, 64);
  settings.nedo_enable_dat = params.extract_input<bool>("Divide & Truncate (DAT)"_ustr);
  settings.nedo_query_radius = std::clamp(
      params.extract_input<float>("DAT Query Radius"_ustr), 0.004f, 0.2f);
  settings.nedo_weights_path = params.extract_input<std::string>("Weights Path"_ustr);
  const bool enforce_rate =
      params.extract_input<bool>("Enforce Minimum Rate"_ustr);
  const int rate = params.extract_input<int>("NeDO Minimum Rate"_ustr);
  const float contact =
      params.extract_input<float>("NeDO Contact Stiffness"_ustr);
  if (settings.engine == geometry::DeformableEngineMode::NEDO) {
    if (enforce_rate && rate > 0) {
      settings.substeps = std::max(
          settings.substeps,
          int(std::ceil(std::min(opts.dt * rate, float(INT_MAX / 64)))));
    }
    settings.contact_stiffness = std::max(contact, 0.0f);
    if (BLI_path_is_rel(settings.nedo_weights_path.c_str())) {
      const char *base =
          ID_BLEND_PATH(params.bmain(), &params.node().owner_tree().id);
      if (base && *base && settings.nedo_weights_path.size() < FILE_MAX) {
        char path[FILE_MAX];
        STRNCPY(path, settings.nedo_weights_path.c_str());
        BLI_path_abs(path, base);
        settings.nedo_weights_path = path;
      }
    }
  }
  settings.smoothing_iterations = std::max(
      params.extract_input<int>("Smoothing Iterations"_ustr), 0);
  const bool stabilize = params.extract_input<bool>("Stabilize Updates"_ustr);
  if (settings.engine == geometry::DeformableEngineMode::NEDO) {
    settings.smoothing_iterations = int(stabilize);
  }
  settings.collision_passes = std::max(params.extract_input<int>("Collision Passes"_ustr), 0);
  settings.post_collision_passes = std::max(
      params.extract_input<int>("Post Collision Passes"_ustr), 0);
  settings.second_order_integration =
      (params.extract_input<MenuValue>("Integration"_ustr).value != 0);
  settings.warm_start_factor = std::clamp(
      params.extract_input<float>("Warm Start"_ustr), 0.0f, 1.0f);
  settings.global_damping = std::clamp(
      params.extract_input<float>("Velocity Damping"_ustr), 0.0f, 1.0f);
  settings.air_resistance = std::max(params.extract_input<float>("Air Resistance"_ustr), 0.0f);
  settings.max_acceleration = std::max(
      params.extract_input<float>("Max Acceleration"_ustr), 0.1f);
  settings.max_velocity = std::max(params.extract_input<float>("Max Velocity"_ustr), 0.1f);
  settings.enable_self_collision = params.extract_input<bool>("Self Collision"_ustr);
  settings.layer_shock = std::max(params.extract_input<float>("Layer Shock"_ustr), 0.0f);
  settings.static_threshold = std::max(params.extract_input<float>("Static Threshold"_ustr), 0.0f);
  settings.dynamic_scale = std::max(params.extract_input<float>("Dynamic Scale"_ustr), 0.0f);
  settings.collision_margin = std::max(
      params.extract_input<float>("Collision Margin"_ustr), 0.0f);
  settings.ground_plane = params.extract_input<bool>("Ground Plane"_ustr);
  settings.ground_height = params.extract_input<float>("Ground Height"_ustr);
  settings.ground_friction = std::max(params.extract_input<float>("Ground Friction"_ustr), 0.0f);

  if (multi_physics_world::is_world_output_deferred_to_multi_solver(params.node())) {
    if (world_in &&
        (world_in->type() == std::optional<StringRef>(multi_physics_world::world_bundle_type_name) ||
         multi_physics_world::has_canonical_multi_world_keys(*world_in)))
    {
      if (const std::optional<BundlePtr> sub = world_in->lookup_path<BundlePtr>(
              multi_physics_world::key_vellum))
      {
        world_in = *sub;
      }
      else {
        world_in = {};
      }
    }
    BundlePtr deferred = multi_physics_world::make_deferred_vellum_world(
        std::move(world_in),
        effector_bundles.is_empty() ? BundlePtr{} : effector_bundles[0],
        opts);
    if (!effector_bundles.is_empty()) {
      BundlePtr editable = deferred ? deferred->copy() : Bundle::create();
      for (const int ei : effector_bundles.index_range()) {
        if (effector_bundles[ei]) {
          multi_physics_world::bundle_set_nested(
              editable.ensure_mutable_inplace(),
              fmt::format("__deferred_effector_{}", ei),
              effector_bundles[ei]);
        }
      }
      deferred = std::move(editable);
    }
    params.set_output("World"_ustr, std::move(deferred));
    return;
  }

  vellum_world::VellumDomainStepResult res = step_vellum_domain_impl(
      params, std::move(world_in), effector_bundles.as_span(), opts, {}, nullptr, nullptr);
  params.set_output("World"_ustr, std::move(res.world_out));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeVellumSolver"_ustr);
  ntype.ui_name = "Vellum Solver";
  ntype.ui_description =
      "Real-time GPU/CPU Vellum solver (XPBD, AVBD, and Neural NeDO) for cloth, balloons, "
      "tetrahedral softbodies, hair, and granular grains with Simulation Zone Effectors";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_solver_cc

namespace blender::nodes::vellum_world {

VellumDomainStepResult step_vellum_domain(GeoNodeExecParams &params,
                                          BundlePtr world_in,
                                          BundlePtr effectors_in,
                                          const VellumDomainStepOptions &opts,
                                          const Span<SharedColliderProxy> extra_colliders,
                                          const geometry::DeformableCouplingInputs *coupling_in,
                                          geometry::DeformableCouplingOutputs *coupling_out)
{
  return node_geo_vellum_solver_cc::step_vellum_domain_impl(
      params,
      std::move(world_in),
      Span<BundlePtr>(&effectors_in, effectors_in ? 1 : 0),
      opts,
      extra_colliders,
      coupling_in,
      coupling_out);
}

}  // namespace blender::nodes::vellum_world
