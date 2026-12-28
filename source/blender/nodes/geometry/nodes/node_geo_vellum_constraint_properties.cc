/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <algorithm>
#include <cstring>

#include "BKE_attribute.hh"
#include "BKE_geometry_fields.hh"
#include "BKE_mesh.hh"
#include "BLI_math_vector.hh"
#include "DNA_meshdata_types.h"
#include "FN_field_evaluation.hh"
#include "GEO_foreach_geometry.hh"
#include "GEO_join_geometries.hh"
#include "RNA_enum_types.hh"

#include "node_geo_vellum_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_constraint_properties_cc {

enum class VellumEdgeTypeMenu : int {
  Stitch = 0,
  Weld = 1,
  Distance = 2,
  Tether = 3,
  Glue = 4,
  Pin = 5,
  Attach = 6,
  Stretch = 7,
  Bend = 8,
  Strut = 9,
  HairBend = 10,
};

enum class VellumRestLengthMode : int {
  Current = 0,
  Explicit = 1,
  Scale = 2,
};

static const EnumPropertyItem vellum_edge_type_items[] = {
    {int(VellumEdgeTypeMenu::Stitch),
     "STITCH",
     0,
     N_("Stitch"),
     N_("Elastic stitch seam constraint between two particles")},
    {int(VellumEdgeTypeMenu::Weld),
     "WELD",
     0,
     N_("Weld"),
     N_("Rigid zero-distance weld constraint locking two particles together")},
    {int(VellumEdgeTypeMenu::Distance),
     "DISTANCE",
     0,
     N_("Distance"),
     N_("Distance / strut constraint preserving target separation between two particles")},
    {int(VellumEdgeTypeMenu::Tether),
     "TETHER",
     0,
     N_("Tether"),
     N_("Maximum-distance leash constraint that activates only when stretched past rest length")},
    {int(VellumEdgeTypeMenu::Glue),
     "GLUE",
     0,
     N_("Glue"),
     N_("Breakable glue bond between particles")},
    {int(VellumEdgeTypeMenu::Pin),
     "PIN",
     0,
     N_("Pin"),
     N_("Pin constraint anchoring a particle toward a target position")},
    {int(VellumEdgeTypeMenu::Attach),
     "ATTACH",
     0,
     N_("Attach"),
     N_("Surface attachment constraint binding a particle to a target point")},
    {int(VellumEdgeTypeMenu::Stretch),
     "STRETCH",
     0,
     N_("Stretch"),
     N_("Structural cloth, hair, or softbody edge stretch constraint")},
    {int(VellumEdgeTypeMenu::Bend),
     "BEND",
     0,
     N_("Bend"),
     N_("Structural dihedral bending hinge constraint between adjacent triangles")},
    {int(VellumEdgeTypeMenu::Strut),
     "STRUT",
     0,
     N_("Strut"),
     N_("Internal softbody strut distance constraint resisting compression")},
    {int(VellumEdgeTypeMenu::HairBend),
     "HAIR_BEND",
     0,
     N_("Hair Bend"),
     N_("Hair strand angular bending constraint")},
    {0, nullptr, 0, nullptr, nullptr},
};

static Span<int> rest_length_types()
{
  static const int items[] = {
      int(VellumEdgeTypeMenu::Stitch),
      int(VellumEdgeTypeMenu::Distance),
      int(VellumEdgeTypeMenu::Tether),
      int(VellumEdgeTypeMenu::Glue),
      int(VellumEdgeTypeMenu::Attach),
      int(VellumEdgeTypeMenu::Stretch),
      int(VellumEdgeTypeMenu::Strut),
  };
  return items;
}

static Span<int> bend_angle_types()
{
  static const int items[] = {
      int(VellumEdgeTypeMenu::Bend),
      int(VellumEdgeTypeMenu::HairBend),
  };
  return items;
}

static Span<int> breakable_types()
{
  static const int items[] = {
      int(VellumEdgeTypeMenu::Stitch),
      int(VellumEdgeTypeMenu::Weld),
      int(VellumEdgeTypeMenu::Distance),
      int(VellumEdgeTypeMenu::Tether),
      int(VellumEdgeTypeMenu::Glue),
      int(VellumEdgeTypeMenu::Pin),
      int(VellumEdgeTypeMenu::Attach),
      int(VellumEdgeTypeMenu::Stretch),
      int(VellumEdgeTypeMenu::Strut),
  };
  return items;
}

static const EnumPropertyItem vellum_restlength_mode_items[] = {
    {int(VellumRestLengthMode::Current),
     "CURRENT",
     0,
     N_("Current Length"),
     N_("Set restlength to each edge's current geometric length")},
    {int(VellumRestLengthMode::Explicit),
     "EXPLICIT",
     0,
     N_("Explicit"),
     N_("Set restlength to an explicit target distance (e.g. 0.01 for zippers)")},
    {int(VellumRestLengthMode::Scale),
     "SCALE",
     0,
     N_("Scale"),
     N_("Multiply existing restlength (or current edge length) by a scale factor")},
    {0, nullptr, 0, nullptr, nullptr},
};

static MStringProperty make_mstring(const StringRef s)
{
  MStringProperty out{};
  const int len = std::min(int(s.size()), int(sizeof(out.s) - 1));
  if (len > 0) {
    std::memcpy(out.s, s.data(), size_t(len));
  }
  out.s[len] = '\0';
  out.s_len = char(len);
  return out;
}

static StringRef edge_type_to_string(const VellumEdgeTypeMenu m)
{
  switch (m) {
    case VellumEdgeTypeMenu::Stitch:
      return "stitch";
    case VellumEdgeTypeMenu::Weld:
      return "weld";
    case VellumEdgeTypeMenu::Distance:
      return "distance";
    case VellumEdgeTypeMenu::Tether:
      return "tether";
    case VellumEdgeTypeMenu::Glue:
      return "glue";
    case VellumEdgeTypeMenu::Pin:
      return "pin";
    case VellumEdgeTypeMenu::Attach:
      return "attach";
    case VellumEdgeTypeMenu::Stretch:
      return "stretch";
    case VellumEdgeTypeMenu::Bend:
      return "bend";
    case VellumEdgeTypeMenu::Strut:
      return "distance";
    case VellumEdgeTypeMenu::HairBend:
      return "bend";
  }
  return "stitch";
}

static void node_declare(NodeDeclarationBuilder &b)
{
  /* Single output with same type & name as first input: align on one row. */
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Geometry>("Constraints"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description(
          "Constraint edge mesh (newly created edges or unpacked Constraints from Vellum Unpack)");
  b.add_output<decl::Geometry>("Constraints"_ustr)
      .propagate_all()
      .align_with_previous()
      .description(
          "Constraint edge mesh with updated Edge attributes ready for Join Geometry / Vellum Pack");

  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Edge selection mask specifying which constraint edges to update");
  b.add_input<decl::Bundle>("World"_ustr)
      .bundle_type(vellum_bundles::vellum_world_bundle_type())
      .description(
          "Optional Vellum World bundle used to resolve exact solver particle indices (pt0, pt1) "
          "and body_tag on newly created constraint edges immediately on the current frame");

  {
    auto &p = b.add_panel("Constraint Type"_ustr)
                  .default_closed(false)
                  .description("Set constraint type string and optional name on selected edges");
    p.add_input<decl::Bool>("Set Type"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Write constraint_type string attribute onto selected edges");
    p.add_input<decl::Menu>("Type"_ustr)
        .static_items(vellum_edge_type_items)
        .default_value(MenuValue(int(VellumEdgeTypeMenu::Stitch)))
        .usage_by_panel_toggle()
        .description("Vellum constraint type written to the Edge 'constraint_type' string attribute");
    p.add_input<decl::String>("Name"_ustr)
        .default_value("")
        .usage_by_panel_toggle()
        .description(
            "Optional name written to the Edge 'constraint_name' string attribute (empty leaves "
            "existing names unchanged)");
  }

  {
    auto &p = b.add_panel("Stiffness & Damping"_ustr)
                  .default_closed(false)
                  .description("Set per-edge constraint stiffness and damping");
    p.add_input<decl::Bool>("Set Stiffness"_ustr)
        .default_value(true)
        .panel_toggle()
        .description("Write stiffness and damping attributes onto selected edges");
    p.add_input<decl::Float>("Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .usage_by_panel_toggle()
        .description("Base constraint stiffness multiplied by Stiffness Scale");
    p.add_input<decl::Menu>("Stiffness Scale"_ustr)
        .static_items(vellum_world::stiffness_scale_items)
        .default_value(MenuValue(8))
        .optional_label()
        .align_with_previous()
        .align_width_factor(0.25f)
        .usage_by_panel_toggle()
        .description("Power-of-10 exponent multiplier for Stiffness");
    p.add_input<decl::Float>("Damping"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .evaluated_geometry_field()
        .usage_by_panel_toggle()
        .description("Constraint velocity damping ratio written to Edge 'damping'");
  }

  {
    auto &p = b.add_panel("Rest Length"_ustr)
                  .default_closed(false)
                  .description("Set or scale target rest length on selected constraint edges");
    p.add_input<decl::Bool>("Set Rest Length"_ustr)
        .default_value(true)
        .panel_toggle()
        .usage_by_menu("Type"_ustr, rest_length_types())
        .description("Write target restlength attribute onto selected edges");
    p.add_input<decl::Menu>("Mode"_ustr)
        .static_items(vellum_restlength_mode_items)
        .default_value(MenuValue(int(VellumRestLengthMode::Explicit)))
        .usage_by_panel_toggle()
        .usage_by_menu("Type"_ustr, rest_length_types())
        .description("How to compute the Edge 'restlength' attribute");
    p.add_input<decl::Float>("Rest Length"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .evaluated_geometry_field()
        .usage_by_panel_toggle()
        .usage_by_menu("Type"_ustr, rest_length_types())
        .usage_by_menu("Mode"_ustr, int(VellumRestLengthMode::Explicit))
        .description("Explicit target rest length in meters (used when Mode is Explicit)");
    p.add_input<decl::Float>("Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .usage_by_panel_toggle()
        .usage_by_menu("Type"_ustr, rest_length_types())
        .usage_by_menu("Mode"_ustr, int(VellumRestLengthMode::Scale))
        .description(
            "Multiplier applied to existing restlength or edge length (used when Mode is Scale)");
  }

  {
    auto &p = b.add_panel("Rest Angle"_ustr)
                  .default_closed(false)
                  .description("Set target dihedral bend rest angle on selected bend constraints");
    p.add_input<decl::Bool>("Set Rest Angle"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Type"_ustr, bend_angle_types())
        .description("Write target rest angle (in radians) to the Edge 'restlength' attribute");
    p.add_input<decl::Float>("Rest Angle"_ustr)
        .default_value(0.0f)
        .subtype(PROP_ANGLE)
        .evaluated_geometry_field()
        .usage_by_panel_toggle()
        .usage_by_menu("Type"_ustr, bend_angle_types())
        .description("Target rest dihedral bend angle (radians)");
  }

  {
    auto &p = b.add_panel("Breaking"_ustr)
                  .default_closed(true)
                  .description("Configure breakable constraint threshold on selected edges");
    p.add_input<decl::Bool>("Set Breaking"_ustr)
        .default_value(false)
        .panel_toggle()
        .usage_by_menu("Type"_ustr, breakable_types())
        .description("Write breakthreshold attribute onto selected edges");
    p.add_input<decl::Float>("Break Threshold"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .usage_by_panel_toggle()
        .usage_by_menu("Type"_ustr, breakable_types())
        .description(
            "Break threshold (0 = unbreakable, > 0 = break when stretch exceeds threshold)");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Constraints"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  BundlePtr world_in = params.extract_input<BundlePtr>("World"_ustr);

  /* Optional World context: extract live particle positions & body_tag so newly created
   * constraint edges immediately resolve exact solver particle indices (pt0, pt1) and body_tag! */
  Vector<float3> world_pos;
  Vector<MStringProperty> world_tags;
  if (world_in) {
    const vellum_world::VellumWorldExtracted ext = vellum_world::extract_vellum_world(
        world_in.get());
    GeometrySet wgeo = ext.combined_geo;
    if (wgeo.is_empty() && !ext.bodies.is_empty()) {
      Vector<GeometrySet> all_g;
      for (const geometry::DeformableBodyDesc &bd : ext.bodies) {
        if (!bd.geometry.is_empty()) {
          all_g.append(bd.geometry);
        }
      }
      if (all_g.size() == 1) {
        wgeo = all_g[0];
      }
      else if (all_g.size() > 1) {
        wgeo = geometry::join_geometries(all_g, {});
      }
    }
    if (const Mesh *wm = wgeo.get_mesh()) {
      const Span<float3> wp = wm->vert_positions();
      world_pos.reinitialize(wp.size());
      world_pos.as_mutable_span().copy_from(wp);
      if (const auto tag_r = wm->attributes().lookup<MStringProperty>("body_tag",
                                                                      bke::AttrDomain::Point))
      {
        const VArraySpan<MStringProperty> ts(tag_r.varray);
        world_tags.reinitialize(ts.size());
        world_tags.as_mutable_span().copy_from(ts);
      }
    }
  }

  const bool set_type = params.extract_input<bool>("Set Type"_ustr);
  const VellumEdgeTypeMenu type_menu = VellumEdgeTypeMenu(
      params.extract_input<MenuValue>("Type"_ustr).value);
  const std::string cons_name = params.extract_input<std::string>("Name"_ustr);

  const bool set_stiff = params.extract_input<bool>("Set Stiffness"_ustr);
  const Field<float> stiff_field = params.extract_input<Field<float>>("Stiffness"_ustr);
  const float stiff_mult = vellum_world::stiffness_scale_mult(
      params.extract_input<MenuValue>("Stiffness Scale"_ustr).value);
  const Field<float> damp_field = params.extract_input<Field<float>>("Damping"_ustr);

  const bool is_bend_type = ELEM(
      type_menu, VellumEdgeTypeMenu::Bend, VellumEdgeTypeMenu::HairBend);
  const bool uses_rest_len = !is_bend_type &&
                             !ELEM(type_menu, VellumEdgeTypeMenu::Weld, VellumEdgeTypeMenu::Pin);

  const bool set_rest = uses_rest_len && params.extract_input<bool>("Set Rest Length"_ustr);
  const VellumRestLengthMode rest_mode = VellumRestLengthMode(
      params.extract_input<MenuValue>("Mode"_ustr).value);
  const Field<float> rest_field = params.extract_input<Field<float>>("Rest Length"_ustr);
  const Field<float> scale_field = params.extract_input<Field<float>>("Scale"_ustr);

  const bool set_angle = is_bend_type && params.extract_input<bool>("Set Rest Angle"_ustr);
  const Field<float> angle_field = params.extract_input<Field<float>>("Rest Angle"_ustr);

  const bool set_break = !is_bend_type && params.extract_input<bool>("Set Breaking"_ustr);
  const Field<float> break_field = params.extract_input<Field<float>>("Break Threshold"_ustr);

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &sub_geo) {
    Mesh *mesh = sub_geo.get_mesh_for_write();
    if (!mesh || mesh->edges_num == 0) {
      return;
    }

    const int edges_num = mesh->edges_num;
    const bke::MeshFieldContext field_context{*mesh, bke::AttrDomain::Edge};
    fn::FieldEvaluator evaluator{field_context, edges_num};
    evaluator.set_selection(selection_field);

    const int idx_stiff = set_stiff ? evaluator.add(stiff_field) : -1;
    const int idx_damp = set_stiff ? evaluator.add(damp_field) : -1;
    const int idx_rest = (set_rest && rest_mode == VellumRestLengthMode::Explicit) ?
                             evaluator.add(rest_field) :
                             -1;
    const int idx_scale = (set_rest && rest_mode == VellumRestLengthMode::Scale) ?
                              evaluator.add(scale_field) :
                              -1;
    const int idx_angle = set_angle ? evaluator.add(angle_field) : -1;
    const int idx_break = set_break ? evaluator.add(break_field) : -1;
    evaluator.evaluate();

    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    if (selection.is_empty()) {
      return;
    }

    bke::MutableAttributeAccessor attrs = mesh->attributes_for_write();
    const Span<float3> pos = mesh->vert_positions();
    const Span<int2> edges = mesh->edges();

    /* Read existing vellum_cid (if any) so we preserve solver-assigned pt0/pt1/body_tag on
     * unpacked constraints while populating all standard attributes immediately on new edges. */
    Vector<int> existing_cids;
    if (const auto cid_r = attrs.lookup<int>("vellum_cid", bke::AttrDomain::Edge)) {
      const VArraySpan<int> cid_s(cid_r.varray);
      existing_cids.reinitialize(edges_num);
      existing_cids.as_mutable_span().copy_from(cid_s);
    }

    if (set_type) {
      const MStringProperty type_ms = make_mstring(edge_type_to_string(type_menu));
      if (auto w = attrs.lookup_or_add_for_write_span<MStringProperty>("constraint_type",
                                                                       bke::AttrDomain::Edge))
      {
        selection.foreach_index([&](const int64_t ei) { w.span[ei] = type_ms; });
        w.finish();
      }
      const bool had_name = attrs.contains("constraint_name");
      if (!cons_name.empty() || !had_name) {
        const MStringProperty name_ms = make_mstring(cons_name);
        if (auto w = attrs.lookup_or_add_for_write_span<MStringProperty>("constraint_name",
                                                                         bke::AttrDomain::Edge))
        {
          if (!cons_name.empty()) {
            selection.foreach_index([&](const int64_t ei) { w.span[ei] = name_ms; });
          }
          w.finish();
        }
      }
    }

    if (set_stiff) {
      const VArray<float> stiff_vals = evaluator.get_evaluated<float>(idx_stiff);
      const VArray<float> damp_vals = evaluator.get_evaluated<float>(idx_damp);
      if (auto w = attrs.lookup_or_add_for_write_span<float>("stiffness", bke::AttrDomain::Edge)) {
        selection.foreach_index([&](const int64_t ei) {
          w.span[ei] = std::max(stiff_vals[ei], 0.0f) * stiff_mult;
        });
        w.finish();
      }
      if (auto w = attrs.lookup_or_add_for_write_span<float>("damping", bke::AttrDomain::Edge)) {
        selection.foreach_index([&](const int64_t ei) {
          w.span[ei] = std::clamp(damp_vals[ei], 0.0f, 1.0f);
        });
        w.finish();
      }
    }
    else {
      if (!attrs.contains("stiffness")) {
        if (auto w = attrs.lookup_or_add_for_write_span<float>("stiffness", bke::AttrDomain::Edge))
        {
          selection.foreach_index([&](const int64_t ei) { w.span[ei] = 1e8f; });
          w.finish();
        }
      }
      if (!attrs.contains("damping")) {
        if (auto w = attrs.lookup_or_add_for_write_span<float>("damping", bke::AttrDomain::Edge)) {
          selection.foreach_index([&](const int64_t ei) { w.span[ei] = 0.01f; });
          w.finish();
        }
      }
    }

    if (set_rest) {
      const bool had_rest = attrs.contains("restlength");
      if (auto w = attrs.lookup_or_add_for_write_span<float>("restlength", bke::AttrDomain::Edge)) {
        if (rest_mode == VellumRestLengthMode::Explicit) {
          const VArray<float> rest_vals = evaluator.get_evaluated<float>(idx_rest);
          selection.foreach_index(
              [&](const int64_t ei) { w.span[ei] = std::max(rest_vals[ei], 0.0f); });
        }
        else if (rest_mode == VellumRestLengthMode::Current) {
          selection.foreach_index([&](const int64_t ei) {
            const int2 e = edges[ei];
            w.span[ei] = math::distance(pos[e[0]], pos[e[1]]);
          });
        }
        else {
          const VArray<float> scale_vals = evaluator.get_evaluated<float>(idx_scale);
          selection.foreach_index([&](const int64_t ei) {
            const int2 e = edges[ei];
            const float base_len = (had_rest && w.span[ei] > 0.0f) ?
                                       w.span[ei] :
                                       math::distance(pos[e[0]], pos[e[1]]);
            w.span[ei] = std::max(base_len * scale_vals[ei], 0.0f);
          });
        }
        w.finish();
      }
    }
    else if (set_angle) {
      const VArray<float> angle_vals = evaluator.get_evaluated<float>(idx_angle);
      if (auto w = attrs.lookup_or_add_for_write_span<float>("restlength", bke::AttrDomain::Edge))
      {
        selection.foreach_index([&](const int64_t ei) { w.span[ei] = angle_vals[ei]; });
        w.finish();
      }
    }
    else if (set_type && ELEM(type_menu, VellumEdgeTypeMenu::Weld, VellumEdgeTypeMenu::Pin)) {
      if (auto w = attrs.lookup_or_add_for_write_span<float>("restlength", bke::AttrDomain::Edge))
      {
        selection.foreach_index([&](const int64_t ei) { w.span[ei] = 0.0f; });
        w.finish();
      }
    }
    else if (!attrs.contains("restlength")) {
      if (auto w = attrs.lookup_or_add_for_write_span<float>("restlength", bke::AttrDomain::Edge))
      {
        selection.foreach_index([&](const int64_t ei) {
          const int2 e = edges[ei];
          w.span[ei] = is_bend_type ? 0.0f : math::distance(pos[e[0]], pos[e[1]]);
        });
        w.finish();
      }
    }

    if (set_break) {
      const VArray<float> brk_vals = evaluator.get_evaluated<float>(idx_break);
      if (auto w = attrs.lookup_or_add_for_write_span<float>("breakthreshold",
                                                             bke::AttrDomain::Edge))
      {
        selection.foreach_index(
            [&](const int64_t ei) { w.span[ei] = std::max(brk_vals[ei], 0.0f); });
        w.finish();
      }
    }
    else if (!attrs.contains("breakthreshold")) {
      if (auto w = attrs.lookup_or_add_for_write_span<float>("breakthreshold",
                                                             bke::AttrDomain::Edge))
      {
        selection.foreach_index([&](const int64_t ei) { w.span[ei] = 0.0f; });
        w.finish();
      }
    }

    /* Populate complete Vellum constraint schema (vellum_cid, pt0, pt1, body_tag) immediately so
     * newly created edges can be inspected and debugged in the Spreadsheet on the same frame! */
    if (!attrs.contains("vellum_cid")) {
      if (auto w = attrs.lookup_or_add_for_write_span<int>("vellum_cid", bke::AttrDomain::Edge)) {
        w.span.fill(0);
        w.finish();
      }
    }

    Vector<int> pt_vids;
    if (const auto vid_r = attrs.lookup<int>("vellum_vert_id", bke::AttrDomain::Point)) {
      const VArraySpan<int> vid_s(vid_r.varray);
      pt_vids.reinitialize(vid_s.size());
      pt_vids.as_mutable_span().copy_from(vid_s);
    }
    Vector<MStringProperty> pt_tags;
    if (const auto tag_r = attrs.lookup<MStringProperty>("body_tag", bke::AttrDomain::Point)) {
      const VArraySpan<MStringProperty> tag_s(tag_r.varray);
      pt_tags.reinitialize(tag_s.size());
      pt_tags.as_mutable_span().copy_from(tag_s);
    }

    auto resolve_world_pt = [&](const int mesh_vi, const int excl) -> int {
      if (world_pos.is_empty()) {
        return (mesh_vi >= 0 && mesh_vi < int(pt_vids.size())) ? pt_vids[mesh_vi] : mesh_vi;
      }
      const int n_world = int(world_pos.size());
      if (mesh_vi >= 0 && mesh_vi < int(pt_vids.size())) {
        const int gv = pt_vids[mesh_vi];
        if (gv >= 0 && gv < n_world && gv != excl &&
            math::distance_squared(pos[mesh_vi], world_pos[gv]) < 1e-4f)
        {
          return gv;
        }
      }
      int best = -1;
      float best_d2 = 1e30f;
      const float3 &p = pos[mesh_vi];
      for (int vi = 0; vi < n_world; ++vi) {
        if (vi == excl) {
          continue;
        }
        const float d2 = math::distance_squared(p, world_pos[vi]);
        if (d2 < best_d2) {
          best_d2 = d2;
          best = vi;
        }
      }
      return best;
    };

    auto w0 = attrs.lookup_or_add_for_write_span<int>("pt0", bke::AttrDomain::Edge);
    auto w1 = attrs.lookup_or_add_for_write_span<int>("pt1", bke::AttrDomain::Edge);
    auto wt = attrs.lookup_or_add_for_write_span<MStringProperty>("body_tag",
                                                                  bke::AttrDomain::Edge);
    selection.foreach_index([&](const int64_t ei) {
      if (!existing_cids.is_empty() && existing_cids[ei] > 0) {
        return;
      }
      const int v0 = edges[ei][0];
      const int v1 = edges[ei][1];
      const int r0 = resolve_world_pt(v0, -1);
      const int r1 = resolve_world_pt(v1, r0);
      if (w0) {
        w0.span[ei] = r0;
      }
      if (w1) {
        w1.span[ei] = r1;
      }
      if (wt) {
        if (r0 >= 0 && r0 < int(world_tags.size())) {
          wt.span[ei] = world_tags[r0];
        }
        else if (v0 >= 0 && v0 < int(pt_tags.size())) {
          wt.span[ei] = pt_tags[v0];
        }
      }
    });
    w0.finish();
    w1.finish();
    wt.finish();
  });

  params.set_output("Constraints"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeVellumConstraintProperties"_ustr);
  ntype.ui_name = "Vellum Constraint Properties";
  ntype.ui_description =
      "Configure Edge attributes (constraint_type, constraint_name, stiffness, damping, "
      "restlength, breakthreshold) on custom or unpacked Vellum constraint edges";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.default_width = 210;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_constraint_properties_cc
