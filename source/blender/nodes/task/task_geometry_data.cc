/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "DNA_curve_types.h"
#include "DNA_curves_types.h"
#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_context.hh"
#include "BKE_curve_legacy_convert.hh"
#include "BKE_geometry_set.hh"
#include "BKE_geometry_set_instances.hh"
#include "BKE_lib_id.hh"
#include "BKE_library.hh"
#include "BKE_material.hh"
#include "BKE_object.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "GEO_join_geometries.hh"
#include "GEO_realize_instances.hh"

#include "NOD_task.hh"

namespace blender {

static bke::GeometrySet geometry_from_id(ID &data)
{
  switch (GS(data.name)) {
    case ID_ME:
      return bke::GeometrySet::from_mesh(reinterpret_cast<Mesh *>(&data),
                                         bke::GeometryOwnershipType::ReadOnly);
    case ID_CV:
      return bke::GeometrySet::from_curves(reinterpret_cast<Curves *>(&data),
                                           bke::GeometryOwnershipType::ReadOnly);
    case ID_PT:
      return bke::GeometrySet::from_pointcloud(reinterpret_cast<PointCloud *>(&data),
                                               bke::GeometryOwnershipType::ReadOnly);
    case ID_CU_LEGACY:
      return bke::GeometrySet::from_curves(
          bke::curve_legacy_to_curves(*reinterpret_cast<Curve *>(&data)));
    default:
      return {};
  }
}

static const ID *component_id(const bke::GeometrySet &geometry, const int component)
{
  switch (component) {
    case 0: return reinterpret_cast<const ID *>(geometry.get_mesh());
    case 1: return reinterpret_cast<const ID *>(geometry.get_curves());
    case 2: return reinterpret_cast<const ID *>(geometry.get_pointcloud());
  }
  return nullptr;
}

static ID *copy_component(Main &bmain, const bke::GeometrySet &geometry, const int component)
{
  const ID *source = component_id(geometry, component);
  if (!source) {
    return nullptr;
  }
  ID *copy = BKE_id_copy_for_use_in_bmain(&bmain, source);
  if (copy) {
    /* Python's session owns the temporary until a scene object references it. */
    id_us_min(copy);
  }
  return copy;
}

ID *task_geometry_read(bContext &C, Object &object, const int component, const bool evaluated)
{
  Main &bmain = *CTX_data_main(&C);
  bke::GeometrySet geometry_set;
  if (evaluated) {
    Depsgraph *depsgraph = CTX_data_ensure_evaluated_depsgraph(&C);
    Object *object_eval = DEG_get_evaluated(depsgraph, &object);
    geometry_set = bke::object_get_evaluated_geometry_set(*object_eval);
    if (geometry_set.has_instances()) {
      geometry_set = geometry::realize_instances(std::move(geometry_set), {}).geometry;
    }
  }
  else if (object.data) {
    geometry_set = geometry_from_id(*static_cast<ID *>(object.data));
  }
  return copy_component(bmain, geometry_set, component);
}

ID *task_geometry_join(Main &bmain, ID &first, ID &second)
{
  if (GS(first.name) != GS(second.name)) {
    return nullptr;
  }
  bke::GeometrySet parts[] = {geometry_from_id(first), geometry_from_id(second)};
  bke::GeometrySet joined = geometry::join_geometries(Span<bke::GeometrySet>(parts, 2),
                                                       bke::AttributeFilter::default_filter());
  const int component = GS(first.name) == ID_ME ? 0 : GS(first.name) == ID_CV ? 1 : 2;
  return copy_component(bmain, joined, component);
}

bool task_geometry_assign(Main &bmain, Object &object, ID &data)
{
  if (object.mode != OB_MODE_OBJECT || !ID_IS_EDITABLE(&object.id) ||
      (data.tag & ID_TAG_NO_MAIN))
  {
    return false;
  }
  ObjectType type;
  switch (GS(data.name)) {
    case ID_ME: type = OB_MESH; break;
    case ID_CV: type = OB_CURVES; break;
    case ID_PT: type = OB_POINTCLOUD; break;
    default: return false;
  }
  const bool curve_family = ELEM(object.type, OB_CURVES, OB_CURVES_LEGACY, OB_SURF, OB_FONT) &&
                            type == OB_CURVES;
  if (object.type != type && !curve_family) {
    return false;
  }
  /* Only the data and its type change. The object, transform, hierarchy, and modifier stack
   * stay intact, including when a legacy curve becomes a modern Curves object. */
  BKE_object_free_derived_caches(&object);
  if (object.data) {
    id_us_min(static_cast<ID *>(object.data));
  }
  id_us_plus(&data);
  object.data = &data;
  object.type = type;
  BKE_object_materials_sync_length(&bmain, &object, &data);
  DEG_id_tag_update(&object.id, ID_RECALC_GEOMETRY | ID_RECALC_TRANSFORM);
  DEG_relations_tag_update(&bmain);
  return true;
}

}  // namespace blender
