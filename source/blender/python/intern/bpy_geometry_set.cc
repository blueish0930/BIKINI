/* SPDX-FileCopyrightText: 2025 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup pythonintern
 *
 * This file contains the `bpy.types.GeometrySet` Python API which is a wrapper for the internal
 * `GeometrySet` type.
 *
 * It's not implemented as RNA type because a `GeometrySet` is standalone (i.e. is not necessarily
 * owned by anything else in Blender like an ID), is wrapping a DNA type and is itself a
 * non-trivial owner of other data (like sub-geometries).
 */

#include <sstream>

#include "BKE_armature_geometry.hh"
#include "BKE_attribute_legacy_convert.hh"
#include "BKE_duplilist.hh"
#include "BKE_geometry_set.hh"
#include "BKE_geometry_set_instances.hh"
#include "BKE_idtype.hh"
#include "BKE_instances.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_pointcloud.hh"

#include "DEG_depsgraph_query.hh"

#include "DNA_ID.h"
#include "DNA_collection_types.h"
#include "DNA_mesh_types.h"
#include "DNA_object_types.h"
#include "DNA_pointcloud_types.h"
#include "DNA_workspace_types.h"

#include "RNA_enum_types.hh"
#include "RNA_prototypes.hh"

#include "BKE_context.hh"
#include "BKE_node.hh"
#include "BKE_report.hh"

#include "DNA_node_types.h"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "BPY_extern.hh"

#include "ED_viewer_path.hh"

#include "NOD_eval_log.hh"
#include "BPY_extern_geometry.hh"

#include "bpy_capi_utils.hh"
#include "bpy_geometry_set.hh"
#include "bpy_rna.hh"

#include "../generic/py_capi_utils.hh"

namespace blender {

using bke::GeometrySet;

extern PyTypeObject bpy_geometry_set_Type;

struct BPy_GeometrySet {
  PyObject_HEAD
  GeometrySet geometry;
  PointCloud *instances_pointcloud;
};

static BPy_GeometrySet *python_object_from_geometry_set(GeometrySet geometry = {})
{
  BPy_GeometrySet *self = reinterpret_cast<BPy_GeometrySet *>(
      bpy_geometry_set_Type.tp_alloc(&bpy_geometry_set_Type, 0));
  if (self == nullptr) {
    return nullptr;
  }
  new (&self->geometry) GeometrySet(std::move(geometry));
  self->instances_pointcloud = nullptr;
  /* We can't safely give access to shared geometries via the Python API currently, because
   * constness can't be enforced. Therefore, ensure that this Python object has its own copy of
   * each data-block. Note that attributes may still be shared with other data in Blender. */
  self->geometry.ensure_no_shared_components();
  return self;
}

static PyObject *BPy_GeometrySet_new(PyTypeObject * /*type*/, PyObject *args, PyObject *kwds)
{
  static const char *kwlist[] = {nullptr};
  if (!PyArg_ParseTupleAndKeywords(args, kwds, "", const_cast<char **>(kwlist))) {
    return nullptr;
  }
  return reinterpret_cast<PyObject *>(python_object_from_geometry_set());
}

static void BPy_GeometrySet_dealloc(BPy_GeometrySet *self)
{
  std::destroy_at(&self->geometry);
  if (self->instances_pointcloud) {
    BKE_id_free(nullptr, self->instances_pointcloud);
  }
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject *>(self));
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_from_evaluated_object_doc,
    ".. staticmethod:: from_evaluated_object(evaluated_object)\n"
    "\n"
    "   Create a geometry set from the evaluated geometry of an evaluated object.\n"
    "   Typically, it's more convenient to use :func:`bpy.types.Object.evaluated_geometry`.\n"
    "\n"
    "   :param evaluated_object: The evaluated object to create a geometry set from.\n"
    "   :type evaluated_object: bpy.types.Object\n");
static BPy_GeometrySet *BPy_GeometrySet_static_from_evaluated_object(PyObject * /*self*/,
                                                                     PyObject *args,
                                                                     PyObject *kwds)
{
  static const char *kwlist[] = {"evaluated_object", nullptr};
  PyObject *py_evaluated_object;
  if (!PyArg_ParseTupleAndKeywords(args,
                                   kwds,
                                   "O" /* `evaluated_object` */
                                   ":from_evaluated_object",
                                   const_cast<char **>(kwlist),
                                   &py_evaluated_object))
  {
    return nullptr;
  }
  ID *evaluated_object_id = nullptr;
  if (!pyrna_id_FromPyObject(py_evaluated_object, &evaluated_object_id)) {
    PyErr_Format(
        PyExc_TypeError, "Expected an Object, not %.200s", Py_TYPE(py_evaluated_object)->tp_name);
    return nullptr;
  }

  if (GS(evaluated_object_id->name) != ID_OB) {
    PyErr_Format(PyExc_TypeError,
                 "Expected an Object, not %.200s",
                 BKE_idtype_idcode_to_name(GS(evaluated_object_id->name)));
    return nullptr;
  }
  Object *evaluated_object = reinterpret_cast<Object *>(evaluated_object_id);
  if (!DEG_is_evaluated(evaluated_object)) {
    PyErr_SetString(PyExc_TypeError, "Expected an evaluated object");
    return nullptr;
  }
  const bool valid_object_type = DEG_object_has_geometry_component(evaluated_object);
  if (!valid_object_type) {
    const char *ob_type_name = "<unknown>";
    RNA_enum_name_from_value(rna_enum_object_type_items, evaluated_object->type, &ob_type_name);
    PyErr_Format(PyExc_TypeError, "Expected a geometry object, not %.200s", ob_type_name);
    return nullptr;
  }
  if (!DEG_object_geometry_is_evaluated(*evaluated_object)) {
    PyErr_SetString(PyExc_TypeError,
                    "Object geometry is not yet evaluated, is the depsgraph evaluated?");
    return nullptr;
  }
  Depsgraph *depsgraph = DEG_get_depsgraph_by_id(*evaluated_object_id);
  if (!depsgraph) {
    PyErr_SetString(PyExc_TypeError, "Object is not owned by a depsgraph");
    return nullptr;
  }

  const bool is_instance_collection = evaluated_object->type == OB_EMPTY &&
                                      evaluated_object->instance_collection;
  GeometrySet geometry;
  if (is_instance_collection) {
    bke::Instances *instances = new bke::Instances(1);
    const int handle = instances->add_new_reference(
        bke::InstanceReference{*evaluated_object->instance_collection});
    instances->reference_handles_for_write().first() = handle;
    instances->transforms_for_write().first() = float4x4::identity();
    geometry.replace_instances(instances);
  }
  else {
    bke::Instances instances = object_duplilist_legacy_instances(*depsgraph, *evaluated_object);
    geometry = bke::object_get_evaluated_geometry_set(*evaluated_object, false);
    if (instances.instances_num() > 0) {
      geometry.replace_instances(new bke::Instances(std::move(instances)));
    }
  }
  BPy_GeometrySet *self = python_object_from_geometry_set(std::move(geometry));
  return self;
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_from_viewer_doc,
    ".. staticmethod:: from_viewer(object)\n"
    "\n"
    "   The geometry of the active Viewer node, when it views a Geometry Nodes modifier of the\n"
    "   object. This is the preview the viewport and the spreadsheet show, logged by the last\n"
    "   evaluation.\n"
    "\n"
    "   :param object: The object, original or evaluated.\n"
    "   :type object: bpy.types.Object\n"
    "   :return: The viewed geometry, or None when the active viewer is not on this object or has\n"
    "      not been evaluated.\n"
    "   :rtype: :class:`bpy.types.GeometrySet` | None\n");
static PyObject *BPy_GeometrySet_static_from_viewer(PyObject * /*self*/,
                                                    PyObject *args,
                                                    PyObject *kwds)
{
  static const char *kwlist[] = {"object", nullptr};
  PyObject *py_object;
  if (!PyArg_ParseTupleAndKeywords(
          args, kwds, "O" /* `object` */ ":from_viewer", const_cast<char **>(kwlist), &py_object))
  {
    return nullptr;
  }
  ID *id = nullptr;
  if (!pyrna_id_FromPyObject(py_object, &id) || GS(id->name) != ID_OB) {
    PyErr_Format(PyExc_TypeError, "Expected an Object, not %.200s", Py_TYPE(py_object)->tp_name);
    return nullptr;
  }
  const Object *object = DEG_get_original(reinterpret_cast<const Object *>(id));
  const bContext *C = BPY_context_get();
  const WorkSpace *workspace = C ? CTX_wm_workspace(C) : nullptr;
  if (workspace == nullptr) {
    Py_RETURN_NONE;
  }
  const std::optional<ed::viewer_path::ViewerPathForGeometryNodesViewer> parsed =
      ed::viewer_path::parse_geometry_nodes_viewer(workspace->viewer_path);
  if (!parsed || parsed->object != object) {
    Py_RETURN_NONE;
  }
  const nodes::eval_log::ViewerNodeLog *viewer_log =
      nodes::eval_log::NodesEvalLog::find_viewer_node_log_for_path(workspace->viewer_path);
  if (viewer_log == nullptr) {
    Py_RETURN_NONE;
  }
  const GeometrySet *geometry = viewer_log->main_geometry();
  if (geometry == nullptr) {
    Py_RETURN_NONE;
  }
  return reinterpret_cast<PyObject *>(python_object_from_geometry_set(*geometry));
}

static PyObject *BPy_GeometrySet_repr(BPy_GeometrySet *self)
{
  std::stringstream ss;
  ss << self->geometry;
  std::string str = ss.str();
  return PyC_UnicodeFromStdStr(str);
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_get_instances_pointcloud_doc,
    ".. method:: instances_pointcloud()\n"
    "\n"
    "   Get a pointcloud that encodes information about the instances of the geometry.\n"
    "   The returned pointcloud should not be modified.\n"
    "   There is a point per instance and per-instance data is stored in point attributes.\n"
    "   The local transforms are stored in the ``instance_transform`` attribute.\n"
    "   The data instanced by each point is referenced by the ``.reference_index`` attribute,\n"
    "   indexing into the list returned by :func:`bpy.types.GeometrySet.instance_references`.\n"
    "\n"
    "   :rtype: bpy.types.PointCloud\n");
static PyObject *BPy_GeometrySet_get_instances_pointcloud(BPy_GeometrySet *self)
{
  const bke::Instances *instances = self->geometry.get_instances();
  if (!instances) {
    Py_RETURN_NONE;
  }
  if (self->instances_pointcloud == nullptr) {
    const int instances_num = instances->instances_num();
    PointCloud *pointcloud = BKE_pointcloud_new_nomain(PointCloudType::Points, instances_num);
    bke::instance_position_varray(*instances).materialize(pointcloud->positions_for_write());
    bke::gather_attributes(instances->attributes(),
                           bke::AttrDomain::Instance,
                           bke::AttrDomain::Point,
                           {},
                           IndexMask(instances_num),
                           pointcloud->attributes_for_write());
    self->instances_pointcloud = pointcloud;
  }
  return pyrna_id_CreatePyObject(&self->instances_pointcloud->id);
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_get_instance_references_doc,
    ".. method:: instance_references()\n"
    "\n"
    "   This returns a list of geometries that is indexed by the ``.reference_index``\n"
    "   attribute of the pointcloud returned by \n"
    "   :func:`bpy.types.GeometrySet.instances_pointcloud`.\n"
    "   It may contain other geometry sets, objects, collections and None values.\n"
    "\n"
    "   :rtype: list[None | bpy.types.Object | bpy.types.Collection | bpy.types.GeometrySet]\n");
static PyObject *BPy_GeometrySet_get_instance_references(BPy_GeometrySet *self)
{
  const bke::Instances *instances = self->geometry.get_instances();
  if (!instances) {
    return PyList_New(0);
  }
  const Span<bke::InstanceReference> references = instances->references();
  PyObject *py_references = PyList_New(references.size());
  for (const int i : references.index_range()) {
    const bke::InstanceReference &reference = references[i];
    switch (reference.type()) {
      case bke::InstanceReference::Type::None: {
        PyList_SET_ITEM(py_references, i, Py_NewRef(Py_None));
        break;
      }
      case bke::InstanceReference::Type::Object: {
        Object &object = reference.object();
        PyList_SET_ITEM(py_references, i, pyrna_id_CreatePyObject(&object.id));
        break;
      }
      case bke::InstanceReference::Type::Collection: {
        Collection &collection = reference.collection();
        PyList_SET_ITEM(py_references, i, pyrna_id_CreatePyObject(&collection.id));
        break;
      }
      case bke::InstanceReference::Type::GeometrySet: {
        const bke::GeometrySet &geometry_set = reference.geometry_set();
        PyList_SET_ITEM(py_references, i, python_object_from_geometry_set(geometry_set));
        break;
      }
    }
  }
  return py_references;
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_get_armature_attributes_doc,
    ".. method:: armature_attributes()\n"
    "\n"
    "   Return a list of ``(name, data_type, domain)`` tuples describing all attributes on\n"
    "   the Armature component of this geometry set (on the ``BONE`` domain).\n"
    "\n"
    "   :rtype: list[tuple[str, str, str]]\n");
static PyObject *BPy_GeometrySet_get_armature_attributes(BPy_GeometrySet *self)
{
  const bke::ArmatureGeometry *armature = self->geometry.get_armature();
  if (!armature) {
    return PyList_New(0);
  }
  PyObject *result = PyList_New(0);
  const bke::AttributeAccessor attrs = armature->attributes();
  attrs.foreach_attribute([&](const bke::AttributeIter &iter) {
    const char *type_id = "FLOAT";
    if (const std::optional<eCustomDataType> cd = bke::attr_type_to_custom_data_type(
            iter.data_type))
    {
      RNA_enum_identifier(rna_enum_attribute_type_items, int(*cd), &type_id);
    }
    PyObject *tuple = PyTuple_New(3);
    PyTuple_SET_ITEM(tuple, 0, PyC_UnicodeFromStdStr(std::string(iter.name)));
    PyTuple_SET_ITEM(tuple, 1, PyUnicode_FromString(type_id ? type_id : "FLOAT"));
    PyTuple_SET_ITEM(tuple, 2, PyUnicode_FromString("BONE"));
    PyList_Append(result, tuple);
    Py_DECREF(tuple);
  });
  return result;
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_name_doc,
    "The name of the geometry set. It can be used for debugging purposes and is not unique.\n"
    "\n"
    ":type: str\n");
static PyObject *BPy_GeometrySet_get_name(BPy_GeometrySet *self, void * /*closure*/)
{
  return PyC_UnicodeFromStdStr(self->geometry.name());
}

static int BPy_GeometrySet_set_name(BPy_GeometrySet *self, PyObject *value, void * /*closure*/)
{
  if (!PyUnicode_Check(value)) {
    PyErr_SetString(PyExc_TypeError, "expected a string");
    return -1;
  }
  const char *name = PyUnicode_AsUTF8(value);
  self->geometry.set_name(name);
  return 0;
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_mesh_doc,
    "The mesh data-block in the geometry set.\n"
    "\n"
    ":type: :class:`bpy.types.Mesh`\n");
static PyObject *BPy_GeometrySet_get_mesh(BPy_GeometrySet *self, void * /*closure*/)
{
  Mesh *base_mesh = self->geometry.get_mesh_for_write();
  if (!base_mesh) {
    Py_RETURN_NONE;
  }
  Mesh *mesh = BKE_mesh_wrapper_ensure_subdivision(base_mesh);
  return pyrna_id_CreatePyObject(reinterpret_cast<ID *>(mesh));
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_mesh_base_doc,
    "The mesh data-block in the geometry set without final subdivision.\n"
    "\n"
    ":type: :class:`bpy.types.Mesh`\n");
static PyObject *BPy_GeometrySet_get_mesh_base(BPy_GeometrySet *self, void * /*closure*/)
{
  Mesh *base_mesh = self->geometry.get_mesh_for_write();
  return pyrna_id_CreatePyObject(reinterpret_cast<ID *>(base_mesh));
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_pointcloud_doc,
    "The point cloud data-block in the geometry set.\n"
    "\n"
    ":type: :class:`bpy.types.PointCloud`\n");
static PyObject *BPy_GeometrySet_get_pointcloud(BPy_GeometrySet *self, void * /*closure*/)
{
  return pyrna_id_CreatePyObject(
      reinterpret_cast<ID *>(self->geometry.get_pointcloud_for_write()));
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_curves_doc,
    "The curves data-block in the geometry set.\n"
    "\n"
    ":type: :class:`bpy.types.Curves`\n");
static PyObject *BPy_GeometrySet_get_curves(BPy_GeometrySet *self, void * /*closure*/)
{
  return pyrna_id_CreatePyObject(reinterpret_cast<ID *>(self->geometry.get_curves_for_write()));
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_volume_doc,
    "The volume data-block in the geometry set.\n"
    "\n"
    ":type: :class:`bpy.types.Volume`\n");
static PyObject *BPy_GeometrySet_get_volume(BPy_GeometrySet *self, void * /*closure*/)
{
  return pyrna_id_CreatePyObject(reinterpret_cast<ID *>(self->geometry.get_volume_for_write()));
}

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_grease_pencil_doc,
    "The Grease Pencil data-block in the geometry set.\n"
    "\n"
    ":type: :class:`bpy.types.GreasePencil`\n");
static PyObject *BPy_GeometrySet_get_grease_pencil(BPy_GeometrySet *self, void * /*closure*/)
{
  return pyrna_id_CreatePyObject(
      reinterpret_cast<ID *>(self->geometry.get_grease_pencil_for_write()));
}

static PyGetSetDef BPy_GeometrySet_getseters[] = {
    {
        "name",
        reinterpret_cast<getter>(BPy_GeometrySet_get_name),
        reinterpret_cast<setter>(BPy_GeometrySet_set_name),
        bpy_geometry_set_name_doc,
        nullptr,
    },
    {
        "mesh",
        reinterpret_cast<getter>(BPy_GeometrySet_get_mesh),
        nullptr,
        bpy_geometry_set_mesh_doc,
        nullptr,
    },
    {
        "mesh_base",
        reinterpret_cast<getter>(BPy_GeometrySet_get_mesh_base),
        nullptr,
        bpy_geometry_set_mesh_base_doc,
        nullptr,
    },
    {
        "pointcloud",
        reinterpret_cast<getter>(BPy_GeometrySet_get_pointcloud),
        nullptr,
        bpy_geometry_set_pointcloud_doc,
        nullptr,
    },
    {
        "curves",
        reinterpret_cast<getter>(BPy_GeometrySet_get_curves),
        nullptr,
        bpy_geometry_set_curves_doc,
        nullptr,
    },
    {
        "volume",
        reinterpret_cast<getter>(BPy_GeometrySet_get_volume),
        nullptr,
        bpy_geometry_set_volume_doc,
        nullptr,
    },
    {
        "grease_pencil",
        reinterpret_cast<getter>(BPy_GeometrySet_get_grease_pencil),
        nullptr,
        bpy_geometry_set_grease_pencil_doc,
        nullptr,
    },
    {nullptr},

};

#ifdef __GNUC__
#  ifdef __clang__
#    pragma clang diagnostic push
#    pragma clang diagnostic ignored "-Wcast-function-type"
#  else
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wcast-function-type"
#  endif
#endif

static PyMethodDef BPy_GeometrySet_methods[] = {
    {"from_evaluated_object",
     reinterpret_cast<PyCFunction>(BPy_GeometrySet_static_from_evaluated_object),
     METH_VARARGS | METH_KEYWORDS | METH_STATIC,
     bpy_geometry_set_from_evaluated_object_doc},
    {"from_viewer",
     reinterpret_cast<PyCFunction>(BPy_GeometrySet_static_from_viewer),
     METH_VARARGS | METH_KEYWORDS | METH_STATIC,
     bpy_geometry_set_from_viewer_doc},
    {"instances_pointcloud",
     reinterpret_cast<PyCFunction>(BPy_GeometrySet_get_instances_pointcloud),
     METH_NOARGS,
     bpy_geometry_set_get_instances_pointcloud_doc},
    {"instance_references",
     reinterpret_cast<PyCFunction>(BPy_GeometrySet_get_instance_references),
     METH_NOARGS,
     bpy_geometry_set_get_instance_references_doc},
    {"armature_attributes",
     reinterpret_cast<PyCFunction>(BPy_GeometrySet_get_armature_attributes),
     METH_NOARGS,
     bpy_geometry_set_get_armature_attributes_doc},
    {nullptr, nullptr, 0, nullptr},
};

#ifdef __GNUC__
#  ifdef __clang__
#    pragma clang diagnostic pop
#  else
#    pragma GCC diagnostic pop
#  endif
#endif

PyDoc_STRVAR(
    /* Wrap. */
    bpy_geometry_set_doc,
    "Stores potentially multiple geometry components of different types.\n"
    "For example, it might contain a mesh, curves and nested instances.\n");
PyTypeObject bpy_geometry_set_Type = {
    /*ob_base*/ PyVarObject_HEAD_INIT(nullptr, 0)
    /*tp_name*/ "GeometrySet",
    /*tp_basicsize*/ sizeof(BPy_GeometrySet),
    /*tp_itemsize*/ 0,
    /*tp_dealloc*/ reinterpret_cast<destructor>(BPy_GeometrySet_dealloc),
    /*tp_vectorcall_offset*/ 0,
    /*tp_getattr*/ nullptr,
    /*tp_setattr*/ nullptr,
    /*tp_as_async*/ nullptr,
    /*tp_repr*/ reinterpret_cast<reprfunc>(BPy_GeometrySet_repr),
    /*tp_as_number*/ nullptr,
    /*tp_as_sequence*/ nullptr,
    /*tp_as_mapping*/ nullptr,
    /*tp_hash*/ nullptr,
    /*tp_call*/ nullptr,
    /*tp_str*/ nullptr,
    /*tp_getattro*/ nullptr,
    /*tp_setattro*/ nullptr,
    /*tp_as_buffer*/ nullptr,
    /*tp_flags*/ Py_TPFLAGS_DEFAULT | Py_TPFLAGS_BASETYPE,
    /*tp_doc*/ bpy_geometry_set_doc,
    /*tp_traverse*/ nullptr,
    /*tp_clear*/ nullptr,
    /*tp_richcompare*/ nullptr,
    /*tp_weaklistoffset*/ 0,
    /*tp_iter*/ nullptr,
    /*tp_iternext*/ nullptr,
    /*tp_methods*/ BPy_GeometrySet_methods,
    /*tp_members*/ nullptr,
    /*tp_getset*/ BPy_GeometrySet_getseters,
    /*tp_base*/ nullptr,
    /*tp_dict*/ nullptr,
    /*tp_descr_get*/ nullptr,
    /*tp_descr_set*/ nullptr,
    /*tp_dictoffset*/ 0,
    /*tp_init*/ nullptr,
    /*tp_alloc*/ nullptr,
    /*tp_new*/ BPy_GeometrySet_new,
};

PyObject *BPyInit_geometry_set_type()
{
  if (PyType_Ready(&bpy_geometry_set_Type) < 0) {
    return nullptr;
  }
  return reinterpret_cast<PyObject *>(&bpy_geometry_set_Type);
}

bool BPY_run_geometry_node_script(bContext *C,
                                  const StringRefNull script,
                                  GeometrySet &geometry_io,
                                  bNodeTree *ntree,
                                  bNode *node)
{
  if (script.is_empty()) {
    return true;
  }

  bool ok = true;
  PyGILState_STATE gilstate;
  /* Null C is allowed: Geometry Nodes evaluation may not have a full UI context. */
  const bool context_set = bpy_context_set_allow_null(C, &gilstate);
  bContext *C_prev = BPY_context_get();

  PyObject *main_mod = PyC_MainModule_Backup();
  PyObject *py_globals = PyC_DefaultNameSpace("<GeometryNodePython>");
  PyObject *py_locals = PyDict_New();

  /* Import bpy into the exec namespace so bare `import bpy` works either way. */
  {
    PyObject *bpy_mod = PyImport_ImportModule("bpy");
    if (bpy_mod) {
      PyDict_SetItemString(py_globals, "bpy", bpy_mod);
      Py_DECREF(bpy_mod);
    }
    else {
      PyErr_Print();
      ok = false;
    }
  }

  BPy_GeometrySet *py_geo = nullptr;
  if (ok) {
    py_geo = python_object_from_geometry_set(std::move(geometry_io));
    if (!py_geo) {
      ok = false;
    }
  }

  if (ok && py_geo) {
    /* Same GeometrySet under both names (aliases). */
    PyDict_SetItemString(py_locals, "geometry", reinterpret_cast<PyObject *>(py_geo));
    PyDict_SetItemString(py_locals, "geo", reinterpret_cast<PyObject *>(py_geo));
    /* globals too so nested functions can see them without nonlocal if assigned carefully */
    PyDict_SetItemString(py_globals, "geometry", reinterpret_cast<PyObject *>(py_geo));
    PyDict_SetItemString(py_globals, "geo", reinterpret_cast<PyObject *>(py_geo));
  }

  if (ok && ntree && node) {
    /* RNA_Node is already StructRNA *; refine to concrete type when registered. */
    StructRNA *node_srna = RNA_Node;
    if (node->typeinfo && node->typeinfo->rna_ext.srna) {
      node_srna = node->typeinfo->rna_ext.srna;
    }
    PointerRNA node_ptr = RNA_pointer_create_discrete(&ntree->id, node_srna, node);
    PyObject *py_node = pyrna_struct_CreatePyObject(&node_ptr);
    if (py_node) {
      PyDict_SetItemString(py_locals, "node", py_node);
      PyDict_SetItemString(py_locals, "self_node", py_node);
      PyDict_SetItemString(py_globals, "node", py_node);
      PyDict_SetItemString(py_globals, "self_node", py_node);
      Py_DECREF(py_node);
    }

    PointerRNA tree_ptr = RNA_id_pointer_create(&ntree->id);
    PyObject *py_tree = pyrna_struct_CreatePyObject(&tree_ptr);
    if (py_tree) {
      PyDict_SetItemString(py_locals, "tree", py_tree);
      PyDict_SetItemString(py_globals, "tree", py_tree);
      Py_DECREF(py_tree);
    }
  }

  if (ok) {
    PyObject *retval = PyRun_String(
        script.c_str(), Py_file_input, py_globals, py_locals);
    if (retval == nullptr) {
      ok = false;
      if (ReportList *wm_reports = C ? CTX_wm_reports(C) : nullptr) {
        BPy_errors_to_report(wm_reports);
      }
      else {
        PyC_Err_CaptureSystemExitCode();
      }
      PyErr_Print();
    }
    else {
      Py_DECREF(retval);
    }
  }

  /* Harvest result GeometrySet from the `geometry` name (preferred), else `geo`. */
  {
    PyObject *py_result = nullptr;
    if (py_locals) {
      py_result = PyDict_GetItemString(py_locals, "geometry");
      if (!py_result) {
        py_result = PyDict_GetItemString(py_locals, "geo");
      }
    }
    if (py_result && PyObject_TypeCheck(py_result, &bpy_geometry_set_Type)) {
      BPy_GeometrySet *gs = reinterpret_cast<BPy_GeometrySet *>(py_result);
      geometry_io = std::move(gs->geometry);
      new (&gs->geometry) GeometrySet();
    }
    else {
      /* Script rebound `geometry` away from a GeometrySet; keep empty output. */
      geometry_io = GeometrySet();
    }
  }

  Py_XDECREF(py_geo);
  Py_XDECREF(py_locals);
  Py_XDECREF(py_globals);
  PyC_MainModule_Restore(main_mod);

  if (context_set && (C != C_prev)) {
    BPY_context_update(C_prev);
  }
  bpy_context_clear(C, &gilstate);

  return ok;
}

}  // namespace blender
