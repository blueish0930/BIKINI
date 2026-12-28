/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* Image Process: Rasterize Setup — binds projection Space (World / UV / Camera) and rasterizer
 * options onto incoming Geometry so downstream Rasterize Geometry and Rasterize Curves share a
 * single, consistent projection setup. */

#include <memory>
#include <string>

#include "BLI_listbase.hh"
#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_string_ref.hh"

#include "DNA_node_types.h"
#include "DNA_object_types.h"

#include "BKE_geometry_set.hh"
#include "BKE_node.hh"
#include "BKE_node_runtime.hh"

#include "BLT_translation.hh"
#include "RNA_types.hh"

#include "COM_input_descriptor.hh"
#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "NOD_image_geometry_cache.hh"
#include "NOD_menu_value.hh"
#include "NOD_socket_declarations.hh"
#include "NOD_socket_declarations_geometry.hh"

#include "node_image_util.hh"

namespace blender::nodes::node_image_rasterize_setup_cc {

using namespace blender::compositor;
using namespace blender::nodes::image_geometry_cache;

static const EnumPropertyItem space_items[] = {
    {int(RasterizeSpace::World),
     "WORLD",
     0,
     N_("World Space"),
     N_("Orthographic projection along a world-space ray or auto-fitted bounds")},
    {int(RasterizeSpace::UV),
     "UV",
     0,
     N_("UV Space"),
     N_("Unwrap mesh onto the image canvas using a Face Corner UV map")},
    {int(RasterizeSpace::Camera),
     "CAMERA",
     0,
     N_("Camera Space"),
     N_("Project using a Blender Camera object (perspective or orthographic)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem fit_mode_items[] = {
    {int(RasterizeFitMode::Manual),
     "MANUAL",
     0,
     N_("Manual"),
     N_("Use Ray Origin, Ray Direction, and Size")},
    {int(RasterizeFitMode::FitUniform),
     "FIT_UNIFORM",
     0,
     N_("Fit Uniform"),
     N_("Auto-fit geometry bounds along Ray Direction preserving aspect ratio")},
    {int(RasterizeFitMode::Stretch),
     "STRETCH",
     0,
     N_("Stretch"),
     N_("Auto-fit geometry bounds along Ray Direction stretching to fill canvas")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem face_cull_items[] = {
    {int(RasterizeFaceCull::None), "NONE", 0, N_("None"), N_("Render both front and back faces")},
    {int(RasterizeFaceCull::Back), "BACK", 0, N_("Back"), N_("Cull back-facing triangles")},
    {int(RasterizeFaceCull::Front), "FRONT", 0, N_("Front"), N_("Cull front-facing triangles")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem depth_mode_items[] = {
    {int(RasterizeDepthMode::Closest),
     "CLOSEST",
     0,
     N_("Closest"),
     N_("Keep surfaces closest to the viewer")},
    {int(RasterizeDepthMode::Farthest),
     "FARTHEST",
     0,
     N_("Farthest"),
     N_("Keep surfaces farthest from the viewer")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem blend_mode_items[] = {
    {int(RasterizeBlendMode::Replace),
     "REPLACE",
     0,
     N_("Replace"),
     N_("Standard depth-tested opaque rasterization")},
    {int(RasterizeBlendMode::Additive),
     "ADDITIVE",
     0,
     N_("Additive"),
     N_("Disable depth testing and add overlapping fragments linearly (for optical caustics and "
        "lens flares)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static RasterizeSpace space_from_node(const bNode *node)
{
  if (!node) {
    return RasterizeSpace::World;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Space" && s.default_value) {
      return RasterizeSpace(s.default_value_typed<bNodeSocketValueMenu>()->value);
    }
  }
  return RasterizeSpace::World;
}

static RasterizeFitMode fit_mode_from_node(const bNode *node)
{
  if (!node) {
    return RasterizeFitMode::Manual;
  }
  for (const bNodeSocket &s : node->inputs) {
    if (s.type == SOCK_MENU && StringRef(s.identifier) == "Fit Mode" && s.default_value) {
      return RasterizeFitMode(s.default_value_typed<bNodeSocketValueMenu>()->value);
    }
  }
  return RasterizeFitMode::Manual;
}

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  const bNode *node = b.node_or_null();
  const RasterizeSpace space = space_from_node(node);
  const RasterizeFitMode fit_mode = fit_mode_from_node(node);

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .structure_type(StructureType::Single)
      .compositor_realization_mode(CompositorInputRealizationMode::None)
      .description("Geometry to attach the rasterize projection setup to");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .structure_type(StructureType::Single)
      .align_with_previous()
      .description(
          "Geometry carrying the attached Rasterize Setup for Rasterize Geometry and Rasterize "
          "Curves");

  b.add_input<decl::Menu>("Space"_ustr)
      .default_value(RasterizeSpace::World)
      .static_items(space_items)
      .structure_type(StructureType::Single)
      .description("Projection space for downstream Rasterize Geometry and Rasterize Curves");

  b.add_input<decl::Menu>("Fit Mode"_ustr)
      .default_value(RasterizeFitMode::Manual)
      .static_items(fit_mode_items)
      .available(space == RasterizeSpace::World)
      .structure_type(StructureType::Single)
      .description("Manual uses Ray Origin & Size; Fit modes auto-fit bounds along Ray Direction");

  b.add_input<decl::Vector>("Ray Origin"_ustr)
      .default_value({0.0f, 0.0f, 0.0f})
      .subtype(PROP_TRANSLATION)
      .available(space == RasterizeSpace::World && fit_mode == RasterizeFitMode::Manual)
      .structure_type(StructureType::Single)
      .description("World-space center of the orthographic projection");

  b.add_input<decl::Vector>("Ray Direction"_ustr)
      .default_value({0.0f, 0.0f, -1.0f})
      .available(space == RasterizeSpace::World)
      .structure_type(StructureType::Single)
      .description("World-space orthographic viewing direction");

  b.add_input<decl::Float>("Size"_ustr)
      .default_value(2.0f)
      .min(0.001f)
      .available(space == RasterizeSpace::World && fit_mode == RasterizeFitMode::Manual)
      .structure_type(StructureType::Single)
      .description("World-space width of the orthographic view");

  b.add_input<decl::String>("UV Map"_ustr)
      .default_value("")
      .available(space == RasterizeSpace::UV)
      .structure_type(StructureType::Single)
      .description("UV map attribute name (empty uses active UV map)");

  b.add_input<decl::Bool>("Flatten UV Z"_ustr)
      .default_value(true)
      .available(space == RasterizeSpace::UV)
      .structure_type(StructureType::Single)
      .description("Flatten UV triangles to Z=0 so faces are never clipped by world Z");

  b.add_input<decl::Object>("Camera"_ustr)
      .available(space == RasterizeSpace::Camera)
      .structure_type(StructureType::Single)
      .description("Camera object for Camera Space projection (empty uses active scene camera)");

  {
    auto &opts = b.add_panel("Options"_ustr)
                     .default_closed(true)
                     .description("Hardware rasterization culling and depth test options");
    opts.add_input<decl::Menu>("Face Culling"_ustr)
        .default_value(RasterizeFaceCull::None)
        .static_items(face_cull_items)
        .structure_type(StructureType::Single)
        .description("Hardware triangle face culling mode");
    opts.add_input<decl::Menu>("Depth Mode"_ustr)
        .default_value(RasterizeDepthMode::Closest)
        .static_items(depth_mode_items)
        .structure_type(StructureType::Single)
        .description("Keep closest or farthest surface at each pixel");
    opts.add_input<decl::Menu>("Blend Mode"_ustr)
        .default_value(RasterizeBlendMode::Replace)
        .static_items(blend_mode_items)
        .structure_type(StructureType::Single)
        .description("Replace uses depth testing; Additive sums overlapping fragments linearly");
  }
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (!ntree || !node) {
    return;
  }
  const RasterizeSpace space = space_from_node(node);
  const RasterizeFitMode fit_mode = fit_mode_from_node(node);
  for (bNodeSocket &sock : node->inputs) {
    const StringRef id(sock.identifier);
    if (id == "Fit Mode" || id == "Ray Direction") {
      bke::node_set_socket_availability(*ntree, sock, space == RasterizeSpace::World);
    }
    else if (id == "Ray Origin" || id == "Size") {
      bke::node_set_socket_availability(
          *ntree, sock, space == RasterizeSpace::World && fit_mode == RasterizeFitMode::Manual);
    }
    else if (id == "UV Map" || id == "Flatten UV Z") {
      bke::node_set_socket_availability(*ntree, sock, space == RasterizeSpace::UV);
    }
    else if (id == "Camera") {
      bke::node_set_socket_availability(*ntree, sock, space == RasterizeSpace::Camera);
    }
  }
}

class RasterizeSetupOperation : public NodeOperation {
 public:
  RasterizeSetupOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &geo_desc = this->get_input_descriptor("Geometry");
    geo_desc.skip_type_conversion = true;
    geo_desc.expects_single_value = true;
    geo_desc.realization_mode = InputRealizationMode::None;
  }

  void execute() override
  {
    Result &geo_out = this->get_result("Geometry");
    if (!geo_out.should_compute()) {
      return;
    }

    const Result &geo_in = this->get_input("Geometry");
    std::shared_ptr<bke::GeometrySet> out_geo;
    if (geo_in.type() == ResultType::Geometry && geo_in.is_allocated()) {
      if (const bke::GeometrySet *src = geo_in.get_single_value<GeometryPtr>().get()) {
        out_geo = std::make_shared<bke::GeometrySet>(*src);
      }
    }
    if (!out_geo) {
      out_geo = std::make_shared<bke::GeometrySet>();
    }

    RasterizeSetupData setup;
    if (this->has_input("Space")) {
      setup.space = RasterizeSpace(
          this->get_input("Space").get_single_value_default<MenuValue>().value);
    }
    if (this->has_input("Fit Mode")) {
      setup.fit_mode = RasterizeFitMode(
          this->get_input("Fit Mode").get_single_value_default<MenuValue>().value);
    }
    if (this->has_input("Ray Origin")) {
      setup.ray_origin = this->get_input("Ray Origin").get_single_value_default<float3>();
    }
    if (this->has_input("Ray Direction")) {
      setup.ray_direction = this->get_input("Ray Direction").get_single_value_default<float3>();
    }
    if (this->has_input("Size")) {
      setup.size = math::max(this->get_input("Size").get_single_value_default<float>(), 1e-4f);
    }
    if (this->has_input("UV Map")) {
      setup.uv_map = this->get_input("UV Map").get_single_value_default<std::string>();
    }
    if (this->has_input("Flatten UV Z")) {
      setup.flatten_uv_z = this->get_input("Flatten UV Z").get_single_value_default<bool>();
    }
    if (this->has_input("Camera")) {
      setup.camera = this->get_input("Camera").get_single_value_default<Object *>();
    }
    if (this->has_input("Face Culling")) {
      setup.face_cull = RasterizeFaceCull(
          this->get_input("Face Culling").get_single_value_default<MenuValue>().value);
    }
    if (this->has_input("Depth Mode")) {
      setup.depth_mode = RasterizeDepthMode(
          this->get_input("Depth Mode").get_single_value_default<MenuValue>().value);
    }
    if (this->has_input("Blend Mode")) {
      setup.blend_mode = RasterizeBlendMode(
          this->get_input("Blend Mode").get_single_value_default<MenuValue>().value);
    }

    std::shared_ptr<const bke::GeometrySet> const_geo = std::move(out_geo);
    store_rasterize_setup(const_geo, setup);

    geo_out.allocate_single_value();
    geo_out.set_single_value(std::move(const_geo));
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new RasterizeSetupOperation(context, node);
}

static void node_register()
{
  static bke::bNodeType ntype;
  img_node_type_base(&ntype, "ImageNodeRasterizeSetup"_ustr);
  ntype.ui_name = "Rasterize Setup";
  ntype.ui_description =
      "Attach projection space (World, UV, or Camera) and rasterization options onto Geometry "
      "for Rasterize Geometry and Rasterize Curves";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_rasterize_setup_cc
