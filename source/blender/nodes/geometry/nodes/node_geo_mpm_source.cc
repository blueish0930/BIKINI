/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "RNA_enum_types.hh"

#include "node_geo_mpm_world.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_mpm_source_cc {

static const EnumPropertyItem emit_mode_items[] = {
    {int(geometry::MpmEmitMode::InitialFill),
     "INITIAL_FILL",
     0,
     N_("Initial Fill"),
     N_("Seed particles once on the initial simulation frame inside the source geometry")},
    {int(geometry::MpmEmitMode::Continuous),
     "CONTINUOUS",
     0,
     N_("Continuous Emitter"),
     N_("Emit new particles into the simulation every active frame")},
    {int(geometry::MpmEmitMode::Drain),
     "DRAIN",
     0,
     N_("Drain (Sink)"),
     N_("Delete particles that enter the source geometry volume each step")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem fill_method_items[] = {
    {int(geometry::MpmFillMethod::Volume),
     "VOLUME",
     0,
     N_("Volume"),
     N_("Fill the closed interior volume of the source geometry uniformly with particles")},
    {int(geometry::MpmFillMethod::Surface),
     "SURFACE",
     0,
     N_("Surface"),
     N_("Seed a shell of particles along the source surface within Surface Thickness")},
    {int(geometry::MpmFillMethod::Points),
     "POINTS",
     0,
     N_("Points"),
     N_("Ingest existing vertices or point cloud points directly as MPM particles")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem packing_items[] = {
    {int(geometry::MpmPackingMode::JitteredGrid),
     "JITTERED_GRID",
     0,
     N_("Jittered Grid"),
     N_("Uniform Cartesian lattice with deterministic random jitter")},
    {int(geometry::MpmPackingMode::BCCLattice),
     "BCC_LATTICE",
     0,
     N_("BCC Lattice"),
     N_("Body-centered cubic lattice packing for isotropic particle distribution")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_output<decl::Bundle>("Source"_ustr)
      .bundle_type(mpm_bundles::mpm_source_bundle_type())
      .description("MPM Source bundle fragment for Join Bundle and MPM Solver");

  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::PointCloud,
                       GeometryComponent::Type::Volume})
      .description("Source mesh, point cloud, or SDF volume defining the emission or drain region");
  b.add_input<decl::Bundle>("Material"_ustr)
      .bundle_type(mpm_bundles::mpm_material_bundle_type())
      .usage_by_menu("Emit Mode"_ustr,
                     {int(geometry::MpmEmitMode::InitialFill),
                      int(geometry::MpmEmitMode::Continuous)})
      .description("Optional MPM Material bundle assigning constitutive behavior to emitted particles");
  b.add_input<decl::Menu>("Emit Mode"_ustr)
      .static_items(emit_mode_items)
      .default_value(MenuValue(geometry::MpmEmitMode::InitialFill))
      .optional_label()
      .description("Whether this source seeds initially, emits continuously, or acts as a drain");
  b.add_input<decl::Menu>("Fill Method"_ustr)
      .static_items(fill_method_items)
      .default_value(MenuValue(geometry::MpmFillMethod::Volume))
      .optional_label()
      .usage_by_menu("Emit Mode"_ustr,
                     {int(geometry::MpmEmitMode::InitialFill),
                      int(geometry::MpmEmitMode::Continuous)})
      .description("How particles are sampled from the input source geometry");
  b.add_input<decl::Menu>("Packing"_ustr)
      .static_items(packing_items)
      .default_value(MenuValue(geometry::MpmPackingMode::JitteredGrid))
      .optional_label()
      .usage_by_menu("Emit Mode"_ustr,
                     {int(geometry::MpmEmitMode::InitialFill),
                      int(geometry::MpmEmitMode::Continuous)})
      .description("Lattice arrangement used when sampling volume or surface particles");
  b.add_input<decl::Vector>("Velocity"_ustr)
      .default_value(float3(0.0f))
      .subtype(PROP_VELOCITY)
      .usage_by_menu("Emit Mode"_ustr,
                     {int(geometry::MpmEmitMode::InitialFill),
                      int(geometry::MpmEmitMode::Continuous)})
      .description("Initial velocity vector assigned to newly emitted particles");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(10.0f)
      .step(0.005f)
      .subtype(PROP_DISTANCE)
      .usage_by_menu("Emit Mode"_ustr,
                     {int(geometry::MpmEmitMode::InitialFill),
                      int(geometry::MpmEmitMode::Continuous)})
      .description("Particle spacing override in meters (0 = inherit Particle Separation from MPM Container)");

  {
    auto &sampling = b.add_panel("Sampling"_ustr)
                         .default_closed(true)
                         .description("Jitter, surface shell thickness, random seed, and particle budget");
    sampling.add_input<decl::Float>("Jitter"_ustr)
        .default_value(0.25f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Emit Mode"_ustr,
                       {int(geometry::MpmEmitMode::InitialFill),
                        int(geometry::MpmEmitMode::Continuous)})
        .description("Random positional perturbation relative to particle spacing");
    sampling.add_input<decl::Float>("Surface Thickness"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .max(5.0f)
        .subtype(PROP_DISTANCE)
        .usage_by_menu("Fill Method"_ustr, int(geometry::MpmFillMethod::Surface))
        .description("Shell thickness in meters when Fill Method is set to Surface");
    sampling.add_input<decl::Int>("Seed"_ustr)
        .default_value(0)
        .min(0)
        .usage_by_menu("Emit Mode"_ustr,
                       {int(geometry::MpmEmitMode::InitialFill),
                        int(geometry::MpmEmitMode::Continuous)})
        .description("Random seed controlling jittered particle placement");
    sampling.add_input<decl::Int>("Max Particles"_ustr)
        .default_value(5000000)
        .min(1)
        .max(50000000)
        .usage_by_menu("Emit Mode"_ustr,
                       {int(geometry::MpmEmitMode::InitialFill),
                        int(geometry::MpmEmitMode::Continuous)})
        .description("Maximum number of particles this source may generate per emission");
  }
}

static bool extract_material_bundle(const Bundle *mat_bundle, geometry::MpmMaterialDesc &r_mat)
{
  if (!mat_bundle) {
    return false;
  }
  if (mat_bundle->type() == std::optional<StringRef>("MpmMaterial")) {
    r_mat = mpm_world::read_mpm_material_from_bundle(*mat_bundle);
    return true;
  }
  bool found = false;
  foreach_nested_bundle_item(
      *mat_bundle, [&](const Span<BundleKey> /*path*/, const BundleItemValue &value) {
        if (found) {
          return;
        }
        if (const BundlePtr *child_ptr = value.as_pointer<BundlePtr>()) {
          if (*child_ptr && (*child_ptr)->type() == std::optional<StringRef>("MpmMaterial")) {
            r_mat = mpm_world::read_mpm_material_from_bundle(**child_ptr);
            found = true;
          }
        }
      });
  return found;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet src_geo = mpm_world::realize_geometry_for_mpm(
      params.extract_input<GeometrySet>("Geometry"_ustr));
  BundlePtr mat_bundle_in = params.extract_input<BundlePtr>("Material"_ustr);

  geometry::MpmSourceDesc src;
  src.geometry = src_geo;
  src.has_explicit_material = extract_material_bundle(mat_bundle_in.get(), src.material);
  src.emit_mode = geometry::MpmEmitMode(params.extract_input<MenuValue>("Emit Mode"_ustr).value);
  src.fill_method = geometry::MpmFillMethod(
      params.extract_input<MenuValue>("Fill Method"_ustr).value);
  src.packing = geometry::MpmPackingMode(params.extract_input<MenuValue>("Packing"_ustr).value);
  src.initial_velocity = params.extract_input<float3>("Velocity"_ustr);
  src.particle_separation_override = std::max(
      params.extract_input<float>("Particle Separation"_ustr), 0.0f);
  src.jitter = std::clamp(params.extract_input<float>("Jitter"_ustr), 0.0f, 1.0f);
  src.surface_thickness = std::max(params.extract_input<float>("Surface Thickness"_ustr), 1e-4f);
  src.seed = params.extract_input<int>("Seed"_ustr);
  src.max_particles = std::max(params.extract_input<int>("Max Particles"_ustr), 1);

  if (params.output_is_required("Source"_ustr)) {
    const std::string key = mpm_world::make_unique_mpm_key(mpm_world::prefix_source, params);

    BundlePtr mat_inner_ptr = Bundle::create();
    Bundle &mat_inner = mat_inner_ptr.ensure_mutable_inplace();
    mpm_world::write_mpm_material_to_bundle(mat_inner, key + "_mat", src.material);
    mat_inner.ensure_owns_direct_data();

    BundlePtr inner_ptr = Bundle::create();
    Bundle &inner = inner_ptr.ensure_mutable_inplace();
    mpm_world::bundle_set_type(inner, "MpmSource");
    mpm_world::bundle_set_val<std::string>(inner, "Source Key", SOCK_STRING, key);
    mpm_world::bundle_set_val<GeometrySet>(inner, "Geometry", SOCK_GEOMETRY, src_geo);
    mpm_world::bundle_set_val<bool>(
        inner, "Has Explicit Material", SOCK_BOOLEAN, src.has_explicit_material);
    mpm_world::bundle_set_nested(inner, "Material", std::move(mat_inner_ptr));
    mpm_world::bundle_set_val<int>(inner, "Emit Mode", SOCK_INT, int(src.emit_mode));
    mpm_world::bundle_set_val<int>(inner, "Fill Method", SOCK_INT, int(src.fill_method));
    mpm_world::bundle_set_val<int>(inner, "Packing", SOCK_INT, int(src.packing));
    mpm_world::bundle_set_val<float3>(inner, "Velocity", SOCK_VECTOR, src.initial_velocity);
    mpm_world::bundle_set_val<float>(
        inner, "Particle Separation", SOCK_FLOAT, src.particle_separation_override);
    mpm_world::bundle_set_val<float>(inner, "Jitter", SOCK_FLOAT, src.jitter);
    mpm_world::bundle_set_val<float>(inner, "Surface Thickness", SOCK_FLOAT, src.surface_thickness);
    mpm_world::bundle_set_val<int>(inner, "Seed", SOCK_INT, src.seed);
    mpm_world::bundle_set_val<int>(inner, "Max Particles", SOCK_INT, src.max_particles);
    inner.ensure_owns_direct_data();

    BundlePtr outer_ptr = Bundle::create();
    Bundle &outer = outer_ptr.ensure_mutable_inplace();
    mpm_world::bundle_set_nested(outer, key, std::move(inner_ptr));
    outer.ensure_owns_direct_data();
    params.set_output("Source"_ustr, std::move(outer_ptr));
  }
}

static void node_register()
{
  static bke::bNodeType ntype;
  geo_node_type_base(&ntype, "GeometryNodeMpmSource"_ustr);
  ntype.ui_name = "MPM Source";
  ntype.ui_description =
      "Emit or drain MPM particles from mesh, point cloud, or volume geometry with an optional MPM Material";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mpm_source_cc
