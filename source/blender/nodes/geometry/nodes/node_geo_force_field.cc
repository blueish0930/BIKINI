/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include <cmath>
#include <mutex>

#include "DNA_object_force_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "BLI_hash_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_rand_c.hh"

#include "BKE_effect.h"
#include "BKE_modifier.hh"
#include "BKE_object.hh"

#include "DEG_depsgraph_query.hh"

#include "NOD_rna_define.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_force_field_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Object>("Object"_ustr)
      .optional_label()
      .description("Force Field object to evaluate");
  auto &position = b.add_input<decl::Vector>("Position"_ustr)
                       .default_input_type(NODE_DEFAULT_INPUT_POSITION_FIELD)
                       .structure_type(StructureType::Dynamic)
                       .description("Position at which to evaluate the force field");
  auto &velocity = b.add_input<decl::Vector>("Velocity"_ustr)
                       .default_value({0.0f, 0.0f, 0.0f})
                       .hide_value()
                       .structure_type(StructureType::Dynamic)
                       .description(
                           "Velocity of the evaluated point, used by velocity-dependent force "
                           "fields such as Drag, Harmonic, Magnetic, and Flow");

  const std::array<int, 2> dynamic_inputs = {position.index(), velocity.index()};
  b.add_output<decl::Vector>("Force"_ustr)
      .inferred_structure_type(dynamic_inputs)
      .propagate_references(dynamic_inputs)
      .description("Evaluated force vector");
}

static void node_layout(ui::Layout &layout, bContext * /*C*/, PointerRNA *ptr)
{
  layout.prop(ptr, "transform_space", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);
}

static void node_init(bNodeTree * /*tree*/, bNode *node)
{
  node->custom1 = GEO_NODE_TRANSFORM_SPACE_RELATIVE;
}

class ForceFieldFunction : public mf::MultiFunction {
 private:
  Depsgraph *depsgraph_;
  Scene *scene_;
  Object *object_;
  PartDeflect pd_;
  SurfaceModifierData *surmd_;
  int eff_flag_;
  uint cfra_;
  float vel_to_frame_;
  bool use_relative_;
  float4x4 self_to_world_;
  float4x4 world_to_self_;
  mutable std::mutex texture_mutex_;
  mf::Signature signature_;

 public:
  ForceFieldFunction(Depsgraph *depsgraph,
                     Scene *scene,
                     Object *object,
                     const PartDeflect &pd,
                     SurfaceModifierData *surmd,
                     const int eff_flag,
                     const uint cfra,
                     const float vel_to_frame,
                     const bool use_relative,
                     const float4x4 &self_to_world,
                     const float4x4 &world_to_self)
      : depsgraph_(depsgraph),
        scene_(scene),
        object_(object),
        pd_(pd),
        surmd_(surmd),
        eff_flag_(eff_flag),
        cfra_(cfra),
        vel_to_frame_(vel_to_frame),
        use_relative_(use_relative),
        self_to_world_(self_to_world),
        world_to_self_(world_to_self)
  {
    /* Avoid per-point scene collider rebuilding when no collider cache is provided. */
    pd_.flag &= ~PFIELD_VISIBILITY;

    mf::SignatureBuilder builder{"Force Field", signature_};
    builder.single_input<float3>("Position");
    builder.single_input<float3>("Velocity");
    builder.single_output<float3>("Force");
    this->set_signature(&signature_);
  }

  void call(const IndexMask &mask, mf::Params params, mf::Context /*context*/) const override
  {
    const VArray<float3> &positions = params.readonly_single_input<float3>(0, "Position");
    const VArray<float3> &velocities = params.readonly_single_input<float3>(1, "Velocity");
    MutableSpan<float3> forces = params.uninitialized_single_output<float3>(2, "Force");

    if (object_ == nullptr || pd_.forcefield == PFIELD_NULL) {
      index_mask::masked_fill(forces, float3(0.0f), mask);
      return;
    }

    /* `do_texture_effector` calls `multitex_ext` with hardcoded thread 0, which is not thread-safe
     * for procedural noise textures. Serialize texture force field calls across threads. */
    std::unique_lock<std::mutex> tex_lock;
    if (pd_.forcefield == PFIELD_TEXTURE) {
      tex_lock = std::unique_lock<std::mutex>(texture_mutex_);
    }

    PartDeflect local_pd = pd_;
    EffectorCache local_eff{};
    local_eff.depsgraph = depsgraph_;
    local_eff.scene = scene_;
    local_eff.ob = object_;
    local_eff.psys = nullptr;
    local_eff.surmd = surmd_;
    local_eff.pd = &local_pd;
    local_eff.flag = eff_flag_;
    local_eff.frame = float(cfra_);

    const bool use_noise = local_pd.f_noise > 0.0f;
    RNG *local_rng = use_noise ? BLI_rng_new(uint(local_pd.seed) + cfra_) : nullptr;
    local_eff.rng = local_rng;

    ListBaseT<EffectorCache> effectors{&local_eff, &local_eff};

    const float3x3 self_to_world_3x3 = float3x3(self_to_world_);
    const float3x3 world_to_self_3x3 = float3x3(world_to_self_);

    mask.foreach_index([&](const int64_t i) {
      float3 loc = positions[i];
      float3 vel = velocities[i];

      if (use_relative_) {
        loc = math::transform_point(self_to_world_, loc);
        vel = self_to_world_3x3 * vel;
      }

      if (use_noise) {
        const uint point_seed = BLI_hash_int_3d(
            uint(local_pd.seed), cfra_, uint(i));
        BLI_rng_srandom(local_rng, point_seed);
      }

      EffectedPoint point{};
      point.loc = loc;
      point.vel = vel;
      point.ave = nullptr;
      point.rot = nullptr;
      point.vel_to_sec = 1.0f;
      point.vel_to_frame = vel_to_frame_;
      point.size = 0.0f;
      point.charge = 1.0f;
      point.flag = 0;
      point.index = int(i);
      point.psys = nullptr;

      float3 world_force(0.0f);
      BKE_effectors_apply(&effectors, nullptr, nullptr, &point, world_force, nullptr, nullptr);

      if (use_relative_) {
        forces[i] = world_to_self_3x3 * world_force;
      }
      else {
        forces[i] = world_force;
      }
    });

    if (local_rng != nullptr) {
      BLI_rng_free(local_rng);
    }
  }

  void hash_unique(UniqueHashBytes &hash) const override
  {
    static constexpr int8_t id = 0;
    hash.add(&id);
    hash.add(object_);
    hash.add(pd_.forcefield);
    hash.add(pd_.shape);
    hash.add(pd_.falloff);
    hash.add(pd_.flag);
    hash.add(pd_.zdir);
    hash.add(pd_.tex_mode);
    hash.add(pd_.f_strength);
    hash.add(pd_.f_damp);
    hash.add(pd_.f_flow);
    hash.add(pd_.f_size);
    hash.add(pd_.f_power);
    hash.add(pd_.f_power_r);
    hash.add(pd_.maxdist);
    hash.add(pd_.mindist);
    hash.add(pd_.maxrad);
    hash.add(pd_.minrad);
    hash.add(pd_.f_noise);
    hash.add(pd_.seed);
    hash.add(pd_.tex);
    hash.add(pd_.f_source);
    hash.add(cfra_);
    hash.add(use_relative_);
    hash.add(self_to_world_);
    hash.add(world_to_self_);
  }
};

static void node_geo_exec(GeoNodeExecParams params)
{
  const bool transform_space_relative = (params.node().custom1 ==
                                         GEO_NODE_TRANSFORM_SPACE_RELATIVE);

  Object *object = params.extract_input<Object *>("Object"_ustr);
  Depsgraph *depsgraph = const_cast<Depsgraph *>(params.depsgraph());
  if (object != nullptr && !DEG_is_evaluated(object) && depsgraph != nullptr) {
    if (Object *eval_ob = DEG_get_evaluated(depsgraph, object)) {
      object = eval_ob;
    }
  }

  if (object == nullptr) {
    params.set_default_remaining_outputs();
    return;
  }

  if (object->pd == nullptr || object->pd->forcefield == PFIELD_NULL) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("Selected object does not have an active Force Field"));
    params.set_default_remaining_outputs();
    return;
  }

  if (!DEG_object_transform_is_evaluated(*object)) {
    params.error_message_add(
        NodeWarningType::Error,
        TIP_("Cannot access object's transforms because it's not evaluated yet. "
             "This can happen when there is a dependency cycle"));
    params.set_default_remaining_outputs();
    return;
  }

  bool use_relative = false;
  float4x4 self_to_world = float4x4::identity();
  float4x4 world_to_self = float4x4::identity();
  if (transform_space_relative) {
    const Object *self_object = params.self_object();
    if (self_object != nullptr) {
      if (DEG_object_transform_is_evaluated(*self_object)) {
        use_relative = true;
        self_to_world = self_object->object_to_world();
        world_to_self = self_object->world_to_object();
      }
      else {
        params.error_message_add(
            NodeWarningType::Error,
            TIP_("Cannot access object's transforms because it's not evaluated yet. "
                 "This can happen when there is a dependency cycle"));
        params.set_default_remaining_outputs();
        return;
      }
    }
  }

  Scene *scene = depsgraph != nullptr ? DEG_get_evaluated_scene(depsgraph) : nullptr;
  const float ctime = depsgraph != nullptr ? DEG_get_ctime(depsgraph) : 0.0f;
  const uint cfra = uint(std::abs(int(ctime)));
  const float fps = (scene != nullptr && scene->r.frs_sec > 0) ?
                        (float(scene->r.frs_sec) / std::max(scene->r.frs_sec_base, 1e-6f)) :
                        24.0f;
  const float vel_to_frame = 1.0f / fps;

  SurfaceModifierData *surmd = nullptr;
  int eff_flag = 0;
  if (object->pd->shape == PFIELD_SHAPE_SURFACE) {
    surmd = reinterpret_cast<SurfaceModifierData *>(
        BKE_modifiers_findby_type(object, eModifierType_Surface));
    if (object->type == OB_CURVES_LEGACY) {
      eff_flag |= PE_USE_NORMAL_DATA;
    }
  }
  else if (object->pd->shape == PFIELD_SHAPE_POINTS) {
    /* Ensure evaluated mesh wrapper before potential multi-threaded field evaluation. */
    BKE_object_get_evaluated_mesh(object);
  }

  auto position = params.extract_input<bke::SocketValueVariant>("Position"_ustr);
  auto velocity = params.extract_input<bke::SocketValueVariant>("Velocity"_ustr);

  std::string error_message;
  bke::SocketValueVariant force;
  if (!execute_multi_function_on_value_variant(
          std::make_shared<ForceFieldFunction>(depsgraph,
                                               scene,
                                               object,
                                               *object->pd,
                                               surmd,
                                               eff_flag,
                                               cfra,
                                               vel_to_frame,
                                               use_relative,
                                               self_to_world,
                                               world_to_self),
          {&position, &velocity},
          {&force},
          params.user_data(),
          error_message))
  {
    params.set_default_remaining_outputs();
    params.error_message_add(NodeWarningType::Error, std::move(error_message));
    return;
  }

  params.set_output("Force"_ustr, std::move(force));
}

static void node_rna(StructRNA *srna)
{
  static const EnumPropertyItem transform_space_items[] = {
      {GEO_NODE_TRANSFORM_SPACE_ORIGINAL,
       "ORIGINAL",
       0,
       "Original",
       "Evaluate the force field directly in world space"},
      {GEO_NODE_TRANSFORM_SPACE_RELATIVE,
       "RELATIVE",
       0,
       "Relative",
       "Evaluate the force field relative to the modified object's transform"},
      {0, nullptr, 0, nullptr, nullptr},
  };

  PropertyRNA *prop = RNA_def_node_enum(
      srna,
      "transform_space",
      "Transform Space",
      "The transformation space used for evaluating the force field",
      transform_space_items,
      NOD_inline_enum_accessors(custom1),
      GEO_NODE_TRANSFORM_SPACE_RELATIVE);
  RNA_def_property_update_runtime(prop, rna_Node_update_relations);
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeForceField"_ustr);
  ntype.ui_name = "Force Field";
  ntype.ui_description = "Evaluate a Force Field object as a vector force field";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.initfunc = node_init;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.draw_buttons = node_layout;
  bke::node_register_type(ntype);

  node_rna(ntype.rna_ext.srna);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_force_field_cc
