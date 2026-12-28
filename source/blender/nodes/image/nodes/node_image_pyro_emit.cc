/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BLI_math_base.hh"
#include "BLI_math_vector_types.hh"

#include "BLT_translation.hh"

#include "COM_node_operation.hh"
#include "COM_result.hh"

#include "NOD_image_pyro_volume3d.hh"
#include "NOD_menu_value.hh"

#include "node_image_util.hh"

#include <algorithm>
#include <cmath>
#include "BLI_math_vector.hh"
#include "COM_context.hh"

namespace blender::nodes::node_image_pyro_emit_cc {

enum class PyroEmitShape : int {
  Sphere = 0,
  Hemisphere = 1,
  Box = 2,
  Cylinder = 3,
  BurstTrail = 4,
};

static const EnumPropertyItem shape_items[] = {
    {int(PyroEmitShape::Sphere), "SPHERE", 0, N_("Sphere"), N_("3D spherical emitter volume")},
    {int(PyroEmitShape::Hemisphere),
     "HEMISPHERE",
     0,
     N_("Hemisphere"),
     N_("Ground-cut hemispherical blast emitter")},
    {int(PyroEmitShape::Box), "BOX", 0, N_("Box"), N_("3D box emitter volume")},
    {int(PyroEmitShape::Cylinder), "CYLINDER", 0, N_("Cylinder"), N_("Vertical 3D cylinder")},
    {int(PyroEmitShape::BurstTrail),
     "BURST_TRAIL",
     0,
     N_("Burst Trail"),
     N_("Tapered continuous source from Trail Start to the animated Center")},
};

enum class PyroEmitMode : int {
  Add = 0,
  Max = 1,
  Set = 2,
  Burst = 3,
};

static const EnumPropertyItem mode_items[] = {
    {int(PyroEmitMode::Add), "ADD", 0, N_("Add"), N_("Add source emission into existing fields")},
    {int(PyroEmitMode::Max), "MAX", 0, N_("Max"), N_("Take the maximum of existing field and source")},
    {int(PyroEmitMode::Burst),
     "BURST",
     0,
     N_("Burst"),
     N_("Add smoke, expansion and velocity, keep maximum source temperature and fuel")},
    {int(PyroEmitMode::Set), "SET", 0, N_("Set"), N_("Blend/overwrite existing field inside emitter")},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle (creates a fresh volume if unlinked)");
  b.add_output<decl::Bundle>("Volume"_ustr)
      .align_with_previous()
      .description("Output 3D Pyro Volume bundle with emitted fields");
  b.add_input<decl::Int>("Voxel Resolution"_ustr)
      .default_value(160)
      .min(16)
      .max(2048)
      .structure_type(StructureType::Single)
      .description("3D voxel resolution when Volume is unlinked");
  b.add_input<decl::Menu>("Shape"_ustr)
      .default_value(PyroEmitShape::Sphere)
      .static_items(shape_items)
      .structure_type(StructureType::Single)
      .description("3D procedural emitter geometry shape");
  b.add_input<decl::Vector>("Center"_ustr)
      .default_value(float3(0.5f, 0.14f, 0.5f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("Normalized 3D emitter center inside unit domain [0..1]^3");
  b.add_input<decl::Vector>("Radius"_ustr)
      .default_value(float3(0.11f, 0.10f, 0.11f))
      .dimensions(3)
      .min(0.005f)
      .max(1.0f)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("3D emitter radii along X, Y, Z");
  b.add_input<decl::Menu>("Mode"_ustr)
      .default_value(PyroEmitMode::Add)
      .static_items(mode_items)
      .structure_type(StructureType::Single)
      .description("How source emission combines with existing volume fields");
  b.add_input<decl::Float>("Amount"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("Global emission multiplier (animate down to 0 after initial blast frames)");
  b.add_input<decl::Float>("Density Scale"_ustr)
      .default_value(10.0f)
      .min(0.0f)
      .max(200.0f)
      .structure_type(StructureType::Single)
      .description("Smoke density emission rate");
  b.add_input<decl::Float>("Temperature Scale"_ustr)
      .default_value(8.5f)
      .min(0.0f)
      .max(200.0f)
      .translation_context(BLT_I18NCONTEXT_UNIT)
      .structure_type(StructureType::Single)
      .description("Temperature emission strength");
  b.add_input<decl::Float>("Fuel Scale"_ustr)
      .default_value(2.5f)
      .min(0.0f)
      .max(200.0f)
      .structure_type(StructureType::Single)
      .description("Combustible fuel emission strength");
  b.add_input<decl::Float>("Divergence Scale"_ustr)
      .default_value(6.0f)
      .min(-100.0f)
      .max(200.0f)
      .structure_type(StructureType::Single)
      .description("Outward expansion divergence injected during emission");
  b.add_input<decl::Float>("Radial Burst"_ustr)
      .default_value(0.45f)
      .min(-20.0f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("Explosive outward 3D radial velocity pulse");
  b.add_input<decl::Vector>("Source Velocity"_ustr)
      .default_value(float3(0.0f, 0.15f, 0.0f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("Directional 3D velocity injected inside emitter");
  b.add_input<decl::Float>("Velocity Noise"_ustr)
      .default_value(0.75f)
      .min(0.0f)
      .max(50.0f)
      .structure_type(StructureType::Single)
      .description("3D velocity burst noise creating organic cauliflower lobes from frame 1");
  b.add_input<decl::Float>("Noise Scale"_ustr)
      .default_value(10.0f)
      .min(0.1f)
      .max(100.0f)
      .structure_type(StructureType::Single)
      .description("3D emitter surface and velocity noise frequency");
  b.add_input<decl::Float>("Noise Amplitude"_ustr)
      .default_value(0.65f)
      .min(0.0f)
      .max(5.0f)
      .structure_type(StructureType::Single)
      .description("3D emitter boundary erosion noise amplitude");
  b.add_input<decl::Float>("Noise Seed"_ustr)
      .default_value(0.0f)
      .structure_type(StructureType::Single)
      .description("Noise seed / time offset");

  b.add_input<decl::Vector>("Trail Start"_ustr)
      .default_value(float3(0.5f, 0.05f, 0.5f))
      .dimensions(3)
      .subtype(PROP_XYZ)
      .structure_type(StructureType::Single)
      .description("Base of a Burst Trail. Animate Center to extend the tip");
  b.add_input<decl::Float>("Trail Base Scale"_ustr)
      .default_value(0.65f)
      .min(0.05f)
      .max(2.0f)
      .structure_type(StructureType::Single)
      .description("Radius at the base relative to the tip, for Burst Trail only");
}

using namespace blender::compositor;

class PyroEmitOperation : public NodeOperation {
 public:
  PyroEmitOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &desc = this->get_input_descriptor("Volume"_ustr);
    desc.skip_type_conversion = true;
    desc.expects_single_value = true;
    desc.realization_mode = InputRealizationMode::None;
  }

  void execute() override
  {
    Result &out_res = this->get_result("Volume"_ustr);
    if (!this->is_result_needed("Volume"_ustr)) {
      return;
    }

    pyro3d::PyroVolumeDataPtr in_vol = pyro3d::extract_volume(this->get_input("Volume"_ustr));
    int res_dim = 128;
    if (const bNodeSocket *rs = this->node().input_by_identifier("Voxel Resolution"_ustr)) {
      if (rs->is_available()) {
        res_dim = this->get_input("Voxel Resolution"_ustr).get_single_value_default<int>();
      }
      else if (const bNodeSocketValueInt *iv = rs->default_value_typed<bNodeSocketValueInt>()) {
        res_dim = iv->value;
      }
    }
    const int shape = this->get_input("Shape"_ustr).get_single_value_default<MenuValue>().value;
    const float3 center = this->get_input("Center"_ustr).get_single_value_default<float3>();
    const float3 radius = this->get_input("Radius"_ustr).get_single_value_default<float3>();
    const int mode = this->get_input("Mode"_ustr).get_single_value_default<MenuValue>().value;
    const float amount = math::max(this->get_input("Amount"_ustr).get_single_value_default<float>(),
                                   0.0f);
    const float d_scale = math::max(
        this->get_input("Density Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float t_scale = math::max(
        this->get_input("Temperature Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float f_scale = math::max(
        this->get_input("Fuel Scale"_ustr).get_single_value_default<float>(), 0.0f);
    const float div_scale = this->get_input("Divergence Scale"_ustr).get_single_value_default<float>();
    const float burst = this->get_input("Radial Burst"_ustr).get_single_value_default<float>();
    const float3 svel = this->get_input("Source Velocity"_ustr).get_single_value_default<float3>();
    const float vnoise = math::max(
        this->get_input("Velocity Noise"_ustr).get_single_value_default<float>(), 0.0f);
    const float nscale = math::max(this->get_input("Noise Scale"_ustr).get_single_value_default<float>(),
                                   0.1f);
    const float namp = math::max(
        this->get_input("Noise Amplitude"_ustr).get_single_value_default<float>(), 0.0f);
    const float nseed = this->get_input("Noise Seed"_ustr).get_single_value_default<float>();

    float4 trail(center.x, center.y, center.z, 1.0f);
    if (shape == int(PyroEmitShape::BurstTrail)) {
      const float3 start = this->get_input("Trail Start"_ustr).get_single_value_default<float3>();
      const float scale = this->get_input("Trail Base Scale"_ustr).get_single_value_default<float>();
      trail = float4(start.x, start.y, start.z, std::clamp(scale, 0.05f, 2.0f));
    }

    pyro3d::PyroVolumeDataPtr out_vol = pyro3d::emit_3d(this->context(),
                                                        in_vol.get(),
                                                        pyro3d::sanitize_voxel_res(res_dim),
                                                        shape,
                                                        center,
                                                        radius,
                                                        mode,
                                                        amount,
                                                        d_scale,
                                                        t_scale,
                                                        f_scale,
                                                        div_scale,
                                                        burst,
                                                        svel,
                                                        vnoise,
                                                        nscale,
                                                        namp,
                                                        nseed,
                                                        trail);
    pyro3d::store_volume(this->context(), out_res, out_vol);
  }
};

static NodeOperation *get_compositor_operation(Context &context, const bNode &node)
{
  return new PyroEmitOperation(context, node);
}

static void node_update(bNodeTree *ntree, bNode *node)
{
  if (ntree == nullptr || node == nullptr) {
    return;
  }
  bNodeSocket *vol_sock = bke::node_find_socket(*node, SOCK_IN, "Volume"_ustr);
  bNodeSocket *res_sock = bke::node_find_socket(*node, SOCK_IN, "Voxel Resolution"_ustr);
  if (vol_sock != nullptr && res_sock != nullptr) {
    /* Inside a simulation zone, Pyro Simulation Output controls Voxel Resolution. */
    bke::node_set_socket_availability(*ntree, *res_sock, !vol_sock->is_directly_linked());
  }
}

enum class BurstPreset : int { Ground = 0, Column = 1, Fan = 2, Air = 3 };
static const EnumPropertyItem burst_items[] = {
    {0, "GROUND", 0, N_("Ground Blast"), N_("Angled crown, side lobes and ground dust")},
    {1, "COLUMN", 0, N_("Rising Column"), N_("Tall narrow hot plume")},
    {2, "FAN", 0, N_("Wide Fan"), N_("Wide lateral burst with a shallow crown")},
    {3, "AIR", 0, N_("Air Burst"), N_("Radial burst without dust or sustained root fire")},
};

static void burst_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();

  b.add_input<decl::Bundle>("Volume"_ustr)
      .description("Input 3D Pyro Volume bundle (creates a fresh volume if unlinked)");
  b.add_output<decl::Bundle>("Volume"_ustr)
      .align_with_previous()
      .description("Output 3D Pyro Volume bundle containing the emitted burst fields");
  b.add_input<decl::Menu>("Preset"_ustr)
      .default_value(BurstPreset::Ground).static_items(burst_items)
      .structure_type(StructureType::Single)
      .description("Explosion burst shape and plume style preset");
  b.add_input<decl::Vector>("Origin"_ustr).default_value(float3(0.61f, 0.064f, 0.5f))
      .dimensions(3).subtype(PROP_XYZ).structure_type(StructureType::Single)
      .description("Normalized 3D burst origin inside unit domain [0..1]^3");
  b.add_input<decl::Int>("Start Frame"_ustr).default_value(1).structure_type(StructureType::Single)
      .description("Frame number when the explosion begins");
  b.add_input<decl::Int>("Duration"_ustr).default_value(6).min(1).max(120)
      .structure_type(StructureType::Single).description("Main trail lifetime in frames");
  b.add_input<decl::Int>("Seed"_ustr).default_value(17).min(0).max(65535)
      .structure_type(StructureType::Single)
      .description("Random seed for burst fragments, trails, and noise variation");
  b.add_input<decl::Int>("Fragments"_ustr).default_value(7).min(0).max(32)
      .structure_type(StructureType::Single).description("Secondary narrow jets");
  b.add_input<decl::Float>("Scale"_ustr).default_value(1.0f).min(0.01f).max(5.0f)
      .description("Overall spatial scale multiplier for the burst size and reach");
  b.add_input<decl::Float>("Tilt"_ustr).default_value(0.0f).min(-180.0f).max(180.0f)
      .description("Counter-clockwise rotation in degrees in the XY plane");
  b.add_input<decl::Float>("Spread"_ustr).default_value(1.0f).min(0.0f).max(4.0f)
      .description("Horizontal spread multiplier for the burst width along X and Z");
  b.add_input<decl::Float>("Impulse"_ustr).default_value(1.0f).min(0.0f).max(5.0f)
      .description("Multiplier for ejection velocity, expansion, and turbulence");
  b.add_input<decl::Float>("Smoke"_ustr).default_value(1.0f).min(0.0f).max(10.0f)
      .description("Smoke density emission multiplier");
  b.add_input<decl::Float>("Fire"_ustr).default_value(1.0f).min(0.0f).max(10.0f)
      .description("Temperature and fuel emission multiplier for flames");
  b.add_input<decl::Float>("Breakup"_ustr).default_value(1.0f).min(0.0f).max(3.0f)
      .description("Noise erosion and turbulent breakup strength on the burst jets");
  b.add_input<decl::Float>("Afterburn"_ustr).default_value(1.0f).min(0.0f).max(3.0f)
      .description("Lifetime of the small secondary root flame");
  b.add_input<decl::Int>("Centers"_ustr).default_value(3).min(1).max(12)
      .structure_type(StructureType::Single).description("Number of independently timed burst centers (CUDA brick pool)");
  b.add_input<decl::Int>("Stagger"_ustr).default_value(2).min(0).max(24)
      .structure_type(StructureType::Single).description("Frames between successive ignitions (CUDA brick pool)");
  b.add_input<decl::Float>("Center Spread"_ustr).default_value(0.065f).min(0.0f).max(0.45f)
      .structure_type(StructureType::Single).description("Radius of secondary burst centers in domain units (CUDA brick pool)");
  b.add_input<decl::Int>("Trail Count"_ustr).default_value(9).min(0).max(48)
      .structure_type(StructureType::Single).description("Separate ballistic smoke paths per center (CUDA brick pool)");
  b.add_input<decl::Int>("Trail Life"_ustr).default_value(11).min(1).max(120)
      .structure_type(StructureType::Single).description("Duration of the secondary smoke paths in frames (CUDA brick pool)");
  b.add_input<decl::Float>("Trail Smoke"_ustr).default_value(0.85f).min(0.0f).max(8.0f)
      .structure_type(StructureType::Single).description("Independent trail density, combined by maximum (CUDA brick pool)");
  b.add_input<decl::Float>("Flame Life"_ustr).default_value(1.35f).min(0.04f).max(8.0f)
      .structure_type(StructureType::Single).description("Seconds to consume one unit of flame (CUDA brick pool)");
  b.add_input<decl::Float>("Burn Expansion"_ustr).default_value(0.7f).min(0.0f).max(8.0f)
      .structure_type(StructureType::Single).description("Additional divergence from burning flame (CUDA brick pool)");
  b.add_input<decl::Float>("Shredding"_ustr).default_value(5.0f).min(0.0f).max(40.0f)
      .structure_type(StructureType::Single).description("Flame-gated velocity breakup (CUDA brick pool)");
  b.add_input<decl::Float>("Micro Detail"_ustr).default_value(1.0f).min(0.0f).max(3.0f)
      .structure_type(StructureType::Single).description("Strength of edge turbulence and volume detail (CUDA brick pool)");
}

class PyroBurstOperation : public NodeOperation {
 public:
  PyroBurstOperation(Context &context, const bNode &node) : NodeOperation(context, node)
  {
    InputDescriptor &desc = this->get_input_descriptor("Volume"_ustr);
    desc.skip_type_conversion = true;
    desc.expects_single_value = true;
    desc.realization_mode = InputRealizationMode::None;
  }

  void execute() override
  {
    Result &result = this->get_result("Volume"_ustr);
    if (!this->is_result_needed("Volume"_ustr)) {
      return;
    }
    auto vol = pyro3d::extract_volume(this->get_input("Volume"_ustr));
    auto scalar = [&](const char *name) { return this->get_input(UString(name)).get_single_value_default<float>(); };
    auto integer = [&](const char *name) { return this->get_input(UString(name)).get_single_value_default<int>(); };
    const int preset = this->get_input("Preset"_ustr).get_single_value_default<MenuValue>().value;
    const float3 origin = this->get_input("Origin"_ustr).get_single_value_default<float3>();
    const int duration = std::clamp(integer("Duration"), 1, 120);
    const float age = float(this->context().get_frame_number()) - float(integer("Start Frame"));
    const float t = 1.0f + age * (6.0f / float(duration));
    const float progress = t < 2 ? (t - 0.75f) * 0.384f : std::min(1.0f, 0.48f + (t - 2) * 0.13f);
    const float width = std::clamp(0.31f + 0.138f * (t - 1), 0.31f, 1.0f);
    const float angle = scalar("Tilt") * 0.01745329252f;
    const float cs = std::cos(angle), sn = std::sin(angle);
    const float spread = std::max(0.0f, scalar("Spread")) * (preset == 1 ? 0.6f : (preset == 2 ? 1.38f : 1.0f));
    const float height = preset == 1 ? 1.24f : (preset == 2 ? 0.7f : 1.0f);
    const float size = std::clamp(scalar("Scale"), 0.01f, 5.0f);
    const float impulse = std::max(0.0f, scalar("Impulse"));
    const float soot = std::max(0.0f, scalar("Smoke"));
    const float fire = std::max(0.0f, scalar("Fire"));
    const float breakup = std::clamp(scalar("Breakup"), 0.0f, 3.0f);
    const float afterburn = std::clamp(scalar("Afterburn"), 0.0f, 3.0f);
    const int seed = std::clamp(integer("Seed"), 0, 65535);
    const float settings[32] = {
        origin.x, origin.y, origin.z, age, float(duration), float(seed), float(preset),
        float(integer("Fragments")), size, angle, spread, impulse, soot, fire, breakup, afterburn,
        float(integer("Centers")), float(integer("Stagger")), scalar("Center Spread"),
        float(integer("Trail Count")), float(integer("Trail Life")), scalar("Trail Smoke"),
        scalar("Flame Life"), scalar("Burn Expansion"), scalar("Shredding"), scalar("Micro Detail")};
    if (auto packed = pyro3d::queue_burst(this->context(), vol.get(), settings)) {
      pyro3d::store_volume(this->context(), result, packed);
      return;
    }
    /* A single clock drives the swept nozzles. Cold soot lobes are
     * independent of fuel. Values are per-frame artistic source weights. */
    struct Jet {
      float x, y, z, r, speed, end, smoke, heat, fuel, expansion;
    };
    static constexpr Jet jets[] = {
        {0,.012f,0,.023f,.08f,4,.32f,3.4f,1.5f,8},
        {-.012f,.001f,0,.078f,.085f,5,.3895f,.16f,.01f,1.4f},
        {-.136f,.21f,.012f,.02976f,1.029f,7,1.2144f,1.549f,.781f,5.2f},
        {-.077f,.219f,-.032f,.02496f,1.05f,7,1.003f,1.856f,.947f,5.1f},
        {-.1435f,.0736f,.0285f,.038f,.73f,6,.97f,1.45f,.979f,5.6f},
        {.021f,.1564f,-.023f,.041f,.82f,7,.58f,2.09f,1.168f,6.1f},
        {.123f,.082f,.016f,.039f,.61f,6,.74f,1.42f,.956f,5.2f},
        {-.036f,.102f,.066f,.033f,.69f,7,.42f,1.91f,1.333f,4.6f},
        {-.018f,.054f,.009f,.028f,.34f,9,.34f,2.009f,1.31f,4.8f},
        {-.104f,.239f,.033f,.01824f,.83f,7,1.03f,1.792f,.794f,4.4f},
        {-.068f,.123f,.059f,.025f,.39f,9,.35f,1.56f,.96f,4.8f},
        {-.129f,.217f,.046f,.026f,.73f,7,2.916f,.05f,0,1},
        {.133f,.101f,.048f,.029f,.36f,6,2.538f,.04f,0,.81f},
        {-.158f,.068f,.061f,.026f,.48f,6,2.322f,.03f,0,1},
        {-.008f,.041f,.047f,.024f,.2f,14,.21f,1.96f,1.41f,3.1f},
    };
    Vector<pyro3d::BurstJet> batch;
    uint32_t state = uint32_t(seed) ^ 0xb1597a21u;
    auto random = [&]() {
      state = state * 1664525u + 1013904223u;
      return float(state >> 8) * (1.0f / 16777216.0f);
    };
    const int count = 15 + std::clamp(integer("Fragments"), 0, 32);
    for (int j = 0; age >= 0 && j < count; j++) {
      Jet jet;
      if (j < 15) {
        jet = jets[j];
      }
      else {
        const float theta = (random() - .5f) * 2.75f + .23f;
        const float reach = .115f + .157f * random();
        jet = {-std::sin(theta) * reach, std::cos(theta) * reach, (random() - .5f) * .19f,
               .007f + .008f * random(), .65f + .48f * random(), 4 + 3 * random(),
               .59f, 1.51f, .53f, 3.2f};
      }
      if (preset == 3 && j >= 2) {
        const float yaw = 2.399963f * j;
        const float radius = std::sqrt(std::max(0.0f, 1.0f - jet.z * jet.z * 45.0f));
        jet.x = .18f * std::cos(yaw) * radius;
        jet.y = .18f * std::sin(yaw) * radius;
      }
      if (t >= (j == 14 ? 1 + 13 * afterburn : jet.end) ||
          (preset == 3 && (j == 1 || j == 14))) {
        continue;
      }
      const float3 move(jet.x * spread, jet.y * height, jet.z * spread);
      const float3 axis(cs * move.x - sn * move.y, sn * move.x + cs * move.y, move.z);
      const float3 tip = origin + axis * (size * .94f * progress);
      const float3 vel = math::normalize(axis) * (.39f * jet.speed * impulse);
      const float3 rad = (j == 0 ? float3(.023f, .018f, .022f) :
                          j == 1 ? float3(.078f, .016f, .075f) :
                                   float3(1.31f * width * jet.r)) * size;
      const float shape = j == 1 ? 1.0f : (j == 0 || (j >= 11 && j <= 13) ? 0.0f : 4.0f);
      batch.append(pyro3d::BurstJet{
          float4(tip, shape), float4(rad, j < 2 ? 0.0f : 3.0f), float4(origin, .76f),
          float4(1.24f * soot * jet.smoke, 2.46f * fire * jet.heat, 2.63f * fire * jet.fuel,
                 impulse * jet.expansion),
          float4(vel, impulse * (j == 1 ? .28f : .14f)),
          float4((j == 1 ? 39.0f : 55.0f) / size, 1.28f * breakup, float(seed + j * 7),
                 impulse * breakup * (j == 1 ? .025f : .355f))});
    }
    if (!batch.is_empty()) {
      vol = pyro3d::emit_3d(this->context(), vol.get(), int3(160), 0, origin, float3(.01f),
                            3, 1, 0, 0, 0, 0, 0, float3(0), 0, 1, 0, 0, float4(0), batch);
    }
    if (!vol) {
      vol = pyro3d::create_volume(int3(160));
    }
    pyro3d::store_volume(this->context(), result, vol);
  }
};

static NodeOperation *get_burst_operation(Context &context, const bNode &node)
{
  return new PyroBurstOperation(context, node);
}


static void node_register()
{
  static bke::bNodeType ntype;

  img_node_type_base(&ntype, "ImageNodePyroEmit"_ustr);
  ntype.ui_name = "Pyro Emit";
  ntype.ui_description =
      "Emit 3D volumetric Density, Temperature, Fuel, Divergence, and burst Velocity into a Pyro "
      "Volume";
  ntype.nclass = NODE_CLASS_INPUT;
  ntype.declare = node_declare;
  ntype.updatefunc = node_update;
  ntype.get_compositor_operation = get_compositor_operation;

  bke::node_register_type(ntype);

  static bke::bNodeType burst;
  img_node_type_base(&burst, "ImageNodePyroBurstSource"_ustr);
  burst.ui_name = "Pyro Burst Source";
  burst.ui_description = "Timed explosion with a crown, radial ejecta, cool soot and afterburn";
  burst.nclass = NODE_CLASS_INPUT;
  burst.declare = burst_declare;
  burst.get_compositor_operation = get_burst_operation;
  bke::node_register_type(burst);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_image_pyro_emit_cc
