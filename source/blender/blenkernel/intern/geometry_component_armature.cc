/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include "BKE_armature_geometry.hh"
#include "BKE_geometry_set.hh"

namespace blender::bke {

/* -------------------------------------------------------------------- */
/** \name Geometry Component Implementation
 * \{ */

ArmatureComponent::ArmatureComponent() : GeometryComponent(Type::Armature) {}

ArmatureComponent::ArmatureComponent(ArmatureGeometry *armature, GeometryOwnershipType ownership)
    : GeometryComponent(Type::Armature), armature_(armature), ownership_(ownership)
{
}

ArmatureComponent::~ArmatureComponent()
{
  this->clear();
}

GeometryComponentPtr ArmatureComponent::copy() const
{
  ArmatureComponent *new_component = new ArmatureComponent();
  if (armature_ != nullptr) {
    new_component->armature_ = new ArmatureGeometry(*armature_);
    new_component->ownership_ = GeometryOwnershipType::Owned;
  }
  return GeometryComponentPtr(new_component);
}

void ArmatureComponent::clear()
{
  BLI_assert(this->is_mutable() || this->is_expired());
  if (ownership_ == GeometryOwnershipType::Owned) {
    delete armature_;
  }
  armature_ = nullptr;
}

bool ArmatureComponent::has_armature() const
{
  return armature_ != nullptr;
}

bool ArmatureComponent::is_empty() const
{
  if (armature_ != nullptr) {
    if (armature_->bones_num() > 0) {
      return false;
    }
  }
  return true;
}

bool ArmatureComponent::owns_direct_data() const
{
  if (armature_ != nullptr) {
    return armature_->owns_direct_data();
  }
  return true;
}

void ArmatureComponent::ensure_owns_direct_data()
{
  if (armature_ != nullptr) {
    if (ownership_ != GeometryOwnershipType::Owned) {
      armature_ = new ArmatureGeometry(*armature_);
      ownership_ = GeometryOwnershipType::Owned;
    }
    armature_->ensure_owns_direct_data();
  }
}

const ArmatureGeometry *ArmatureComponent::get() const
{
  return armature_;
}

ArmatureGeometry *ArmatureComponent::get_for_write()
{
  BLI_assert(this->is_mutable());
  if (ownership_ == GeometryOwnershipType::ReadOnly && armature_ != nullptr) {
    armature_ = new ArmatureGeometry(*armature_);
    ownership_ = GeometryOwnershipType::Owned;
  }
  return armature_;
}

void ArmatureComponent::replace(ArmatureGeometry *armature, GeometryOwnershipType ownership)
{
  BLI_assert(this->is_mutable());
  this->clear();
  armature_ = armature;
  ownership_ = ownership;
}

ArmatureGeometry *ArmatureComponent::release()
{
  BLI_assert(this->is_mutable());
  ArmatureGeometry *armature = armature_;
  armature_ = nullptr;
  return armature;
}

void ArmatureComponent::count_memory(MemoryCounter &memory) const
{
  if (armature_) {
    armature_->count_memory(memory);
  }
}

std::optional<AttributeAccessor> ArmatureComponent::attributes() const
{
  return AttributeAccessor(armature_, armature_attribute_accessor_functions());
}

std::optional<MutableAttributeAccessor> ArmatureComponent::attributes_for_write()
{
  return MutableAttributeAccessor(armature_, armature_attribute_accessor_functions());
}

/** \} */

}  // namespace blender::bke
