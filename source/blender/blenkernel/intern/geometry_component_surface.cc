/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup bke
 */

#include "BKE_geometry_set.hh"
#include "BKE_lib_id.hh"
#include "BKE_surface_geometry.hh"
#include "DNA_mesh_types.h"

namespace blender::bke {

SurfaceComponent::SurfaceComponent() : GeometryComponent(Type::Surface) {}

SurfaceComponent::SurfaceComponent(SurfaceGeometry *surface, GeometryOwnershipType ownership)
    : GeometryComponent(Type::Surface), surface_(surface), ownership_(ownership)
{
}

SurfaceComponent::~SurfaceComponent()
{
  this->clear();
}

GeometryComponentPtr SurfaceComponent::copy() const
{
  SurfaceComponent *new_component = new SurfaceComponent();
  if (surface_ != nullptr) {
    new_component->surface_ = new SurfaceGeometry(*surface_);
    new_component->ownership_ = GeometryOwnershipType::Owned;
  }
  return GeometryComponentPtr(new_component);
}

void SurfaceComponent::clear()
{
  BLI_assert(this->is_mutable() || this->is_expired());
  if (mesh_for_render_ != nullptr) {
    BKE_id_free(nullptr, mesh_for_render_);
    mesh_for_render_ = nullptr;
  }
  if (ownership_ == GeometryOwnershipType::Owned) {
    delete surface_;
  }
  surface_ = nullptr;
}

bool SurfaceComponent::has_surface() const
{
  return surface_ != nullptr;
}

bool SurfaceComponent::is_empty() const
{
  if (surface_ != nullptr && !surface_->is_empty()) {
    return false;
  }
  return true;
}

bool SurfaceComponent::owns_direct_data() const
{
  if (surface_ != nullptr) {
    return surface_->owns_direct_data();
  }
  return true;
}

void SurfaceComponent::ensure_owns_direct_data()
{
  if (surface_ != nullptr) {
    if (ownership_ != GeometryOwnershipType::Owned) {
      surface_ = new SurfaceGeometry(*surface_);
      ownership_ = GeometryOwnershipType::Owned;
    }
    surface_->ensure_owns_direct_data();
  }
}

const SurfaceGeometry *SurfaceComponent::get() const
{
  return surface_;
}

SurfaceGeometry *SurfaceComponent::get_for_write()
{
  BLI_assert(this->is_mutable());
  if (mesh_for_render_ != nullptr) {
    BKE_id_free(nullptr, mesh_for_render_);
    mesh_for_render_ = nullptr;
  }
  if (ownership_ == GeometryOwnershipType::ReadOnly && surface_ != nullptr) {
    surface_ = new SurfaceGeometry(*surface_);
    ownership_ = GeometryOwnershipType::Owned;
  }
  return surface_;
}

void SurfaceComponent::replace(SurfaceGeometry *surface, GeometryOwnershipType ownership)
{
  BLI_assert(this->is_mutable());
  this->clear();
  surface_ = surface;
  ownership_ = ownership;
}

SurfaceGeometry *SurfaceComponent::release()
{
  BLI_assert(this->is_mutable());
  if (mesh_for_render_ != nullptr) {
    BKE_id_free(nullptr, mesh_for_render_);
    mesh_for_render_ = nullptr;
  }
  SurfaceGeometry *surface = surface_;
  surface_ = nullptr;
  return surface;
}

void SurfaceComponent::count_memory(MemoryCounter &memory) const
{
  if (surface_) {
    surface_->count_memory(memory);
  }
}

const Mesh *SurfaceComponent::get_mesh_for_render() const
{
  if (surface_ == nullptr || surface_->is_empty()) {
    return nullptr;
  }
  if (mesh_for_render_ != nullptr) {
    return mesh_for_render_;
  }
  std::lock_guard lock{mesh_for_render_mutex_};
  if (mesh_for_render_ != nullptr) {
    return mesh_for_render_;
  }
  mesh_for_render_ = surface_->tessellate_for_render();
  return mesh_for_render_;
}

std::optional<AttributeAccessor> SurfaceComponent::attributes() const
{
  if (surface_ == nullptr) {
    return std::nullopt;
  }
  return surface_->attributes();
}

std::optional<MutableAttributeAccessor> SurfaceComponent::attributes_for_write()
{
  SurfaceGeometry *surface = this->get_for_write();
  if (surface == nullptr) {
    return std::nullopt;
  }
  return surface->attributes_for_write();
}

}  // namespace blender::bke
