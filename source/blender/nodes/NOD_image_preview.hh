/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"

namespace blender {

struct ImBuf;
struct bNodeTree;

namespace compositor {
class Domain;
}

namespace nodes {

enum class ImagePreviewMode : short {
  CanvasSize = 0,
  Stretch = 1,
  Fit = 2,
};

ImagePreviewMode image_backdrop_mode(const bNodeTree &tree);
void image_backdrop_mode_set(bNodeTree &tree, ImagePreviewMode mode);

/** Place the input in the target canvas, keeping its lazy transformation and data window. */
compositor::Domain image_preview_canvas_input(const compositor::Domain &input,
                                             const compositor::Domain &canvas,
                                             ImagePreviewMode mode);

/** Record the image footprint in normalized output coordinates for the preview outline. */
void image_preview_set_outline(ImBuf &buffer,
                               const compositor::Domain *input,
                               const compositor::Domain &output);
Span<float> image_preview_outline(const ImBuf &buffer);

}  // namespace nodes
}  // namespace blender
