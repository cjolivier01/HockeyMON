#pragma once

#include "hockeymon/csrc/play_tracker/PlayTracker.h"

namespace hm::play_tracker {

// Conversion from reference-rink pixels and reference-frame intervals to the
// current rink and processing cadence. Identity is also the legacy replay unit.
struct MotionScale {
  double x, y, frames;

  static MotionScale FromReference(
      const BBox& rink,
      double fps,
      double reference_width,
      double reference_height,
      double reference_fps);
  int Duration(double reference_frames) const;
  float SpeedX(double value) const;
  float SpeedY(double value) const;
  float AccelX(double value) const;
  float AccelY(double value) const;
  float Damping(double value) const;
};

// Apply exactly once, after resolving all reference-unit overrides. Crop limits
// stay in image coordinates; motion geometry uses the unpadded rink bounds.
void ScaleCameraMotion(
    PlayTrackerConfig& config,
    const MotionScale& scale,
    const BBox& rink,
    const BBox& crop_bounds);

} // namespace hm::play_tracker
