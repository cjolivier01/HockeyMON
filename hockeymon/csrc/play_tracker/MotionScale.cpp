#include "hockeymon/csrc/play_tracker/MotionScale.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace hm::play_tracker {
namespace {
double Positive(double value) {
  if (!std::isfinite(value) || value <= 0)
    throw std::invalid_argument(
        "Camera scaling requires positive finite rink dimensions and frame rates");
  return value;
}
float Finite(double value) {
  if (!std::isfinite(value) ||
      std::abs(value) > std::numeric_limits<float>::max())
    throw std::invalid_argument("Camera scaled value is not representable");
  return static_cast<float>(value);
}
} // namespace

MotionScale MotionScale::FromReference(
    const BBox& rink,
    double fps,
    double width,
    double height,
    double reference_fps) {
  if (!std::isfinite(rink.left) || !std::isfinite(rink.top) ||
      !std::isfinite(rink.right) || !std::isfinite(rink.bottom))
    throw std::invalid_argument("Camera rink bounds must be finite");
  return {
      Positive(rink.width()) / Positive(width),
      Positive(rink.height()) / Positive(height),
      Positive(fps) / Positive(reference_fps)};
}
int MotionScale::Duration(double value) const {
  const double scaled = value * frames;
  if (!std::isfinite(scaled) || value < 0 ||
      scaled > std::numeric_limits<int>::max() - 1)
    throw std::invalid_argument("Camera duration is out of range");
  return value == 0 ? 0 : std::max(1, static_cast<int>(std::round(scaled)));
}
float MotionScale::SpeedX(double v) const {
  return Finite(v * x / frames);
}
float MotionScale::SpeedY(double v) const {
  return Finite(v * y / frames);
}
float MotionScale::AccelX(double v) const {
  return Finite(v * x / (frames * frames));
}
float MotionScale::AccelY(double v) const {
  return Finite(v * y / (frames * frames));
}
float MotionScale::Damping(double v) const {
  // A per-frame speed ratio. The overshoot ratio is a damping in practice, but
  // its control and the checkpoint validation allow any nonnegative ratio, so
  // one above one is converted too: its frame-rate conversion is the same.
  if (!std::isfinite(v) || v < 0)
    throw std::invalid_argument(
        "Camera speed ratio must be finite and nonnegative");
  return Finite(std::pow(v, 1 / frames));
}

void ScaleCameraMotion(
    PlayTrackerConfig& c,
    const MotionScale& s,
    const BBox& rink,
    const BBox& crop) {
  Positive(s.x);
  Positive(s.y);
  Positive(s.frames);
  auto& d = c.play_detector;
  // Keep detector velocities in actual pixels per processed frame, including
  // catch-up acceleration. Do not normalize velocity twice through
  // fps_speed_scale.
  d.fps_speed_scale = 1;
  d.min_considered_group_velocity = s.SpeedX(d.min_considered_group_velocity);
  d.group_velocity_speed_ratio =
      Finite(d.group_velocity_speed_ratio / s.frames);
  d.max_positions = std::max(2, s.Duration(d.max_positions));
  d.max_velocity_positions = std::min(
      d.max_positions,
      size_t(std::max(2, s.Duration(d.max_velocity_positions))));
  if (d.max_positions > 4096)
    throw std::invalid_argument(
        "Scaled camera history exceeds checkpoint limit");
  d.nonstop_delay_count = s.Duration(d.nonstop_delay_count);
  d.overshoot_stop_delay_count = s.Duration(d.overshoot_stop_delay_count);
  d.overshoot_scale_speed_ratio = s.Damping(d.overshoot_scale_speed_ratio);
  c.max_lost_track_age = s.Duration(c.max_lost_track_age);
  for (auto& b : c.living_boxes) {
    b.max_speed_x = s.SpeedX(b.max_speed_x);
    b.max_speed_y = s.SpeedY(b.max_speed_y);
    b.max_speed_w = s.SpeedX(b.max_speed_w);
    b.max_speed_h = s.SpeedY(b.max_speed_h);
    b.max_accel_x = s.AccelX(b.max_accel_x);
    b.max_accel_y = s.AccelY(b.max_accel_y);
    b.max_accel_w = s.AccelX(b.max_accel_w);
    b.max_accel_h = s.AccelY(b.max_accel_h);
    b.min_width = Finite(b.min_width * s.x);
    b.min_height = Finite(b.min_height * s.y);
    // The widest shot is bound by the picture, not by the rink, so these two
    // are image pixels and are only clamped here. Converting them from the
    // reference instead would pin the frame to the rink's own height, and a
    // fixed aspect ratio turns that into a narrower frame: a 2520-pixel rink
    // in a 2991-pixel canvas loses 16% of the horizontal field of view and
    // cuts the goal off the end of a 16:9 crop. Zero keeps meaning "the
    // arena box".
    b.max_width = std::min(Finite(b.max_width), crop.width());
    b.max_height = std::min(Finite(b.max_height), crop.height());
    b.stop_translation_on_dir_change_delay =
        s.Duration(b.stop_translation_on_dir_change_delay);
    b.cancel_stop_hysteresis_frames =
        s.Duration(b.cancel_stop_hysteresis_frames);
    b.stop_delay_cooldown_frames = s.Duration(b.stop_delay_cooldown_frames);
    b.post_nonstop_stop_delay_count =
        s.Duration(b.post_nonstop_stop_delay_count);
    b.time_to_dest_speed_limit_frames =
        s.Duration(b.time_to_dest_speed_limit_frames);
    b.resizing_stop_on_dir_change_delay =
        s.Duration(b.resizing_stop_on_dir_change_delay);
    b.resizing_stop_cancel_hysteresis_frames =
        s.Duration(b.resizing_stop_cancel_hysteresis_frames);
    b.resizing_stop_delay_cooldown_frames =
        s.Duration(b.resizing_stop_delay_cooldown_frames);
    b.resizing_time_to_dest_speed_limit_frames =
        s.Duration(b.resizing_time_to_dest_speed_limit_frames);
    b.time_to_dest_stop_speed_threshold =
        s.SpeedX(b.time_to_dest_stop_speed_threshold);
    b.resizing_time_to_dest_stop_speed_threshold =
        s.SpeedX(b.resizing_time_to_dest_stop_speed_threshold);
    b.translation_step = b.resizing_step = Finite(1 / s.frames);
    b.motion_frame_scale = s.frames;
    b.translation_y_scale = b.resizing_y_scale = Finite(s.y / s.x);
    b.sticky_pixel_scale = Finite(s.x);
    b.motion_arena = rink;
    b.arena_box = crop;
  }
}
} // namespace hm::play_tracker
