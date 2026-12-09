#include "hockeymon/csrc/play_tracker/MotionScale.h"
#include "hockeymon/csrc/play_tracker/LivingBoxImpl.h"
#include "hockeymon/csrc/play_tracker/PlayTrackerSnapshot.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

using namespace hm;
using namespace hm::play_tracker;
namespace {
void Check(bool value, const char* message) {
  if (!value)
    throw std::runtime_error(message);
}
void Near(double a, double b, double tolerance, const char* message) {
  if (std::abs(a - b) > tolerance) {
    std::cerr << message << ": " << a << " != " << b << '\n';
    throw std::runtime_error(message);
  }
}
PlayTrackerConfig Reference() {
  PlayTrackerConfig c;
  c.no_wide_start = true;
  c.ignore_largest_bbox = false;
  AllLivingBoxConfig b;
  b.name = "follower";
  b.arena_box = BBox(0, 0, 6800, 2337.5);
  b.max_width = 6800;
  b.max_height = 2337.5;
  b.min_width = 400;
  b.min_height = 200;
  b.max_speed_x = 34;
  b.max_speed_y = 12;
  b.max_accel_x = b.max_accel_y = 1;
  b.max_speed_w = 18;
  b.max_speed_h = 7;
  b.max_accel_w = b.max_accel_h = 1;
  b.time_to_dest_speed_limit_frames = 20;
  b.time_to_dest_stop_speed_threshold = .25;
  b.resizing_time_to_dest_speed_limit_frames = 10;
  b.resizing_time_to_dest_stop_speed_threshold = .25;
  b.stop_translation_on_dir_change_delay = 10;
  b.resizing_stop_on_dir_change_delay = 4;
  b.cancel_stop_hysteresis_frames = 2;
  b.resizing_stop_cancel_hysteresis_frames = 10;
  b.sticky_translation = false;
  c.living_boxes.push_back(b);
  return c;
}
BBox Map(const BBox& b, double scale, double offset) {
  return BBox(
      b.left * scale + offset,
      b.top * scale + offset,
      b.right * scale + offset,
      b.bottom * scale + offset);
}
std::vector<BBox> Trajectory(double fps, double scale, double padding) {
  auto c = Reference();
  auto rink = Map(*c.living_boxes[0].arena_box, scale, padding);
  const auto units = MotionScale::FromReference(rink, fps, 6800, 2337.5, 30);
  ScaleCameraMotion(
      c, units, rink, BBox(0, 0, rink.right + padding, rink.bottom + padding));
  LivingBox box(
      "follower",
      Map(BBox(1800, 650, 3000, 1350), scale, padding),
      c.living_boxes[0]);
  std::vector<BBox> results;
  for (int i = 0; i < int(fps * 4); ++i) {
    const auto dest = Map(BBox(2200, 750, 3700, 1550), scale, padding);
    const auto b = box.forward(dest);
    if ((i + 1) % int(fps) == 0)
      results.emplace_back(
          (b.left - padding) / scale,
          (b.top - padding) / scale,
          (b.right - padding) / scale,
          (b.bottom - padding) / scale);
  }
  return results;
}
void Breakaway(double fps, double spatial, bool moving) {
  auto c = Reference();
  auto rink = Map(*c.living_boxes[0].arena_box, spatial, 200);
  ScaleCameraMotion(
      c, MotionScale::FromReference(rink, fps, 6800, 2337.5, 30), rink, rink);
  PlayTracker tracker(rink, c);
  PlayTrackerResults result;
  for (int i = 0; i < int(fps); ++i) {
    std::vector<size_t> ids{1, 2, 3, 4, 5};
    std::vector<BBox> boxes;
    for (size_t id : ids) {
      const double x = 2000 + id * 100 + i * (moving ? 4 : 2) * 30 / fps;
      boxes.push_back(Map(BBox(x, 800, x + 40, 920), spatial, 200));
    }
    result = tracker.forward(ids, boxes);
  }
  Check(
      bool(
          result.play_detection &&
          result.play_detection->breakaway_target_bbox) == moving,
      "Breakaway threshold changed across units");
}
void Padding() {
  auto c = Reference();
  c.no_wide_start = false;
  c.living_boxes[0].sticky_translation = true;
  c.living_boxes[0].dynamic_acceleration_scaling = .8;
  const BBox rink(1000, 800, 7800, 3137.5);
  const auto make = [&](const BBox& canvas) {
    auto scaled = c;
    ScaleCameraMotion(
        scaled,
        MotionScale::FromReference(rink, 30, 6800, 2337.5, 30),
        rink,
        canvas);
    return std::make_unique<PlayTracker>(canvas, scaled);
  };
  auto a = make(BBox(0, 0, 9000, 4000));
  auto b = make(BBox(0, 0, 18000, 8000));
  for (int i = 0; i < 120; ++i) {
    std::vector<size_t> ids;
    std::vector<BBox> boxes;
    if (i < 60) {
      for (int id = 1; id <= 5; ++id) {
        ids.push_back(id);
        boxes.emplace_back(
            3800 + id * 100 + i * 4, 1700, 3850 + id * 100 + i * 4, 1850);
      }
    }
    const auto first = a->forward(ids, boxes).tracking_boxes[0];
    const auto second = b->forward(ids, boxes).tracking_boxes[0];
    Near(first.center().x, second.center().x, .001, "Padding changed pan");
    Near(
        first.center().y,
        second.center().y,
        .001,
        "Padding changed vertical framing");
    Near(first.width(), second.width(), .001, "Padding changed zoom");
  }
}
void AnisotropicStickyHold() {
  std::optional<float> reference_gain;
  for (double sy : {.5, 1., 2.}) {
    auto c = Reference();
    auto& b = c.living_boxes[0];
    b.resizing_enabled = false;
    b.sticky_translation = true;
    b.sticky_size_ratio_to_frame_width = 10;
    b.sticky_translation_gaussian_mult = 5;
    const BBox rink(0, 0, 6800, 2337.5 * sy);
    ScaleCameraMotion(
        c, MotionScale::FromReference(rink, 30, 6800, 2337.5, 30), rink, rink);
    LivingBox box(
        "follower", BBox(2000, 700 * sy, 3200, 1300 * sy), c.living_boxes[0]);
    const auto held = box.forward(BBox(2000, 800 * sy, 3200, 1400 * sy));
    Check(
        box.TranslatingBox::get_state().translation_is_frozen,
        "Unequal axis scaling changed pan hold");
    Near(
        held.center().y / sy,
        1000,
        .001,
        "Unequal axis scaling moved held camera");
    box.forward(BBox(2000, 1000 * sy, 3200, 1600 * sy));
    Check(
        !box.TranslatingBox::get_state().translation_is_frozen,
        "Unequal axis scaling prevented pan release");
    c = Reference();
    c.living_boxes[0].sticky_translation = true;
    c.living_boxes[0].dynamic_acceleration_scaling = .8;
    c.living_boxes[0].arena_angle_from_vertical = .75;
    c.living_boxes[0].resizing_enabled = false;
    ScaleCameraMotion(
        c, MotionScale::FromReference(rink, 30, 6800, 2337.5, 30), rink, rink);
    LivingBox edge(
        "follower", BBox(500, 100 * sy, 1700, 500 * sy), c.living_boxes[0]);
    edge.forward(BBox(1000, 200 * sy, 2200, 600 * sy));
    const auto gain =
        edge.get_translation_state().last_arena_edge_center_position_scale;
    if (reference_gain)
      Near(
          gain,
          *reference_gain,
          1e-6,
          "Unequal axis scaling changed edge acceleration");
    reference_gain = gain;
    PlayTracker tracker(rink, c);
    Check(
        bool(PlayTracker::from_snapshot(
            deserialize_snapshot(serialize_snapshot(tracker.snapshot())))),
        "Unequal axis geometry must restore with the same projection validation");
  }
}
void SizeLimitsAreImagePixels() {
  // The widest shot is bound by the picture, not by the ice. Converting these
  // two from the reference instead pins the frame to the rink's own height,
  // and a fixed aspect ratio turns that into a narrower frame: on a 2520-tall
  // rink in a 2991-tall canvas the widest 16:9 crop falls from 5317 to 4480
  // and the goal leaves the end of the frame.
  // The geometry here is not that game's. This test writes the canvas into
  // the limits, the way the caller now does, and against a rink larger than
  // the reference the old conversion then saturated at the same clamp and the
  // case could not fail. A rink smaller than the reference on both axes —
  // a 7680 x 2160 stitch with a 1800-pixel rink — separates them.
  const BBox rink(600, 200, 5600, 2000); // 5000 x 1800: s.x = 0.735, s.y = 0.770
  const BBox canvas(0, 0, 7680, 2160);
  const auto units =
      MotionScale::FromReference(rink, 60000.0 / 1001, 6800, 2337.5, 30);
  auto canvas_sized = Reference();
  canvas_sized.living_boxes[0].max_width = canvas.width();
  canvas_sized.living_boxes[0].max_height = canvas.height();
  ScaleCameraMotion(canvas_sized, units, rink, canvas);
  const auto& limited = canvas_sized.living_boxes[0];
  Near(limited.max_width, canvas.width(), 1e-3, "widest frame follows the picture");
  Near(
      limited.max_height,
      canvas.height(),
      1e-3,
      "tallest frame follows the picture");
  // Converting these from the reference would give 5647 x 1663 here, and the
  // follower's fixed aspect would turn that into a 2956-pixel-wide frame
  // against the 3840 the picture allows.
  Check(
      limited.max_height * 16 / 9 > 3800,
      "widest 16:9 frame must not shrink to the rink's height");
  auto oversized = Reference();
  oversized.living_boxes[0].max_width = 99000;
  oversized.living_boxes[0].max_height = 99000;
  ScaleCameraMotion(oversized, units, rink, canvas);
  Near(
      oversized.living_boxes[0].max_width,
      canvas.width(),
      1e-3,
      "a limit past the picture is clamped");
  auto unset = Reference();
  unset.living_boxes[0].max_width = 0;
  unset.living_boxes[0].max_height = 0;
  ScaleCameraMotion(unset, units, rink, canvas);
  Check(
      unset.living_boxes[0].max_width == 0 &&
          unset.living_boxes[0].max_height == 0,
      "zero still means the arena box");
  // The minimum stays reference pixels: how tight the camera may zoom is a
  // fraction of the ice, not of whatever padding the canvas carries.
  Near(
      unset.living_boxes[0].min_height,
      200 * rink.height() / 2337.5,
      1e-3,
      "tightest frame follows the rink");
}
} // namespace
int main() {
  try {
    Padding();
    AnisotropicStickyHold();
    SizeLimitsAreImagePixels();
    const auto reference = Trajectory(30, 1, 0);
    for (double fps : {15., 30., 60., 120.}) {
      for (double spatial : {.5, 1., 2.}) {
        const auto actual = Trajectory(fps, spatial, 600);
        for (size_t i = 0; i < actual.size(); ++i) {
          Near(
              actual[i].center().x,
              reference[i].center().x,
              fps == 30 ? .01 : 34 * std::max(1., 30 / fps),
              "pan trajectory per second");
          Near(
              actual[i].width(),
              reference[i].width(),
              fps == 30 ? .01 : 36 * std::max(1., 30 / fps),
              "zoom trajectory per second");
        }
        Breakaway(fps, spatial, true);
        Breakaway(fps, spatial, false);
      }
    }
    auto c = Reference();
    c.living_boxes[0].sticky_translation = true;
    const BBox rink(500, 400, 14100, 5075);
    const auto scale = MotionScale::FromReference(rink, 60, 6800, 2337.5, 30);
    ScaleCameraMotion(c, scale, rink, rink);
    Near(c.living_boxes[0].max_accel_x, .5, 1e-6, "acceleration units");
    Near(
        c.play_detector.min_considered_group_velocity,
        3,
        1e-6,
        "velocity units");
    Check(
        c.living_boxes[0].stop_translation_on_dir_change_delay == 20,
        "braking duration");
    Check(
        c.play_detector.max_velocity_positions == 20,
        "velocity history duration");
    Near(
        std::pow(scale.Damping(.7), 60),
        std::pow(.7, 30),
        1e-8,
        "damping per second");
    // The overshoot ratio's control goes to two, and a checkpoint accepts any
    // nonnegative ratio. One above one converts the same way.
    Near(
        std::pow(scale.Damping(1.25), 60),
        std::pow(1.25, 30),
        1e-3,
        "a ratio above one per second");
    Check(
        scale.Damping(0) == 0 && scale.Damping(1) == 1,
        "the ends of damping");
    for (const double refused :
         {-0.1,
          std::numeric_limits<double>::quiet_NaN(),
          std::numeric_limits<double>::infinity()}) {
      bool thrown = false;
      try {
        scale.Damping(refused);
      } catch (const std::invalid_argument&) {
        thrown = true;
      }
      Check(thrown, "a negative or non-finite ratio is refused");
    }
    {
      // A configured ratio above one starts a scaled tracker.
      auto fast = Reference();
      fast.play_detector.overshoot_scale_speed_ratio = 1.25;
      ScaleCameraMotion(fast, scale, rink, rink);
      Near(
          std::pow(fast.play_detector.overshoot_scale_speed_ratio, 60),
          std::pow(1.25, 30),
          1e-3,
          "a configured ratio above one");
    }
    PlayTracker tracker(rink, c);
    const auto saved = serialize_snapshot(tracker.snapshot());
    Check(
        serialize_snapshot(deserialize_snapshot(saved)) == saved,
        "scaled checkpoint round trip");
    // Historical checkpoints omit the derived unit fields. They must retain
    // identity behavior; a new checkpoint missing those fields is malformed.
    PlayTracker legacy(*Reference().living_boxes[0].arena_box, Reference());
    auto state = legacy.snapshot();
    const auto strip_units = [](const std::string& input) {
      std::istringstream lines(input);
      std::string line, output;
      while (std::getline(lines, line)) {
        if (line.rfind("translation_step ", 0) == 0 ||
            line.rfind("motion_frame_scale ", 0) == 0 ||
            line.rfind("translation_y_scale ", 0) == 0 ||
            line.rfind("sticky_pixel_scale ", 0) == 0 ||
            line.rfind("motion_arena ", 0) == 0 ||
            line.rfind("resizing_step ", 0) == 0 ||
            line.rfind("resizing_y_scale ", 0) == 0)
          continue;
        output += line + "\n";
      }
      return output;
    };
    bool rejected = false;
    try {
      deserialize_snapshot(strip_units(serialize_snapshot(state)));
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Check(rejected, "New checkpoint must require its unit fields");
    state.schema_version = 1;
    state.implementation = "hockeymon-play-tracker-2026-09-replay-v1";
    const auto historical =
        deserialize_snapshot(strip_units(serialize_snapshot(state)));
    Check(
        historical.living_boxes[0].config.translation_step == 1 &&
            !historical.living_boxes[0].config.motion_arena,
        "Historical checkpoints preserve identity units");
    Check(
        bool(PlayTracker::from_snapshot(historical)),
        "Historical checkpoint restore");
    const auto fractional =
        MotionScale::FromReference(rink, 60000.0 / 1001, 6800, 2337.5, 30);
    Near(fractional.SpeedX(3), 3.003, 1e-5, "Rational 59.94 FPS speed");
    Check(fractional.Duration(10) == 20, "Rational 59.94 FPS duration");
    std::cout
        << "Camera scaling trajectories, breakaways and checkpoints passed\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
