#include "hockeymon/csrc/play_tracker/LivingBoxImpl.h"
#include "hockeymon/csrc/play_tracker/PlayTrackerSnapshot.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using hm::BBox;
using hm::Point;
using hm::PointDiff;
using namespace hm::play_tracker;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

bool near(float a, float b, float tolerance = 1e-3f) {
  return std::abs(a - b) <= tolerance;
}

const BBox kArena(0, 0, 4000, 1000);

AllLivingBoxConfig follower_config() {
  AllLivingBoxConfig c;
  c.name = "follower";
  c.arena_box = kArena;
  c.min_width = 300;
  c.min_height = 180;
  c.max_width = 4000;
  c.max_height = 1000;
  c.max_speed_x = 18;
  c.max_speed_y = 3;
  c.max_accel_x = 2;
  c.max_accel_y = 0.5f;
  c.max_speed_w = 10;
  c.max_speed_h = 8;
  c.max_accel_w = 0.4f;
  c.max_accel_h = 0.4f;
  c.sticky_translation = true;
  c.sticky_size_ratio_to_frame_width = 10;
  c.unsticky_translation_size_ratio = 0.75f;
  c.scale_dest_width = 1.5f;
  c.scale_dest_height = 1.5f;
  return c;
}

BBox centered(float x, float y, float width, float height) {
  return BBox(Point{x, y}, hm::WHDims{width, height});
}

void destination_is_scaled_and_clamped() {
  LivingBox box("1", centered(1300, 500, 400, 267), follower_config());
  expect(!box.get_trace().valid, "no trace before the first step");

  box.forward(centered(1900, 450, 200, 100));
  LivingBoxTrace trace = box.get_trace();
  expect(trace.valid, "trace after a step");
  expect(
      near(trace.destination.left, 1750) && near(trace.destination.top, 375) &&
          near(trace.destination.right, 2050) &&
          near(trace.destination.bottom, 525),
      "destination carries this box's scale");
  expect(
      near(trace.pan_target.x, 1900) && near(trace.pan_target.y, 450),
      "an unobstructed target is the destination centre");

  // 150 px of a 300 px wide scaled destination hang over the right edge.
  box.forward(centered(4000, 450, 200, 100));
  trace = box.get_trace();
  expect(
      near(trace.destination.left, 3850) && near(trace.destination.right, 4000),
      "destination is clipped to the arena");
  expect(near(trace.pan_target.x, 3925), "target follows the clipped box");
}

void target_ignores_an_axis_held_at_the_arena_edge() {
  // Against the left edge, asked to go further left and up.
  LivingBox box("1", BBox(0, 300, 600, 700), follower_config());
  const Point before = box.bounding_box().center();
  box.forward(centered(100, 250, 100, 100));
  const LivingBoxTrace trace = box.get_trace();
  expect(
      trace.destination.center().x < before.x,
      "the destination really is to the left");
  expect(near(trace.pan_target.x, before.x), "held axis reads the box centre");
  expect(near(trace.pan_target.y, 250), "free axis reads the destination");
}

// Every frame, the freeze flag must change exactly as the reported distance and
// thresholds say. This is what lets a drawing of the two zones be trusted. The
// destination alternates between two places, held long enough to arrive at
// each.
void check_freeze_script(const std::string& name, Point first, Point second) {
  AllLivingBoxConfig config = follower_config();
  // Fast enough on both axes to arrive within a phase.
  config.max_speed_y = 18;
  config.max_accel_y = 2;
  LivingBox box("1", centered(first.x, first.y, 600, 338), config);
  size_t freezes = 0, releases = 0;
  bool vertical_offset = false, horizontal_offset = false;
  for (size_t frame = 0; frame < 800; ++frame) {
    const Point target = (frame / 100) % 2 ? second : first;
    const Point before = box.bounding_box().center();
    const auto sizes = box.get_sticky_translation_sizes();
    const bool was_frozen = box.get_translation_state().translation_is_frozen;

    box.forward(centered(target.x, target.y, 400, 225));

    const LivingBoxTrace trace = box.get_trace();
    expect(
        trace.pan_hold_tested,
        name + ": hold is tested outside catch-up windows");
    const PointDiff offset{
        .dx = trace.pan_target.x - before.x,
        .dy = trace.pan_target.y - before.y};
    horizontal_offset |= std::abs(offset.dx) > 100;
    vertical_offset |= std::abs(offset.dy) > 100;
    // Through the interface a drawing uses.
    const ILivingBox& interface = box;
    const float distance = interface.get_sticky_translation_distance(offset);
    const bool frozen = box.get_translation_state().translation_is_frozen;
    const bool expected = was_frozen ? !(distance >= std::get<1>(sizes))
                                     : distance <= std::get<0>(sizes);
    expect(
        frozen == expected,
        name + ": freeze flag disagrees with the reported distance at frame " +
            std::to_string(frame));
    freezes += !was_frozen && frozen;
    releases += was_frozen && !frozen;
  }
  expect(
      freezes >= 2 && releases >= 2, name + ": the script froze and released");
  expect(
      horizontal_offset == (first.x != second.x) &&
          vertical_offset == (first.y != second.y),
      name + ": the script measured offsets along the axes it moves on");
}

void freeze_decisions_follow_the_reported_distance() {
  check_freeze_script("horizontal", Point{1300, 500}, Point{1750, 500});
  check_freeze_script("vertical", Point{1300, 350}, Point{1300, 650});
  check_freeze_script("diagonal", Point{1300, 350}, Point{1700, 650});
}

void hold_is_not_tested_during_catch_up() {
  LivingBox box("1", centered(1300, 500, 600, 338), follower_config());
  const BBox dest = centered(1900, 500, 400, 225);
  box.forward(dest);
  expect(box.get_trace().pan_hold_tested, "tested before the window");
  box.adjust_speed(1.0f, std::nullopt, 2.0f, /*nonstop_delay=*/3);
  for (int frame = 0; frame < 3; ++frame) {
    box.forward(dest);
    expect(!box.get_trace().pan_hold_tested, "skipped inside the window");
  }
  box.forward(dest);
  box.forward(dest);
  expect(box.get_trace().pan_hold_tested, "tested again after the window");
}

void trace_is_not_part_of_a_snapshot() {
  PlayTrackerConfig config;
  config.no_wide_start = true;
  config.ignore_largest_bbox = false;
  for (int i = 0; i < 2; ++i) {
    config.living_boxes.push_back(follower_config());
    config.living_boxes.back().name = i == 0 ? "fast" : "follower";
  }
  PlayTracker tracker(kArena, config);
  auto step = [](PlayTracker& target, size_t frame) {
    std::vector<size_t> ids;
    std::vector<BBox> boxes;
    for (size_t i = 0; i < 6; ++i) {
      const float left = 500.0f + 60.0f * i + 2.0f * frame;
      ids.push_back(i + 1);
      boxes.emplace_back(left, 400, left + 25, 495);
    }
    target.forward(ids, boxes);
  };
  for (size_t frame = 0; frame < 5; ++frame) {
    step(tracker, frame);
  }
  expect(tracker.get_live_box(1)->get_trace().valid, "stepped tracker traces");
  auto restored = PlayTracker::from_snapshot(
      deserialize_snapshot(serialize_snapshot(tracker.snapshot())));
  expect(!restored->get_live_box(1)->get_trace().valid, "restored has none");
  step(*restored, 5);
  step(tracker, 5);
  const auto a = tracker.get_live_box(1)->get_trace();
  const auto b = restored->get_live_box(1)->get_trace();
  expect(
      b.valid && near(a.pan_target.x, b.pan_target.x) &&
          near(a.destination.left, b.destination.left) &&
          near(a.destination.right, b.destination.right),
      "a restored tracker traces the same next step");
}

// The follower aims to be a fixed multiple of the box it follows. That
// multiple is tunable while the tracker runs, and applies to the next
// destination rather than resizing the box where it stands.
void destination_scale_is_tunable() {
  LivingBox box("1", centered(1300, 500, 400, 267), follower_config());
  expect(
      near(box.get_size_scale().width, 1.5f) &&
          near(box.get_size_scale().height, 1.5f),
      "the configured scale is the starting scale");

  box.forward(centered(1900, 450, 200, 100));
  LivingBoxTrace trace = box.get_trace();
  expect(
      near(trace.destination.right - trace.destination.left, 300) &&
          near(trace.destination.bottom - trace.destination.top, 150),
      "the configured scale sizes the destination");

  box.set_destination_scale(2.0f, 2.0f);
  expect(
      near(box.get_size_scale().width, 2.0f) &&
          near(box.get_size_scale().height, 2.0f),
      "the new scale is reported");
  box.forward(centered(1900, 450, 200, 100));
  trace = box.get_trace();
  expect(
      near(trace.destination.right - trace.destination.left, 400) &&
          near(trace.destination.bottom - trace.destination.top, 200),
      "the next destination carries the new scale");

  // Narrowing it again is what zooming in looks like.
  box.set_destination_scale(1.1f, 1.1f);
  box.forward(centered(1900, 450, 200, 100));
  trace = box.get_trace();
  expect(
      near(trace.destination.right - trace.destination.left, 220) &&
          near(trace.destination.bottom - trace.destination.top, 110),
      "a smaller scale gives a smaller destination");

  box.set_destination_scale(1.8f, 1.2f);
  for (float invalid :
       {0.0f,
        -1.0f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::denorm_min()}) {
    for (bool invalid_width : {false, true}) {
      bool rejected = false;
      try {
        box.set_destination_scale(
            invalid_width ? invalid : 2.0f, invalid_width ? 2.0f : invalid);
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      expect(
          rejected && near(box.config().scale_dest_width, 1.8f) &&
              near(box.config().scale_dest_height, 1.2f),
          "invalid tuning must preserve both effective scales");
    }
  }
}

void tuned_destination_scale_survives_snapshot() {
  PlayTrackerConfig config;
  config.no_wide_start = true;
  config.ignore_largest_bbox = false;
  config.living_boxes = {follower_config(), follower_config()};
  PlayTracker tracker(kArena, config);
  tracker.get_live_box(1)->set_destination_scale(1.8f, 1.2f);
  auto restored = PlayTracker::from_snapshot(
      deserialize_snapshot(serialize_snapshot(tracker.snapshot())));
  const auto scale = restored->snapshot().living_boxes.at(1).config;
  expect(
      near(scale.scale_dest_width, 1.8f) && near(scale.scale_dest_height, 1.2f),
      "checkpoint must retain independently tuned scale axes");
  for (int frame = 0; frame < 20; ++frame) {
    std::vector<size_t> ids{1, 2, 3, 4, 5, 6};
    std::vector<BBox> boxes;
    for (size_t id : ids)
      boxes.emplace_back(
          500 + id * 60 + frame * 2, 400, 525 + id * 60 + frame * 2, 495);
    tracker.forward(ids, boxes);
    restored->forward(ids, boxes);
    const auto a = tracker.get_live_box(1)->get_trace().destination;
    const auto b = restored->get_live_box(1)->get_trace().destination;
    expect(
        near(a.left, b.left) && near(a.top, b.top) && near(a.right, b.right) &&
            near(a.bottom, b.bottom),
        "restored tuning must produce the same following destinations");
  }
}

} // namespace

int main() {
  try {
    destination_is_scaled_and_clamped();
    destination_scale_is_tunable();
    tuned_destination_scale_survives_snapshot();
    target_ignores_an_axis_held_at_the_arena_edge();
    freeze_decisions_follow_the_reported_distance();
    hold_is_not_tested_during_catch_up();
    trace_is_not_part_of_a_snapshot();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "living-box trace tests passed\n";
  return 0;
}
