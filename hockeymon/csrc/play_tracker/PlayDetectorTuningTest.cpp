#include "hockeymon/csrc/play_tracker/PlayTrackerSnapshot.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using hm::BBox;
using namespace hm::play_tracker;

void expect(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void expect_invalid(const std::function<void()>& operation) {
  bool rejected = false;
  try {
    operation();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  expect(rejected, "invalid tuning was accepted");
}

PlayTrackerConfig config() {
  PlayTrackerConfig config;
  config.no_wide_start = true;
  config.ignore_largest_bbox = false;
  config.play_detector.min_considered_group_velocity = 3.0f;
  for (int i = 0; i < 2; ++i) {
    AllLivingBoxConfig c;
    c.name = i == 0 ? "fast" : "follower";
    c.arena_box = BBox(0, 0, 4000, 1000);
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
    config.living_boxes.push_back(c);
  }
  return config;
}

// Six skaters: four move right at `speed` pixels a frame, two stand still.
PlayTrackerResults advance(PlayTracker& tracker, size_t frame, float speed) {
  std::vector<size_t> ids;
  std::vector<BBox> boxes;
  for (size_t i = 0; i < 6; ++i) {
    const float left = 500.0f + 60.0f * i + (i < 4 ? speed * frame : 0.0f);
    ids.push_back(i + 1);
    boxes.emplace_back(left, 400, left + 25, 495);
  }
  return tracker.forward(ids, boxes);
}

void vote_is_reported() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  PlayTrackerResults results;
  for (size_t frame = 0; frame < 12; ++frame) {
    results = advance(tracker, frame, 5.0f);
  }
  const auto& detection = *results.play_detection;
  expect(detection.motions.size() == 6, "every considered track is reported");
  expect(detection.moving_right == 4 && detection.moving_left == 0, "vote");
  for (size_t i = 0; i < detection.motions.size(); ++i) {
    const auto& motion = detection.motions[i];
    expect(motion.tracking_id == i + 1, "motions are ordered by track");
    const float expected = i < 4 ? 5.0f : 0.0f;
    expect(
        std::abs(motion.velocity.dx - expected) < 1e-3f, "reported velocity");
  }
  // Four of six is over the default half, so the breakaway is declared.
  expect(detection.breakaway_target_bbox.has_value(), "breakaway declared");
}

void threshold_changes_take_effect_at_once() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  size_t frame = 0;
  PlayTrackerResults results;
  for (; frame < 12; ++frame) {
    results = advance(tracker, frame, 5.0f);
  }
  expect(
      results.play_detection->breakaway_target_bbox.has_value(),
      "fires at the configured velocity");

  // Raise the velocity above the skaters' speed: nobody counts any more.
  tracker.set_breakaway_detection(8.0f, 0.5f, 0.3f, 2.0f, 2);
  results = advance(tracker, frame++, 5.0f);
  expect(
      !results.play_detection->breakaway_target_bbox.has_value() &&
          results.play_detection->moving_right == 0,
      "velocity threshold applies on the next frame");
  expect(
      results.play_detection->motions.size() == 6,
      "track histories survive the change");

  // Back down, but require more of the group than is moving.
  tracker.set_breakaway_detection(3.0f, 0.8f, 0.3f, 2.0f, 2);
  results = advance(tracker, frame++, 5.0f);
  expect(
      !results.play_detection->breakaway_target_bbox.has_value() &&
          results.play_detection->moving_right == 4,
      "ratio threshold applies on the next frame");

  tracker.set_breakaway_detection(3.0f, 0.6f, 0.3f, 2.0f, 2);
  results = advance(tracker, frame++, 5.0f);
  expect(
      results.play_detection->breakaway_target_bbox.has_value(),
      "fires again once the ratio allows it");
}

void snapshot_carries_live_tuning() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  size_t frame = 0;
  for (; frame < 12; ++frame) {
    advance(tracker, frame, 5.0f);
  }
  // Four of six still count, but that is no longer enough of the group. The
  // configuration this tracker started with would declare a breakaway.
  tracker.set_breakaway_detection(4.0f, 0.75f, 0.1f, 4.0f, 7);
  const PlayTrackerSnapshot snapshot = tracker.snapshot();
  const auto& saved = snapshot.config.play_detector;
  expect(
      saved.min_considered_group_velocity == 4.0f &&
          saved.group_ratio_threshold == 0.75f &&
          saved.group_velocity_speed_ratio == 0.1f &&
          saved.scale_speed_constraints == 4.0f &&
          saved.nonstop_delay_count == 7,
      "snapshot records the live values");
  auto restored = PlayTracker::from_snapshot(
      deserialize_snapshot(serialize_snapshot(snapshot)));
  const auto a = advance(tracker, frame, 5.0f);
  const auto b = advance(*restored, frame, 5.0f);
  expect(
      !a.play_detection->breakaway_target_bbox.has_value() &&
          !b.play_detection->breakaway_target_bbox.has_value() &&
          a.play_detection->moving_right == 4 &&
          b.play_detection->moving_right == 4,
      "restored tracker uses the live values");
}

void too_few_tracks_never_fire() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  PlayTrackerResults results;
  for (size_t frame = 0; frame < 12; ++frame) {
    std::vector<size_t> ids;
    std::vector<BBox> boxes;
    for (size_t i = 0; i + 1 < PlayDetector::kMinTracks; ++i) {
      const float left = 500.0f + 60.0f * i + 5.0f * frame;
      ids.push_back(i + 1);
      boxes.emplace_back(left, 400, left + 25, 495);
    }
    results = tracker.forward(ids, boxes);
  }
  const auto& detection = *results.play_detection;
  expect(
      detection.moving_right + 1 == PlayDetector::kMinTracks &&
          !detection.breakaway_target_bbox.has_value(),
      "a unanimous group below the minimum size is not a breakaway");
}

void rejects_values_a_snapshot_would_reject() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  expect_invalid(
      [&] { tracker.set_breakaway_detection(0.0f, 0.5f, 0.3f, 2.0f, 2); });
  expect_invalid(
      [&] { tracker.set_breakaway_detection(3.0f, 0.4f, 0.3f, 2.0f, 2); });
  expect_invalid(
      [&] { tracker.set_breakaway_detection(3.0f, 1.1f, 0.3f, 2.0f, 2); });
  expect_invalid(
      [&] { tracker.set_breakaway_detection(3.0f, 0.5f, -0.1f, 2.0f, 2); });
  expect_invalid(
      [&] { tracker.set_breakaway_detection(3.0f, 0.5f, 0.3f, -1.0f, 2); });
  // A rejected call changes nothing.
  expect(
      tracker.snapshot().config.play_detector.min_considered_group_velocity ==
          3.0f,
      "rejected tuning left the detector unchanged");
}

} // namespace

int main() {
  try {
    vote_is_reported();
    threshold_changes_take_effect_at_once();
    snapshot_carries_live_tuning();
    too_few_tracks_never_fire();
    rejects_values_a_snapshot_would_reject();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "play-detector tuning tests passed\n";
  return 0;
}
