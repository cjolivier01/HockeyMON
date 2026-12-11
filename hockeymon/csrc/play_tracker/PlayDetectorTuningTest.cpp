#include "hockeymon/csrc/play_tracker/PlayTrackerSnapshot.h"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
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

// Six skaters. The first `moving` of them skate at (dx, dy) pixels a frame and
// the rest stand still.
struct Skating {
  size_t moving{4};
  float dx{5.0f};
  float dy{0.0f};
};

BBox skater(size_t index, size_t frame, const Skating& skating) {
  const bool moves = index < skating.moving;
  const float left =
      2000.0f + 60.0f * index + (moves ? skating.dx * frame : 0.0f);
  const float top = 400.0f + (moves ? skating.dy * frame : 0.0f);
  return BBox(left, top, left + 25, top + 95);
}

PlayTrackerResults advance(
    PlayTracker& tracker,
    size_t frame,
    const Skating& skating) {
  std::vector<size_t> ids;
  std::vector<BBox> boxes;
  for (size_t i = 0; i < 6; ++i) {
    ids.push_back(i + 1);
    boxes.push_back(skater(i, frame, skating));
  }
  return tracker.forward(ids, boxes);
}

PlayTrackerResults advance(PlayTracker& tracker, size_t frame, float speed) {
  return advance(tracker, frame, Skating{.moving = 4, .dx = speed});
}

bool same_detection(const PlayDetectorConfig& a, const PlayDetectorConfig& b) {
  return a.min_considered_group_velocity == b.min_considered_group_velocity &&
      a.group_ratio_threshold == b.group_ratio_threshold &&
      a.group_velocity_speed_ratio == b.group_velocity_speed_ratio &&
      a.scale_speed_constraints == b.scale_speed_constraints &&
      a.nonstop_delay_count == b.nonstop_delay_count &&
      a.breakaway_edge_bias == b.breakaway_edge_bias;
}

void vote_is_reported() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  const Skating skating{.moving = 4, .dx = 5.0f, .dy = 1.5f};
  PlayTrackerResults results;
  for (size_t frame = 0; frame < 12; ++frame) {
    results = advance(tracker, frame, skating);
  }
  const auto& detection = *results.play_detection;
  expect(detection.motions.size() == 6, "every considered track is reported");
  expect(detection.moving_right == 4 && detection.moving_left == 0, "vote");
  for (size_t i = 0; i < detection.motions.size(); ++i) {
    const auto& motion = detection.motions[i];
    expect(motion.tracking_id == i + 1, "motions are ordered by track");
    const bool moves = i < 4;
    expect(
        std::abs(motion.velocity.dx - (moves ? 5.0f : 0.0f)) < 1e-3f &&
            std::abs(motion.velocity.dy - (moves ? 1.5f : 0.0f)) < 1e-3f,
        "reported velocity");
    const hm::Point centre = skater(i, 11, skating).center();
    expect(
        std::abs(motion.center.x - centre.x) < 1e-3f &&
            std::abs(motion.center.y - centre.y) < 1e-3f,
        "reported centre is the track's last box centre");
  }
  // Four of six is over the default half, so the breakaway is declared.
  expect(detection.breakaway_target_bbox.has_value(), "breakaway declared");
}

void leftward_motion_is_counted_on_its_own_side() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  PlayTrackerResults results;
  for (size_t frame = 0; frame < 12; ++frame) {
    results = advance(tracker, frame, Skating{.moving = 5, .dx = -4.0f});
  }
  const auto& detection = *results.play_detection;
  expect(
      detection.moving_left == 5 && detection.moving_right == 0,
      "leftward skaters count as moving left");
  expect(
      detection.breakaway_target_bbox.has_value(),
      "five of six moving left is a breakaway");
}

void a_skater_exactly_at_the_speed_counts() {
  // The detector counts speeds at or above the setting. Three pixels a frame
  // from integer positions is exactly 3.0.
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  PlayTrackerResults results;
  for (size_t frame = 0; frame < 12; ++frame) {
    results = advance(tracker, frame, 3.0f);
  }
  const auto& detection = *results.play_detection;
  expect(
      detection.motions[0].velocity.dx == 3.0f,
      "the fixture is exactly at the setting");
  expect(
      detection.moving_right == 4 &&
          detection.breakaway_target_bbox.has_value(),
      "the vote counts a skater exactly at the setting, as the decision does");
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
  tracker.set_breakaway_detection(8.0f, 0.5f, 0.3f, 2.0f, 2, 0.5f);
  results = advance(tracker, frame++, 5.0f);
  expect(
      !results.play_detection->breakaway_target_bbox.has_value() &&
          results.play_detection->moving_right == 0,
      "velocity threshold applies on the next frame");
  expect(
      results.play_detection->motions.size() == 6,
      "track histories survive the change");

  // Back down, but require more of the group than is moving.
  tracker.set_breakaway_detection(3.0f, 0.8f, 0.3f, 2.0f, 2, 0.5f);
  results = advance(tracker, frame++, 5.0f);
  expect(
      !results.play_detection->breakaway_target_bbox.has_value() &&
          results.play_detection->moving_right == 4,
      "ratio threshold applies on the next frame");

  tracker.set_breakaway_detection(3.0f, 0.6f, 0.3f, 2.0f, 2, 0.5f);
  results = advance(tracker, frame++, 5.0f);
  expect(
      results.play_detection->breakaway_target_bbox.has_value(),
      "fires again once the ratio allows it");
}

// The bias places the breakaway target between the cluster's own centre and
// the leading skater, and a live change applies on the very next frame.
void edge_bias_places_the_target() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  size_t frame = 0;
  PlayTrackerResults results;
  // Skate long and fast enough that the four movers are clearly ahead of the
  // two who stand still, so the cluster's centre and the leading skater are
  // not the same point.
  for (; frame < 30; ++frame) {
    results = advance(tracker, frame, 20.0f);
  }
  expect(
      results.play_detection->breakaway_target_bbox.has_value(),
      "a breakaway is running before the bias is changed");

  // The skaters keep moving, so both ends are read from the same frame that
  // produced the target rather than carried between frames.
  for (const float bias : {0.0f, 0.25f, 0.5f, 0.75f, 1.0f}) {
    tracker.set_breakaway_detection(3.0f, 0.5f, 0.3f, 2.0f, 2, bias);
    results = advance(tracker, frame++, 20.0f);
    expect(
        results.play_detection->breakaway_target_bbox.has_value() &&
            results.play_detection->breakaway_edge_center.has_value(),
        "the bias does not change whether a breakaway is declared");
    const float cluster = results.final_cluster_box.center().x;
    const float edge = results.play_detection->breakaway_edge_center->x;
    const float placed =
        results.play_detection->breakaway_target_bbox->center().x;
    expect(edge > cluster, "the leading skater is ahead of the cluster");
    expect(
        std::abs(placed - (cluster + (edge - cluster) * bias)) < 1e-2f,
        "the target sits at the configured fraction of the way to the edge");
    expect(
        results.play_detection->breakaway_target_bbox->width() ==
            results.final_cluster_box.width(),
        "the bias moves the target without resizing it");
  }
}

void snapshot_carries_live_tuning() {
  PlayTracker tracker(BBox(0, 0, 4000, 1000), config());
  size_t frame = 0;
  for (; frame < 12; ++frame) {
    advance(tracker, frame, 5.0f);
  }
  // Four of six still count, but that is no longer enough of the group. The
  // configuration this tracker started with would declare a breakaway.
  tracker.set_breakaway_detection(4.0f, 0.75f, 0.1f, 4.0f, 7, 0.5f);
  const PlayTrackerSnapshot snapshot = tracker.snapshot();
  const auto& saved = snapshot.config.play_detector;
  expect(
      saved.min_considered_group_velocity == 4.0f &&
          saved.group_ratio_threshold == 0.75f &&
          saved.group_velocity_speed_ratio == 0.1f &&
          saved.scale_speed_constraints == 4.0f &&
          saved.nonstop_delay_count == 7 &&
          saved.breakaway_edge_bias == 0.5f,
      "snapshot records the live values");
  auto restored = PlayTracker::from_snapshot(
      deserialize_snapshot(serialize_snapshot(snapshot)));
  expect(
      same_detection(
          restored->breakaway_detection(), tracker.breakaway_detection()) &&
          restored->breakaway_detection().nonstop_delay_count == 7,
      "a restored tracker has every live value");
  const auto a = advance(tracker, frame, 5.0f);
  const auto b = advance(*restored, frame, 5.0f);
  expect(
      !a.play_detection->breakaway_target_bbox.has_value() &&
          !b.play_detection->breakaway_target_bbox.has_value() &&
          a.play_detection->moving_right == 4 &&
          b.play_detection->moving_right == 4,
      "restored tracker decides with the live values");
}

// The three settings that shape the chase only act once a breakaway is
// declared. A tracker restored in the middle of one must move as the original
// does.
void restored_tracker_chases_with_the_live_values() {
  PlayTrackerConfig tuned = config();
  // Without the time-to-destination cap, so that the chase is what sets the
  // fast box's speed.
  tuned.living_boxes[0].time_to_dest_speed_limit_frames = 0;
  PlayTracker tracker(BBox(0, 0, 4000, 1000), tuned);
  PlayTracker untuned(BBox(0, 0, 4000, 1000), tuned);
  size_t frame = 0;
  for (; frame < 12; ++frame) {
    advance(tracker, frame, 5.0f);
    advance(untuned, frame, 5.0f);
  }
  tracker.set_breakaway_detection(3.0f, 0.5f, 0.9f, 4.0f, 7, 0.5f);
  auto restored = PlayTracker::from_snapshot(
      deserialize_snapshot(serialize_snapshot(tracker.snapshot())));
  bool chased = false, differs_from_untuned = false;
  for (size_t step = 0; step < 30; ++step, ++frame) {
    const auto a = advance(tracker, frame, 5.0f);
    const auto b = advance(*restored, frame, 5.0f);
    const auto c = advance(untuned, frame, 5.0f);
    chased |= a.play_detection->breakaway_target_bbox.has_value();
    expect(
        a.tracking_boxes.size() == 2 && b.tracking_boxes.size() == 2,
        "both cameras have two boxes");
    for (size_t i = 0; i < 2; ++i) {
      expect(
          a.tracking_boxes[i].left == b.tracking_boxes[i].left &&
              a.tracking_boxes[i].right == b.tracking_boxes[i].right &&
              a.tracking_boxes[i].top == b.tracking_boxes[i].top &&
              a.tracking_boxes[i].bottom == b.tracking_boxes[i].bottom,
          "the restored camera moves exactly as the tuned one at step " +
              std::to_string(step));
      differs_from_untuned |=
          a.tracking_boxes[i].left != c.tracking_boxes[i].left;
    }
  }
  expect(chased, "the script declares a breakaway");
  expect(
      differs_from_untuned,
      "the chase settings change the camera, so the comparison means something");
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
  size_t frame = 0;
  for (; frame < 12; ++frame) {
    advance(tracker, frame, 5.0f);
  }
  const PlayDetectorConfig before = tracker.breakaway_detection();
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  const size_t too_long =
      static_cast<size_t>(std::numeric_limits<hm::IntValue>::max());
  const std::vector<std::function<void()>> rejected = {
      [&] { tracker.set_breakaway_detection(0.0f, 0.6f, 0.4f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(-1.0f, 0.6f, 0.4f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(nan, 0.6f, 0.4f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(infinity, 0.6f, 0.4f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.4f, 0.4f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, 1.1f, 0.4f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, nan, 0.4f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.6f, -0.1f, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.6f, infinity, 3.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.6f, 0.4f, -1.0f, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.6f, 0.4f, nan, 5, 0.5f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.6f, 0.4f, 3.0f, 5, -0.1f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.6f, 0.4f, 3.0f, 5, 1.1f); },
      [&] { tracker.set_breakaway_detection(4.0f, 0.6f, 0.4f, 3.0f, 5, nan); },
      [&] {
        tracker.set_breakaway_detection(4.0f, 0.6f, 0.4f, 3.0f, 5, infinity);
      },
      [&] {
        tracker.set_breakaway_detection(4.0f, 0.6f, 0.4f, 3.0f, too_long, 0.5f);
      },
  };
  for (const auto& call : rejected) {
    expect_invalid(call);
    // Every other value in these calls is acceptable and differs from what is
    // in force, so a setter that assigned before it validated would show here.
    expect(
        same_detection(tracker.breakaway_detection(), before),
        "a rejected call leaves the live detector unchanged");
    expect(
        same_detection(tracker.snapshot().config.play_detector, before),
        "a rejected call leaves the stored configuration unchanged");
  }
  // The longest delay the validator accepts is accepted here.
  tracker.set_breakaway_detection(3.0f, 0.5f, 0.3f, 2.0f, too_long - 1, 0.5f);
  tracker.set_breakaway_detection(
      before.min_considered_group_velocity,
      before.group_ratio_threshold,
      before.group_velocity_speed_ratio,
      before.scale_speed_constraints,
      before.nonstop_delay_count,
      before.breakaway_edge_bias);
  const auto results = advance(tracker, frame, 5.0f);
  expect(
      results.play_detection->moving_right == 4 &&
          std::abs(results.play_detection->motions[0].velocity.dx - 5.0f) <
              1e-3f,
      "track histories survive rejected and accepted calls");
}

} // namespace

int main() {
  try {
    vote_is_reported();
    leftward_motion_is_counted_on_its_own_side();
    a_skater_exactly_at_the_speed_counts();
    threshold_changes_take_effect_at_once();
    edge_bias_places_the_target();
    snapshot_carries_live_tuning();
    restored_tracker_chases_with_the_live_values();
    too_few_tracks_never_fire();
    rejects_values_a_snapshot_would_reject();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  std::cout << "play-detector tuning tests passed\n";
  return 0;
}
