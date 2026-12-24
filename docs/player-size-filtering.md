# Player size filtering

Program Controls → Tracking provides three controls:

- **Ignore largest players (0 = off)** excludes the configured number of largest tracked bounding-box areas. The default is 1; enter 0 to disable it.
- **Ignore oversized players** enables the additional percentage filter. It defaults to unchecked.
- **Larger than other players' average (%)** sets the percentage above the average area of the other players. The default, 100%, excludes areas strictly greater than twice that average.

Changes apply live and Save Preset stores them for the game. These filters select players before both play framing and breakaway detection; they apply independently of the fast/follower motion tuning checkboxes.

The largest-count filter ranks all tracked people by bounding-box area before
referee and goalie exclusions. A role excluded from that largest-N group uses up
its slot: with count 1, a largest referee is removed without also dropping the
largest skater. A smaller referee does not consume the largest slot. Several
refs can consume several slots, but only if they are in the original largest N.
Ties follow input order.

Native recording captures the exact pre-role TLBR boxes, including excluded
refs and goalies, in each track's `camera_box_tlbr` telemetry attribute. Native
ranking uses those same float coordinates, so replay does not reconstruct area
from separately rounded widths and accidentally reverse a near tie.
When only camera capture is enabled, the same ordered boxes live in per-frame
`native-ranking` configuration events. Raw tracking capture remains optional;
role inclusion overrides require its class observations.

Role exclusions always apply. Size filtering then preserves at least three of
the remaining eligible subjects; when fewer than four remain after role
exclusions, size filters remove nobody else. The percentage filter compares each
survivor with the mean area of the other survivors, excluding itself. These
comparisons use one snapshot after role and largest-count exclusions, without
recalculating the mean after each percentage removal.

The matching defaults in hstream's `configs/baseline.yaml` and HockeyMON's `hmlib/config/baseline.yaml` are:

```yaml
rink:
  tracking:
    cam_ignore_largest: true
    cam_ignore_largest_count: 1
    cam_ignore_oversized: false
    cam_oversized_percent: 100
```

`cam_ignore_largest` remains the compatibility enable switch for existing rink and game configurations. A legacy `false` still disables the count filter. Editing the count in the Program UI updates both the count and that switch. The percentage filter is independent.

Native play-tracker YAML uses `ignore-largest-bbox`, `ignore-largest-bbox-count`, `ignore-oversized-bboxes`, and `oversized-bbox-percent`. HockeyMON's native and Python play trackers use the same selection rules. Size means bounding-box **area**, not height or real-world player size; the filter helps with nearby referees and bench traffic but does not classify those roles.
