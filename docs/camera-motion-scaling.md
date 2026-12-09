# Native camera motion scaling

`hockeymon/csrc/play_tracker/MotionScale.*` converts a fully resolved camera
configuration from reference-rink pixel units and reference-frame intervals
to the current unpadded rink bounds and processing cadence. Call it once after
applying configuration overrides, before constructing `PlayTracker`.

The reference is supplied by the caller, with application defaults in the
shared `hmlib/config/baseline.yaml` / HStream `configs/baseline.yaml` under
`rink.camera.motion_reference`: 6800 × 2337.5 at 29.97 FPS. This approximates the
historical 8000 × 2750 uncropped panorama minus 15% per axis. No new UI is
provided. The separate `hmlib` Python configurator is not switched to this
native resolver by this change; existing callers without conversion retain
identity units.

Distances scale by the rink extent for each axis, with the exception of the
two maximum box dimensions described below, speeds by extent/FPS, and
accelerations by extent/FPS². Frame-count durations round to the nearest frame;
a positive duration remains at least one frame, and zero remains disabled.
Repeated damping uses an exponential
conversion. Player velocity history and breakaway detection/catch-up use
consistent processing-frame units. The conversion also stores units needed
by distance-to-acceleration gains, independent vertical stop thresholds,
per-frame reversal damping, and the pan hold's speed-derived distance cap.
The motion rectangle is separate from the allowable crop rectangle.

The minimum box size converts: how tight the camera may zoom is a fraction of
the ice. The maximum does not. `max_width` and `max_height` are image pixels
and are only clamped to the crop, because the widest shot is bound by the
picture the crop is taken from. Converting them from the reference instead
pins the frame to the rink's own height, and a fixed aspect ratio turns that
into a narrower frame: on a 2520-pixel rink in a 2991-pixel canvas the widest
16:9 crop falls from 5317 to 4480 pixels, 16% of the horizontal field of view,
and the goal leaves the end of the frame. Zero keeps meaning the arena box.

The reference tuning's speeds and accelerations are slower than a hockey rush.
`rink.camera.max_speed_ratio_*` and `max_accel_ratio_*` raise them, in
reference units and before this conversion, so the response they set is the
same physical speed and acceleration at any cadence. The shared baseline ships
1.5 and 2.5; see the comment there for what was measured and on which
recording, and what changes for a 29.97 FPS source. `hmlib`'s Python camera
reads the same four keys. It normalizes frame rate the same way — `camera.py`
divides acceleration by `_speed_scale` and `play_tracker.py` divides by it
again — but that scale folds in image width rather than the rink extent, so
its acceleration goes as the square of the image width where this path scales
by the rink extent once, and the same multiplier does not land identically.
`hmlib/camera/play_tracker.py` also still defaults all four ratios to 1.0 in
code, which no longer matches the shared baseline.

Snapshot schema 2 records these derived units. Schema 1 remains readable with
identity units, while schema 2 requires the fields. Callers must reject
velocity-state transfer across changed units or geometry. HStream's adapter
applies the same conversion to incoming runtime edits and restores scaled
base limits on reset.

`motion_scale_test` exercises spatial/temporal trajectory equivalence,
breakaway classification, rational FPS, damping, and checkpoint handling.
Discrete control-state transitions retain a one-frame timing tolerance.
