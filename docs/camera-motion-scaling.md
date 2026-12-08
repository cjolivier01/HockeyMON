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

Distances scale by the rink extent for each axis, speeds by extent/FPS, and
accelerations by extent/FPS². Frame-count durations round to the nearest frame;
a positive duration remains at least one frame, and zero remains disabled.
Repeated damping uses an exponential
conversion. Player velocity history and breakaway detection/catch-up use
consistent processing-frame units. The conversion also stores units needed
by distance-to-acceleration gains, independent vertical stop thresholds,
per-frame reversal damping, and the pan hold's speed-derived distance cap.
The motion rectangle is separate from the allowable crop rectangle.

Snapshot schema 2 records these derived units. Schema 1 remains readable with
identity units, while schema 2 requires the fields. Callers must reject
velocity-state transfer across changed units or geometry. HStream's adapter
applies the same conversion to incoming runtime edits and restores scaled
base limits on reset.

`motion_scale_test` exercises spatial/temporal trajectory equivalence,
breakaway classification, rational FPS, damping, and checkpoint handling.
Discrete control-state transitions retain a one-frame timing tolerance.
