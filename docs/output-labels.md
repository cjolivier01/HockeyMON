# Output labels

`--output-label "camera trial-2"` adds `--camera_trial_2` before the run's
numeric index. `--label` is an alias. The desktop and browser expose **Output
label** in Output Routing. Saving a preset retains it; clearing the field
explicitly overrides an inherited label. The canonical configuration key is
`output.label`, whose empty default lives in `hmlib/config/baseline.yaml`.

A run can publish these files together:

```
game-program_8k_output-with-audio--camera_trial_2-17.mp4
game-program_4k_output-with-audio--camera_trial_2-17.mp4
game-stitched_output-with-audio--camera_trial_2-17.mp4
game_telemetry--camera_trial_2-17.db
```

Labels accept ASCII letters, numbers, spaces, hyphens and underscores. Spaces,
hyphens and repeated underscores become one underscore; leading and trailing
separators disappear. The resulting label must fit 64 characters. Empty text
means no label. Other characters are rejected, including path separators.

The label is descriptive, not a separate version series.
Changing or clearing it continues above the highest existing numeric generation.
Native managed publication freezes it in the run manifest, so finalizer retries
keep the original destinations. Archive origin sidecars follow their video names.
Private working files and protocol identities remain owned by their existing
run; a standalone CLI's working video also carries the label.

HockeyMON uses the same spelling and generation rules for published videos,
telemetry and companions. Explicit numbered output filenames retain their index.
Unlabeled existing exports remain readable by Highlights, Camera Experiments and
other archive consumers.

HockeyMONStream gives a run that planned its camera the label `lookahead`, or
`lookahead_<label>` where the run has a label of its own:
`game-program_8k_output-with-audio--lookahead-18.mp4`. It is a label like any
other to every reader here.

HStream’s `scripts/find_obsolete_mp4s.py` keeps the newest generation of every
label: a file is superseded only by a newer one that carries the same label, or
by a newer one without a label where it has none. Its dry run, confirmed
cleanup, origin-sidecar pairing and Plex selection go by the numeric index
within a label. Original camera files are outside its export-name patterns.
`~/Videos/find_obsolete_mp4s.py` may point to that tracked script; no separate
copy needs maintenance.
