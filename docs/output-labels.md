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

The label is descriptive, not a separate version series or a retention flag.
Changing or clearing it continues above the highest existing numeric generation.
Native managed publication freezes it in the run manifest, so finalizer retries
keep the original destinations. Archive origin sidecars follow their video names.
Private working files and protocol identities remain owned by their existing
run; a standalone CLI's working video also carries the label.

HockeyMON uses the same spelling and generation rules for published videos,
telemetry and companions. Explicit numbered output filenames retain their index.
Unlabeled existing exports remain readable by Highlights, Camera Experiments and
other archive consumers.

HockeyMONStream publishes a run that planned its camera under `lookahead`, ahead
of the run's own label where it has one, behind one dash:
`game-program_8k_output-with-audio-lookahead-18.mp4`,
`game_telemetry-lookahead_camera_trial_2-19.db`. HockeyMON plans no camera and
writes no such name. Its telemetry reader and its publisher's numbering read
them: the number of such a file counts in the game's one series
(`output_label.PUBLISHED_LABEL`). The workspace catalog lists no labelled
archive, behind one dash or two.

HStream’s `scripts/find_obsolete_mp4s.py` compares generations across labels. Its dry run,
confirmed cleanup, origin-sidecar pairing and Plex selection use the numeric
index. A label does not protect an older output from cleanup. Original camera
files are outside its export-name patterns. `~/Videos/find_obsolete_mp4s.py` may
point to this tracked script; no separate copy needs maintenance.
