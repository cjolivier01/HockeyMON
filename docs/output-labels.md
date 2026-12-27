# Output labels

`--output-label "camera trial-2"` adds `-camera_trial_2` before the run's
numeric index. `--label` is an alias. The desktop and browser expose **Output
label** in Output Routing. Saving a preset retains it; clearing the field
explicitly overrides an inherited label. The canonical configuration key is
`output.label`, whose empty default lives in `hmlib/config/baseline.yaml`.

A run can publish these files together:

```
game-program_8k_output-with-audio-camera_trial_2-17.mp4
game-program_4k_output-with-audio-camera_trial_2-17.mp4
game-stitched_output-with-audio-camera_trial_2-17.mp4
game_telemetry-camera_trial_2-17.db
```

Labels accept ASCII letters, numbers, spaces, hyphens and underscores. Spaces,
hyphens and repeated underscores become one underscore; leading and trailing
separators disappear. The resulting label must fit 64 characters. Empty text
means no label. Other characters are rejected, including path separators. A
label that is a number alone is rejected too: behind one dash a number is the
run's generation. `2` and `007` are refused; `trial 2` is `trial_2` and `1 2`
is `1_2`.

## The label in a name

A label has one written form: one dash and the label, directly before the
name's generation number, or at the end of the stem where the name has no
number. That is `STEM-label-N.ext` and `STEM-label.ext`.

A label is read only after a known stem, and is optional there:
`STEM(?:LABEL)?(?:-(\d+))?.ext`. The known stems are the ones this project
writes: `…_output`, `…_output-with-audio`, `…_telemetry`, `tracking`,
`detections`, `camera`, `camera_fast`, `rink_mask_N`, `hstream_telemetry`,
`hstream_replay` and the like. The label's part is one pattern,
`hmlib.utils.output_label.PUBLISHED_LABEL`: a dash, then a word of letters,
digits and underscores that holds at least one character that is not a digit.
Every reader here uses that constant, but for the output-content helper
(`hmlib/ui/hstream_web_content.py`), which the browser service mirrors and which
keeps a copy of the text that a test holds equal. HockeyMONStream
(`hm::output_label::kPublishedPattern`) and the browser service
(`stream.artifact_names.PUBLISHED_LABEL`) keep the same text.

HockeyMON also labels names whose stem it does not know, such as an explicit
`--output-video my-video.mp4` or a save plugin's custom file name. A label
cannot be told from the rest of such a name by its form, so the code that needs
it is given the run's own label and matches that text as it is written:

- `add_output_label` leaves a name alone that already ends in this run's
  label, and recognises no other label.
- The publisher's numbering takes the run's label off a name before it looks
  for the same artifact's generations under other labels.
- `-with-audio` goes ahead of the run's label and number.

Nothing takes the last word behind a dash for a label.

These consequences are accepted:

- `-lookahead-18` does not say that a camera was planned. A run that planned
  none and whose own label is `lookahead` gets the same name.
- A file renamed by hand to `game-program_8k_output-with-audio-edited-17.mp4`
  reads as a run labelled `edited`. So do the two name parts HockeyMON writes
  itself after an archive's stem, `-full` and `-partN`.
- A name that already ends in the run's label counts as labelled: `my-video.mp4`
  under the label `video` stays `my-video.mp4`.
- A run labelled `tracking` is published without the order that links its
  tracking CSV last: every file of such a run reads as a tracking file.
- Files published earlier with two dashes before the label (`…--label-N`) are
  read by nothing until they are renamed.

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
`game-program_8k_output-with-audio-lookahead-18.mp4`,
`game_telemetry-lookahead_camera_trial_2-19.db`. HockeyMON plans no camera. Its
telemetry reader and its publisher's numbering read such a name as they read
any labelled one: its number counts in the game's one series. The workspace
catalog reads no label, so it lists no labelled archive; `-full` and `-partN`
after an archive's stem are name parts of its own.

HStream’s `scripts/find_obsolete_mp4s.py` keeps the newest generation of every
label: a file is superseded only by a newer one that carries the same label, or
by a newer one without a label where it has none. Its dry run, confirmed
cleanup, origin-sidecar pairing and Plex selection go by the numeric index
within a label. Original camera files are outside its export-name patterns.
`~/Videos/find_obsolete_mp4s.py` may point to that tracked script; no separate
copy needs maintenance.
