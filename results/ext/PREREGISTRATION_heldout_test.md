# Locked held-out test: walking, stair climbing and driving (PhysioNet accelerometry-walk-climb-drive 1.0.0)
Written 2026-11-28 18:21 UTC, BEFORE the dataset was downloaded or opened.

## Frozen system
- code/fis.py sha256 prefix: 9164ec9a3dc2af5f  (v3: 15 rules, five-level exercise output)
- results/ext/frozen_models.pkl sha256 prefix: abbcaf934cee4d14  (anchors fitted only on the 35 main-study participants)
- Only the wrist-vibration input is tested (this dataset has accelerometry only). Feature: log10 power of |acc| above 3.5 Hz,
  30-s windows, left-wrist accelerometer resampled to 32 Hz and expressed in g. No parameter is changed after this file.

## Predictions (decision rules fixed in advance)
1. Walking: >= 90% of windows read as movement (membership of "vibration Low" < 0.5).
2. Stair climbing (ascending and descending pooled): >= 90% of windows read as movement.
3. Driving: we have no strong prior. We will report the share of driving windows read as movement and the median vibration,
   and treat any share above 20% as a failure mode that would suppress stress detection during driving.
4. Median vibration during walking will exceed the main-study aerobic (cycling) anchor (-0.17).
Outcome reporting: all four results are reported in the paper whatever they are.
