# Preregistration — Does the HEP follow the skin response, at equal heart rate?

*Laura — written on 2026-12-02, **before** any of the data below was downloaded or analysed.
Any later change will be added to the "Deviations" section at the end, with its date and reason.*

## Background (exploration, already done)

In [`laura_hep_peau.ipynb`](laura_hep_peau.ipynb) (13 participants from the HEP analysis), the
fronto-central HEP was more negative during videos followed by a skin conductance response (SCR)
than during videos without one: 100–351 ms, −0.31 µV, p = 0.033. Heart rate was also faster in these
videos (RR −18 ms, p = 0.007). Once beats were matched for RR interval, the effect kept its size
(−0.34 µV) but was no longer significant (p = 0.18; t(12) ≈ −1.41, d ≈ 0.39). The window, the SCR
definition and the matching procedure below are taken unchanged from that exploration.

## Hypothesis (single confirmatory test)

**H1.** In participants never used for any HEP analysis, the fronto-central HEP is more negative for
beats during videos *with* an SCR than for beats during videos *without* an SCR, **when beats are
matched for RR interval**.

## Participants

- Pool: training participants with at least one emotion-video session whose skin sensor and ECG were
  marked usable in the team's quality table (`latence/step4_sets/sessions.csv`: `ok_GSR` and `ok_HR`),
  excluding the 26 participants already used in the HEP analysis. 233 participants qualify.
- **70 participants drawn at random** (`numpy.random.default_rng(2026)`, 89 sessions), listed in
  [`participants_hep_scr.txt`](participants_hep_scr.txt) and
  [`participants_hep_scr_sessions.csv`](participants_hep_scr_sessions.csv). Only these sessions are
  downloaded. Some of these participants belong to the team's exploration or confirmation sets for the
  skin-window test; this does not matter here, because no HEP or SCR-split analysis was ever run on them.
- Power: with d = 0.39 (exploration estimate), 50 usable participants give 86 % power (one-sided,
  α = 0.05); with d = 0.30, 67 %. About 80 % of drawn participants are expected to be usable.

## Processing (unchanged code)

- EEG/ECG: `hep_utils.load_video_session` (CURATED data, 0.5–30 Hz, flat/noisy and pulse electrodes
  interpolated, average reference, 50 Hz notch on the ECG before `r_peaks`); epochs −200 to +800 ms,
  baseline −200 to −50 ms, next beat ≥ 600 ms later, peak-to-peak < 150 µV (`hep_utils.hep_epochs`).
- Measure: mean of the fronto-central cluster (Fz, F1, F2, FCz, FC1, FC2, C1, C2), **mean amplitude
  100–351 ms** (fixed, not re-derived from the new data).
- Skin: `gsr_utils` (Hugo's functions, unchanged). A recording day is excluded if the smoothed skin
  conductance range is < 0.05 µS. A video is "with SCR" if a non-artefact SCR starts between +1 and +11 s
  after its onset, "without SCR" otherwise; videos whose onset + 11 s falls after the end of the
  recording are excluded. All videos are used, rated or not (ratings are not needed).
- RR matching, per participant: beats with a valid RR interval are binned in 20 ms bins (0.3–2.0 s);
  in each bin, the same number of beats is drawn at random from both conditions
  (`numpy.random.default_rng(0)`).

## Inclusion

A participant is included if they have ≥ 50 beats in each condition before matching and ≥ 40 matched
beats per condition.

## Confirmatory test

- Per participant: difference with SCR − without SCR of the matched-beat mean amplitude (100–351 ms).
- **One-sample t-test, one-sided (H1: mean difference < 0), α = 0.05.** The Wilcoxon signed-rank test
  is reported alongside but is not the decision criterion.
- Decision: if p < 0.05, H1 is supported. Otherwise, it is not, and the effect (if any) is reported
  with its 95 % confidence interval.

## Secondary analyses (reported, not confirmatory)

1. Same comparison without RR matching (the exploration contrast).
2. Positive window 352–539 ms (matched).
3. Whole-scalp cluster-based permutation test (electrodes × time, 0–600 ms, matched beats).
4. Across participants, relation between the RR difference and the HEP difference.
5. Latency of the negative component (50 % fractional area, jackknife).
6. Arousal ratings of videos with vs without SCR.

## Deviations

- **2026-12-02 — code bug fix, no change to the analysis.** `gsr_utils.scr_per_video` crashed for a
  recording with no SCR at all (an empty table selected columns instead of rows), first seen for P009.
  Fixed so that such a recording gives "no SCR" for every video, as intended. Videos with at least one
  SCR are classified exactly as before. Participants that crashed are re-run with the fixed code;
  this was done before any result of the confirmatory test was computed.
