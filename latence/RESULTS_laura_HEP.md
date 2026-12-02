# Step 2 — Heartbeat-evoked potential (HEP) and arousal

*Laura — analysis notebooks: [`laura_hep.ipynb`](laura_hep.ipynb) (single participant, method),
[`laura_hep_groupe.ipynb`](laura_hep_groupe.ipynb) (group, high vs low),
[`laura_hep_corrections.ipynb`](laura_hep_corrections.ipynb) (window corrections),
[`laura_hep_repos.ipynb`](laura_hep_repos.ipynb) (videos vs rest),
[`laura_hep_peau.ipynb`](laura_hep_peau.ipynb) (HEP and skin response),
[`arousal_definition.ipynb`](arousal_definition.ipynb) (definition of high / low arousal).*

## Summary

- A robust heartbeat-evoked potential is present in the group: real heartbeats produce a
  centro-parietal positivity (160–596 ms, cluster p = 0.0005) and a frontal negativity
  (148–452 ms, p = 0.004) compared with randomly placed surrogate beats.
- **The HEP does not differ between high- and low-arousal videos**, neither in amplitude
  (p ≥ 0.52) nor in latency (0 ± 13 ms), nor anywhere on the scalp (smallest cluster p = 0.65).
- **The HEP does not differ between watching videos and resting with eyes open** (smallest cluster
  p = 0.35; latency −6 ± 12 ms, p = 0.62).
- Exploratory lead: the HEP is more negative during videos that trigger a skin conductance response
  (SCR) (−0.31 µV, p = 0.033), but heart rate also differs between these videos, and the effect is
  no longer significant once beats are matched for heart rate (−0.34 µV, p = 0.18).
- Cardiac controls (heart rate, ECG shape, surrogate beats) show that none of the null results is
  masked by, and none of the positive results is produced by, the cardiac field artefact — except
  for the SCR lead, where this cannot be fully excluded.

## 1. Methods

**Participants and data.** 26 participants (the 25 drawn with seed 42 for the team analyses, plus
P001), CURATED data, up to two recording days each, all emotion videos. Four were excluded
(P086: not enough videos per condition; P097, P448, P462: fewer than 50 usable beats per condition),
leaving **22 participants**.

**Definition of high / low arousal.** Participants use the 1–9 rating scale very differently (mean
rating from 2.6 to 7.6 across participants; cohort 1 gives integer ratings, cohorts 2–5 use a
slider), so a fixed threshold is not appropriate. We compared four definitions on all 317 training
participants (27 221 rated videos) and chose **per-participant tertiles**: "low" = the participant's
least arousing third of videos, "high" = the most arousing third, middle third discarded. This keeps
308/317 participants with a median of 33 videos per group and a median rating gap of 4.9 points;
the videos a participant calls "high" are also rated as more arousing by the other participants
(+1.9 points), and videos seen twice fall into the same group 94 % of the time. Participants with a
rating SD < 1 or fewer than 8 videos per group are excluded. Ratings come from `labels_train.csv`
only; implementation in [`arousal_split.py`](arousal_split.py).

**Preprocessing.** EEG band-pass 0.5–30 Hz; flat or very noisy electrodes interpolated; average
reference. Two pitfalls specific to the HEP were handled:
- *Pulse electrodes*: an electrode lying over an artery records the pulse wave 200–400 ms after the
  R peak, i.e. inside the HEP window, with a much larger amplitude (on P001, electrode C1 alone
  created a −1 µV fake HEP over the whole fronto-central cluster). Such electrodes were detected
  automatically (beat-locked response > 5 robust SD above the other electrodes) and interpolated.
- *Mains noise on the ECG*: 50 Hz was notch-filtered before R-peak detection (Hugo's validated
  `r_peaks`); without it, R peaks were shifted by a median of 4 ms on noisy recordings, which matters
  when measuring latencies.

**Epochs.** −200 to +800 ms around each R peak occurring during a video; baseline −200 to −50 ms
(before the QRS complex); a beat is kept if the next beat comes ≥ 600 ms later and the peak-to-peak
amplitude is < 150 µV. The main measure is the mean over a fronto-central cluster
(Fz, F1, F2, FCz, FC1, FC2, C1, C2).

**Statistics.** Each participant contributes one average per condition; tests are run across
participants (paired t-test and Wilcoxon). Whole-scalp effects were tested with cluster-based
permutation tests (electrodes × time, 0–600 ms, 2000 permutations), which require no choice of
window or electrodes. Latency = 50 % fractional-area latency of the negative component, compared with
the jackknife procedure (Miller, Patterson & Ulrich, 1998; Ulrich & Miller, 2001). Amplitude and
latency windows were defined on the average of the two conditions being compared ("collapsed
localizer"), bounded by zero crossings and never starting before 100 ms (end of the QRS complex), so
that the window cannot favour either condition.

**Controls.** (1) Surrogate beats: same videos, same number of time points, placed at random — the
resulting "HEP" should be flat. (2) Heart rate (RR interval): a faster heart brings the T wave and the
next beat earlier and can mimic a latency change. (3) Mean ECG shape: a difference could leak into
the EEG through the cardiac field artefact.

## 2. A heartbeat-evoked potential is present

The whole-scalp cluster test comparing real and surrogate beats (22 participants) finds a positive
centro-parietal cluster (160–596 ms, 32 electrodes, p = 0.0005) and a negative frontal cluster
(148–452 ms, 26 electrodes, p = 0.004). On the fronto-central cluster, the HEP is a negative
deflection between ~150 and 320 ms (peak ≈ 255 ms; real − surrogate −0.34 µV, p < 0.001) followed by a
positivity after ~380 ms (+0.17 µV, p = 0.04).

![Cluster test real vs surrogate beats](figures_laura/fig1_hep_exists_clusters.png)
*Figure 1. Real − surrogate beats, t-values over the scalp for the two significant clusters (marked
electrodes belong to the cluster).*

![HEP real vs surrogate](figures_laura/fig2_hep_real_vs_surrogate.png)
*Figure 2. Fronto-central HEP, mean of 22 participants (band = 95 % CI across participants).*

## 3. The HEP does not change with arousal

| Measure (fronto-central) | Low | High | High − low | p |
|---|---|---|---|---|
| Negative component, 100–361 ms | −0.29 µV | −0.27 µV | +0.02 µV | 0.78 (Wilcoxon 0.87) |
| Positive component, 362–600 ms | +0.08 µV | +0.14 µV | +0.06 µV | 0.52 (Wilcoxon 0.41) |
| Latency of the negative component | 229 ms | 229 ms | 0 ± 13 ms (jackknife SE) | 1.00 |

- Whole scalp: no cluster (smallest p = 0.65).
- Individual differences are spread evenly around zero: 11 of 22 participants have a larger
  amplitude in high arousal (Figure 4).
- Controls: identical heart rate (RR high − low −3 ms, p = 0.48) and mean ECG (p = 0.28); no relation
  between the RR difference and the HEP difference across participants (r = 0.13, p = 0.57). Nothing
  could therefore mask or create a difference.
- Sensitivity: the latency is measured with a group-level precision of ~10 ms; simulations in which
  an effect was added to the data indicate that a shift of about 30 ms or an amplitude change of about
  0.3 µV would have been detected. Smaller effects cannot be excluded with 22 participants.

![High vs low](figures_laura/fig3_high_vs_low.png)
*Figure 3. Fronto-central HEP for low- and high-arousal videos; shaded areas = windows defined on the
mean of both conditions.*

![Amplitude per participant](figures_laura/fig4_amplitude_per_participant.png)
*Figure 4. High − low amplitude difference (250–450 ms) for each participant.*

![Cardiac controls](figures_laura/fig5_cardiac_controls_high_low.png)
*Figure 5. Cardiac controls: RR interval per participant (left) and normalised mean ECG (right).*

## 4. The HEP does not differ between videos and rest

To test whether the brain processes heartbeats differently while watching videos in general, we
compared the video HEP with the HEP at rest with eyes open (30 s from the resting-state recording +
2 × 60 s from the artefact task, per day), with the same cleaning and the same interpolated
electrodes. 16 participants had enough resting beats (median 137 beats at rest vs 908 during videos).

| Measure (fronto-central) | Rest (eyes open) | Videos | Videos − rest | p |
|---|---|---|---|---|
| Negative component, 100–379 ms | −0.36 µV | −0.26 µV | +0.10 µV | 0.31 |
| Positive component, 421–475 ms | −0.10 µV | +0.15 µV | +0.25 µV | 0.17 |
| Latency of the negative component | 235 ms | 229 ms | −6 ± 12 ms | 0.62 |

- Whole scalp: no cluster (smallest p = 0.35).
- Heart rate identical (RR 875 ms during videos vs 880 ms at rest, p = 0.65).

![Videos vs rest](figures_laura/fig6_videos_vs_rest.png)
*Figure 6. Fronto-central HEP during videos and at rest with eyes open (16 participants).*

*Note on window choice.* In a first version, the latency was searched within a fixed 200–600 ms window,
which cut off the onset of the negative component; this produced an apparent trend (rest later by
−38 ± 31 ms, p = 0.24) that disappears when the latency is measured over the whole component. All
conclusions above use the corrected windows; the window-free cluster tests are unaffected.

## 5. Exploratory lead: HEP and skin conductance responses

Because the arousal rating is subjective, we also split the videos by an objective bodily reaction:
a video is "with SCR" if a skin conductance response (detected with Hugo's functions, artefacts
excluded) starts 1–11 s after its onset.

- **Consistency with Hugo's analysis**: SCRs are slightly more frequent after videos rated as
  arousing (median Spearman rho = 0.11, 11/16 participants positive, p = 0.011; Hugo: 0.16).
- **HEP**: in the 13 participants with enough beats in both conditions, the HEP is more negative
  during videos with an SCR (100–351 ms: −0.31 µV, p = 0.033, Wilcoxon p = 0.027, 10/13 participants);
  no latency difference (+16 ± 18 ms, p = 0.40).
- **But**: the heart beats faster during these videos (RR −18 ms, p = 0.007). When beats are matched
  for RR interval (20 ms bins), the effect keeps a similar size (−0.34 µV) but is no longer
  significant (p = 0.18, 8/13 participants), with fewer beats. Across participants the HEP difference
  does not follow the RR difference (r = −0.04), which makes a purely cardiac explanation unlikely
  but does not rule it out. The p = 0.033 is also not corrected for the two windows tested.

![HEP with vs without SCR](figures_laura/fig7_scr_vs_noscr.png)
*Figure 7. Fronto-central HEP for videos with and without an SCR (13 participants).*

This is a lead, not a result: it would fit the idea that the HEP tracks the actual state of the body
rather than the reported feeling, but it needs more participants with a working skin sensor
(15 recording days had to be excluded for a flat or saturated sensor).

## 6. Interpretation for the project

With these data, the HEP is clearly present but distinguishes neither high from low arousal nor
videos from rest. For the prediction step (step 4), HEP amplitude or latency is therefore unlikely to
carry useful information about the arousal rating, and "comparing each participant with their own
rest" through the HEP should not add much. The link with skin responses is the only lead worth
following, as it concerns the body's reaction rather than the self-report.

## 7. Limitations

- 22 participants (16 for rest, 13 for the skin analysis): small effects may go unnoticed.
- Ratings are subjective and relative; for 22 of the 317 participants the low and high thresholds are
  less than one point apart.
- The fronto-central cluster comes from the literature, whereas the HEP in these data is mainly
  centro-parietal (positive) and frontal (negative); the whole-scalp cluster tests compensate for this.
- The HEP overlaps in time with the T wave: part of its shape may come from the cardiac field
  artefact. This does not affect the condition comparisons (identical ECG), but limits the
  interpretation of the shape itself. A cardiac ICA was tested on P001 and found no cardiac component.
- Rest recordings are short (at most 2.5 min with eyes open per day), so the rest HEP is noisier.
- In the skin analysis, an SCR can start up to 11 s after video onset, so some "with SCR" beats
  precede the skin response; videos with an SCR are also rated slightly more arousing (5.6 vs 5.1),
  so the two contrasts partly overlap.
