# Reading each body signal at its own time to predict arousal

**HABS Neuro-AI Hackathon 2026 · Team 06** — Hugo Trebert, Laura Ehrentrant, Maroua Zoubir, Mikhail Iakovlev · Mentor: Moritz

📄 **Written summary: [`docs/summary.pdf`](docs/summary.pdf)** · 📖 Dataset: [`DATASET.md`](DATASET.md)

## Question

Body signals do not react to a video at the same time: heart rate changes within a second, skin conductance
starts 1–3 s after a stimulus and peaks several seconds later. **Does reading each signal at its own latency,
instead of in the video window, improve the prediction of high vs low self-reported arousal in participants a
model has never seen?**

## Main result

After an exploration on 37 participants, we **preregistered one test** ([`latence/step4_preregistration.md`](latence/step4_preregistration.md)):
skin conductance read **2–12 s** after video onset instead of 0–10 s. We ran it once on **219 participants never
used before**, in three sets.

![Confirmation](latence/figures/step4_confirmation.png)

| Set | Participants | Skin 2–12 s vs 0–10 s (logistic regression) | Same test, autoencoder |
|---|---|---|---|
| Cohorts 1–2, day 1 (**primary**) | 98 | **+0.007 AUC, p = 0.020** | +0.014, p = 0.012 |
| Cohorts 1–2, day 2 (same people, second day) | 109 | +0.005, p = 0.07 | −0.002, p = 0.84 |
| Cohorts 3–5, day 1 (other people, other video order) | 66 | +0.016, p = 0.0001 | +0.012, p = 0.001 |

AUC is computed within each test participant (leave-one-participant-out); p: Wilcoxon signed-rank on the
per-participant differences.

- **Small but replicated gain**, found again by a model of a different kind (Maroua's multimodal autoencoder,
  trained without ratings) and with a different definition of high / low arousal (Mikhail's rater calibration).
- **Only the skin carries arousal information** here; heart rate, pupil and respiration add nothing on new
  participants. Adding skin-response (SCR) features gives another ≈ +0.014.
- **Several "effects" were artefacts of the trial structure**: the 5 s preparation screen before each video
  produced a false brain → skin link; the HEP (brain response to heartbeats) is clearly present but does not
  change with arousal.

## Where to look

| Step | Main notebook / script | Author | Language |
|---|---|---|---|
| 1 · Validate the delay tool (breathing → heart rate) | [`latence/hugo_latency_validation.ipynb`](latence/hugo_latency_validation.ipynb) | Hugo | EN |
| Heart → skin delay | [`starting_notebooks/maroua_latence_coeur_peau.ipynb`](starting_notebooks/maroua_latence_coeur_peau.ipynb) | Maroua | EN |
| 2 · Heartbeat-evoked potential (HEP) | [`latence/laura_hep_corrections.ipynb`](latence/laura_hep_corrections.ipynb) (final), [`laura_hep_groupe`](latence/laura_hep_groupe.ipynb), [`laura_hep_repos`](latence/laura_hep_repos.ipynb), [`laura_hep_peau`](latence/laura_hep_peau.ipynb) | Laura | FR |
| 3 · Brain → skin (null result) | [`latence/hugo_brain_skin.ipynb`](latence/hugo_brain_skin.ipynb) | Hugo | EN |
| 4 · **Prediction: exploration and confirmation** | [`latence/hugo_arousal.ipynb`](latence/hugo_arousal.ipynb) (section 4.4 = figure above) | Hugo | EN |
| 4 · Autoencoder on the same test sets | [`starting_notebooks/maroua_autoencodeur_peau_2_12.ipynb`](starting_notebooks/maroua_autoencodeur_peau_2_12.ipynb) | Maroua | EN |
| High / low arousal definition | [`latence/arousal_split.py`](latence/arousal_split.py), [`latence/arousal_definition.ipynb`](latence/arousal_definition.ipynb) | Laura | FR |
| Rater calibration (robustness) | [`arousal/`](arousal/) (`compute_arousal_thresholds.py`) | Mikhail | FR |

Shared code: [`latence/physio_utils.py`](latence/physio_utils.py) (ECG R-peaks, heart rate, respiration, delays),
[`latence/hep_utils.py`](latence/hep_utils.py) (HEP), [`latence/gsr_utils.py`](latence/gsr_utils.py) (skin responses),
[`latence/arousal_pipeline.py`](latence/arousal_pipeline.py) (step 4: feature extraction and evaluation).
The other notebooks are earlier explorations, kept for the record. Notebooks are in English or French (see table).

## Reproduce the main result

**Environment** (Python 3.12):

```bash
conda env create -f starting_notebooks/environment.yml && conda activate hackathon-eeg   # includes torch (CPU) for the autoencoder
export HABS_DATA=/path/to/dataset      # folder with PREPROCESSED/, CURATED/ and labels_train.csv (read only)
```

**1. Feature extraction** (1-s bins around each video, no ratings used), on the HABS machine:
`process.py` calls [`latence/process_step4.py`](latence/process_step4.py) (Actions → HABS → Run workflow).
Download `all_trials.csv` and `all_participants.csv` into a folder `OUT` outside the dataset.

**2. Preregistered test and replications:**

```bash
EXCL="latence/participants_dev20.txt latence/participants_confirm20_final.txt"   # exploration set
python latence/arousal_pipeline.py evaluate --data-root $HABS_DATA --features OUT --days 1 --cohorts 1 2 --exclude $EXCL --save
python latence/arousal_pipeline.py evaluate --data-root $HABS_DATA --features OUT --days 2 --cohorts 1 2 --exclude $EXCL --save
python latence/arousal_pipeline.py evaluate --data-root $HABS_DATA --features OUT --days 1 --cohorts 3 4 5 --exclude $EXCL --save
# add --split calib for Mikhail's calibrated high / low split
```

**3. Figure:** run section 4.4 of `latence/hugo_arousal.ipynb` with `HABS_RESULTS=OUT`.

**Autoencoder:** run `starting_notebooks/maroua_autoencodeur_peau_2_12.ipynb` with `HABS_ALL_TRIALS=OUT/all_trials.csv`;
it uses the exact test sets of [`latence/step4_sets/`](latence/step4_sets/). Its results are in
`starting_notebooks/resultats_autoencodeur_peau_2_12/`.

**HEP:** `python latence/hep_group.py --all` (CURATED data), then Laura's notebooks.

## Team

- **Hugo**: delay tool and its validation, brain → skin tests, preregistered test, feature extraction, skin quality criterion.
- **Laura**: HEP pipeline and tests, team high / low arousal definition, signal pitfalls (50 Hz, pulse artefacts), leakage check.
- **Maroua**: heart → skin delay, multimodal autoencoder and model comparisons, marker-to-clip pitfall.
- **Mikhail**: rater-bias calibration of arousal ratings.

<sub>The original hackathon instructions (accounts, GPU runs) are in [`docs/HACKATHON_TEMPLATE_README.md`](docs/HACKATHON_TEMPLATE_README.md).</sub>
