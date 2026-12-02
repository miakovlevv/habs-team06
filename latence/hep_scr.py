"""HEP with vs without a skin conductance response (SCR), at equal heart rate.

Processing for the preregistered test (hep_scr_preregistration.md). Same chain as the exploration
(laura_hep_peau.ipynb + hep_group.py), without the arousal split (ratings are not needed):

  - EEG/ECG: hep_utils.load_video_session + hep_epochs (unchanged);
  - skin: gsr_utils (Hugo's functions, unchanged); flat day (range < 0.05 uS) excluded;
    video "with SCR" = non-artefact SCR starting +1 to +11 s after onset;
    videos whose onset + 11 s falls after the end of the recording are excluded;
  - RR matching per participant: 20 ms bins (0.3-2.0 s), same number of beats drawn in both
    conditions in each bin, numpy.random.default_rng(0).

One file per participant in HABS_DATA/derivatives/hep_scr/<subj>.npz, plus resume_scr.csv.
The other derivatives (hep/, hep_repos/) are not touched.

    python latence/hep_scr.py --sessions latence/participants_hep_scr_sessions.csv
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from physio_utils import DATA  # noqa: E402
from gsr_utils import FG, FLAT_RANGE, gsr_qc, read_gsr, scr_detect, scr_per_video, smooth_gsr  # noqa: E402
from hep_utils import FC_CLUSTER, cluster_wave, hep_epochs, load_labels, load_video_session  # noqa: E402

MIN_BEATS = 50        # per condition, before matching (preregistration)
MIN_MATCHED = 40      # per condition, after matching (preregistration)
RR_BINS = np.arange(0.3, 2.0, 0.02)
STEP = 4              # all-electrode data kept at 1000/4 = 250 Hz (whole-scalp secondary test)


def match_rr(rr, flag, seed=0):
    """Indices of RR-matched beats (with SCR, without SCR): same algorithm as the exploration."""
    rng = np.random.default_rng(seed)
    ok = ~np.isnan(rr) & ~np.isnan(flag)
    yes, no = np.where(ok & (flag == 1))[0], np.where(ok & (flag == 0))[0]
    by, bn = np.digitize(rr[yes], RR_BINS), np.digitize(rr[no], RR_BINS)
    sy, sn = [], []
    for b in np.unique(by):
        iy, i_n = yes[by == b], no[bn == b]
        k = min(len(iy), len(i_n))
        if k:
            sy += list(rng.choice(iy, k, replace=False))
            sn += list(rng.choice(i_n, k, replace=False))
    return np.array(sy, int), np.array(sn, int)


def process_subject(subj, days, labels):
    qc_days, vid_rows = {}, []
    waves, xs, flags, rrs, vids = [], [], [], [], []
    times = ch_names = None
    for d in days:
        g = smooth_gsr(read_gsr(subj, day=d))
        q = gsr_qc(g)
        qc_days[str(d)] = {"range_uS": round(float(q["range_uS"]), 4), "flat": bool(q["range_uS"] < FLAT_RANGE)}
        if qc_days[str(d)]["flat"]:
            continue
        scr = scr_detect(g)
        seg = load_video_session(subj, d, verbose=False)
        tr = seg["trials"]
        ok = (tr.on_s + 11 <= len(g) / FG).to_numpy()
        flag_of = {}
        for (has, amp), r in zip(scr_per_video(scr, tr.on_s[ok]), tr[ok].itertuples()):
            flag_of[r.trial] = float(has)
            vid_rows.append({"day": d, "trial": r.trial, "video": r.video, "arousal": r.arousal,
                             "scr": bool(has), "amp_uS": amp})
        ep = hep_epochs(seg)
        meta = ep.metadata.reset_index(drop=True)
        waves.append(cluster_wave(ep).astype(np.float32))
        xs.append((ep.get_data() * 1e6)[:, :, ::STEP].astype(np.float32))
        flags.append(meta.trial.map(flag_of).to_numpy(float))
        rrs.append(meta.rr_s.to_numpy(float))
        vids.append((str(d) + "_" + meta.trial.astype(str)).to_numpy())
        times, ch_names = ep.times, ep.ch_names
        del seg, ep

    summary = {"subj": subj, "days": json.dumps(days), "gsr_qc": json.dumps(qc_days)}
    if not waves:
        summary["excluded"] = "all days flat"
        return None, summary, pd.DataFrame(vid_rows)

    w, x = np.concatenate(waves), np.concatenate(xs)
    flag, rr, vid = np.concatenate(flags), np.concatenate(rrs), np.concatenate(vids)
    # float32 like the exploration (hep_group stored wave_rr in float32): RR values lying exactly on a
    # 20 ms bin edge fall in the same bin, so the matching reproduces the exploration exactly.
    rr = rr.astype(np.float32)
    n_yes, n_no = int((flag == 1).sum()), int((flag == 0).sum())
    sy, sn = match_rr(rr, flag)
    summary.update({"videos_scr": int(sum(r["scr"] for r in vid_rows)),
                    "videos_no_scr": int(sum(not r["scr"] for r in vid_rows)),
                    "beats_scr": n_yes, "beats_no_scr": n_no, "matched_per_cond": len(sy),
                    "rr_scr_s": float(np.nanmean(rr[flag == 1])) if n_yes else np.nan,
                    "rr_no_scr_s": float(np.nanmean(rr[flag == 0])) if n_no else np.nan})
    if n_yes < MIN_BEATS or n_no < MIN_BEATS:
        summary["excluded"] = f"fewer than {MIN_BEATS} beats in a condition"
    elif len(sy) < MIN_MATCHED:
        summary["excluded"] = f"fewer than {MIN_MATCHED} matched beats per condition"

    arrays = {"times": times, "times_250": times[::STEP], "ch_names": np.array(ch_names),
              "cluster": np.array(FC_CLUSTER),
              "waves": w, "beat_scr": flag.astype(np.float32), "beat_rr": rr.astype(np.float32),
              "beat_video": vid.astype(str), "matched_scr": sy, "matched_no_scr": sn}
    for name, idx in [("scr", flag == 1), ("no_scr", flag == 0), ("scr_m", sy), ("no_scr_m", sn)]:
        if np.size(x[idx]):
            arrays[f"evoked_{name}"] = x[idx].mean(0)          # (electrodes, time at 250 Hz), uV
    return arrays, summary, pd.DataFrame(vid_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", type=Path, required=True, help="CSV with columns participant, day")
    ap.add_argument("--out", type=Path, default=Path(DATA) / "derivatives" / "hep_scr")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    sessions = pd.read_csv(args.sessions)
    args.out.mkdir(parents=True, exist_ok=True)
    summary_file = args.out / "resume_scr.csv"
    done = pd.read_csv(summary_file) if summary_file.is_file() else pd.DataFrame(columns=["subj"])
    labels = load_labels()
    subjects = sorted(sessions.participant.unique())
    for i, subj in enumerate(subjects, 1):
        if not args.force and (args.out / f"{subj}.npz").is_file():
            print(f"[{i}/{len(subjects)}] {subj}: already done", flush=True)
            continue
        days = sorted(int(d) for d in sessions[sessions.participant == subj].day)
        t = time.time()
        try:
            arrays, summary, videos = process_subject(subj, days, labels)
            if arrays is not None:
                np.savez_compressed(args.out / f"{subj}.npz", **arrays)
            videos.assign(subj=subj).to_csv(args.out / f"{subj}_videos.csv", index=False)
            msg = summary.get("excluded") or (f"beats SCR {summary['beats_scr']} / no SCR {summary['beats_no_scr']},"
                                              f" matched {summary['matched_per_cond']}")
        except Exception as err:
            summary = {"subj": subj, "excluded": f"error: {err!r}"}
            msg = summary["excluded"]
            traceback.print_exc()
        print(f"[{i}/{len(subjects)}] {subj} ({time.time() - t:.0f} s): {msg}", flush=True)
        done = pd.concat([done[done.subj != subj], pd.DataFrame([summary])], ignore_index=True)
        done.to_csv(summary_file, index=False)


if __name__ == "__main__":
    main()
