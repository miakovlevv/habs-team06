from arousal_utils import *
from build_ratings_csv import *
import argparse
import pandas as pd

root = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="", help="dossier contenant les JSON (ou un fichier)")
    ap.add_argument("--output", help="CSV de sortie")
    args = ap.parse_args()

    if args.source =="":
        lab = pd.read_csv(root / "labels_train.csv", na_values=["TESTSUBJECT"])
        lab = lab[lab.rating_arousal.notna() & (lab.flagged_outliers != 1)]
        long = lab.rename(columns={"participant_id": "pid", "rating_arousal": "rating"})[["pid", "video", "rating"]]
        cal = fit_calibration(long)
    else:
        out = build_ratings_csv(args.source)
        cal = fit_calibration(out)
    
    table, cuts = participant_scales(cal, n_classes=4)

    table.to_csv(args.output)