from arousal_utils import *
from build_ratings_csv import *
import argparse
import os
import pandas as pd

root = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # Les données doivent être stockées dans HABS_DATA ou, par défaut, dans sample/
    ap.add_argument(
        "--output",
        required=True,
        help="Chemin du CSV de sortie"
    )

    args = ap.parse_args()

    # Utilisation exclusive des labels d'entraînement pour éviter toute fuite de données.
    data_dir = Path(os.environ.get("HABS_DATA", root / "sample"))
    lab = pd.read_csv(data_dir / "labels_train.csv", na_values=["TESTSUBJECT"])

    lab = lab[
        lab.rating_arousal.notna() &
        (lab.flagged_outliers != 1)
    ]

    long = lab.rename(
        columns={
            "participant_id": "pid",
            "rating_arousal": "rating"
        }
    )[["pid", "video", "rating"]]

    cal = fit_calibration(long)

    table, cuts = participant_scales(cal, n_classes=4)

    table.to_csv(args.output, index=False)