"""Entry point of the HABS platform (Actions -> HABS -> Run workflow): the platform calls process(data_dir, out_dir).

Team 06 uses it for the step-4 feature extraction on the whole dataset (latence/process_step4.py):
for every rated video, heart rate, skin conductance, pupil and respiration in 1-s bins from -5 to +15 s around
video onset, plus skin-response (SCR) features. No rating is used. Writes all_trials.csv and
all_participants.csv into out_dir; the evaluation then runs locally (latence/arousal_pipeline.py evaluate,
see README.md).

Optional environment variables: HABS_DAYS (default "1 2"), HABS_WORKERS, HABS_TIME_BUDGET_MIN, HABS_LIMIT.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "latence"))
from process_step4 import process  # noqa: E402,F401
