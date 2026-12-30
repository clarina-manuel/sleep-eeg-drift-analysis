import wfdb
import pandas as pd
import numpy as np
import os

RECORD_PATH = "data/correct/slp01a"
OUTPUT_PATH = "src/preprocessing/slp01a_stages.csv"

annotation = wfdb.rdann(RECORD_PATH, 'st')

fs = 250
epoch_length = 30

samples = annotation.sample
raw_notes = annotation.aux_note

window_indices = (samples / (fs * epoch_length)).astype(int)

clean_stages = []

for note in raw_notes:
    if note is None or note == "":
        clean_stages.append(None)
        continue

    # Extract first token (stage number)
    first_token = note.strip().split()[0]
    clean_stages.append(first_token)

stage_df = pd.DataFrame({
    "window": window_indices,
    "Stage": clean_stages
})

stage_df = stage_df.drop_duplicates(subset="window")
stage_df = stage_df.dropna()

stage_df.to_csv(OUTPUT_PATH, index=False)

print(stage_df.head())
print("Unique stages:", stage_df["Stage"].unique())