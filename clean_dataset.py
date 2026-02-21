#!/usr/bin/env python3
"""Create a cleaned A/L dataset CSV without training a model."""

from __future__ import annotations

import argparse

from al_admission_xgboost import clean_dataset_only


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean A/L 2020 dataset and export CSV.")
    parser.add_argument(
        "--csv-path",
        default="2020_al_data_kaggle_upload_new_old_syllabi.csv",
        help="Raw input CSV path.",
    )
    parser.add_argument(
        "--output-path",
        default="2020_al_data_cleaned.csv",
        help="Path for cleaned CSV output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = clean_dataset_only(args.csv_path, args.output_path)
    print(f"Cleaned dataset written to: {out}")


if __name__ == "__main__":
    main()
