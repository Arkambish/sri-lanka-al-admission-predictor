#!/usr/bin/env python3
"""CLI prediction utility for a single candidate profile."""

from __future__ import annotations

import argparse
import os

import joblib
import numpy as np

from al_admission_xgboost import BAND_DISPLAY, build_inference_row, recommend_universities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict A/L competitiveness band for one candidate.")
    parser.add_argument("--model-path", default="outputs_al/model.joblib", help="Path to model artifact.")
    parser.add_argument("--stream", required=True)
    parser.add_argument("--sub1", required=True)
    parser.add_argument("--sub2", required=True)
    parser.add_argument("--sub3", required=True)
    parser.add_argument("--sub1-r", default="S")
    parser.add_argument("--sub2-r", default="S")
    parser.add_argument("--sub3-r", default="S")
    parser.add_argument("--ge-r", default="S")
    parser.add_argument("--cgt-score", default="")
    parser.add_argument("--syllabus", default="new")
    parser.add_argument("--gender", default="female")
    parser.add_argument("--birth-year", type=int, default=2002)
    parser.add_argument("--birth-month", type=int, default=1)
    parser.add_argument("--birth-day", type=int, default=1)
    parser.add_argument("--known-zscore", type=float, default=np.nan)
    parser.add_argument("--district", default="", help="Optional district for recommendation adjustment.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.model_path):
        raise FileNotFoundError(f"Model artifact not found: {args.model_path}")

    artifact = joblib.load(args.model_path)
    row = build_inference_row(
        {
            "stream": args.stream,
            "sub1": args.sub1,
            "sub2": args.sub2,
            "sub3": args.sub3,
            "sub1_r": args.sub1_r,
            "sub2_r": args.sub2_r,
            "sub3_r": args.sub3_r,
            "ge_r": args.ge_r,
            "cgt_score": args.cgt_score if str(args.cgt_score).strip() else np.nan,
            "syllabus": args.syllabus,
            "gender": args.gender,
            "birth_year": args.birth_year,
            "birth_month_num": args.birth_month,
            "birth_day": args.birth_day,
        }
    )

    preprocessor = artifact["preprocessor"]
    model = artifact["model"]
    label_encoder = artifact["label_encoder"]

    transformed = preprocessor.transform(row)
    proba = model.predict_proba(transformed)[0]
    pred_idx = int(np.argmax(proba))
    pred_band = str(label_encoder.inverse_transform([pred_idx])[0])
    confidence = float(proba[pred_idx])

    stream_quantiles = artifact.get("stream_quantiles", {})
    band_zscore_medians = artifact.get("band_zscore_medians", {})
    if np.isnan(args.known_zscore):
        zscore = band_zscore_medians.get(args.stream.upper(), {}).get(pred_band)
        if zscore is None:
            zscore = stream_quantiles.get(args.stream.upper(), {}).get("q50", 0.0)
    else:
        zscore = float(args.known_zscore)

    rec = recommend_universities(
        args.stream.upper(),
        float(zscore),
        stream_quantiles,
        district=args.district,
    )

    print("Predicted band:", BAND_DISPLAY.get(pred_band, pred_band))
    print(f"Confidence: {confidence * 100:.2f}%")
    print(f"Z-score used: {float(zscore):.3f}")
    if args.district:
        print("District:", args.district)
    print("Tier:", rec["tier"])
    print("Suggested universities:")
    for uni in rec["recommendations"]:
        print("-", uni)
    print("Suggested course pathways:")
    for course in rec.get("courses", []):
        print("-", course)


if __name__ == "__main__":
    main()
