"""Replay real flow-feature rows from a CSV through the trained detector.

This is a zero-privilege alternative to website_monitor.py's live packet
sniffing: no admin/root rights, no Npcap, and it never touches the network.
Each CSV row is scored by the real trained model, and results are written to
the same outputs/live_alerts.json and outputs/live_metrics.json files the
dashboard already reads -- so you see real detections on real recorded
traffic, just replayed instead of captured live.

The CSV can be:
  * a held-out slice of the original dataset (with a Label/" Label" column
    for comparison), or
  * any CSV sharing at least some of the model's feature column names --
    missing columns are filled with 0, same as live traffic.

Usage:
    python replay_csv.py path/to/flows.csv
    python replay_csv.py path/to/flows.csv --delay 0.3 --limit 200
"""
from __future__ import annotations

import argparse
import time

import joblib
import numpy as np
import pandas as pd

from config import BENIGN_LABEL, LABEL_COLUMN
from inference_contract import align_features, validate_bundle
from website_monitor import (  # noqa: E402  (reuses the real detection logic)
    HEALTH_FILE,
    OUTPUTS_DIR,
    apply_imputer_if_compatible,
    classify_status,
    log_event_to_json,
    runtime,
    update_health,
)


def load_bundle():
    bundle = joblib.load("outputs/inference_bundle.pkl")
    validate_bundle(bundle)
    return bundle


def replay(csv_path: str, delay: float, limit: int | None) -> None:
    bundle = load_bundle()
    model = bundle["model"]
    scaler = bundle["scaler"]
    selected_features = bundle["features"]
    label_encoder = bundle.get("label_encoder")

    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    label_col = LABEL_COLUMN.strip()
    true_labels = df[label_col] if label_col in df.columns else None

    feature_df = df.drop(columns=[c for c in [label_col] if c in df.columns])
    feature_df = feature_df.select_dtypes(include=[np.number])
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan).fillna(0)
    aligned = align_features(feature_df, selected_features)
    aligned = apply_imputer_if_compatible(aligned)

    if limit:
        aligned = aligned.head(limit)

    print(f"Replaying {len(aligned):,} rows from {csv_path}")
    print("Writing to outputs/live_alerts.json and outputs/live_metrics.json")
    print("(open the Streamlit dashboard to watch alerts arrive)\n")

    correct = 0
    total = 0

    for i in range(len(aligned)):
        row = aligned.iloc[[i]]
        scaled = pd.DataFrame(
            scaler.transform(row), columns=row.columns, index=row.index
        )
        raw_pred = int(np.array(model.predict(scaled)).flatten()[0])
        pred = (
            str(label_encoder.inverse_transform([raw_pred])[0])
            if label_encoder is not None
            else str(raw_pred)
        )

        confidence = None
        if hasattr(model, "predict_proba"):
            confidence = float(model.predict_proba(scaled)[0][raw_pred])
        conf = confidence if confidence is not None else 0.0

        status = classify_status(pred, conf, ip_type="CSV-Replay")

        src_label = f"REPLAY_ROW_{i}"
        if true_labels is not None:
            actual = str(true_labels.iloc[i]).strip()
            total += 1
            correct += int(
                (actual == BENIGN_LABEL) == (pred == BENIGN_LABEL)
            )
            src_label = f"REPLAY_ROW_{i} (actual={actual})"

        log_event_to_json(src_label, pred, conf, status)
        runtime["windows_processed"] += 1
        runtime["predictions"] += 1
        if status == "ATTACK":
            runtime["alerts_emitted"] += 1
        update_health()

        marker = "🚨" if status == "ATTACK" else ("⚠️ " if status == "SUSPICIOUS" else "  ")
        print(f"{marker} row {i:>5}  pred={pred:<20} conf={conf:.2f}  status={status}")
        time.sleep(delay)

    if total:
        print(f"\nBenign-vs-attack agreement with CSV labels: {correct}/{total} "
              f"({100 * correct / total:.1f}%)")
    print("\nDone.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay a CSV of flow rows through the trained detector")
    parser.add_argument("csv_path", help="CSV file with flow-feature columns (and optionally a Label column)")
    parser.add_argument("--delay", type=float, default=0.3, help="Seconds between rows (default 0.3)")
    parser.add_argument("--limit", type=int, default=None, help="Only replay the first N rows")
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        replay(args.csv_path, args.delay, args.limit)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
