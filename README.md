# DDoS Detection Pipeline

A machine-learning pipeline that trains models to recognise DDoS traffic from
network-flow features, then deploys the best one as a **real-time detector**
that scores live traffic and raises alerts on a dashboard.

Trained and evaluated on the real [CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html)
dataset (~10M sampled rows across 11 attack-type CSVs).

## Results

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| J48 (Decision Tree) | 0.795 | 0.824 | 0.795 | 0.782 | 0.971 |
| Random Forest | 0.875 | 0.901 | 0.875 | 0.864 | 0.985 |
| Naive Bayes | 0.460 | 0.518 | 0.460 | 0.410 | 0.917 |
| **XGBoost (deployed)** | **0.897** | **0.913** | **0.897** | **0.886** | **0.986** |

XGBoost is selected automatically for deployment (`RECALL_WEIGHT`/`PRECISION_WEIGHT`
in `config.py` control that trade-off). 5-fold cross-validation on a 500k-row
sample confirms the recall is stable (0.897 ± 0.001), not a lucky split. Full
run log: `training output.txt`.

## How it works

```
CSV flow data → preprocess → feature selection (top-K) → train 4 models
    → pick best for deployment → outputs/inference_bundle.pkl
                                          │
                 ┌────────────────────────┼─────────────────────────┐
                 ▼                        ▼                         ▼
     website_monitor.py          replay_csv.py              demo_replay_attack.py
     (live packet sniffing,      (replays a CSV of real     (sends synthetic
      needs admin/root)           flow rows, no privileges)  feature values, no
                                                               CSV needed)
                                          │
                                          ▼
                              outputs/live_alerts.json, live_metrics.json
                                          │
                                          ▼
                                    streamlit run app.py  (dashboard)
```

All three right-hand paths feed the same detector logic and the same
dashboard — they differ only in where the traffic comes from.

## Quick start

```bash
pip install -r requirements.txt

# 1. Train models and generate outputs/inference_bundle.pkl
python main.py --mode train

# 2. See results + live alerts
streamlit run app.py
```

### Feeding the detector

Pick whichever fits what you have available:

| Method | Needs admin/root? | Traffic source |
|---|---|---|
| `python website_monitor.py` | **Yes** (raw packet capture; Npcap required on Windows) | Real live network traffic |
| `python replay_csv.py path/to/flows.csv` | No | Real recorded flow rows from a CSV, replayed through the real model |
| `python demo_replay_attack.py` | No | Synthetic attack-shaped values, for a quick demo |

`website_monitor.py` is the real detector: it sniffs live packets, builds
flow features in the same shape the model was trained on, and scores them.
Running it requires elevated privileges because raw packet capture does
(Administrator on Windows, with [Npcap](https://npcap.com) installed; root
on Linux/macOS), and it should only be pointed at a network you own or are
authorised to monitor (a VM lab is a good place to test this). If live
sniffing can't start (missing privileges or Npcap), the process logs why and
keeps running with just the demo injection server, rather than crashing —
run with `--no-sniff` to skip sniffing entirely and only use the demo
server.

`replay_csv.py` exists so the pipeline can be exercised end-to-end — real
model, real flow data — without needing admin rights or a live capture
environment. It accepts any CSV with flow-feature columns; if the CSV has
the original `Label` column it also reports how often the detector's
benign/attack call matched the known label.

`demo_replay_attack.py` is the fastest way to show detection working live on
the dashboard: it posts synthetic feature values to the detector's local
demo endpoint. **It does not generate network traffic and is safe to run
anywhere.**

## Known limitations / design notes

- **Spoofable source IPs.** A handful of IP prefixes are treated as
  "likely cloud/CDN" to cut false-positive noise from legitimately bursty
  traffic. This never fully exempts a source from detection — it only
  raises the confidence bar needed to flag it (see `classify_status` in
  `website_monitor.py`) — since source IPs are trivially spoofed, especially
  in a SYN flood.
- **Live-traffic features are approximate.** `inference_contract.py` builds
  a best-effort approximation of the training-time flow features (packet
  rate, byte rate, SYN ratio, etc.) from a short rolling packet window,
  since a live capture can't reconstruct every CICFlowMeter statistic the
  offline dataset has. This is a reasonable approximation, not an identical
  feature set.
- **Resampling targets in `data_loader.py`** (how many rows of each attack
  class to keep) are set manually per class to balance a very skewed
  dataset. They're tuned for CIC-DDoS2019's specific class sizes and would
  need revisiting for a different dataset.

## Key outputs (in `outputs/`, not committed to git)

- `inference_bundle.pkl` — deployment-ready model bundle
- `model_performance.csv`, `cv_results.csv`, `pipeline_results.json` — training metrics
- `preprocess_report.json` — preprocessing and data-validation report
- `live_alerts.json`, `live_metrics.json` — realtime alert feed + detector health

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Covers preprocessing, the live-feature-building contract, the dataset
resampling logic, and the realtime status-classification rules (including a
regression test for the spoofed-IP issue above).
