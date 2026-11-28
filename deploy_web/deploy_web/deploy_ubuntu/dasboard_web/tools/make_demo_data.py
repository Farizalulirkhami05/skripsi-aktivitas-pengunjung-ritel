# -*- coding: utf-8 -*-
"""
make_demo_data.py — membuat DATA PALSU kecil untuk menguji server tanpa data asli.

  python tools/make_demo_data.py --out /tmp/demo_data
  DATA_DIR=/tmp/demo_data python app.py

JANGAN dijalankan dengan --out menunjuk ke data_pengujian asli.
"""
import argparse, os
import numpy as np, pandas as pd

ACTS = ["buyingproduct", "putback", "sightseeing"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tracks", type=int, default=6)
    a = ap.parse_args()
    bb, pr = os.path.join(a.out, "bbox_results"), os.path.join(a.out, "predictions")
    os.makedirs(bb, exist_ok=True); os.makedirs(pr, exist_ok=True)
    rng = np.random.default_rng(1)
    for cam in ("Cam 1", "Cam 2", "Cam 3", "Cam 4"):
        for part in ("demo_part1", "demo_part2"):
            rows, prow = [], []
            for tid in range(1, a.tracks + 1):
                f0 = int(rng.integers(0, 50)); n = int(rng.integers(120, 300))
                cx, cy = rng.uniform(200, 760), rng.uniform(120, 420)
                for k in range(n):
                    cx = np.clip(cx + rng.normal(0, 4), 20, 940); cy = np.clip(cy + rng.normal(0, 3), 20, 520)
                    rows.append({"frame": f0 + k, "id": tid, "x1": cx - 30, "y1": cy - 80, "x2": cx + 30,
                                 "y2": cy + 80, "x": cx, "y": cy})
                for w, s in enumerate(range(0, n - 50 + 1, 25)):
                    prow.append({"track_id": tid, "window_id": w, "start_frame": f0 + s, "end_frame": f0 + s + 49,
                                 "predicted_activity": ACTS[int(rng.integers(0, 3))], "confidence": 0.9})
            pd.DataFrame(rows).to_csv(os.path.join(bb, f"{cam}_{part}_bbox.csv"), index=False)
            pd.DataFrame(prow).to_csv(os.path.join(pr, f"{cam}_{part}_predictions.csv"), index=False)
    print("OK ->", a.out)

if __name__ == "__main__":
    main()
