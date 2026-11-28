# -*- coding: utf-8 -*-
"""
build_segments.py (versi VPS) — tulis ulang segments.json dari CAM_WINDOWS (config.py)
dengan pemetaan SPAN-LINEAR: frame 0 tiap kamera = jam mulai, frame terakhir = jam akhir.

  python build_segments.py
Catatan: file segments.json bawaan paket ini sudah jadi; jalankan ulang hanya bila
bbox_results atau CAM_WINDOWS berubah. Lalu restart service.
"""
import argparse, json
from datetime import datetime
import config as C
from timeline import build_manifest_from_windows, count_frames  # noqa: F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.SEGMENTS_PATH))
    ap.add_argument("--fps", type=int, default=C.FPS_DEFAULT)
    a = ap.parse_args()

    man = build_manifest_from_windows(C.BBOX_DIR, C.CAM_WINDOWS, C.CAM_FOLDERS, a.fps)
    if not man["parts"]:
        print(f"[!] Tidak ada part terbentuk — cek isi {C.BBOX_DIR}")
        return
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=2, ensure_ascii=False)

    print(f"Ditulis: {a.out}\n")
    print(f"{'Kamera':8} {'#part':>5} {'#frame':>8} {'fps_eff':>9}   jendela")
    for cam in C.CAM_FOLDERS:
        ps = [p for p in man["parts"].values() if p["cam"] == cam]
        if not ps:
            continue
        total = sum(p["segments"][0]["n_frames"] for p in ps)
        s, e = C.CAM_WINDOWS[cam]
        print(f"{cam:8} {len(ps):5d} {total:8d} {ps[0]['fps']:9.4f}   {s[11:]} -> {e[11:]}")
    sess = man.get("session", {})
    print(f"\nJendela sesi GLOBAL: {sess.get('start_iso','')[11:]} .. {sess.get('end_iso','')[11:]}")


if __name__ == "__main__":
    main()
