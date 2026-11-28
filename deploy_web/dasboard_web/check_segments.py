# -*- coding: utf-8 -*-
"""check_segments.py (versi VPS) — verifikasi jam mulai/selesai tiap part, kamera, dan sesi."""
import json
import config as C
from timeline import load_timeline, ms_to_iso


def main():
    if not C.SEGMENTS_PATH.exists():
        print(f"[!] {C.SEGMENTS_PATH} tidak ada. Jalankan build_segments.py dulu.")
        return
    manifest = json.load(open(C.SEGMENTS_PATH, encoding="utf-8"))
    tl = load_timeline(str(C.SEGMENTS_PATH))
    parts = manifest.get("parts", {})
    print(f"segments.json : {C.SEGMENTS_PATH}\njumlah part   : {len(parts)}\n")

    per_cam = {}
    hdr = f"{'PART':52} {'#frame':>7}  {'MULAI':>19}  {'SELESAI':>19}"
    print(hdr + "\n" + "-" * len(hdr))
    for key, part in sorted(parts.items()):
        cam = part.get("cam", "")
        vn = key[len(cam) + 1:] if cam and key.startswith(cam + "_") else key
        n = sum(int(s.get("n_frames", 0)) for s in part.get("segments") or [])
        t0, tN = tl.resolve_ms(cam, vn, 0), tl.resolve_ms(cam, vn, max(0, n - 1))
        print(f"{key[:52]:52} {n:7d}  {ms_to_iso(t0) or '--':>19}  {ms_to_iso(tN) or '--':>19}")
        lo, hi = per_cam.get(cam, [None, None])
        for t in (t0, tN):
            if t is not None:
                lo = t if lo is None else min(lo, t)
                hi = t if hi is None else max(hi, t)
        per_cam[cam] = [lo, hi]

    print(f"\n{'KAMERA':10}  {'MULAI':>19}  {'SELESAI':>19}")
    for cam in sorted(per_cam):
        print(f"{cam:10}  {ms_to_iso(per_cam[cam][0]):>19}  {ms_to_iso(per_cam[cam][1]):>19}")
    lo, hi = tl.span_ms()
    if lo is not None:
        print(f"\nRENTANG SESI: {ms_to_iso(lo)} .. {ms_to_iso(hi)}  ({(hi - lo) / 60000:.1f} menit)")


if __name__ == "__main__":
    main()
