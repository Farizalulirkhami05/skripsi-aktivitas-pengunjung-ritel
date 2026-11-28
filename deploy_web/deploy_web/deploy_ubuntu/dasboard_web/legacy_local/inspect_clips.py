# -*- coding: utf-8 -*-
"""
inspect_clips.py
================
Mengintip METADATA tiap potongan video untuk memulihkan jam mulai (timecode)
tanpa harus menonton satu per satu. Untuk tiap klip dicetak:
  - durasi (detik & HH:MM:SS)
  - creation_time  (tag metadata; sering = jam rekam/ekspor, PERLU diverifikasi)
  - timecode dari NAMA FILE (bila polanya cocok, mis. 09-34-12 / 20230615_093412)
  - n_frames (dari bbox CSV bila ada)

Output: clip_timecodes.csv  -> kolom "real_start_iso" sengaja DIKOSONGKAN untuk
Anda isi/verifikasi, lalu dipindahkan ke segments.json (mode EKSAK).

Pakai:
  python inspect_clips.py
  python inspect_clips.py --root "E:\\WEB DEPLOY SKRIPSI"
"""

import os, glob, re, json, csv, argparse, subprocess
from datetime import datetime, timedelta

# ---- default sama dg app.py ----
ROOT_DEFAULT = r"E:\WEB DEPLOY SKRIPSI"
CAM_FOLDERS = ["Cam 1", "Cam 2", "Cam 3", "Cam 4"]
RECORDING_DATE = "2023-06-15"     # dipakai bila nama file hanya memuat HH-MM-SS

# Pola timecode umum pada nama file (urut dari paling spesifik)
NAME_PATTERNS = [
    # 2023-06-15_09-34-12 / 2023-06-15 09.34.12 / 20230615_093412
    (r"(20\d{2})[-_ ]?(\d{2})[-_ ]?(\d{2})[ _T]?(\d{2})[-.:]?(\d{2})[-.:]?(\d{2})", "ymdhms"),
    # 09-34-12 / 09.34.12 / 093412  (jam saja -> pakai RECORDING_DATE)
    (r"(?<!\d)(\d{2})[-.:](\d{2})[-.:](\d{2})(?!\d)", "hms"),
]


def ffprobe_info(path):
    """Return dict {duration, creation_time, tc_stream, fps} via ffprobe, atau {}."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", path],
            capture_output=True, text=True, timeout=60)
        if out.returncode != 0:
            return {}
        j = json.loads(out.stdout or "{}")
        fmt = j.get("format", {})
        tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
        info = {"duration": float(fmt.get("duration", 0) or 0),
                "creation_time": tags.get("creation_time"),
                "tc_stream": None, "fps": None}
        for s in j.get("streams", []):
            if s.get("codec_type") == "video":
                st = {k.lower(): v for k, v in (s.get("tags") or {}).items()}
                info["tc_stream"] = st.get("timecode")
                rate = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
                try:
                    num, den = rate.split("/")
                    info["fps"] = (float(num) / float(den)) if float(den) else None
                except Exception:
                    pass
                break
        return info
    except Exception:
        return {}


def cv2_duration(path):
    """Fallback durasi via OpenCV (frames/fps) bila ffprobe tak ada."""
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        nf = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        return (nf / fps if fps else 0.0), (fps or None)
    except Exception:
        return 0.0, None


def name_timecode(name):
    """Ekstrak ISO dari nama file bila ada pola timecode; else None."""
    for pat, kind in NAME_PATTERNS:
        m = re.search(pat, name)
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        try:
            if kind == "ymdhms":
                return datetime(g[0], g[1], g[2], g[3], g[4], g[5]).isoformat()
            if kind == "hms":
                y, mo, d = (int(x) for x in RECORDING_DATE.split("-"))
                return datetime(y, mo, d, g[0], g[1], g[2]).isoformat()
        except Exception:
            continue
    return None


def bbox_nframes(bbox_dir, cam, video_name):
    bf = os.path.join(bbox_dir, f"{cam}_{video_name}_bbox.csv")
    if not os.path.exists(bf):
        return None
    try:
        import pandas as pd
        mx = pd.read_csv(bf, usecols=["frame"])["frame"].max()
        return int(mx) + 1 if mx == mx else None
    except Exception:
        return None


def hhmmss(sec):
    return str(timedelta(seconds=round(sec))) if sec else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "clip_timecodes.csv"))
    args = ap.parse_args()

    input_dir = os.path.join(args.root, "INPUT", "raw_video_cut_part")
    bbox_dir = os.path.join(args.root, "RESULT",
                            "RESULT_PREDICT_BiGRU_PENGUJIAN_NEW_DEPTH_OVERLAY",
                            "bbox_results")

    have_ffprobe = subprocess.run(["ffprobe", "-version"],
                                  capture_output=True).returncode == 0 \
        if _which("ffprobe") else False

    rows = []
    for cam in CAM_FOLDERS:
        d = os.path.join(input_dir, cam)
        files = []
        for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv"):
            files += glob.glob(os.path.join(d, ext))
        for path in sorted(files):
            base = os.path.basename(path)
            video_name = os.path.splitext(base)[0]
            info = ffprobe_info(path) if have_ffprobe else {}
            dur = info.get("duration") or 0.0
            fps = info.get("fps")
            if not dur:
                dur, fps = cv2_duration(path)
            rows.append({
                "cam": cam,
                "video_name": video_name,
                "file": base,
                "n_frames": bbox_nframes(bbox_dir, cam, video_name),
                "duration_sec": round(dur, 3) if dur else "",
                "duration_hms": hhmmss(dur),
                "fps": round(fps, 3) if fps else "",
                "creation_time": info.get("creation_time") or "",
                "timecode_stream": info.get("tc_stream") or "",
                "timecode_from_name": name_timecode(base) or "",
                "real_start_iso": "",   # <- ISI/verifikasi ini
            })

    # tulis CSV
    cols = ["cam", "video_name", "file", "n_frames", "duration_sec", "duration_hms",
            "fps", "creation_time", "timecode_stream", "timecode_from_name", "real_start_iso"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # ringkasan layar
    print(f"Input dir : {input_dir}")
    print(f"ffprobe   : {'ADA' if have_ffprobe else 'TIDAK (pakai OpenCV utk durasi saja)'}")
    print(f"Klip      : {len(rows)}\n")
    if not rows:
        print("[!] Tidak ada file video di INPUT/raw_video_cut_part/Cam*. Cek --root.")
        return
    hdr = f"{'CAM':6} {'FILE':28} {'DURASI':>9} {'creation_time':>21} {'nama->timecode':>21}"
    print(hdr); print("-" * len(hdr))
    for r in rows:
        print(f"{r['cam']:6} {r['file'][:28]:28} {str(r['duration_hms']):>9} "
              f"{(r['creation_time'] or '-'):>21} {(r['timecode_from_name'] or '-'):>21}")

    # diagnosa sumber timecode
    n_name = sum(1 for r in rows if r["timecode_from_name"])
    n_ct = sum(1 for r in rows if r["creation_time"])
    print("\nSUMBER TIMECODE yang terdeteksi:")
    print(f"  - dari NAMA FILE : {n_name}/{len(rows)} klip")
    print(f"  - creation_time  : {n_ct}/{len(rows)} klip (VERIFIKASI: jam rekam vs jam ekspor)")
    print(f"\nDitulis: {args.out}")
    print("Isi/verifikasi kolom 'real_start_iso' lalu pindahkan ke segments.json.")


def _which(prog):
    from shutil import which
    return which(prog)


if __name__ == "__main__":
    main()
