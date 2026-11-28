# -*- coding: utf-8 -*-
"""
export_web_data.py
==================
Menyiapkan data untuk dashboard web (index.html) dari hasil pipeline skripsi.

Untuk TIAP kamera (Cam 1-4) diambil SATU video-part (agar timeline heatmap
sinkron dengan video yang diputar), lalu:
  bbox CSV + predictions CSV  ->  transform koordinat ke denah  ->  titik (x,y,frame,aktivitas)

Output (folder ./web):
  web/heatmap_data.json     <- titik + konfigurasi kamera + info denah
  web/assets/floorplan.png  <- salinan BG_retail_plan.png
  web/assets/cam{1..4}.mp4  <- salinan video visualisasi per kamera

Cara pakai (Windows):
  1. Taruh file ini di dalam folder yang sama dengan index.html (folder web),
     ATAU di mana saja lalu sesuaikan OUT_DIR di bawah.
  2. Sesuaikan ROOT bila lokasi berbeda.
  3. python export_web_data.py
  4. cd web  &&  python -m http.server 8000
  5. buka http://localhost:8000
"""

import os, glob, json, shutil

import numpy as np
import pandas as pd
try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

# ============================================================
# KONFIG PATH — sesuaikan bila perlu
# ============================================================
ROOT = r"E:\WEB DEPLOY SKRIPSI"

RESULT_DIR = os.path.join(
    ROOT, "RESULT", "RESULT_PREDICT_BiGRU_PENGUJIAN_NEW_DEPTH_OVERLAY"
)
BBOX_DIR   = os.path.join(RESULT_DIR, "bbox_results")
PRED_DIR   = os.path.join(RESULT_DIR, "predictions")
# Sumber video: normal (bbox biasa) & depth overlay
VIZ_DIR       = os.path.join(RESULT_DIR, "visualizations")
VIZ_DEPTH_DIR = os.path.join(RESULT_DIR, "visualization_depth_overlay")
BASE_IMAGE    = os.path.join(ROOT, "BG_retail_plan.png")

# Heatmap KDE yang SUDAH jadi (dari notebook) + centroid gabungan
HEATMAP_IMG_DIR = os.path.join(RESULT_DIR, "coba_heatmap_denah")   # {aktivitas}_heatmap.jpg
CENTROID_DIR    = os.path.join(RESULT_DIR, "coba_heatmap")         # centroid_map_cam{1-4}.npy

# Waktu awal sesi. Nilai sebenarnya diambil dari segments.json (rentang jam nyata);
# ini hanya fallback bila segments.json belum dibuat.
START_DATETIME = "2023-06-15T09:09:59"

# Output web (default: folder ./web relatif terhadap lokasi script)
OUT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
ASSET_DIR  = os.path.join(OUT_DIR, "assets")

# Manifest jam nyata (lihat timeline.py). Dicari di folder script maupun folder web.
def _seg_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "segments.json"), os.path.join(OUT_DIR, "segments.json")):
        if os.path.exists(p):
            return p
    return os.path.join(here, "segments.json")

# Jendela rekaman nyata tiap kamera (HARUS sama dg build_segments.py / app.py).
CAM_WINDOWS = {
    "Cam 1": ("2023-06-15T09:10:07", "2023-06-15T12:08:10"),
    "Cam 2": ("2023-06-15T09:09:59", "2023-06-15T09:50:23"),
    "Cam 3": ("2023-06-15T09:15:12", "2023-06-15T10:45:47"),
    "Cam 4": ("2023-06-15T09:13:19", "2023-06-15T10:39:58"),
}


def _build_manifest_from_windows():
    """Bangun manifest span-linear dari CAM_WINDOWS + scan bbox (bila segments.json
    belum ada), supaya export tetap 'sesuai jam'."""
    from datetime import datetime as _dt, timedelta as _td
    manifest = {"fps_default": 15, "cameras": {}, "parts": {}}
    starts, ends = [], []
    for folder in ["Cam 1", "Cam 2", "Cam 3", "Cam 4"]:
        win = CAM_WINDOWS.get(folder)
        if not win:
            continue
        s_iso, e_iso = win
        manifest["cameras"][folder] = {"raw_start": s_iso}
        files = sorted(glob.glob(os.path.join(BBOX_DIR, f"{folder}_*_bbox.csv")))
        parts = []
        for bf in files:
            base = os.path.basename(bf)
            vn = base[len(folder) + 1:-len("_bbox.csv")]
            try:
                mx = pd.read_csv(bf, usecols=["frame"])["frame"].max()
                n = int(mx) + 1 if mx == mx else 0
            except Exception:
                n = 0
            if n > 0:
                parts.append((f"{folder}_{vn}", vn, n))
        if not parts:
            continue
        total = sum(n for *_, n in parts)
        W = (_dt.fromisoformat(e_iso) - _dt.fromisoformat(s_iso)).total_seconds()
        fps_eff = (total - 1) / W if (total > 1 and W > 0) else 15.0
        sdt, cum = _dt.fromisoformat(s_iso), 0
        for (key, vn, n) in parts:
            ps = sdt + _td(seconds=cum / fps_eff)
            manifest["parts"][key] = {"cam": folder, "fps": round(fps_eff, 6),
                "segments": [{"out_frame_start": 0,
                              "real_start_iso": ps.isoformat(timespec="seconds"),
                              "n_frames": int(n)}]}
            cum += n
        starts.append(s_iso); ends.append(e_iso)
    if starts:
        manifest["session"] = {"start_iso": min(starts, key=_dt.fromisoformat),
                               "end_iso": max(ends, key=_dt.fromisoformat)}
    return manifest


_TIMELINE = None
def get_timeline():
    global _TIMELINE
    if _TIMELINE is None:
        try:
            from timeline import load_timeline, Timeline
            from datetime import datetime as _dt
            fb = _dt.fromisoformat(START_DATETIME).timestamp() * 1000.0
            seg = _seg_path()
            if os.path.exists(seg):
                _TIMELINE = load_timeline(seg, fallback_start_ms=fb, fallback_fps=15)
                print(f"  [timeline] segments.json dimuat ({seg})")
            else:
                man = _build_manifest_from_windows()
                _TIMELINE = Timeline(man, fallback_start_ms=fb, fallback_fps=15)
                if man.get("parts"):
                    print(f"  [timeline] segments.json tak ada -> dibangun otomatis "
                          f"({len(man['parts'])} part, sesi {man.get('session')})")
                    try:
                        with open(seg, "w", encoding="utf-8") as fh:
                            json.dump(man, fh, indent=2, ensure_ascii=False)
                        print(f"  [timeline] ditulis -> {seg}")
                    except Exception as e:
                        print(f"  [timeline] gagal tulis segments.json: {e}")
                else:
                    print(f"  [timeline] tak ada bbox di {BBOX_DIR} -> fallback linear")
        except Exception as e:
            print(f"  [timeline] gagal muat ({e}) -> fallback linear")
            _TIMELINE = None
    return _TIMELINE

# ============================================================
# KONFIG KAMERA (identik notebook heatmap)
# ============================================================
CAMERA_CONFIGS = {
    1: {"fov": (272, 458, 752, 678), "rotation": 180, "color": "#F87171"},
    2: {"fov": (272, 246, 752, 466), "rotation":   0, "color": "#34D399"},
    3: {"fov": (272,  42, 752, 262), "rotation":   0, "color": "#60A5FA"},
    4: {"fov": ( 44, 328, 264, 801), "rotation":  90, "color": "#F5B342"},
}
RAW_W, RAW_H = 1920, 1080
INPUT_W, INPUT_H = 960, 540          # resolusi centroid pada CSV (downscaled)
ACTIVITIES = ["buyingproduct", "putback", "sightseeing"]
CAM_FOLDERS = ["Cam 1", "Cam 2", "Cam 3", "Cam 4"]


def transform_point(cx, cy, cfg):
    """Video (downscaled) -> denah (piksel). Sama seperti notebook heatmap."""
    fov_x0, fov_y0, fov_x1, fov_y1 = cfg["fov"]
    rot = cfg["rotation"]
    map_w, map_h = fov_x1 - fov_x0, fov_y1 - fov_y0
    cx_raw = cx * (RAW_W / INPUT_W)
    cy_raw = cy * (RAW_H / INPUT_H)
    nx, ny = cx_raw / RAW_W, cy_raw / RAW_H
    if   rot == 0:   fx, fy = nx, ny
    elif rot == 90:  fx, fy = ny, 1 - nx
    elif rot == 180: fx, fy = 1 - nx, 1 - ny
    else:            fx, fy = nx, ny
    return round(fov_x0 + fx * map_w, 1), round(fov_y0 + fy * map_h, 1)


def pick_video_name(cam_folder):
    """Ambil satu video-part utk kamera ini (yang punya bbox + predictions)."""
    prefix = f"{cam_folder}_"
    bbox_files = sorted(glob.glob(os.path.join(BBOX_DIR, f"{prefix}*_bbox.csv")))
    for bf in bbox_files:
        base = os.path.basename(bf)[len(prefix):-len("_bbox.csv")]
        pred = os.path.join(PRED_DIR, f"{cam_folder}_{base}_predictions.csv")
        if os.path.exists(pred):
            return base
    if bbox_files:  # tetap pakai walau prediksi belum ada
        return os.path.basename(bbox_files[0])[len(prefix):-len("_bbox.csv")]
    return None


def build_camera(cam_folder):
    cam_id = int("".join(ch for ch in cam_folder if ch.isdigit()) or "1")
    cfg = CAMERA_CONFIGS.get(cam_id, CAMERA_CONFIGS[1])
    video_name = pick_video_name(cam_folder)
    if video_name is None:
        print(f"  [{cam_folder}] tidak ada bbox CSV, dilewati.")
        return None, []

    bbox_csv = os.path.join(BBOX_DIR, f"{cam_folder}_{video_name}_bbox.csv")
    pred_csv = os.path.join(PRED_DIR, f"{cam_folder}_{video_name}_predictions.csv")
    print(f"  [{cam_folder}] video-part: {video_name}")

    df_b = pd.read_csv(bbox_csv).rename(columns={"id": "track_id"})
    df_b = df_b[["track_id", "frame", "x", "y"]]

    points = []
    tl = get_timeline()
    if os.path.exists(pred_csv):
        df_p = pd.read_csv(pred_csv)[
            ["track_id", "start_frame", "end_frame", "predicted_activity"]
        ]
        m = pd.merge(df_b, df_p, on="track_id", how="inner")
        m = m[(m["frame"] >= m["start_frame"]) & (m["frame"] <= m["end_frame"])]
        m = m.drop_duplicates(subset=["track_id", "frame"])
        for _, r in m.iterrows():
            a = str(r["predicted_activity"]).lower().strip()
            if a not in ACTIVITIES:
                continue
            mx, my = transform_point(r["x"], r["y"], cfg)
            fr = int(r["frame"])
            pt = {"x": mx, "y": my, "f": fr, "a": a, "c": cam_id}
            if tl is not None:
                t_ms = tl.resolve_ms(cam_folder, video_name, fr)
                if t_ms is not None:
                    pt["t"] = t_ms
            points.append(pt)
    else:
        print(f"      (predictions belum ada -> titik tanpa label dilewati)")

    # fps + salin video (normal & depth)
    fps = 15
    os.makedirs(ASSET_DIR, exist_ok=True)

    def find_and_copy(src_dir, suffix, dst_name):
        # cari video visualisasi; fallback ke video mentah di INPUT
        cand = os.path.join(src_dir, f"{cam_folder}_{video_name}_{suffix}.mp4")
        src = cand if os.path.exists(cand) else None
        if src is None:
            for ext in ("mp4", "avi", "mov", "mkv"):
                raw = os.path.join(ROOT, "INPUT", "raw_video_cut_part", cam_folder,
                                   f"{video_name}.{ext}")
                if os.path.exists(raw):
                    src = raw
                    break
        if src and os.path.exists(src):
            dst = os.path.join(ASSET_DIR, dst_name)
            try:
                shutil.copy(src, dst)
                return f"assets/{dst_name}", src
            except Exception as e:
                print(f"      gagal salin {dst_name}: {e}")
        return None, src

    video_normal, srcN = find_and_copy(VIZ_DIR, "prediction", f"cam{cam_id}_normal.mp4")
    video_depth,  srcD = find_and_copy(VIZ_DEPTH_DIR, "prediction_depth_overlay", f"cam{cam_id}_depth.mp4")

    ref = srcN or srcD
    if ref and HAS_CV2:
        cap = cv2.VideoCapture(ref)
        f = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if f and f > 0:
            fps = int(round(f))
    if not (video_normal or video_depth):
        print(f"      video visualisasi tidak ditemukan -> panel kamera akan sintetis.")

    cam_obj = {
        "id": cam_id, "label": cam_folder, "color": cfg["color"],
        "fov": list(cfg["fov"]),
        "video": video_normal,             # kompatibilitas dashboard lama (index.html)
        "video_normal": video_normal,
        "video_depth": video_depth,
        "offset": 0,
    }
    print(f"      titik: {len(points)}  fps: {fps}  normal: {video_normal}  depth: {video_depth}")
    return cam_obj, points, fps


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(ASSET_DIR, exist_ok=True)

    # floor plan
    fp_w, fp_h, fp_web = 800, 850, None
    if os.path.exists(BASE_IMAGE):
        dst = os.path.join(ASSET_DIR, "floorplan.png")
        shutil.copy(BASE_IMAGE, dst)
        fp_web = "assets/floorplan.png"
        if HAS_CV2:
            im = cv2.imread(BASE_IMAGE)
            if im is not None:
                fp_h, fp_w = im.shape[:2]
        print(f"Floor plan  : {fp_w}x{fp_h} -> {fp_web}")
    else:
        print("WARNING: BG_retail_plan.png tidak ditemukan, dashboard pakai denah sintetis.")

    cameras, all_points, fps_seen = [], [], []
    print("Memproses kamera:")
    for folder in CAM_FOLDERS:
        res = build_camera(folder)
        if res[0] is None:
            continue
        cam_obj, pts, fps = res
        cameras.append(cam_obj)
        all_points.extend(pts)
        fps_seen.append(fps)

    fps_final = (max(set(fps_seen), key=fps_seen.count) if fps_seen else 15)

    # ---- Heatmap KDE yang SUDAH jadi: tinggal salin (tidak dihitung ulang) ----
    heatmaps = {}
    for a in ACTIVITIES:
        src = os.path.join(HEATMAP_IMG_DIR, f"{a}_heatmap.jpg")
        if os.path.exists(src):
            dst = os.path.join(ASSET_DIR, f"heatmap_{a}.jpg")
            try:
                shutil.copy(src, dst)
                heatmaps[a] = f"assets/heatmap_{a}.jpg"
            except Exception as e:
                print(f"  gagal salin heatmap {a}: {e}")
        else:
            print(f"  heatmap {a} tidak ditemukan di {HEATMAP_IMG_DIR} (dashboard pakai demo untuk kartu ini).")

    # ---- Hitung jumlah titik per aktivitas dari centroid gabungan (untuk angka di kartu) ----
    counts = {a: 0 for a in ACTIVITIES}
    for cam_id in (1, 2, 3, 4):
        npy = os.path.join(CENTROID_DIR, f"centroid_map_cam{cam_id}.npy")
        if os.path.exists(npy):
            try:
                d = np.load(npy, allow_pickle=True).item()
                for a in ACTIVITIES:
                    counts[a] += len(d.get(a, []))
            except Exception as e:
                print(f"  gagal baca {npy}: {e}")
    if sum(counts.values()) == 0:  # fallback dari titik per-part
        for p in all_points:
            counts[p["a"]] = counts.get(p["a"], 0) + 1

    # durasi sesi (dari video-part terpanjang bila cv2 ada, else perkiraan dari frame)
    duration_sec = 20.0
    max_f = max((p["f"] for p in all_points), default=0)
    if max_f:
        duration_sec = round((max_f + 1) / fps_final, 2)

    # override waktu pakai rentang jam nyata dari manifest (bila tersedia)
    start_dt = START_DATETIME
    _tl = get_timeline()
    if _tl is not None:
        lo, hi = _tl.span_ms()
        if lo is not None and hi is not None:
            from datetime import datetime as _dt
            start_dt = _dt.fromtimestamp(lo / 1000.0).isoformat()
            duration_sec = round((hi - lo) / 1000.0, 2)

    data = {
        "floorplan": {"width": fp_w, "height": fp_h, "image": fp_web},
        "fps": fps_final,
        "start_datetime": start_dt,
        "duration_sec": duration_sec,
        "cameras": cameras if cameras else None,
        "activities": ACTIVITIES,
        "heatmaps": heatmaps,     # <- gambar KDE yang sudah ada
        "counts": counts,
        "points": all_points,     # (dipakai dashboard live index.html; analytics.html abaikan)
    }
    if data["cameras"] is None:
        del data["cameras"]

    out_json = os.path.join(OUT_DIR, "heatmap_data.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f)
    print("\nSelesai.")
    print(f"  {out_json}")
    print(f"  Total titik: {len(all_points)} | Kamera: {len(cameras)} | fps: {data['fps']}")
    print("\nJalankan dashboard:")
    print(f"  cd \"{OUT_DIR}\"")
    print("  python -m http.server 8000")
    print("  buka http://localhost:8000")


if __name__ == "__main__":
    main()
