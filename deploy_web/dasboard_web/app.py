# -*- coding: utf-8 -*-
"""
app.py — Retail Activity Heatmap (Flask) — VERSI VPS LINUX
==========================================================
Pembagian kerja (tetap sama dengan versi laptop):
  - Ekstraksi BERAT (YOLO+SORT, DepthAnythingV2, ResNet50 -> fused 4096) sudah
    dikerjakan di Google Colab. Hasilnya ada di  data_pengujian/ .
  - Server ini hanya membaca bbox CSV + label aktivitas, memetakan centroid ke
    denah 4 kamera, lalu menghitung KDE heatmap per aktivitas.
  - Label aktivitas: dari folder predictions (PREDICTION_SOURCE=csv, default,
    ringan) atau BiGRU live dari fitur .npy (PREDICTION_SOURCE=bigru).

Jalankan (produksi):  gunicorn -c gunicorn.conf.py app:app
Jalankan (uji lokal): python app.py
"""
import base64
import glob
import hashlib
import io
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
from flask import Flask, abort, jsonify, redirect, request, send_file, send_from_directory

import config as C
from timeline import (Timeline, _iso_ms, build_manifest_from_windows,
                      load_timeline, ms_to_iso)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Rectangle as MplRectangle
from matplotlib.path import Path as MplPath
import seaborn as sns
from PIL import Image

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except Exception:          # torch opsional (hanya untuk PREDICTION_SOURCE=bigru)
    HAS_TORCH = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("heatmap")

ACTIVITIES = C.ACTIVITIES
ACT_IDX = {a: i for i, a in enumerate(ACTIVITIES)}


# ============================================================
# MODEL BiGRU (opsional)
# ============================================================
if HAS_TORCH:
    class GRUClassifier(nn.Module):
        def __init__(self, input_dim, hidden_dim, num_layers, num_classes, dropout=0.3):
            super().__init__()
            self.input_norm = nn.LayerNorm(input_dim)
            self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True,
                              dropout=dropout if num_layers > 1 else 0.0, bidirectional=True)
            d = hidden_dim * 2
            self.attention = nn.Sequential(nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 1))
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(d, num_classes)

        def forward(self, x):
            x = self.input_norm(x)
            o, _ = self.gru(x)
            w = torch.softmax(self.attention(o), dim=1)
            ctx = torch.sum(w * o, dim=1)
            return self.fc(self.dropout(ctx))


MODELS = {"bigru": None, "device": "cpu", "bigru_ok": False}


def load_models():
    """Muat BiGRU hanya bila PREDICTION_SOURCE=bigru. Tidak pernah memaksa GPU."""
    dev = "cpu"
    if HAS_TORCH:
        if C.DEVICE == "cuda" or (C.DEVICE == "auto" and torch.cuda.is_available()):
            dev = "cuda" if torch.cuda.is_available() else "cpu"
    MODELS["device"] = dev

    if C.PREDICTION_SOURCE != "bigru":
        log.info("PREDICTION_SOURCE=csv -> label dibaca dari folder predictions (BiGRU tidak dimuat).")
        return
    if not HAS_TORCH:
        log.warning("PREDICTION_SOURCE=bigru tetapi torch tidak terpasang -> fallback ke predictions CSV.")
        return
    if not C.BIGRU_PATH.exists():
        log.warning("Checkpoint %s tidak ada -> fallback ke predictions CSV.", C.BIGRU_PATH)
        return
    try:
        m = GRUClassifier(C.INPUT_DIM, C.HIDDEN_DIM, C.NUM_LAYERS, C.NUM_CLASSES, C.DROPOUT).to(dev)
        ck = torch.load(str(C.BIGRU_PATH), map_location=dev, weights_only=False)
        sd = ck.get("model_state_dict", ck.get("state_dict", ck)) if isinstance(ck, dict) else ck
        m.load_state_dict(sd)
        m.eval()
        MODELS["bigru"], MODELS["bigru_ok"] = m, True
        log.info("BiGRU dimuat (%s) dari %s", dev, C.BIGRU_PATH)
    except Exception as e:
        log.error("Gagal load BiGRU: %s -> fallback ke predictions CSV", e)


def run_bigru_predict(fused, metadata_df, batch=64):
    """BiGRU sliding window per track -> DataFrame prediksi (batched)."""
    m, dev = MODELS["bigru"], MODELS["device"]
    md = metadata_df.reset_index(drop=True)          # index = posisi baris di fused.npy
    md = md.sort_values(["track_id", "frame"])
    L, S = C.SEQUENCE_LENGTH, C.STRIDE
    rows = []
    for tid, tm in md.groupby("track_id", sort=True):
        idx, frames = tm.index.values, tm["frame"].values
        n = len(idx)
        if n < L:
            continue
        starts = list(range(0, n - L + 1, S))
        for b0 in range(0, len(starts), batch):
            chunk = starts[b0:b0 + batch]
            wins = np.stack([fused[idx[s:s + L]] for s in chunk]).astype(np.float32)
            with torch.inference_mode():
                probs = torch.softmax(m(torch.from_numpy(wins).to(dev)), dim=1).cpu().numpy()
            for j, s in enumerate(chunk):
                k = int(np.argmax(probs[j]))
                rows.append({"track_id": int(tid), "window_id": (b0 + j),
                             "start_frame": int(frames[s]), "end_frame": int(frames[s + L - 1]),
                             "predicted_activity": ACTIVITIES[k], "confidence": float(probs[j][k])})
    return pd.DataFrame(rows)


# ============================================================
# HELPER
# ============================================================
def cam_id_from_folder(folder):
    m = re.search(r"(\d+)", folder or "")
    cid = int(m.group(1)) if m else 1
    return cid if cid in C.CAMERA_CONFIGS else 1


def transform_series(xs, ys, cam_id):
    """Centroid video (960x540) -> piksel denah. Identik notebook heatmap."""
    cfg = C.CAMERA_CONFIGS.get(cam_id, C.CAMERA_CONFIGS[1])
    x0, y0, x1, y1 = cfg["fov"]
    rot = cfg["rotation"]
    mw, mh = x1 - x0, y1 - y0
    nx, ny = xs / C.INPUT_W, ys / C.INPUT_H
    if rot == 0:
        fx, fy = nx, ny
    elif rot == 90:
        fx, fy = ny, 1 - nx
    elif rot == 180:
        fx, fy = 1 - nx, 1 - ny
    else:
        fx, fy = nx, ny
    return x0 + fx * mw, y0 + fy * mh


def find_result_file(base_dir, folder, video_name, suffix):
    """Cari '<folder>_<video_name><suffix>' (tepat); fallback glob longgar."""
    exact = os.path.join(str(base_dir), f"{folder}_{video_name}{suffix}")
    if os.path.exists(exact):
        return exact
    hits = glob.glob(os.path.join(str(base_dir), f"*{video_name}{suffix}"))
    return hits[0] if hits else None


def parse_ms(s, default=None):
    v = _iso_ms(s)
    return default if v is None else v


def list_parts():
    """[(folder, cam_id, video_name, bbox_path)] dari bbox_results."""
    out = []
    for folder in C.CAM_FOLDERS:
        for bf in sorted(glob.glob(os.path.join(str(C.BBOX_DIR), f"{folder}_*_bbox.csv"))):
            base = os.path.basename(bf)
            out.append((folder, cam_id_from_folder(folder), base[len(folder) + 1:-len("_bbox.csv")], bf))
    return out


def load_predictions(folder, video_name):
    """DataFrame prediksi untuk satu part (BiGRU live bila diminta, else CSV). None bila tak ada."""
    if C.PREDICTION_SOURCE == "bigru" and MODELS["bigru_ok"]:
        feat = find_result_file(C.FEAT_DIR, folder, video_name, "_fused.npy")
        meta = find_result_file(C.FEAT_DIR, folder, video_name, "_metadata.csv")
        if feat and meta:
            try:
                df = run_bigru_predict(np.load(feat), pd.read_csv(meta))
                if not df.empty:
                    return df, "bigru_live"
            except Exception as e:
                log.warning("BiGRU %s gagal (%s) -> pakai CSV", video_name, e)
    pc = find_result_file(C.PRED_DIR, folder, video_name, "_predictions.csv")
    if pc:
        try:
            return pd.read_csv(pc), "csv"
        except Exception as e:
            log.warning("Gagal baca %s: %s", pc, e)
    return None, None


def match_activity(df_b, df_p):
    """Gabungkan bbox x window prediksi. Return DataFrame (track_id, frame, x, y, a, conf).
    1 frame masuk >1 window -> window_id terbesar. Vektorisasi (tanpa iterrows)."""
    id_col = "id" if "id" in df_b.columns else "track_id"
    b = df_b[[id_col, "frame", "x", "y"]].rename(columns={id_col: "track_id"})
    p = df_p[["track_id", "start_frame", "end_frame", "predicted_activity"]].copy()
    p["window_id"] = df_p["window_id"] if "window_id" in df_p.columns else 0
    p["conf"] = df_p["confidence"] if "confidence" in df_p.columns else 0.0
    m = b.merge(p, on="track_id", how="inner")
    m = m[(m["frame"] >= m["start_frame"]) & (m["frame"] <= m["end_frame"])]
    if m.empty:
        return m.assign(a=pd.Series(dtype=str))
    m = m.sort_values("window_id").drop_duplicates(subset=["track_id", "frame"], keep="last")
    m["a"] = m["predicted_activity"].astype(str).str.lower().str.strip()
    return m[m["a"].isin(ACTIVITIES)]


# ============================================================
# TIMELINE
# ============================================================
_TIMELINE = None
_TL_LOCK = threading.Lock()


def get_timeline():
    global _TIMELINE
    with _TL_LOCK:
        if _TIMELINE is not None:
            return _TIMELINE
        fb = parse_ms(C.START_DATETIME, 0)
        if C.SEGMENTS_PATH.exists():
            _TIMELINE = load_timeline(str(C.SEGMENTS_PATH), fallback_start_ms=fb, fallback_fps=C.FPS_DEFAULT)
            log.info("segments.json dimuat (%s) | %d part", C.SEGMENTS_PATH, len(_TIMELINE.parts))
        else:
            man = build_manifest_from_windows(C.BBOX_DIR, C.CAM_WINDOWS, C.CAM_FOLDERS, C.FPS_DEFAULT)
            _TIMELINE = Timeline(man, fallback_start_ms=fb, fallback_fps=C.FPS_DEFAULT)
            log.info("segments.json tidak ada -> dibangun dari CAM_WINDOWS (%d part)", len(man.get("parts", {})))
            try:
                C.SEGMENTS_PATH.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception as e:
                log.warning("tak bisa tulis segments.json: %s", e)
        return _TIMELINE


# ============================================================
# CENTROID (array numpy, di-cache ke RAM + disk)
# ============================================================
CENTROIDS = None
CENT_SIG = ""
_CENT_LOCK = threading.Lock()
_CENT_STATE = {"building": False, "error": None}


def _signature():
    h = hashlib.sha1()
    h.update(f"{C.PREDICTION_SOURCE}|{MODELS['bigru_ok']}|{C.CAM_WINDOWS}|{C.CAMERA_CONFIGS}|v2".encode())
    dirs = [(C.BBOX_DIR, "*_bbox.csv"), (C.PRED_DIR, "*_predictions.csv")]
    if C.PREDICTION_SOURCE == "bigru":
        dirs.append((C.FEAT_DIR, "*_fused.npy"))
    for d, pat in dirs:
        for f in sorted(glob.glob(os.path.join(str(d), pat))):
            st = os.stat(f)
            h.update(f"{os.path.basename(f)}:{st.st_size}:{st.st_mtime_ns}".encode())
    if C.SEGMENTS_PATH.exists():
        st = C.SEGMENTS_PATH.stat()
        h.update(f"seg:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _disk_cache_path():
    return C.CACHE_DIR / "centroids.npz"


def build_centroids(force=False):
    """Kumpulkan titik denah + label + jam nyata untuk SEMUA kamera & part."""
    global CENTROIDS, CENT_SIG
    with _CENT_LOCK:
        if CENTROIDS is not None and not force:
            return CENTROIDS
        _CENT_STATE["building"] = True
        try:
            sig = _signature()
            CENT_SIG = sig
            cp = _disk_cache_path()
            if not force and cp.exists():
                try:
                    z = np.load(cp, allow_pickle=False)
                    if str(z["sig"]) == sig:
                        CENTROIDS = {"x": z["x"], "y": z["y"], "a": z["a"], "t": z["t"], "cam": z["cam"]}
                        CENTROIDS["n"] = len(CENTROIDS["x"])
                        log.info("centroid dimuat dari cache disk (%d titik)", CENTROIDS["n"])
                        return CENTROIDS
                except Exception as e:
                    log.warning("cache disk tidak valid (%s) -> hitung ulang", e)

            t0 = time.time()
            tl = get_timeline()
            X, Y, A, T, CM = [], [], [], [], []
            for folder, cam_id, vname, bf in list_parts():
                try:
                    df_b = pd.read_csv(bf)
                except Exception as e:
                    log.warning("skip %s: %s", bf, e)
                    continue
                df_p, _ = load_predictions(folder, vname)
                if df_p is None or df_p.empty:
                    continue
                m = match_activity(df_b, df_p)
                if m.empty:
                    continue
                xs, ys = transform_series(m["x"].to_numpy(float), m["y"].to_numpy(float), cam_id)
                X.append(xs.astype(np.float32))
                Y.append(ys.astype(np.float32))
                A.append(m["a"].map(ACT_IDX).to_numpy(np.int8))
                T.append(tl.resolve_ms_array(folder, vname, m["frame"].to_numpy(int)))
                CM.append(np.full(len(m), cam_id, np.int8))

            if X:
                CENTROIDS = {"x": np.concatenate(X), "y": np.concatenate(Y), "a": np.concatenate(A),
                             "t": np.concatenate(T), "cam": np.concatenate(CM)}
            else:
                CENTROIDS = {"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32),
                             "a": np.zeros(0, np.int8), "t": np.zeros(0), "cam": np.zeros(0, np.int8)}
            CENTROIDS["n"] = len(CENTROIDS["x"])
            log.info("build_centroids: %d titik dalam %.1fs", CENTROIDS["n"], time.time() - t0)
            try:
                C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cp, sig=np.array(sig), x=CENTROIDS["x"], y=CENTROIDS["y"],
                                    a=CENTROIDS["a"], t=CENTROIDS["t"], cam=CENTROIDS["cam"])
            except Exception as e:
                log.warning("tak bisa tulis cache disk: %s", e)
            _CENT_STATE["error"] = None
            return CENTROIDS
        except Exception as e:
            _CENT_STATE["error"] = str(e)
            raise
        finally:
            _CENT_STATE["building"] = False


# ============================================================
# KDE RENDER
# ============================================================
_RENDER_LOCK = threading.Lock()     # pyplot TIDAK thread-safe -> serialisasi
_RENDER_CACHE = OrderedDict()
_BASE_ARR = None


def _base_image():
    global _BASE_ARR
    if _BASE_ARR is None and C.BASE_IMAGE.exists():
        try:
            _BASE_ARR = np.array(Image.open(C.BASE_IMAGE).convert("RGB"))
        except Exception as e:
            log.warning("gagal baca denah: %s", e)
    return _BASE_ARR


def floorplan_size():
    b = _base_image()
    return (b.shape[1], b.shape[0]) if b is not None else (800, 850)


def render_kde(sel, fp_w, fp_h):
    """sel[activity] = (x, y, cam) arrays. KDE per kamera, ditumpuk (identik notebook)."""
    base = _base_image()
    CAM_BOX = {1: "red", 2: "green", 3: "blue", 4: "orange"}
    out = {}
    for a in ACTIVITIES:
        xs, ys, cams = sel.get(a, (np.zeros(0), np.zeros(0), np.zeros(0)))
        fig = plt.figure(figsize=(fp_w / C.KDE_DPI, fp_h / C.KDE_DPI), dpi=C.KDE_DPI)
        try:
            ax = fig.add_axes([0, 0, 1, 1])
            ax.axis("off")
            ax.set_xlim(0, fp_w)
            ax.set_ylim(fp_h, 0)

            if len(xs):
                for cid in sorted(set(int(c) for c in np.unique(cams))):
                    mk = cams == cid
                    cx, cy = xs[mk], ys[mk]
                    if C.KDE_MAX_POINTS and len(cx) > C.KDE_MAX_POINTS:
                        pick = np.random.default_rng(0).choice(len(cx), C.KDE_MAX_POINTS, replace=False)
                        cx, cy = cx[pick], cy[pick]
                    if len(cx) < 2:
                        continue
                    try:
                        sns.kdeplot(x=cx, y=cy, levels=C.KDE_LEVELS, thresh=C.KDE_THRESH,
                                    cmap=C.KDE_CMAP, fill=True, alpha=C.KDE_ALPHA, ax=ax,
                                    gridsize=C.KDE_GRIDSIZE)
                    except Exception as e:      # mis. semua titik identik -> matriks singular
                        log.warning("KDE %s cam %s dilewati: %s", a, cid, e)
                codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
                patch = PathPatch(MplPath(C.CLIP_RECT1 + C.CLIP_RECT2, codes * 2),
                                  facecolor="none", edgecolor="none")
                ax.add_patch(patch)
                for col in ax.collections:
                    col.set_clip_path(patch)

            for cid, cfg in C.CAMERA_CONFIGS.items():
                x0, y0, x1, y1 = cfg["fov"]
                col = CAM_BOX.get(cid, "black")
                ax.add_patch(MplRectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2,
                                          edgecolor=col, facecolor="none"))
                ax.text(x0 + 5, y0 + 5, f"Cam {cid}", fontsize=11, fontweight="bold", color="white",
                        va="top", ha="left", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.2", facecolor=col, edgecolor="none", alpha=0.85))
            buf = io.BytesIO()
            fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, dpi=C.KDE_DPI)
        finally:
            plt.close(fig)
        buf.seek(0)
        heat = np.array(Image.open(buf).convert("RGB"))

        if base is not None:
            if heat.shape[:2] != base.shape[:2]:
                heat = np.array(Image.fromarray(heat).resize((base.shape[1], base.shape[0])))
            res = (0.7 * base + 0.3 * heat).astype(np.uint8)
        else:
            res = heat
        b = io.BytesIO()
        Image.fromarray(res).save(b, format="PNG", optimize=False)
        out[a] = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    return out


def _render_disk_file(key):
    h = hashlib.sha1(f"{CENT_SIG}|{key}".encode()).hexdigest()[:20]
    return C.CACHE_DIR / "renders" / f"{h}.json"


def _disk_load(key):
    p = _render_disk_file(key)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _disk_save(key, res, keep=40):
    try:
        p = _render_disk_file(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res), encoding="utf-8")
        files = sorted(p.parent.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        for old in files[keep:]:
            old.unlink(missing_ok=True)
    except Exception as e:
        log.warning("tak bisa simpan render ke disk: %s", e)


def generate(start_ms, end_ms):
    """Hitung (atau ambil dari cache RAM/disk) heatmap untuk rentang [start_ms, end_ms]."""
    cache = build_centroids()
    # Rentang di luar jendela sesi dipangkas (hasil identik, tapi kunci cache sama
    # untuk "tanpa rentang", "seluruh sesi", dan jam yang dibulatkan ke menit).
    lo, hi = get_timeline().span_ms()
    if lo is not None and (start_ms is None or start_ms < lo):
        start_ms = lo
    if hi is not None and (end_ms is None or end_ms > hi):
        end_ms = hi
    key = (None if start_ms is None else int(start_ms // 1000),
           None if end_ms is None else int(end_ms // 1000))
    with _RENDER_LOCK:
        if key in _RENDER_CACHE:
            _RENDER_CACHE.move_to_end(key)
            return _RENDER_CACHE[key]
        res = _disk_load(key)
        if res is None:
            t = cache["t"]
            mask = np.ones(len(t), bool)
            if start_ms is not None:
                mask &= t >= start_ms
            if end_ms is not None:
                mask &= t <= end_ms
            sel, counts, per_cam = {}, {}, {}
            for a, i in ACT_IDX.items():
                mk = mask & (cache["a"] == i)
                sel[a] = (cache["x"][mk], cache["y"][mk], cache["cam"][mk])
                counts[a] = int(mk.sum())
            for cid in (np.unique(cache["cam"][mask]) if mask.any() else []):
                per_cam[str(int(cid))] = int((mask & (cache["cam"] == cid)).sum())
            fp_w, fp_h = floorplan_size()
            t0 = time.time()
            images = render_kde(sel, fp_w, fp_h)
            res = {"images": images, "counts": counts, "per_cam": per_cam,
                   "floorplan": {"width": fp_w, "height": fp_h},
                   "render_sec": round(time.time() - t0, 2)}
            _disk_save(key, res)
        _RENDER_CACHE[key] = res
        while len(_RENDER_CACHE) > C.RENDER_CACHE_SIZE:
            _RENDER_CACHE.popitem(last=False)
        return res


# ============================================================
# SESSION (opsional; untuk halaman live lama)
# ============================================================
def build_session(folder, video_name):
    cam_id = cam_id_from_folder(folder)
    bbox_csv = find_result_file(C.BBOX_DIR, folder, video_name, "_bbox.csv")
    if not bbox_csv:
        return {"ok": False, "error": f"bbox CSV untuk '{video_name}' tidak ditemukan"}
    df_b = pd.read_csv(bbox_csv)
    df_p, src = load_predictions(folder, video_name)
    id_col = "id" if "id" in df_b.columns else "track_id"
    b = df_b.rename(columns={id_col: "track_id"})
    if df_p is not None and not df_p.empty:
        m = match_activity(df_b, df_p)[["track_id", "frame", "a", "conf"]]
        b = b.merge(m, on=["track_id", "frame"], how="left")
    else:
        b["a"], b["conf"], src = None, 0.0, "none"
    b["conf"] = b["conf"].fillna(0.0)

    boxes, points, counts = [], [], {a: 0 for a in ACTIVITIES}
    mx, my = transform_series(b["x"].to_numpy(float), b["y"].to_numpy(float), cam_id)
    for r, px, py in zip(b.itertuples(index=False), mx, my):
        a = r.a if isinstance(r.a, str) else None
        boxes.append({"f": int(r.frame), "id": int(r.track_id), "x1": float(r.x1), "y1": float(r.y1),
                      "x2": float(r.x2), "y2": float(r.y2), "a": a, "conf": round(float(r.conf), 3)})
        if a in counts:
            points.append({"x": round(float(px), 1), "y": round(float(py), 1), "f": int(r.frame), "a": a})
            counts[a] += 1
    max_f = max((x["f"] for x in boxes), default=0)
    fp_w, fp_h = floorplan_size()
    fps = C.FPS_DEFAULT
    return {"ok": True, "video_name": video_name, "camera_folder": folder, "cam_id": cam_id,
            "fps": fps, "width": C.INPUT_W, "height": C.INPUT_H, "num_frames": max_f + 1,
            "duration": round((max_f + 1) / fps, 2), "pred_source": src,
            "activities": ACTIVITIES, "act_color": C.ACT_COLOR,
            "floorplan": {"width": fp_w, "height": fp_h},
            "counts": counts, "boxes": boxes, "points": points, "has_depth_video": False}


# ============================================================
# FLASK
# ============================================================
app = Flask(__name__, template_folder=str(C.BASE_DIR / "templates"))
app.config["JSON_SORT_KEYS"] = False

from admin import init_admin  # noqa: E402
init_admin(app)


def _page(name):
    p = C.BASE_DIR / "templates" / name
    if not p.exists():
        return (f"templates/{name} tidak ditemukan di {p.parent}", 404)
    return send_from_directory(str(p.parent), name, max_age=0)


def _is_admin():
    tok = request.args.get("token") or request.headers.get("X-Admin-Token", "")
    return bool(C.ADMIN_TOKEN) and tok == C.ADMIN_TOKEN


@app.after_request
def _headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/")
def index():
    return _page("index.html")


@app.route("/live")
def live_console():
    if (C.BASE_DIR / "templates" / "live.html").exists():
        return _page("live.html")
    return redirect("/")


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True})


@app.route("/logo/<path:name>")
def logo_file(name):
    d = C.BASE_DIR / "logo"
    if not (d / name).is_file():
        abort(404)
    return send_from_directory(str(d), name, max_age=86400)


@app.route("/api/status")
def api_status():
    cuda_ok, gpu_name = False, None
    if HAS_TORCH:
        try:
            cuda_ok = torch.cuda.is_available()
            gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        except Exception:
            pass
    return jsonify({
        "bigru_loaded": MODELS["bigru_ok"], "yolo_loaded": False,
        "device": MODELS["device"], "force_gpu": False,
        "cuda_available": cuda_ok, "gpu_name": gpu_name,
        "prediction_source": C.PREDICTION_SOURCE, "torch": HAS_TORCH, "cv2": False,
        "root_exists": C.DATA_DIR.is_dir(), "data_dir": str(C.DATA_DIR),
        "floorplan_exists": C.BASE_IMAGE.exists(),
        "centroids_ready": CENTROIDS is not None,
        "centroid_points": (CENTROIDS or {}).get("n", 0),
        "building": _CENT_STATE["building"], "build_error": _CENT_STATE["error"],
        "note": "Ekstraksi fitur dikerjakan di Google Colab; server ini menghitung heatmap KDE dari hasilnya.",
    })


@app.route("/api/videos")
def api_videos():
    """Daftar part dari bbox_results (video .mp4 tidak ada di VPS)."""
    items = [{"folder": f, "cam_id": cid, "name": v, "path": f"{f}/{v}", "has_video": False}
             for (f, cid, v, _) in list_parts()]
    return jsonify({"videos": items, "input_dir": str(C.BBOX_DIR)})


@app.route("/api/session")
def api_session():
    folder, name = request.args.get("cam", ""), request.args.get("name", "")
    if not (folder and name):                       # kompatibel dgn parameter lama ?path=.../Cam 1/xxx.mp4
        path = request.args.get("path", "").replace("\\", "/")
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 2:
            folder, name = parts[-2], os.path.splitext(parts[-1])[0]
    if folder not in C.CAM_FOLDERS or not name or "/" in name or ".." in name:
        return jsonify({"ok": False, "error": "parameter cam/name tidak valid"})
    try:
        return jsonify(build_session(folder, name))
    except Exception as e:
        log.exception("session gagal")
        return jsonify({"ok": False, "error": str(e)})


@app.route("/media/floorplan")
def media_floorplan():
    if not C.BASE_IMAGE.exists():
        abort(404)
    return send_file(str(C.BASE_IMAGE), mimetype="image/png", conditional=True)


@app.route("/media/video")
@app.route("/media/depthvideo")
def media_video_unavailable():
    abort(404)          # video mp4 tidak disimpan di VPS


@app.route("/api/meta")
def api_meta():
    tl = get_timeline()
    lo, hi = tl.span_ms()
    cams = sorted({cid for (_, cid, _, _) in list_parts()})
    if lo is None or hi is None:
        lo = parse_ms(C.START_DATETIME, 0)
        hi = lo + 3600 * 1000
    return jsonify({"ok": True, "start_datetime": ms_to_iso(lo), "end_datetime": ms_to_iso(hi),
                    "fps": C.FPS_DEFAULT, "duration_sec": round((hi - lo) / 1000.0, 1),
                    "cameras": cams, "has_segments": tl.loaded,
                    "windows": {k: list(v) for k, v in C.CAM_WINDOWS.items()},
                    "ready": CENTROIDS is not None, "building": _CENT_STATE["building"]})


@app.route("/api/generate")
def api_generate():
    refresh = request.args.get("refresh") == "1"
    if refresh:
        if not _is_admin():
            refresh = False                         # publik tidak boleh memicu hitung ulang
        else:
            with _RENDER_LOCK:
                _RENDER_CACHE.clear()
            build_centroids(force=True)

    start_arg, end_arg = request.args.get("start", ""), request.args.get("end", "")
    s_ms, e_ms = parse_ms(start_arg), parse_ms(end_arg)
    if s_ms is not None and e_ms is not None and s_ms > e_ms:
        s_ms, e_ms = e_ms, s_ms
    try:
        res = generate(s_ms, e_ms)
    except Exception as e:
        log.exception("generate gagal")
        return jsonify({"ok": False, "error": f"gagal membuat heatmap: {e}"}), 500

    lo, hi = get_timeline().span_ms()
    span = {"start": ms_to_iso(lo), "end": ms_to_iso(hi)} if lo is not None and hi is not None else None
    return jsonify({"ok": True, "images": res["images"], "counts": res["counts"],
                    "per_cam": res["per_cam"], "floorplan": res["floorplan"], "span": span,
                    "requested": {"start": start_arg, "end": end_arg},
                    "render_sec": res["render_sec"],
                    "note": f"KDE dihitung di server; label dari {C.PREDICTION_SOURCE}"})


# ============================================================
# INIT (dipanggil saat import -> jalan di bawah gunicorn maupun python app.py)
# ============================================================
def _prewarm():
    try:
        build_centroids()
        lo, hi = get_timeline().span_ms()
        generate(lo, hi)
        if hi is not None:
            generate(lo, (hi // 60000) * 60000)     # jam selesai dibulatkan ke menit (picker index.html)
        log.info("prewarm selesai (heatmap sesi penuh siap)")
    except Exception:
        log.exception("prewarm gagal")


def _init():
    log.info("DATA_DIR=%s | PREDICTION_SOURCE=%s", C.DATA_DIR, C.PREDICTION_SOURCE)
    if not C.DATA_DIR.is_dir():
        log.warning("DATA_DIR tidak ditemukan: %s", C.DATA_DIR)
    if not C.BASE_IMAGE.exists():
        log.warning("Denah %s tidak ada -> heatmap tanpa gambar latar. Taruh BG_retail_plan.png di assets/.", C.BASE_IMAGE)
    load_models()
    get_timeline()
    if C.PREWARM:
        threading.Thread(target=_prewarm, daemon=True, name="prewarm").start()


_init()

if __name__ == "__main__":
    app.run(host=C.HOST, port=C.PORT, debug=False, threaded=True)
