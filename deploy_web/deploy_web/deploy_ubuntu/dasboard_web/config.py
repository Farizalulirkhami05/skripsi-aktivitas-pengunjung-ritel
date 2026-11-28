# -*- coding: utf-8 -*-
"""
config.py — satu-satunya tempat pengaturan path & parameter (versi VPS Linux).

Semua nilai bisa di-override lewat environment variable atau file `.env`
di folder ini (lihat .env.example). Tidak ada path Windows (E:\\...) lagi.

Struktur di VPS:
  /root/project/web_skripsi/
      data_pengujian/      <- hasil Colab (bbox_results, predictions, features_..., dst)
      dasboard_web/        <- folder ini (kode + segments.json + templates)
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv():
    """Loader .env sederhana (tanpa dependency)."""
    p = BASE_DIR / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _env(key, default):
    return os.environ.get(key, default)


def _bool(key, default):
    return str(_env(key, default)).strip().lower() in ("1", "true", "yes", "on")


# ---------------- PATH ----------------
PROJECT_ROOT = Path(_env("PROJECT_ROOT", str(BASE_DIR.parent)))          # /root/project/web_skripsi
DATA_DIR = Path(_env("DATA_DIR", str(PROJECT_ROOT / "data_pengujian")))

BBOX_DIR = DATA_DIR / "bbox_results"
FEAT_DIR = DATA_DIR / "features_rgb_depth_fused"
PRED_ROOT = DATA_DIR / "predictions"
STAGING_DIR = Path(_env("STAGING_DIR", str(PROJECT_ROOT / "data_staging")))


def _active_model():
    import json
    try:
        return json.loads((STAGING_DIR / "state.json").read_text(encoding="utf-8")).get("model", "bigru")
    except Exception:
        return _env("PRED_MODEL", "bigru")


PRED_MODEL = _active_model()
# fallback ke folder datar bila subfolder model belum ada
PRED_DIR = PRED_ROOT / PRED_MODEL if (PRED_ROOT / PRED_MODEL).is_dir() else PRED_ROOT
BASE_IMAGE = Path(_env("BASE_IMAGE", str(BASE_DIR / "assets" / "BG_retail_plan.png")))
BIGRU_PATH = Path(_env("BIGRU_PATH", str(BASE_DIR / "models" / "best_bigru_fused.pth")))
SEGMENTS_PATH = Path(_env("SEGMENTS_PATH", str(BASE_DIR / "segments.json")))
CACHE_DIR = Path(_env("CACHE_DIR", str(BASE_DIR / "cache")))

# ---------------- SERVER ----------------
HOST = _env("HOST", "127.0.0.1")        # 127.0.0.1 = hanya lewat Cloudflare Tunnel (aman)
PORT = int(_env("PORT", "5000"))
# Token untuk aksi berat (?refresh=1). Kosong = refresh dinonaktifkan untuk publik.
ADMIN_TOKEN = _env("ADMIN_TOKEN", "")

# ---------------- MODEL ----------------
INPUT_DIM, HIDDEN_DIM, NUM_LAYERS, NUM_CLASSES, DROPOUT = 4096, 128, 1, 3, 0.50
SEQUENCE_LENGTH, STRIDE = 50, 25
ACTIVITIES = ["buyingproduct", "putback", "sightseeing"]
ACT_COLOR = {"buyingproduct": "#10B981", "putback": "#EF4444", "sightseeing": "#3B82F6"}

# "csv"   -> label dari folder predictions (RINGAN, disarankan untuk VPS tanpa GPU)
# "bigru" -> jalankan BiGRU dari fitur .npy (butuh torch + best_bigru_fused.pth; CPU lambat)
PREDICTION_SOURCE = _env("PREDICTION_SOURCE", "csv").lower()
# Device: "auto" (cuda bila ada, else cpu) | "cpu" | "cuda"
DEVICE = _env("DEVICE", "auto").lower()

# ---------------- KAMERA / DENAH (identik notebook heatmap) ----------------
CAMERA_CONFIGS = {
    1: {"fov": (272, 458, 752, 678), "rotation": 180},
    2: {"fov": (272, 246, 752, 466), "rotation": 0},
    3: {"fov": (272, 42, 752, 262), "rotation": 0},
    4: {"fov": (44, 328, 264, 801), "rotation": 90},
}
RAW_W, RAW_H = 1920, 1080
INPUT_W, INPUT_H = 960, 540
CAM_FOLDERS = ["Cam 1", "Cam 2", "Cam 3", "Cam 4"]
FPS_DEFAULT = 15
START_DATETIME = "2023-06-15T09:09:59"       # fallback saja

# Jendela rekaman nyata tiap kamera (mulai, akhir) — 15 Juni 2023.
CAM_WINDOWS = {
    "Cam 1": ("2023-06-15T09:10:07", "2023-06-15T12:08:10"),
    "Cam 2": ("2023-06-15T09:09:59", "2023-06-15T09:50:23"),
    "Cam 3": ("2023-06-15T09:15:12", "2023-06-15T10:45:47"),
    "Cam 4": ("2023-06-15T09:13:19", "2023-06-15T10:39:58"),
}

# ---------------- KDE (identik notebook) ----------------
KDE_LEVELS, KDE_THRESH, KDE_CMAP, KDE_ALPHA, KDE_DPI = 10, 0.05, "coolwarm", 0.8, 100
KDE_GRIDSIZE = int(_env("KDE_GRIDSIZE", "200"))
KDE_MAX_POINTS = int(_env("KDE_MAX_POINTS", "0"))   # 0 = semua titik. Isi mis. 60000 bila VPS lambat/RAM kecil
CLIP_RECT1 = [(272, 42), (752, 42), (752, 678), (272, 678), (272, 42)]   # Cam 1-3
CLIP_RECT2 = [(44, 328), (274, 328), (274, 801), (44, 801), (44, 328)]   # Cam 4

RENDER_CACHE_SIZE = int(_env("RENDER_CACHE_SIZE", "24"))   # jumlah rentang waktu yang di-cache di RAM
PREWARM = _bool("PREWARM", "1")                            # hitung centroid + heatmap sesi penuh saat start
