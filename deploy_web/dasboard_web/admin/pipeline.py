# -*- coding: utf-8 -*-
"""Validasi, staging, publish, sync Drive, rebuild. Tanpa dependensi baru."""
import filecmp
import json
import os
import re
import shutil
import subprocess
import threading
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd

import config as C

MODEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,19}$")
FILE_RE = re.compile(r"^[\w .()\-]+\.(csv|zip)$", re.I)
BBOX_COLS = ["video_name", "frame", "x1", "y1", "x2", "y2", "x", "y"]      # + id / track_id
PRED_COLS = ["track_id", "window_id", "start_frame", "end_frame", "confidence"]
PROB_COLS = [f"prob_{a}" for a in C.ACTIVITIES]

INBOXES = {"drive": C.STAGING_DIR / "drive_inbox", "upload": C.STAGING_DIR / "upload_inbox"}
REJECTED = C.STAGING_DIR / "rejected"
LOG_FILE = C.BASE_DIR / "logs" / "admin.log"

JOB = {"name": None, "running": False, "started": None, "finished": None,
       "ok": None, "msg": "", "detail": None}
_JOB_LOCK = threading.Lock()
_REBUILD_LOCK = threading.Lock()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"{_now()}  {msg}\n")


def tail_log(n=40):
    try:
        return LOG_FILE.read_text(encoding="utf-8").splitlines()[-n:]
    except Exception:
        return []


def ensure_dirs():
    for root in INBOXES.values():
        (root / "bbox").mkdir(parents=True, exist_ok=True)
        (root / "predictions").mkdir(parents=True, exist_ok=True)
    REJECTED.mkdir(parents=True, exist_ok=True)


# ---------------- validasi ----------------
def _bad_numeric(df, cols):
    for c in cols:
        bad = pd.to_numeric(df[c], errors="coerce").isna()
        if bad.any():
            return f"kolom '{c}' kosong/non-numerik (baris {int(bad.values.argmax()) + 2})"
    return None


def validate(kind, path):
    """Return None bila valid, selain itu string alasan."""
    suffix = "_bbox.csv" if kind == "bbox" else "_predictions.csv"
    if not path.name.endswith(suffix):
        return f"nama file harus berakhiran {suffix}"
    if not any(path.name.startswith(f + "_") for f in C.CAM_FOLDERS):
        return "nama file harus diawali 'Cam N_' (mis. 'Cam 1_...')"
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return f"CSV tidak terbaca: {e}"
    if df.empty:
        return "file kosong"

    if kind == "bbox":
        idc = "id" if "id" in df.columns else ("track_id" if "track_id" in df.columns else None)
        if idc is None:
            return "kolom 'id' / 'track_id' tidak ada"
        miss = [c for c in BBOX_COLS if c not in df.columns]
        if miss:
            return "kolom hilang: " + ", ".join(miss)
        return _bad_numeric(df, [idc] + [c for c in BBOX_COLS if c != "video_name"])

    miss = [c for c in PRED_COLS + PROB_COLS + ["predicted_activity"] if c not in df.columns]
    if miss:
        return "kolom hilang: " + ", ".join(miss)
    err = _bad_numeric(df, PRED_COLS + PROB_COLS)
    if err:
        return err
    probs = df[PROB_COLS].apply(pd.to_numeric)
    if ((probs < 0) | (probs > 1)).any().any():
        return "ada probabilitas di luar rentang 0..1"
    bad = ((probs.sum(axis=1) - 1).abs() > 0.02).values
    if bad.any():
        return f"jumlah probabilitas tidak ~ 1 (baris {int(bad.argmax()) + 2})"
    act = df["predicted_activity"].astype(str).str.lower().str.strip()
    bad = (~act.isin(C.ACTIVITIES)).values
    if bad.any():
        i = int(bad.argmax())
        return f"predicted_activity tidak dikenal '{df['predicted_activity'].iloc[i]}' (baris {i + 2})"
    if (df["start_frame"] > df["end_frame"]).any():
        return "ada window dengan start_frame > end_frame"
    return None


# ---------------- staging ----------------
def collect():
    items = []
    for src, root in INBOXES.items():
        for p in sorted((root / "bbox").rglob("*.csv")):
            items.append({"src": src, "kind": "bbox", "model": None, "path": p})
        pr = root / "predictions"
        if pr.is_dir():
            for md in sorted(d for d in pr.iterdir() if d.is_dir() and MODEL_RE.match(d.name)):
                for p in sorted(md.rglob("*.csv")):
                    items.append({"src": src, "kind": "predictions", "model": md.name, "path": p})
    return items


def collect_view(limit=200):
    return [{"src": i["src"], "kind": i["kind"], "model": i["model"] or "-", "name": i["path"].name,
             "kb": round(i["path"].stat().st_size / 1024, 1)} for i in collect()[:limit]]


def count_rejected():
    return len(list(REJECTED.glob("*.csv"))) if REJECTED.is_dir() else 0


def _dest(it):
    if it["kind"] == "bbox":
        return C.BBOX_DIR / it["path"].name
    return C.PRED_ROOT / it["model"] / it["path"].name


def process(dry_run=False):
    """Validasi semua file di staging; bila tidak dry_run, publish yang valid."""
    res = {"ok": [], "same": [], "rejected": []}
    for it in collect():
        p = it["path"]
        label = f"{it['kind']}{'/' + it['model'] if it['model'] else ''}/{p.name}"
        err = validate(it["kind"], p)
        if err:
            res["rejected"].append((label, err))
            if not dry_run:
                REJECTED.mkdir(parents=True, exist_ok=True)
                tgt = REJECTED / f"{datetime.now():%Y%m%d-%H%M%S}_{p.name}"
                shutil.move(str(p), str(tgt))
                Path(str(tgt) + ".txt").write_text(err, encoding="utf-8")
                log(f"DITOLAK {label}: {err}")
            continue
        dst = _dest(it)
        if dst.exists() and filecmp.cmp(p, dst, shallow=False):
            res["same"].append(label)
            if not dry_run:
                p.unlink()
            continue
        res["ok"].append(label)
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(p, tmp)
            os.replace(tmp, dst)
            p.unlink()
            log(f"PUBLISH {label}")
    return res


def save_upload(files, kind, model):
    if kind not in ("bbox", "predictions"):
        raise ValueError("jenis data tidak valid")
    root = INBOXES["upload"]
    if kind == "predictions":
        if not MODEL_RE.match(model or ""):
            raise ValueError("nama model: huruf kecil/angka/_/- (maks 20 karakter)")
        target = root / "predictions" / model
    else:
        target = root / "bbox"
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in files:
        name = os.path.basename(f.filename.replace("\\", "/"))
        if not FILE_RE.match(name):
            raise ValueError(f"nama file tidak diizinkan: {name}")
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(f.stream) as z:
                infos = [i for i in z.infolist()
                         if not i.is_dir() and i.filename.lower().endswith(".csv")]
                if sum(i.file_size for i in infos) > 500 * 2**20:
                    raise ValueError("isi zip terlalu besar (>500 MB)")
                for i in infos:
                    base = os.path.basename(i.filename.replace("\\", "/"))
                    if base.startswith(".") or not FILE_RE.match(base):
                        continue
                    with z.open(i) as s, open(target / base, "wb") as o:
                        shutil.copyfileobj(s, o)
                    n += 1
        else:
            f.save(str(target / name))
            n += 1
    log(f"UPLOAD {n} file -> {kind}{'/' + model if kind == 'predictions' else ''}")
    return n


# ---------------- inventaris & model ----------------
def list_models():
    if not C.PRED_ROOT.is_dir():
        return []
    return sorted(d.name for d in C.PRED_ROOT.iterdir() if d.is_dir() and MODEL_RE.match(d.name))


def inventory():
    bbox = {p.name[:-len("_bbox.csv")] for p in C.BBOX_DIR.glob("*_bbox.csv")}
    models = {}
    for m in list_models():
        names = {p.name[:-len("_predictions.csv")] for p in (C.PRED_ROOT / m).glob("*_predictions.csv")}
        models[m] = {"n": len(names), "no_bbox": sorted(names - bbox), "no_pred": sorted(bbox - names)}
    return {"n_bbox": len(bbox), "models": models}


def set_model(name):
    if not MODEL_RE.match(name or "") or not (C.PRED_ROOT / name).is_dir():
        raise ValueError("model tidak ditemukan")
    C.PRED_MODEL, C.PRED_DIR = name, C.PRED_ROOT / name
    C.STAGING_DIR.mkdir(parents=True, exist_ok=True)
    (C.STAGING_DIR / "state.json").write_text(json.dumps({"model": name}), encoding="utf-8")
    log(f"MODEL AKTIF -> {name}")


# ---------------- rebuild (in-process, tanpa restart) ----------------
def rebuild():
    import app as A                      # modul yang sedang dijalankan gunicorn
    from timeline import build_manifest_from_windows
    with _REBUILD_LOCK:
        man = build_manifest_from_windows(C.BBOX_DIR, C.CAM_WINDOWS, C.CAM_FOLDERS, C.FPS_DEFAULT)
        if man.get("parts"):
            tmp = C.SEGMENTS_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, C.SEGMENTS_PATH)
        with A._TL_LOCK:
            A._TIMELINE = None
        with A._RENDER_LOCK:
            A._RENDER_CACHE.clear()
        A.build_centroids(force=True)
        try:
            lo, hi = A.get_timeline().span_ms()
            A.generate(lo, hi)
            if hi is not None:
                A.generate(lo, (hi // 60000) * 60000)
        except Exception as e:
            log(f"prewarm gagal: {e}")
        log(f"REBUILD selesai ({A.CENTROIDS['n']} titik)")


# ---------------- sync Drive ----------------
def sync_drive():
    remote = os.environ.get("RCLONE_REMOTE", "").strip()
    if not remote:
        raise RuntimeError("RCLONE_REMOTE belum diisi di .env")
    if not shutil.which("rclone"):
        raise RuntimeError("rclone belum terpasang (jalankan deploy/setup_rclone.sh)")
    dst = INBOXES["drive"]
    dst.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["rclone", "copy", remote, str(dst), "--include", "*.csv", "-v"],
                       capture_output=True, text=True, timeout=1800)
    log("RCLONE: " + (r.stderr or "")[-600:].replace("\n", " | "))
    if r.returncode:
        raise RuntimeError("rclone gagal: " + (r.stderr or "")[-250:])


def job_sync():
    sync_drive()
    res = process(dry_run=True)
    JOB["detail"] = res
    return (f"{len(res['ok'])} file baru/berubah di staging, {len(res['same'])} identik, "
            f"{len(res['rejected'])} akan ditolak. Tekan Publish.")


def job_publish():
    res = process(dry_run=False)
    JOB["detail"] = res
    msg = f"{len(res['ok'])} dipublish, {len(res['same'])} identik, {len(res['rejected'])} ditolak"
    if res["ok"]:
        rebuild()
        msg += "; heatmap dibangun ulang"
    return msg


def job_model():
    rebuild()
    return f"model aktif: {C.PRED_MODEL}"


def run_job(name, fn):
    if not _JOB_LOCK.acquire(blocking=False):
        return False

    def _w():
        JOB.update(name=name, running=True, started=_now(), finished=None, ok=None, msg="", detail=None)
        try:
            JOB.update(ok=True, msg=fn() or "selesai")
        except Exception as e:
            log(f"JOB {name} GAGAL: {e}")
            JOB.update(ok=False, msg=str(e))
        finally:
            JOB.update(running=False, finished=_now())
            _JOB_LOCK.release()

    threading.Thread(target=_w, daemon=True, name="admin-job").start()
    return True
