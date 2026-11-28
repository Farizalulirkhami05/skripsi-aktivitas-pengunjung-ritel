# -*- coding: utf-8 -*-
"""
timeline.py
===========
Memetakan (folder kamera, video_name, nomor frame video-potong) -> timestamp
jam-dinding NYATA, memakai manifest segments.json.

Perubahan versi VPS:
  * Semua waktu diperlakukan sebagai "jam dinding naif" (tanpa zona waktu) dan
    dikonversi lewat UTC, jadi hasilnya SAMA di laptop (WIB) maupun VPS (UTC).
  * resolve_ms_array(): versi vektor (numpy) -> jutaan titik tidak lambat.
  * build_manifest_from_windows(): dipakai bersama oleh app.py & build_segments.py.

Format segments.json: lihat docstring versi lama (parts -> segments -> real_start_iso/n_frames).
"""
import glob
import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np

_UTC = timezone.utc


def _iso_ms(iso):
    """ISO string (jam dinding naif) -> epoch ms (UTC-anchored)."""
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(str(iso))
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        return dt.replace(tzinfo=_UTC).timestamp() * 1000.0
    except Exception:
        return None


def ms_to_iso(ms):
    """epoch ms (UTC-anchored) -> ISO jam dinding naif."""
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=_UTC).replace(tzinfo=None).isoformat(timespec="seconds")


class Timeline:
    def __init__(self, manifest=None, fallback_start_ms=None, fallback_fps=15):
        manifest = manifest or {}
        self.fps_default = manifest.get("fps_default", fallback_fps)
        self.cameras = manifest.get("cameras", {})
        self.parts = manifest.get("parts", {})
        self.session = manifest.get("session") or {}
        self.fallback_start_ms = fallback_start_ms
        self.fallback_fps = fallback_fps
        self._cam_ms = {name: _iso_ms(c.get("raw_start")) for name, c in self.cameras.items()}
        self.loaded = bool(self.parts)

    # ---- API ----
    def resolve_ms(self, folder, video_name, frame):
        part = self._lookup_part(folder, video_name)
        if part is None:
            return self._fallback(frame)
        cam = part.get("cam", folder)
        cam_ms = self._cam_ms.get(cam)
        fps = part.get("fps", self.fps_default) or self.fps_default
        segs = part.get("segments") or []
        if not segs:
            return self._fallback(frame)
        for s in segs:
            f0 = int(s.get("out_frame_start", 0))
            n = s.get("n_frames")
            in_seg = (frame >= f0) if n is None else (f0 <= frame < f0 + int(n))
            if in_seg:
                base = self._segment_base_ms(cam_ms, s)
                return None if base is None else base + ((frame - f0) / fps) * 1000.0
        s = segs[-1]
        base = self._segment_base_ms(cam_ms, s)
        if base is None:
            return self._fallback(frame)
        f0 = int(s.get("out_frame_start", 0))
        return base + ((frame - f0) / fps) * 1000.0

    def resolve_ms_array(self, folder, video_name, frames):
        """Versi vektor resolve_ms. Mengembalikan float64 array (tidak pernah NaN:
        yang tak bisa dipetakan jatuh ke fallback)."""
        frames = np.asarray(frames, dtype=np.int64)
        out = np.full(frames.shape, np.nan, dtype=np.float64)
        part = self._lookup_part(folder, video_name)
        if part is not None:
            cam = part.get("cam", folder)
            cam_ms = self._cam_ms.get(cam)
            fps = part.get("fps", self.fps_default) or self.fps_default
            segs = part.get("segments") or []
            for s in segs:
                base = self._segment_base_ms(cam_ms, s)
                if base is None:
                    continue
                f0 = int(s.get("out_frame_start", 0))
                n = s.get("n_frames")
                mask = (frames >= f0) if n is None else ((frames >= f0) & (frames < f0 + int(n)))
                mask &= np.isnan(out)
                out[mask] = base + ((frames[mask] - f0) / fps) * 1000.0
            if segs:  # ekstrapolasi dari segmen terakhir
                base = self._segment_base_ms(cam_ms, segs[-1])
                if base is not None:
                    f0 = int(segs[-1].get("out_frame_start", 0))
                    m = np.isnan(out)
                    out[m] = base + ((frames[m] - f0) / fps) * 1000.0
        m = np.isnan(out)
        if m.any():
            fb = self.fallback_start_ms if self.fallback_start_ms is not None else 0.0
            out[m] = fb + (frames[m] / self.fallback_fps) * 1000.0
        return out

    def span_ms(self):
        s = _iso_ms(self.session.get("start_iso"))
        e = _iso_ms(self.session.get("end_iso"))
        if s is not None and e is not None:
            return s, e
        lo = hi = None
        for _, part in self.parts.items():
            cam_ms = self._cam_ms.get(part.get("cam"))
            fps = part.get("fps", self.fps_default) or self.fps_default
            for seg in part.get("segments") or []:
                base = self._segment_base_ms(cam_ms, seg)
                if base is None:
                    continue
                n = seg.get("n_frames")
                end = base + ((int(n) / fps) * 1000.0 if n else 0.0)
                lo = base if lo is None else min(lo, base)
                hi = end if hi is None else max(hi, end)
        return lo, hi

    # ---- internal ----
    def _segment_base_ms(self, cam_ms, seg):
        iso = seg.get("real_start_iso")
        if iso:
            return _iso_ms(iso)
        if cam_ms is None:
            return None
        return cam_ms + float(seg.get("raw_offset_sec", 0.0)) * 1000.0

    def _fallback(self, frame):
        if self.fallback_start_ms is None:
            return None
        return self.fallback_start_ms + (frame / self.fallback_fps) * 1000.0

    def _lookup_part(self, folder, video_name):
        for key in (f"{folder}_{video_name}", video_name, f"{folder} {video_name}"):
            if key in self.parts:
                return self.parts[key]
        return None


def load_timeline(path, fallback_start_ms=None, fallback_fps=15):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception:
        manifest = {}
    return Timeline(manifest, fallback_start_ms=fallback_start_ms, fallback_fps=fallback_fps)


# ---------------------------------------------------------------
# Pembuat manifest SPAN-LINEAR (dipakai app.py & build_segments.py)
# ---------------------------------------------------------------
def count_frames(bbox_csv):
    """Jumlah frame = max(frame)+1 dari bbox CSV."""
    try:
        import pandas as pd
        mx = pd.read_csv(bbox_csv, usecols=["frame"])["frame"].max()
        return int(mx) + 1 if mx == mx else 0
    except Exception:
        return 0


def build_manifest_from_windows(bbox_dir, cam_windows, cam_folders, fps_default=15):
    """Seluruh frame satu kamera dipetakan LINEAR ke jendela rekaman [mulai, akhir]."""
    manifest = {"fps_default": fps_default, "cameras": {}, "parts": {}}
    starts, ends = [], []
    for folder in cam_folders:
        win = cam_windows.get(folder)
        if not win:
            continue
        s_iso, e_iso = win
        manifest["cameras"][folder] = {"raw_start": s_iso}

        parts = []
        for bf in sorted(glob.glob(os.path.join(str(bbox_dir), f"{folder}_*_bbox.csv"))):
            base = os.path.basename(bf)
            video_name = base[len(folder) + 1:-len("_bbox.csv")]
            n = count_frames(bf)
            if n > 0:
                parts.append((f"{folder}_{video_name}", video_name, n))
        if not parts:
            continue

        total = sum(n for *_, n in parts)
        W = (datetime.fromisoformat(e_iso) - datetime.fromisoformat(s_iso)).total_seconds()
        fps_eff = (total - 1) / W if (total > 1 and W > 0) else float(fps_default)

        start_dt, cum = datetime.fromisoformat(s_iso), 0
        for (key, _vn, n) in parts:
            part_start = start_dt + timedelta(seconds=cum / fps_eff)
            manifest["parts"][key] = {
                "cam": folder,
                "fps": round(fps_eff, 6),
                "segments": [{"out_frame_start": 0,
                              "real_start_iso": part_start.isoformat(timespec="seconds"),
                              "n_frames": int(n)}],
            }
            cum += n
        starts.append(s_iso)
        ends.append(e_iso)

    if starts:
        manifest["session"] = {"start_iso": min(starts, key=datetime.fromisoformat),
                               "end_iso": max(ends, key=datetime.fromisoformat)}
    return manifest
