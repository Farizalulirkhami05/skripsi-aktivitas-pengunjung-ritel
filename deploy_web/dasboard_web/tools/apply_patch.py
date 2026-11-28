# -*- coding: utf-8 -*-
"""Patch config.py dan app.py secara idempoten (aman dijalankan berulang).

  python tools/apply_patch.py            # dari folder dasboard_web
"""
import re
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

CONFIG_BLOCK = '''PRED_ROOT = DATA_DIR / "predictions"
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
'''

APP_ANCHOR = 'app.config["JSON_SORT_KEYS"] = False'
APP_BLOCK = APP_ANCHOR + "\n\nfrom admin import init_admin  # noqa: E402\ninit_admin(app)"


def patch_config():
    p = BASE / "config.py"
    s = p.read_text(encoding="utf-8")
    if "PRED_ROOT" in s:
        print("config.py : sudah dipatch, dilewati")
        return
    pat = re.compile(r'^PRED_DIR\s*=\s*DATA_DIR\s*/\s*"predictions"\s*$', re.M)
    if not pat.search(s):
        sys.exit('config.py : baris PRED_DIR = DATA_DIR / "predictions" tidak ditemukan -> patch manual')
    p.write_text(pat.sub(lambda m: CONFIG_BLOCK.rstrip("\n"), s, count=1), encoding="utf-8")
    print("config.py : dipatch")


def patch_app():
    p = BASE / "app.py"
    s = p.read_text(encoding="utf-8")
    if "init_admin" in s:
        print("app.py    : sudah dipatch, dilewati")
        return
    if s.count(APP_ANCHOR) != 1:
        sys.exit("app.py    : anchor JSON_SORT_KEYS tidak ditemukan -> patch manual")
    p.write_text(s.replace(APP_ANCHOR, APP_BLOCK, 1), encoding="utf-8")
    print("app.py    : dipatch")


if __name__ == "__main__":
    patch_config()
    patch_app()
