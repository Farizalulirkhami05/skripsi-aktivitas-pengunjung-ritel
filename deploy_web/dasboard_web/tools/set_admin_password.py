# -*- coding: utf-8 -*-
"""Isi/ubah ADMIN_USER, ADMIN_PASSWORD_HASH, SECRET_KEY, RCLONE_REMOTE di .env.

  venv/bin/python tools/set_admin_password.py            # interaktif
  venv/bin/python tools/set_admin_password.py --keep-secret
"""
import getpass
import secrets
import sys
from pathlib import Path

from werkzeug.security import generate_password_hash

ENV = Path(__file__).resolve().parent.parent / ".env"


def read_env():
    d = {}
    if ENV.exists():
        for line in ENV.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                d[k.strip()] = v.strip()
    return d


def write_env(d):
    ENV.write_text("\n".join(f"{k}={v}" for k, v in d.items()) + "\n", encoding="utf-8")
    ENV.chmod(0o600)


def main():
    d = read_env()
    user = input(f"Username admin [{d.get('ADMIN_USER', 'admin')}]: ").strip() or d.get("ADMIN_USER", "admin")
    while True:
        p1 = getpass.getpass("Password baru (min 10 karakter): ")
        if len(p1) < 10:
            print("  terlalu pendek.")
            continue
        if p1 != getpass.getpass("Ulangi password: "):
            print("  tidak sama.")
            continue
        break
    d["ADMIN_USER"] = user
    d["ADMIN_PASSWORD_HASH"] = generate_password_hash(p1)
    if "--keep-secret" not in sys.argv and not d.get("SECRET_KEY"):
        d["SECRET_KEY"] = secrets.token_hex(32)
    d.setdefault("SECRET_KEY", secrets.token_hex(32))
    cur = d.get("RCLONE_REMOTE", "")
    d["RCLONE_REMOTE"] = input(f"RCLONE_REMOTE (mis. gdrive:Folder/HASIL_WEB) [{cur}]: ").strip() or cur
    write_env(d)
    print(f"Tersimpan di {ENV}")


if __name__ == "__main__":
    main()
