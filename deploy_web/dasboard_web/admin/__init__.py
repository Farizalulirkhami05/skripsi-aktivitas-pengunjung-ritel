# -*- coding: utf-8 -*-
import hmac
import logging
import os
import secrets
import time

from flask import (Blueprint, abort, flash, jsonify, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash

import config as C
from . import pipeline as P

log = logging.getLogger("heatmap")
bp = Blueprint("admin", __name__, url_prefix="/admin")
LAST_CHECK = {}


def _csrf():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


@bp.context_processor
def _ctx():
    return {"csrf": _csrf}


@bp.before_request
def _guard():
    if request.method == "POST" and not hmac.compare_digest(
            request.form.get("csrf", ""), session.get("csrf", "")):
        abort(400)
    if request.endpoint != "admin.login" and not session.get("adm"):
        return redirect(url_for("admin.login"))


@bp.after_request
def _nocache(resp):
    resp.headers["Cache-Control"] = "no-store"
    return resp


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        ok_u = hmac.compare_digest(request.form.get("u", ""), os.environ.get("ADMIN_USER", "admin"))
        ok_p = check_password_hash(os.environ["ADMIN_PASSWORD_HASH"], request.form.get("p", ""))
        if ok_u and ok_p:
            session.clear()
            session["adm"] = True
            return redirect(url_for("admin.home"))
        time.sleep(1)
        flash("Username atau password salah.")
    return render_template("admin/login.html")


@bp.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("admin.login"))


@bp.route("/")
def home():
    return render_template(
        "admin/dashboard.html", inv=P.inventory(), staging=P.collect_view(), job=P.JOB,
        log=P.tail_log(40), active=C.PRED_MODEL, models=P.list_models(),
        remote=os.environ.get("RCLONE_REMOTE", ""), last_check=LAST_CHECK, nrej=P.count_rejected())


@bp.route("/status")
def status():
    return jsonify(P.JOB)


def _back(tab):
    return redirect(url_for("admin.home") + "#" + tab)


def _start(name, fn, tab):
    if not P.run_job(name, fn):
        flash("Masih ada job lain yang berjalan, tunggu sampai selesai.")
    return _back(tab)


@bp.post("/sync")
def sync():
    return _start("Sync Drive", P.job_sync, "drive")


@bp.post("/publish")
def publish():
    return _start("Publish", P.job_publish, "drive")


@bp.post("/check")
def check():
    LAST_CHECK.clear()
    LAST_CHECK.update(P.process(dry_run=True))
    return _back("drive")


@bp.post("/model")
def model():
    try:
        P.set_model(request.form.get("model", ""))
    except ValueError as e:
        flash(str(e))
        return _back("data")
    return _start("Ganti model", P.job_model, "data")


@bp.post("/upload")
def upload():
    kind = request.form.get("kind", "")
    mdl = (request.form.get("model_new") or request.form.get("model") or "").strip().lower()
    files = [f for f in request.files.getlist("files") if f.filename]
    try:
        if not files:
            raise ValueError("pilih file dulu")
        n = P.save_upload(files, kind, mdl)
        flash(f"{n} file masuk staging. Tekan Cek / Publish.")
    except Exception as e:
        flash(f"Upload gagal: {e}")
    return _back("upload")


def init_admin(app):
    key = os.environ.get("SECRET_KEY", "")
    if not key or not os.environ.get("ADMIN_PASSWORD_HASH"):
        log.warning("SECRET_KEY / ADMIN_PASSWORD_HASH belum diisi di .env -> /admin dinonaktifkan")
        return
    app.secret_key = key
    app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                      SESSION_COOKIE_SECURE=os.environ.get("ADMIN_COOKIE_SECURE", "1") != "0",
                      MAX_CONTENT_LENGTH=95 * 1024 * 1024)
    P.ensure_dirs()
    app.register_blueprint(bp)
    log.info("/admin aktif")
