# gunicorn -c gunicorn.conf.py app:app
import config as C

bind = f"{C.HOST}:{C.PORT}"
# 1 worker + banyak thread: cache centroid/render ada di RAM satu proses (tidak digandakan).
workers = 1
threads = 4
timeout = 300            # render KDE sesi penuh bisa beberapa detik-menit di CPU VPS
graceful_timeout = 30
accesslog = "-"
errorlog = "-"
