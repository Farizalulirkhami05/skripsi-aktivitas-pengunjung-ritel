# Heatmap Aktivitas Ritel — versi VPS

Struktur di VPS:
```
/root/project/web_skripsi/
├── data_pengujian/          <- hasil Colab (bbox_results, predictions, features_..., dst)
└── dasboard_web/            <- kode ini
    ├── app.py  config.py  timeline.py  segments.json
    ├── build_segments.py  check_segments.py
    ├── gunicorn.conf.py  requirements*.txt  .env.example
    ├── templates/index.html
    ├── assets/              <- TARUH BG_retail_plan.png DI SINI
    ├── models/              <- (opsional) best_bigru_fused.pth
    ├── cache/               <- cache centroid otomatis
    ├── deploy/              <- heatmap.service, setup_vps.sh
    ├── tools/make_demo_data.py
    └── legacy_local/        <- skrip khusus PC lama (tidak dipakai di VPS)
```

## 1. Upload data dari PC (PowerShell)
Wajib: `bbox_results` dan `predictions`. `features_rgb_depth_fused` hanya bila PREDICTION_SOURCE=bigru.
```
scp -r "E:\WEB DEPLOY SKRIPSI\RESULT\RESULT_PREDICT_BiGRU_PENGUJIAN_NEW_DEPTH_OVERLAY\bbox_results"  root@IP_VPS:/root/project/web_skripsi/data_pengujian/
scp -r "E:\WEB DEPLOY SKRIPSI\RESULT\RESULT_PREDICT_BiGRU_PENGUJIAN_NEW_DEPTH_OVERLAY\predictions"   root@IP_VPS:/root/project/web_skripsi/data_pengujian/
scp "E:\WEB DEPLOY SKRIPSI\BG_retail_plan.png" root@IP_VPS:/root/project/web_skripsi/dasboard_web/assets/
```
(`scp -r` ke folder yang sudah ada membuat subfolder; bila sudah ada isinya, timpa/hapus `.gitkeep` tidak masalah.)

## 2. Pasang & jalankan
```
cd /root/project && unzip web_skripsi_vps.zip
bash /root/project/web_skripsi/dasboard_web/deploy/setup_vps.sh
curl -s http://127.0.0.1:5000/healthz
```
Cloudflare Tunnel (Zero Trust): arahkan Public Hostname ke `http://localhost:5000`.

## 3. Operasi
```
systemctl restart heatmap          # setelah ganti data / .env
journalctl -u heatmap -f           # log
./venv/bin/python check_segments.py   # cek jam tiap kamera
```
Ganti/ tambah data -> `./venv/bin/python build_segments.py` lalu `systemctl restart heatmap`
(cache centroid otomatis dihitung ulang karena signature file berubah).

## Perbedaan dari versi laptop
- Path Windows dihapus; semua lewat `config.py` / `.env`.
- GPU tidak wajib; default label dari `predictions/*.csv`. BiGRU live masih ada (`PREDICTION_SOURCE=bigru`, `pip install -r requirements-bigru.txt`).
- YOLO & pemutaran video dibuang (mp4 tidak di VPS); `/api/videos` & `/api/session` membaca bbox CSV.
- Waktu dihitung konsisten (UTC-anchored) sehingga sama di PC maupun VPS.
- Server: gunicorn 1 worker x 4 thread, bind 127.0.0.1 (hanya lewat tunnel), lock untuk matplotlib, cache LRU, cache disk centroid, prewarm sesi penuh.
- `?refresh=1` hanya jalan dengan `ADMIN_TOKEN` (cegah publik memicu hitung ulang).
- Perbaikan kecil BiGRU live: indeks fitur memakai posisi baris asli metadata.
- `templates/index.html` memakai tampilan lama Anda (Bootstrap); API-nya kompatibel penuh.
