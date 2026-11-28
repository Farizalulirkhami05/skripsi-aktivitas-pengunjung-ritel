<div align="center">

# Pengenalan Aktivitas Pengunjung Toko Ritel

### Analisis Spasio-Temporal *Pseudo-Depth Image* dan GRU Berbasis Kamera Monokular

Skripsi · Pengenalan aktivitas pelanggan (*human activity recognition*) pada toko ritel menggunakan kamera CCTV monokular *top-down*, fusi fitur **RGB + Depth**, dan **BiGRU**.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/YOLO11m-Detection-00FFFF)
![Depth Anything V2](https://img.shields.io/badge/Depth_Anything_V2-Large-green)
![BiGRU](https://img.shields.io/badge/BiGRU-Sequence_Model-blueviolet)
![Deploy](https://img.shields.io/badge/Deploy-Ubuntu_%2B_Cloudflare_Tunnel-F38020?logo=cloudflare&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[**Program (Colab)**](https://colab.research.google.com/drive/1BrLsQFV941JPnKKJH99LlCFCM_gic6bC) ·
[**Notebook**](notebooks/Main_Program.ipynb) ·
[**Dashboard Web**](#dashboard-web-retail-activity-analytics) ·
[**Tautan Dataset dan Model**](#tautan-dataset-model-dan-hasil)

</div>

---

## Ringkasan

Penelitian ini mengenali aktivitas pengunjung toko ritel dari rekaman kamera monokular yang dipasang dari atas (*top-down*). Karena kamera monokular tidak memiliki sensor kedalaman, sistem memperkirakan **pseudo-depth** dengan **Depth Anything V2** lalu menggabungkannya dengan fitur RGB. Urutan fitur selama 50 frame dimodelkan dengan **BiGRU** untuk mengklasifikasikan aktivitas.

**Kelas aktivitas**

| Kelas | Keterangan |
|---|---|
| `buying` | Pengunjung mengambil / membeli produk |
| `putback` | Pengunjung mengembalikan produk |
| `sightseeing` | Pengunjung hanya melihat-lihat |

**Kontribusi utama**
- Fusi fitur **RGB (ResNet50, 2048-D) + Depth (Depth Anything V2 + ResNet50, 2048-D) menjadi 4096-D** per frame.
- Pemodelan temporal **BiGRU** pada matriks urutan **50 frame × 4096-D**.
- Pemetaan hasil prediksi ke **denah toko** dan pembuatan **heatmap aktivitas (KDE)** dari empat kamera (cam1 sampai cam4).
- **Dashboard web** untuk eksplorasi heatmap berdasarkan rentang waktu, dijalankan di VPS Ubuntu dan diekspos melalui Cloudflare Tunnel.

---

## Pipeline Pembuatan Dataset dan Ekstraksi Fitur

<div align="center">
  <img src="assets/pipeline_dataset.png" alt="Pipeline pembuatan dataset dan ekstraksi fitur paralel RGB + Depth" width="100%">
</div>

| Tahap | Proses |
|---|---|
| 1 | Video CCTV penuh di-*downscale*, lalu dipotong menjadi klip aktivitas berdurasi **2 detik** (**50 frame**) |
| 2 | **YOLOv11m** mendeteksi orang (*bounding box*) pada setiap frame, dilanjutkan pelacakan **SORT + ReID** |
| 3 | **Koreksi data dan interpolasi linier** untuk mengisi *missing detection* |
| 4 | **Crop ROI** dari bounding box |
| 5 | **Ekstraksi fitur paralel**: cabang **RGB** (ResNet50, 2048-D) dan cabang **Depth** (Depth Anything V2, lalu ResNet50, 2048-D) |
| 6 | **Fusi fitur** menjadi vektor **4096-D** dan disusun menjadi **matriks urutan 50 × 4096** |
| 7 | **BiGRU** mengklasifikasikan aktivitas (`buying`, `putback`, `sightseeing`) |

### Contoh Analisis Pseudo-Depth pada ROI

<div align="center">
  <img src="assets/roi_depth_analysis.png" alt="Analisis depth pada ROI: citra asli, depth map, heatmap, dan distribusi" width="100%">
</div>

Gambar di atas memperlihatkan satu ROI (video `buyingproduct(01)`, frame 2, track 1): citra asli, peta kedalaman berwarna, *depth heatmap*, serta distribusi nilai kedalaman. Informasi ini melengkapi fitur RGB, terutama untuk membedakan gerakan tangan ke arah rak.

---

## Dashboard Web: Retail Activity Analytics

<div align="center">
  <img src="assets/dashboard_web.png" alt="Dashboard web Retail Activity Analytics" width="100%">
</div>

Dashboard menampilkan **heatmap aktivitas pada denah toko** untuk tiga kelas (*Buying Product*, *Put Back*, *Sightseeing*) beserta jumlah titik terdeteksi.

**Fitur**
- Filter **rentang tanggal dan jam** (mulai dan selesai), serta tombol *rentang penuh* untuk semua data.
- Tiga panel heatmap (KDE) per kelas aktivitas pada denah toko, dengan jumlah titik per kelas.
- Tombol **Generate Heatmaps** untuk membuat ulang heatmap sesuai rentang waktu yang dipilih.
- Indikator status (*online*, model **BiGRU (csv)**, perangkat, rentang data) dan tema **Normal / Light / Dark**.

**Deployment**
- Server: **VPS Ubuntu**
- Aplikasi: Python (`app.py`) dijalankan dengan **Gunicorn** (`gunicorn.conf.py`)
- Akses publik: **Cloudflare Tunnel**
- Kode dan data uji: [`deploy_web/`](deploy_web/)

Menjalankan secara lokal:

```bash
cd deploy_web/web_dashboard
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# letakkan data uji di deploy_web/data_pengujian/ (CSV bbox, interpolasi, prediksi)
gunicorn -c gunicorn.conf.py app:app
```

---

## Struktur Repositori

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── assets/                    # gambar untuk README
├── docs/
│   └── LINKS.md               # daftar tautan lengkap
├── notebooks/
│   └── Main_Program.ipynb     # seluruh pipeline (preprocessing, training, pengujian)
├── results/                   # contoh hasil (grafik, CSV kecil)
└── deploy_web/
    ├── web_dashboard/         # kode dashboard web
    └── data_pengujian/        # CSV bbox YOLO, interpolasi, dan prediksi BiGRU
```

> Video, fitur `.npy`, dan bobot model berukuran besar sehingga disimpan di Google Drive dan ditautkan di bawah.

---

## Tautan Dataset, Model, dan Hasil

<details>
<summary><b>Program dan Dataset Video</b></summary>

| Item | Tautan |
|---|---|
| Seluruh program (Google Colab) | [Buka Colab](https://colab.research.google.com/drive/1BrLsQFV941JPnKKJH99LlCFCM_gic6bC) |
| Video preprocessing cam1 - cam4 | [Drive](https://drive.google.com/drive/folders/1aE8SEWCm2HyLI_Ec1R5i9xyFlowqgwVS?usp=sharing) |
| Raw video testing cam1 - cam4 | [Drive](https://drive.google.com/drive/folders/1Fd5KszlS3C2LrxBTyd1-IeD9nh0tneRP?usp=sharing) |

</details>

<details>
<summary><b>Model dan Tools</b></summary>

| Item | Tautan |
|---|---|
| Semua hasil pretrain dan model training | [Drive](https://drive.google.com/drive/folders/17u47-zNVFLbx_gjFwoAYW7yTcGufK7ni?usp=sharing) |
| Model training YOLOv11m top-down view class person | [Drive](https://drive.google.com/drive/folders/1J42LB5XLpayH38XibckLNPFWFWPh7cwx?usp=sharing) |
| Tools pretrain: SORT + ReID, Depth Anything V2 Large | [Drive](https://drive.google.com/drive/folders/1PD1ZcZn5rDZCZFB4yYheg6LYkDj5Y5CP?usp=sharing) |

</details>

<details>
<summary><b>Preprocessing Dataset (Data Latih)</b></summary>

| Tahap | Tautan |
|---|---|
| YOLOv11m detect + SORT ReID | [Drive](https://drive.google.com/drive/folders/1G1d5Ao0jNmpv77lZGpbxImGVoQ_rWJEP?usp=sharing) |
| Interpolasi linier, missing detection (CSV) | [Drive](https://drive.google.com/drive/folders/115O3fQwGk6wDrhHfafn_dHnBf8-Ab_5Y?usp=sharing) |
| Ekstraksi RGB + Depth (ResNet50 + Depth Anything V2), fusi 4096-D (.npy) | [Drive](https://drive.google.com/drive/folders/1Taxgfmf-6tK72bM_AVo4c7MCrDHGbOZa?usp=sharing) |

</details>

<details>
<summary><b>Hasil Pelatihan Model BiGRU</b></summary>

| Model | Tautan |
|---|---|
| Fusi fitur RGB + Depth (ResNet50 + DAV2, 4096-D) | [Drive](https://drive.google.com/drive/folders/1ofIGZ1QE01vCQAF8HpVanZSq9zX_7PPC?usp=sharing) |
| Fitur RGB ResNet50 (2048-D), sebagai pembanding | [Drive](https://drive.google.com/drive/folders/1sRAiHpYJ9VEHZazKBAw_XhcCwLmJ5FeO?usp=sharing) |

</details>

<details>
<summary><b>Pengujian Video Baru (Model BiGRU Fusi Fitur)</b></summary>

| Tahap / Hasil | Tautan |
|---|---|
| Seluruh pengujian video baru dan pembuatan heatmap | [Drive](https://drive.google.com/drive/folders/1t0VT2dYRPlY9f4agYLsaYcdr6awv93OY?usp=sharing) |
| YOLOv11m detect + SORT ReID | [Drive](https://drive.google.com/drive/folders/1YetfI82CMxfpGFYVgWoU4vWAoO0OPTCT?usp=sharing) |
| Interpolasi linier, missing detection (CSV) | [Drive](https://drive.google.com/drive/folders/1TNvwbh4YkOjk_zYXLOLSjcfy6UEYr7br?usp=sharing) |
| Ekstraksi RGB + Depth, fusi 4096-D (.npy) | [Drive](https://drive.google.com/drive/folders/1dWQvBWm_XQnMPNV_YnD49xmXz3ElwrGr?usp=sharing) |
| Prediksi aktivitas beserta probabilitas BiGRU | [Drive](https://drive.google.com/drive/folders/1uR0T7g9PNSPzEjfCp3TBFOKU7JFA4RaD?usp=sharing) |
| Visualisasi prediksi | [Drive](https://drive.google.com/drive/folders/1m5w-HyNTWvhW4xEIogmXX_cytTiJfY6b?usp=sharing) |
| Konversi centroid bbox dan pemetaan prediksi cam1 - cam4 (letak dan FOV kamera pada denah) | [Drive](https://drive.google.com/drive/folders/1gvN4xFW4Chx_fGxuRUzVgWjc1cglbB36?usp=sharing) |
| Heatmap aktivitas (KDE) | [Drive](https://drive.google.com/drive/folders/1G1I-OV4j6Da6txti-W1Vqrkx17-uMzhV?usp=sharing) |

</details>

---

## Cara Menjalankan Pipeline

1. Buka [notebook Google Colab](https://colab.research.google.com/drive/1BrLsQFV941JPnKKJH99LlCFCM_gic6bC) atau [`notebooks/Main_Program.ipynb`](notebooks/Main_Program.ipynb).
2. Aktifkan runtime GPU (*Runtime > Change runtime type > GPU*).
3. Unduh dataset, model, dan tools dari tautan di atas, lalu hubungkan Google Drive pada Colab.
4. Jalankan sel notebook sesuai urutan: deteksi dan pelacakan, interpolasi, ekstraksi fitur, pelatihan BiGRU, pengujian, lalu pembuatan heatmap.

---

## Teknologi

| Kategori | Tools |
|---|---|
| Deteksi dan pelacakan | Ultralytics YOLOv11m, SORT + ReID |
| Ekstraksi fitur | ResNet50, Depth Anything V2 (Large) |
| Model temporal | BiGRU (PyTorch) |
| Analisis spasial | OpenCV, NumPy, Pandas, SciPy (KDE), Matplotlib |
| Deployment | Ubuntu VPS, Gunicorn, Cloudflare Tunnel |

---

## Lisensi dan Atribusi

Kode pada repositori ini dirilis di bawah lisensi **MIT** (lihat [LICENSE](LICENSE)). Komponen pihak ketiga tunduk pada lisensinya masing-masing:

- **Depth Anything V2**: model *Small* berlisensi Apache-2.0, sedangkan model *Base/Large/Giant* berlisensi **CC-BY-NC-4.0** (non-komersial). Penelitian ini memakai model *Large*, sehingga penggunaannya terbatas pada keperluan non-komersial.
- **Ultralytics YOLO**: mengikuti lisensi Ultralytics (AGPL-3.0 untuk penggunaan open-source).
- **ResNet50** dan **SORT**: mengikuti lisensi masing-masing repositori sumber.

## Sitasi

Jika repositori ini bermanfaat, mohon sitasi karya Depth Anything V2 yang digunakan:

```bibtex
@article{depth_anything_v2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv:2406.09414},
  year={2024}
}
```

## Penulis

**Farizalulirkhami05** · [github.com/Farizalulirkhami05](https://github.com/Farizalulirkhami05)
