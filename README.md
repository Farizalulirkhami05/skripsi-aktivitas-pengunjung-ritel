<div align="center">

# Pengenalan Aktivitas Pengunjung Toko Ritel

### Analisis Spasio-Temporal *Pseudo-Depth Image* dan GRU Berbasis Kamera Monokular

**Farizalul Irkhami** · NIM 2241160106<br>
D4 Jaringan Telekomunikasi Digital · Jurusan Teknik Elektro · **Politeknik Negeri Malang**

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
[**Hasil Komparasi**](#hasil-pelatihan-dan-komparasi-model) ·
[**Heatmap**](#hasil-klasifikasi-heatmap-aktivitas-pada-denah-toko) ·
[**Dashboard Web**](#dashboard-web-retail-activity-analytics) ·
[**Tautan Dataset dan Model**](#tautan-dataset-model-dan-hasil)

</div>

---

## Demo Prediksi: RGB View vs Depth View

<table>
  <tr>
    <th align="center" width="50%">RGB View</th>
    <th align="center" width="50%">Depth View</th>
  </tr>
  <tr>
    <td><img src="assets/predict_rgb_overlay.png" alt="Prediksi aktivitas pada citra RGB asli" width="100%"></td>
    <td><img src="assets/predict_depth_overlay.png" alt="Prediksi aktivitas dengan overlay pseudo-depth Depth Anything V2" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><sub>Prediksi pada citra RGB asli (frame 916)</sub></td>
    <td align="center"><sub>Prediksi dengan overlay <i>pseudo-depth</i> Depth Anything V2 (frame 917)</sub></td>
  </tr>
</table>

**Hasil prediksi pada contoh di atas** (Camera 01, track ID 27, satu orang terlacak)

| Kelas | Probabilitas BiGRU | |
|---|:-:|---|
| `buying` (buyingproduct) | **0,67** | ✅ Kelas terprediksi |
| `putback` | 0,26 | |
| `sightseeing` | 0,08 | |

**Komparasi kedua tampilan**

| Aspek | RGB View | Depth View |
|---|---|---|
| **Masukan visual** | Citra RGB dari kamera CCTV *top-down* | ROI pengunjung dengan *pseudo-depth* dari Depth Anything V2 |
| **Isi tampilan** | *Bounding box*, centroid, label kelas, dan probabilitas BiGRU | Informasi yang sama, dengan peta kedalaman berwarna di dalam ROI |
| **Informasi yang menonjol** | Warna pakaian, tekstur, produk di rak | Bentuk tubuh dan jarak relatif ke kamera: kepala/bahu (merah, dekat) vs lengan yang menjulur ke rak (hijau–biru, lebih jauh) |
| **Kelemahan** | Sensitif terhadap pencahayaan dan warna yang mirip dengan latar | Detail tekstur dan warna hilang; hanya struktur geometri yang tersisa |
| **Peran dalam model** | Cabang RGB, ResNet50 → **2048-D** | Cabang Depth, Depth Anything V2 Large → ResNet50 → **2048-D** |
| **Kegunaan** | Memeriksa hasil deteksi dan prediksi pada video asli | Melihat posisi tangan terhadap rak, yang melengkapi fitur RGB |

Kedua tampilan diambil dari frame berurutan (916 dan 917) pada klip yang sama. Fitur RGB dan fitur Depth digabung menjadi vektor **4096-D** per frame sebelum diklasifikasikan oleh BiGRU. Fusi ini menaikkan akurasi uji dari **76,09%** (RGB saja) menjadi **79,71%** (lihat [Hasil Komparasi](#hasil-pelatihan-dan-komparasi-model)).

<details>
<summary><b>Lihat gambar komparasi gabungan</b></summary>

<div align="center">
  <img src="assets/komparasi_prediksi_rgb_vs_depth.png" alt="Komparasi prediksi aktivitas: RGB View dan Depth View" width="100%">
</div>

</details>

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
- Pemodelan temporal **BiGRU + Attention** pada matriks urutan **50 frame × 4096-D**. Fusi RGB + Depth mencapai akurasi uji **79,71%**, dibanding **76,09%** untuk fitur RGB saja.
- Pemetaan hasil prediksi ke **denah toko** dan pembuatan **heatmap aktivitas (KDE)** dari empat kamera (cam1 sampai cam4).
- **Dashboard web** untuk eksplorasi heatmap berdasarkan rentang waktu, dijalankan di VPS Ubuntu dan diekspos melalui Cloudflare Tunnel.

---

## Pipeline Sistem Keseluruhan

<div align="center">
  <img src="assets/pipeline_all.png" alt="Pipeline keseluruhan sistem: Input, Process, Output" width="100%">
</div>

Sistem terdiri dari tiga blok utama: **Input** (video aktivitas dari NVR CCTV), **Process** (deteksi, ekstraksi fitur, klasifikasi), dan **Output** (heatmap aktivitas pada denah toko).

| Tahap | Proses |
|---|---|
| 1. Input | Video aktivitas `mp4` dari NVR CCTV, dipotong menjadi klip 2 detik (**50 frame**) |
| 2. Deteksi dan pelacakan | **YOLOv11m** (class person, *top-down view*) + **SORT ReID** menghasilkan ROI pada tiap frame |
| 3. Interpolasi | **Interpolasi linier** untuk mengisi *missing detection* |
| 4. Ekstraksi fitur paralel | Cabang **RGB** (ResNet50, 2048-D) dan cabang **Depth** (Depth Anything V2 Large, lalu ResNet50, 2048-D) |
| 5. Fusi fitur | Digabung menjadi vektor **4096-D**, disusun menjadi **matriks urutan 50 × 4096** |
| 6. Klasifikasi | **BiGRU** (arah maju dan mundur, *hidden* 128 per arah, konkatenasi 2H = 256) dengan *fully connected* dan *softmax* untuk 3 kelas |
| 7. Prediksi dan centroid | Hasil prediksi dipasangkan dengan **centroid bounding box** tiap orang |
| 8. Klasifikasi zona spasial | Centroid dikonversi (koordinat X, Y) ke **denah toko** dari kamera cam1 sampai cam4 |
| 9. Output | **Heatmap aktivitas (KDE)** untuk `buying`, `putback`, dan `sightseeing` |

<details>
<summary><b>Detail tahap pembuatan dataset dan ekstraksi fitur</b></summary>

<div align="center">
  <img src="assets/pipeline_dataset.png" alt="Pipeline pembuatan dataset dan ekstraksi fitur paralel RGB + Depth" width="100%">
</div>

</details>

### Contoh Analisis Pseudo-Depth pada ROI

<div align="center">
  <img src="assets/roi_depth_analysis.png" alt="Analisis depth pada ROI: citra asli, depth map, heatmap, dan distribusi" width="100%">
</div>

Gambar di atas memperlihatkan satu ROI (video `buyingproduct(01)`, frame 2, track 1): citra asli, peta kedalaman berwarna, *depth heatmap*, serta distribusi nilai kedalaman. Informasi ini melengkapi fitur RGB, terutama untuk membedakan gerakan tangan ke arah rak.

---

## Hasil Pelatihan dan Komparasi Model

Dua skenario fitur dilatih dengan arsitektur yang sama (**BiGRU + Attention**, LayerNorm internal tanpa *scaler*) dan dievaluasi pada **138 sampel data uji** (buying 50, putback 34, sightseeing 54).

| Skenario | Fitur masukan | Akurasi uji | Macro-F1 |
|---|---|---|---|
| Pembanding | RGB, ResNet50 (**2048-D**) | 0,7609 | 0,7445 |
| **Diusulkan** | RGB + Depth, ResNet50 + Depth Anything V2 Large (**4096-D**) | **0,7971** | **0,7791** |

Fusi RGB + Depth meningkatkan akurasi uji sebesar **3,62 poin persentase** (105 menjadi 110 sampel benar dari 138).

<div align="center">
  <img src="assets/komparasi_akurasi.png" alt="Grafik komparasi akurasi per kelas" width="75%">
</div>

### Akurasi per kelas

| Kelas | RGB 2048-D | Fused 4096-D | Selisih |
|---|---|---|---|
| `buying` | 0,660 | **0,680** | +0,020 |
| `putback` | 0,676 | **0,706** | +0,030 |
| `sightseeing` | 0,907 | **0,963** | +0,056 |

Semua kelas membaik, dengan peningkatan terbesar pada `sightseeing`. Kelas `buying` dan `putback` masih saling tertukar, yang wajar karena gerakan tangan keduanya mirip (mengambil dan mengembalikan produk di rak).

### Confusion matrix (data uji)

| RGB 2048-D | Prediksi buying | Prediksi putback | Prediksi sightseeing |
|---|:-:|:-:|:-:|
| **Aktual buying** | 33 | 11 | 6 |
| **Aktual putback** | 10 | 23 | 1 |
| **Aktual sightseeing** | 2 | 3 | 49 |

| Fused 4096-D | Prediksi buying | Prediksi putback | Prediksi sightseeing |
|---|:-:|:-:|:-:|
| **Aktual buying** | 34 | 13 | 3 |
| **Aktual putback** | 9 | 24 | 1 |
| **Aktual sightseeing** | 2 | 0 | 52 |

### Kurva pelatihan dan evaluasi

**BiGRU, fitur gabungan RGB + Depth (ResNet50 + Depth Anything V2 Large, 4096-D)**

<div align="center">
  <img src="assets/training_bigru_fused_4096d.png" alt="Hasil pelatihan BiGRU fused feature 4096-D" width="100%">
</div>

**BiGRU, fitur RGB (ResNet50, 2048-D)**

<div align="center">
  <img src="assets/training_bigru_rgb_2048d.png" alt="Hasil pelatihan BiGRU fitur RGB 2048-D" width="100%">
</div>

> **Catatan:** jumlah data uji relatif kecil (138 sampel), sehingga selisih akurasi dua model setara beberapa sampel saja. Pada kedua model, akurasi latih lebih tinggi daripada akurasi validasi, menandakan adanya *gap* generalisasi.

---

## Hasil Klasifikasi: Heatmap Aktivitas pada Denah Toko

Prediksi BiGRU dari keempat kamera dipetakan ke denah toko (skala 1:100) menggunakan centroid *bounding box*, lalu divisualisasikan sebagai heatmap kepadatan (**KDE**). Warna yang lebih hangat (merah muda sampai merah) menandakan kepadatan aktivitas yang lebih tinggi.

<table>
  <tr>
    <th align="center" width="33%">Buying Product<br><sub>Membeli produk</sub></th>
    <th align="center" width="33%">Put Back<br><sub>Mengembalikan produk</sub></th>
    <th align="center" width="33%">Sightseeing<br><sub>Melihat-lihat</sub></th>
  </tr>
  <tr>
    <td><img src="assets/heatmap_buying.png" alt="Heatmap Buying Product"></td>
    <td><img src="assets/heatmap_putback.png" alt="Heatmap Put Back"></td>
    <td><img src="assets/heatmap_sightseeing.png" alt="Heatmap Sightseeing"></td>
  </tr>
  <tr>
    <td align="center"><b>19.863</b> titik<br><sub>30,5%</sub></td>
    <td align="center"><b>7.613</b> titik<br><sub>11,7%</sub></td>
    <td align="center"><b>37.631</b> titik<br><sub>57,8%</sub></td>
  </tr>
</table>

<sub>Jumlah titik diambil dari dashboard pada rentang data penuh (total 65.107 titik). Persentase dihitung dari total tersebut.</sub>

**Legenda area kamera pada denah**

| Warna bingkai | Kamera |
|:-:|---|
| Merah | Cam 1 |
| Hijau | Cam 2 |
| Biru | Cam 3 |
| Kuning/oranye | Cam 4 (lorong rak sisi kiri) |

**Pengamatan**
- **Buying Product**: kepadatan terpusat di area rak pada Cam 1, 2, dan 3, serta memanjang di lorong sisi kiri (Cam 4).
- **Put Back**: lebih sedikit dan terpusat di beberapa titik, yaitu area tengah Cam 1, rak bagian atas Cam 2, dan sebagian kecil di Cam 3 dan Cam 4.
- **Sightseeing**: paling tersebar, mencakup hampir seluruh area rak di Cam 1 sampai Cam 3 dan lorong Cam 4.

<details>
<summary><b>Lihat heatmap ukuran penuh</b></summary>

<div align="center">
  <img src="assets/heatmap_buying.png" alt="Heatmap Buying Product ukuran penuh" width="85%">
  <br><br>
  <img src="assets/heatmap_putback.png" alt="Heatmap Put Back ukuran penuh" width="85%">
  <br><br>
  <img src="assets/heatmap_sightseeing.png" alt="Heatmap Sightseeing ukuran penuh" width="85%">
</div>

</details>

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

## Ucapan Terima Kasih dan Sitasi

Penelitian ini dibangun di atas karya open-source berikut. Terima kasih kepada para penulis dan kontributornya.

| Komponen | Peran dalam penelitian | Sumber |
|---|---|---|
| **Depth Anything V2** | Estimasi pseudo-depth dari citra RGB monokular | [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) |
| **Ultralytics YOLO11** | Deteksi orang (class person, *top-down view*) | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) |
| **SORT** | Pelacakan objek antar frame | [abewley/sort](https://github.com/abewley/sort) |
| **ResNet50** | Ekstraksi fitur RGB dan Depth | [pytorch/vision](https://github.com/pytorch/vision) |

Jika repositori ini bermanfaat, mohon sitasi juga karya aslinya:

```bibtex
@article{depth_anything_v2,
  title={Depth Anything V2},
  author={Yang, Lihe and Kang, Bingyi and Huang, Zilong and Zhao, Zhen and Xu, Xiaogang and Feng, Jiashi and Zhao, Hengshuang},
  journal={arXiv:2406.09414},
  year={2024}
}

@software{yolo11_ultralytics,
  author  = {Jocher, Glenn and Qiu, Jing},
  title   = {Ultralytics YOLO11},
  version = {11.0.0},
  year    = {2024},
  url     = {https://github.com/ultralytics/ultralytics},
  license = {AGPL-3.0}
}

@inproceedings{bewley2016sort,
  title     = {Simple Online and Realtime Tracking},
  author    = {Bewley, Alex and Ge, Zongyuan and Ott, Lionel and Ramos, Fabio and Upcroft, Ben},
  booktitle = {IEEE International Conference on Image Processing (ICIP)},
  year      = {2016}
}

@inproceedings{he2016resnet,
  title     = {Deep Residual Learning for Image Recognition},
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2016}
}
```

## Penulis

| | |
|---|---|
| **Nama** | Farizalul Irkhami |
| **NIM** | 2241160106 |
| **Program Studi** | D4 Jaringan Telekomunikasi Digital |
| **Jurusan** | Teknik Elektro |
| **Institusi** | Politeknik Negeri Malang |
| **GitHub** | [Farizalulirkhami05](https://github.com/Farizalulirkhami05) |
| **Dashboard** | [retailactivity.site](https://retailactivity.site/) |
