# Pengenalan Aktivitas Pengunjung Toko Ritel Menggunakan Analisis Spasio-Temporal Pseudo-Depth Image dan GRU Berbasis Kamera Monokular

Repositori ini berisi tautan seluruh artefak skripsi: program (Google Colab), dataset video, hasil preprocessing, model hasil pelatihan, hasil pengujian video baru, serta visualisasi (denah dan heatmap aktivitas).

## Gambaran Umum

Sistem mengenali aktivitas pengunjung toko ritel dari kamera **monokular top-down** dengan memanfaatkan **pseudo-depth image** sebagai informasi kedalaman tambahan, kemudian memodelkan urutan waktunya dengan **BiGRU**.

**Kelas aktivitas:** `buying`, `putback`, `sightseeing`

## Alur Pipeline

```
Video (cam1 - cam4)
   |
   |- 1. Deteksi orang      : YOLOv11m (class person, top-down view)
   |- 2. Pelacakan          : SORT + ReID
   |- 3. Interpolasi linier : mengisi missing detection (file CSV)
   |- 4. Ekstraksi fitur
   |      |- RGB   : ResNet50 (2048-D)
   |      |- Depth : Depth Anything V2 Large (pseudo-depth) + ResNet50
   |      +- Fusi RGB + Depth : 4096-D (file .npy)
   |- 5. Klasifikasi        : BiGRU (probabilitas tiap aktivitas)
   +- 6. Visualisasi        : prediksi pada video, konversi centroid bbox ke denah
                              (FOV kamera cam1 - cam4), heatmap aktivitas (KDE)
```

## Struktur Repositori

```
.
|- README.md
|- LICENSE
|- requirements.txt
|- .gitignore
|- docs/LINKS.md      # daftar lengkap tautan
|- notebooks/         # salin notebook Colab (.ipynb) ke sini bila ingin
|- models/            # bobot model (disarankan tetap di Google Drive)
|- data/              # dataset (disarankan tetap di Google Drive)
+- results/
```

> File video dan model berukuran besar sehingga disimpan di Google Drive dan ditautkan di bawah.

## Program

| Item | Tautan |
|---|---|
| Seluruh program (Google Colab) | [Buka Colab](https://colab.research.google.com/drive/1BrLsQFV941JPnKKJH99LlCFCM_gic6bC) |

## Dataset Video

| Item | Tautan |
|---|---|
| Video preprocessing cam1 - cam4 | [Drive](https://drive.google.com/drive/folders/1aE8SEWCm2HyLI_Ec1R5i9xyFlowqgwVS?usp=sharing) |
| Raw video testing cam1 - cam4 | [Drive](https://drive.google.com/drive/folders/1Fd5KszlS3C2LrxBTyd1-IeD9nh0tneRP?usp=sharing) |

## Model dan Tools

| Item | Tautan |
|---|---|
| Semua hasil pretrain dan model training | [Drive](https://drive.google.com/drive/folders/17u47-zNVFLbx_gjFwoAYW7yTcGufK7ni?usp=sharing) |
| Model training YOLOv11m top-down view class person | [Drive](https://drive.google.com/drive/folders/1J42LB5XLpayH38XibckLNPFWFWPh7cwx?usp=sharing) |
| Tools pretrain: SORT + ReID, Depth Anything V2 Large | [Drive](https://drive.google.com/drive/folders/1PD1ZcZn5rDZCZFB4yYheg6LYkDj5Y5CP?usp=sharing) |

## Preprocessing Dataset (Data Latih)

| Tahap | Tautan |
|---|---|
| YOLOv11m detect + SORT ReID | [Drive](https://drive.google.com/drive/folders/1G1d5Ao0jNmpv77lZGpbxImGVoQ_rWJEP?usp=sharing) |
| Interpolasi linier, missing detection (CSV) | [Drive](https://drive.google.com/drive/folders/115O3fQwGk6wDrhHfafn_dHnBf8-Ab_5Y?usp=sharing) |
| Ekstraksi RGB + Depth (ResNet50 + Depth Anything V2), fusi 4096-D (.npy) | [Drive](https://drive.google.com/drive/folders/1Taxgfmf-6tK72bM_AVo4c7MCrDHGbOZa?usp=sharing) |

## Hasil Pelatihan Model

| Model | Tautan |
|---|---|
| Fusi fitur RGB + Depth (ResNet50 + DAV2, 4096-D) dengan BiGRU | [Drive](https://drive.google.com/drive/folders/1ofIGZ1QE01vCQAF8HpVanZSq9zX_7PPC?usp=sharing) |
| Fitur RGB ResNet50 (2048-D) dengan BiGRU (pembanding) | [Drive](https://drive.google.com/drive/folders/1sRAiHpYJ9VEHZazKBAw_XhcCwLmJ5FeO?usp=sharing) |

## Pengujian Video Baru (Model BiGRU Fusi Fitur)

| Tahap / Hasil | Tautan |
|---|---|
| Seluruh pengujian video baru dan pembuatan heatmap | [Drive](https://drive.google.com/drive/folders/1t0VT2dYRPlY9f4agYLsaYcdr6awv93OY?usp=sharing) |
| YOLOv11m detect + SORT ReID | [Drive](https://drive.google.com/drive/folders/1YetfI82CMxfpGFYVgWoU4vWAoO0OPTCT?usp=sharing) |
| Interpolasi linier, missing detection (CSV) | [Drive](https://drive.google.com/drive/folders/1TNvwbh4YkOjk_zYXLOLSjcfy6UEYr7br?usp=sharing) |
| Ekstraksi RGB + Depth, fusi 4096-D (.npy) | [Drive](https://drive.google.com/drive/folders/1dWQvBWm_XQnMPNV_YnD49xmXz3ElwrGr?usp=sharing) |
| Prediksi aktivitas (buying, putback, sightseeing) beserta probabilitas BiGRU | [Drive](https://drive.google.com/drive/folders/1uR0T7g9PNSPzEjfCp3TBFOKU7JFA4RaD?usp=sharing) |
| Visualisasi prediksi | [Drive](https://drive.google.com/drive/folders/1m5w-HyNTWvhW4xEIogmXX_cytTiJfY6b?usp=sharing) |
| Konversi centroid bbox dan pemetaan prediksi cam1 - cam4 (letak & FOV kamera pada denah) | [Drive](https://drive.google.com/drive/folders/1gvN4xFW4Chx_fGxuRUzVgWjc1cglbB36?usp=sharing) |
| Heatmap aktivitas (KDE) | [Drive](https://drive.google.com/drive/folders/1G1I-OV4j6Da6txti-W1Vqrkx17-uMzhV?usp=sharing) |

## Cara Menjalankan

1. Buka [notebook Google Colab](https://colab.research.google.com/drive/1BrLsQFV941JPnKKJH99LlCFCM_gic6bC).
2. Gunakan runtime GPU (Runtime > Change runtime type > GPU).
3. Unduh dataset, model, dan tools dari tautan di atas, lalu hubungkan ke Google Drive pada Colab.
4. Jalankan sel notebook sesuai urutan pipeline.

## Teknologi

Python, PyTorch, Ultralytics YOLOv11, SORT, ResNet50, Depth Anything V2, BiGRU, OpenCV, NumPy, Pandas, SciPy (KDE), Matplotlib.

## Lisensi

Dirilis di bawah lisensi MIT (lihat [LICENSE](LICENSE)). Model dan tools pihak ketiga (YOLO, Depth Anything V2, ResNet50, SORT) tunduk pada lisensi masing-masing.
