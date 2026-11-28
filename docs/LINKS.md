# Daftar Tautan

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
