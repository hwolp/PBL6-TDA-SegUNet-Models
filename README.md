# PBL6 — TDA-SegUNet: Phân đoạn U não Đa vùng trên ảnh MRI BraTS 2020

Kho lưu trữ tổ chức theo **từng phiên bản thực nghiệm (`experiments/01` → `07`)**, gom gọn notebook huấn luyện *(đã gỡ sạch hoàn toàn khóa bí mật)*, lịch sử huấn luyện (`history.json`), kết quả kiểm thử độc lập 155 lát & 70 lát, biểu đồ so sánh và liên kết Google Drive tới trọng số `.pt` cùng bộ dữ liệu đã tiền xử lý.

> **Nhóm thực hiện:** Nhóm 23.10 — Khoa Công nghệ Thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng (PBL6).  
> **Repository hệ thống Web (FastAPI + React + AI Worker):** [hwolp/Brain-Tumor-Segmentation](https://github.com/hwolp/Brain-Tumor-Segmentation)  
> **Trọng số mô hình (`.pt`) & Dataset (`.rar`):** Xem tại [**DRIVE_LINKS.md**](DRIVE_LINKS.md).

---

## Cấu trúc thư mục theo từng phiên bản

```text
PBL6-TDA-SegUNet-Models/
├── README.md                                            # Tổng quan & bảng so sánh mọi phiên bản
├── DRIVE_LINKS.md                                       # Link Google Drive tải trọng số .pt & dataset
├── requirements.txt                                     # Thư viện Python tiền xử lý & TDA
├── src/                                                 # Mã nguồn dùng chung (Z-score, CCA, GUDHI TDA, tạo tập 70 lát)
│   ├── tda_seg_unet/                                    # preprocess.py, tda.py, dataset.py, model.py
│   ├── create_demo2.py
│   └── visualize_test_slice.py
├── experiments/                                         # Mỗi phiên bản mô hình nằm gọn trong 1 thư mục con
│   ├── 01_baseline_unet_2ch_cce_dice/                   # U-Net 2D nền (2 kênh MRI) — notebook sạch, history, eval CSV
│   ├── 02_tda_segunet_6ch_cce/                          # TDA-SegUNet gốc 6ch (CCE thuần) — notebook sạch, history, eval CSV
│   ├── 03_tda_segunet_6ch_cce_dice/                     # TDA-SegUNet gốc 6ch (CCE+Dice 220ep) — TDA_CCE_DICE_LOSS_no_key.ipynb
│   ├── 04_resnet34_6ch_bat2_60ep/                       # ResNet-34 6ch (Batch=2, 60ep) — history, eval CSV
│   ├── 05_resnet34_6ch_fix_tda_50ep/                    # ResNet-34 6ch Fix-TDA — notebook, history, eval CSV
│   ├── 06_resnet34_8ch_4mri_concat_50ep/                # ResNet-34 8ch 4-MRI Concat — notebook, history, eval CSV
│   └── 07_dual_branch_resnet34_4mri_film_v2/            # ⭐ Dual-Branch ResNet-34 (4 MRI) + CoordConv TDA-FiLM (V2)
└── comparison/                                          # Tổng hợp & biểu đồ so sánh chéo tất cả phiên bản
    ├── comparison_155slices_summary.json
    ├── benchmark_results.json
    └── figures/
```

| # | Thư mục phiên bản | Kiến trúc & Đầu vào | Trọng số (Google Drive) |
|---|---|---|---|
| 01 | [`01_baseline_unet_2ch_cce_dice`](experiments/01_baseline_unet_2ch_cce_dice/) | U-Net 2D (`2` MRI, CCE+Dice, `1,94M`) | [Drive](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW) |
| 02 | [`02_tda_segunet_6ch_cce`](experiments/02_tda_segunet_6ch_cce/) | TDA-SegUNet (`2` MRI + `4` PI, CCE, `1,94M`) | [Drive](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW) |
| 03 | [`03_tda_segunet_6ch_cce_dice`](experiments/03_tda_segunet_6ch_cce_dice/) | TDA-SegUNet (`2` MRI + `4` PI, CCE+Dice, 220ep) | [Drive](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW) |
| 04 | [`04_resnet34_6ch_bat2_60ep`](experiments/04_resnet34_6ch_bat2_60ep/) | ResNet-34 (`6` kênh, Batch=2, 60ep, `22,22M`) | [Drive](https://drive.google.com/drive/folders/1wrLws23-I2tCt7QhhnhpcZrfJ1EyycQQ) |
| 05 | [`05_resnet34_6ch_fix_tda_50ep`](experiments/05_resnet34_6ch_fix_tda_50ep/) | ResNet-34 (`6` kênh, Fix-TDA Aug, 50ep) | [Drive](https://drive.google.com/drive/folders/1wrLws23-I2tCt7QhhnhpcZrfJ1EyycQQ) |
| 06 | [`06_resnet34_8ch_4mri_concat_50ep`](experiments/06_resnet34_8ch_4mri_concat_50ep/) | ResNet-34 (`4` MRI + `4` PI ghép sớm, 50ep) | [Drive](https://drive.google.com/drive/folders/1Rn3gozfbZDi7WzpBs5k1xtX_8fxxbZla) |
| 07 | [`07_dual_branch_resnet34_4mri_film_v2`](experiments/07_dual_branch_resnet34_4mri_film_v2/) ⭐ | **Dual-Branch ResNet-34 (`4` MRI) + CoordConv TDA-FiLM (`22,44M`)** | [Drive](https://drive.google.com/drive/folders/1ctsobiA9fv4LrGYPnU0LU4ygRZbPWTk5) |

---

## Kiến trúc chính mới nhất (V2): Dual-Branch ResNet-34 (4 MRI) + CoordConv TDA-FiLM

![Kiến trúc Dual-Branch ResNet-34 + CoordConv TDA-FiLM](experiments/07_dual_branch_resnet34_4mri_film_v2/figures/fig_v2_dual_branch_tda_film_architecture.png)

## Tiến độ Validation mới nhất của V2 (đến Epoch 50/60)

| Tiêu chí Validation (74 ca, 4.585 lát) | Epoch | WT Global | TC Global | ET Global | ET/ca |
|---|---:|---:|---:|---:|---:|
| **Best `tc_et_score`** (`0,20 WT + 0,45 TC + 0,35 ET`) | Ep 21 | 92.48% | 89.07% | 86.96% | 73.36% |
| **Best WT Global** | Ep 32 | **92.69%** | 89.00% | 86.29% | 74.05% |
| **Best TC Global** | Ep 36 | 92.58% | **89.10%** | 86.82% | 73.52% |
| **Best ET Global** | Ep 23 | 92.60% | 88.77% | **87.27%** | 73.47% |
| **Best ET/ca** | Ep 14 | 92.42% | 88.59% | 86.93% | **76.71%** |

![So sánh Validation Dice các phiên bản](comparison/figures/val_comparison_all_versions_latest.png)

---

## So sánh kết quả trên tập Kiểm thử độc lập Toàn khối (36 ca × 155 lát = 5.580 lát)

| Mô hình / Checkpoint | Kênh | Tham số | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline SegUNet (2 kênh MRI, CCE+Dice, Best Ep 50 / 50 Ep) | 2 | 1.94M | 89.57% | 85.27% | 79.35% | 84.02% | 91.10% / 87.70% / 85.03% |
| TDA-SegUNet UNet gốc (6 kênh, CCE thuần, Best Ep 49 / 50 Ep) | 6 | 1.94M | 90.33% | 86.49% | 78.33% | 82.94% | 91.70% / 88.08% / 83.84% |
| TDA-SegUNet UNet gốc (6 kênh, CCE+Dice, Best Ep 136 / 220 Ep) | 6 | 1.94M | 90.59% | 86.38% | 79.10% | 83.76% | 91.82% / 87.26% / 84.72% |
| TDA-SegUNet + ResNet34 (Bat=2, 60 Ep, Best ET Case Ep 44) | 6 | 22.22M | 90.10% | 86.86% | 83.11% | 85.05% | 91.54% / 87.73% / 85.05% |
| TDA-SegUNet + ResNet34 (Bat=2, 60 Ep, Best ET Global Ep 53) | 6 | 22.22M | 90.84% | 88.15% | 79.53% | 84.21% | 91.84% / 89.02% / 84.48% |
| ResNet-34 6ch Fix-TDA (50 Ep, Best ET Case) Ep 45 | 6 | 22.22M | 90.80% | 85.91% | 79.03% | 83.68% | 91.66% / 87.89% / 85.72% |
| ResNet-34 6ch Fix-TDA (50 Ep, Best ET Global) Ep 49 | 6 | 22.22M | 89.83% | 86.60% | 79.67% | 84.36% | 91.51% / 87.78% / 85.49% |
| TDA-SegUNet + ResNet34 8ch 4-MRI (50 Ep, Best ET Global) Ep 32 | 8 | 22.22M | 90.25% | 85.57% | 79.13% | 83.78% | 91.49% / 86.14% / 84.54% |
| TDA-SegUNet + ResNet34 8ch 4-MRI (50 Ep, Best ET Case) Ep 50 | 8 | 22.22M | 90.43% | 85.95% | 79.53% | 84.21% | 91.83% / 87.67% / 85.05% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Best ET Global) Ep 9 | 8 | 22.44M | 90.27% | 84.39% | 82.19% | 84.08% | 91.56% / 86.48% / 85.13% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Best ET Case) Ep 10 | 8 | 22.44M | 90.06% | 85.77% | 82.14% | 84.03% | 91.39% / 87.70% / 85.21% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Best TC+ET) Ep 11 | 8 | 22.44M | 89.65% | 86.19% | 79.02% | 83.67% | 91.35% / 87.85% / 84.89% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Best TC+ET) Ep 12 | 8 | 22.44M | 90.56% | 86.56% | 79.32% | 83.99% | 91.87% / 87.77% / 85.23% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Best ET Global) Ep 14 | 8 | 22.44M | 90.12% | 85.47% | 79.47% | 84.14% | 91.44% / 88.23% / 85.61% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Best TC+ET) Ep 21 | 8 | 22.44M | 90.88% | 86.18% | 82.97% | 84.91% | 91.72% / 87.50% / 85.42% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Best ET Global) Ep 23 | 8 | 22.44M | 90.56% | 86.75% | 82.36% | 84.26% | 91.66% / 88.88% / 85.43% |
| V2 Dual-Branch TDA-FiLM 4-MRI (Latest) Ep 44 | 8 | 22.44M | 90.93% | 85.60% | 82.42% | 84.33% | 92.02% / 88.09% / 85.60% |

> Chi tiết tổng hợp nằm tại [`comparison/comparison_155slices_summary.json`](comparison/comparison_155slices_summary.json) và từng file CSV theo bệnh nhân nằm trong thư mục `eval/` của từng phiên bản.

## Bảo mật khóa Google Drive

Toàn bộ các notebook trong `experiments/` đã được gỡ sạch hoàn toàn khóa Google Service Account (`GDRIVE_SERVICE_ACCOUNT_INFO = ""`). Để bật đồng bộ Google Drive khi chạy trên Kaggle, hãy tạo Secret mang tên **`GDRIVE_SERVICE_ACCOUNT`** trong `Kaggle Add-ons -> Secrets`.
