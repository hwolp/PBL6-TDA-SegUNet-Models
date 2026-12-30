# PBL6 — TDA-SegUNet: Phân đoạn U não Đa vùng trên ảnh MRI BraTS 2020

Kho lưu trữ gom gọn **4 phiên bản thực nghiệm chính (`experiments/01` → `04`)**, gồm notebook huấn luyện *(đã gỡ sạch hoàn toàn khóa bí mật)*, lịch sử huấn luyện (`history.json`), kết quả kiểm thử độc lập 155 lát & 70 lát, biểu đồ so sánh và liên kết Google Drive tới trọng số `.pt` cùng bộ dữ liệu đã tiền xử lý.

> **Nhóm thực hiện:** Nhóm 23.10 — Khoa Công nghệ Thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng (PBL6).  
> **Repository hệ thống Web (FastAPI + React + AI Worker):** [hwolp/Brain-Tumor-Segmentation](https://github.com/hwolp/Brain-Tumor-Segmentation)  
> **Trọng số mô hình (`.pt`) & Dataset (`.rar`):** Xem tại [**DRIVE_LINKS.md**](DRIVE_LINKS.md).

---

## Cấu trúc thư mục (4 phiên bản chính)

```text
PBL6-TDA-SegUNet-Models/
├── README.md                                            # Tổng quan & bảng so sánh 4 phiên bản
├── DRIVE_LINKS.md                                       # Link Google Drive tải trọng số .pt & dataset
├── requirements.txt                                     # Thư viện Python tiền xử lý & TDA
├── src/                                                 # Mã nguồn dùng chung (Z-score, CCA, GUDHI TDA, tạo tập 70 lát)
│   ├── tda_seg_unet/                                    # preprocess.py, tda.py, dataset.py, model.py
│   ├── create_demo2.py
│   └── visualize_test_slice.py
├── experiments/                                         # 4 phiên bản mô hình theo luồng phát triển (01 -> 04)
│   ├── 01_baseline_unet_2ch_cce_dice/                   # 01 — Baseline U-Net 2ch (CCE + Dice)
│   ├── 02_tda_segunet_6ch_cce/                          # 02 — TDA-SegUNet 6ch (CCE — bài báo gốc)
│   ├── 03_resnet34_6ch_dice_cce/                        # 03 — ResNet-34 6ch (Dice + CCE)
│   └── 04_dual_branch_resnet34_4mri_film_v2/            # 04 — Dual-Branch ResNet-34 (4 MRI) + CoordConv TDA-FiLM (V2) ⭐
└── comparison/                                          # Tổng hợp & biểu đồ so sánh chéo 4 phiên bản
    ├── comparison_155slices_summary.json
    └── figures/
        ├── val_comparison_4_versions.png
        └── test_155slices_comparison_4_versions.png
```

| # | Thư mục phiên bản | Kiến trúc, Đầu vào & Hàm mất mát | Trọng số (Google Drive) |
|---|---|---|---|
| 01 | [`01_baseline_unet_2ch_cce_dice`](experiments/01_baseline_unet_2ch_cce_dice/) | Baseline U-Net 2D (`2` MRI, `CCE + Dice`, `1,94M`) | [Drive](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW) |
| 02 | [`02_tda_segunet_6ch_cce`](experiments/02_tda_segunet_6ch_cce/) | TDA-SegUNet 6 kênh (`2` MRI + `4` PI, `CCE`, `1,94M`) | [Drive](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW) |
| 03 | [`03_resnet34_6ch_dice_cce`](experiments/03_resnet34_6ch_dice_cce/) | ResNet-34 6 kênh (`2` MRI + `4` PI, `Dice + CCE`, `22,22M`) | [Drive](https://drive.google.com/drive/folders/1wrLws23-I2tCt7QhhnhpcZrfJ1EyycQQ) |
| 04 | [`04_dual_branch_resnet34_4mri_film_v2`](experiments/04_dual_branch_resnet34_4mri_film_v2/) ⭐ | **Dual-Branch ResNet-34 (`4` MRI) + CoordConv TDA-FiLM (`Region Loss`, `22,44M`)** | [Drive](https://drive.google.com/drive/folders/1ctsobiA9fv4LrGYPnU0LU4ygRZbPWTk5) |

---

## Kiến trúc chính (V2): Dual-Branch ResNet-34 (4 MRI) + CoordConv TDA-FiLM

![Kiến trúc Dual-Branch ResNet-34 + CoordConv TDA-FiLM](experiments/04_dual_branch_resnet34_4mri_film_v2/figures/fig_v2_dual_branch_tda_film_architecture.png)

## Kết quả Validation của V2 (hoàn tất 60/60 epoch)

| Tiêu chí Validation (74 ca, 4.585 lát) | Epoch | WT Global | TC Global | ET Global | ET/ca |
|---|---:|---:|---:|---:|---:|
| **Best `tc_et_score`** (`0,20 WT + 0,45 TC + 0,35 ET`) | Ep 21 | 92.48% | 89.07% | 86.96% | 73.36% |
| **Best WT Global** | Ep 32 | **92.69%** | 89.00% | 86.29% | 74.05% |
| **Best TC Global** | Ep 36 | 92.58% | **89.10%** | 86.82% | 73.52% |
| **Best ET Global** | Ep 23 | 92.60% | 88.77% | **87.27%** | 73.47% |
| **Best ET/ca** | Ep 14 | 92.42% | 88.59% | 86.93% | **76.71%** |

![So sánh Validation Dice 4 phiên bản](comparison/figures/val_comparison_4_versions.png)

---

## So sánh kết quả trên tập Kiểm thử độc lập Toàn khối (36 ca × 155 lát = 5.580 lát)

![So sánh Test 155 lát 4 phiên bản](comparison/figures/test_155slices_comparison_4_versions.png)

| Mô hình / Checkpoint | Kênh | Tham số | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01 — Baseline U-Net 2ch (CCE+Dice, Ep 50) | 2 | 1.94M | 89.57% | 85.27% | 79.35% | 84.02% | 91.10% / 87.70% / 85.03% |
| 02 — TDA-SegUNet 6ch (CCE, Ep 49) | 6 | 1.94M | 90.33% | 86.49% | 78.33% | 82.94% | 91.70% / 88.08% / 83.84% |
| 03 — ResNet-34 6ch (Dice+CCE, Best ET Case Ep 44) | 6 | 22.22M | 90.10% | 86.86% | 83.11% | 85.05% | 91.54% / 87.73% / 85.05% |
| 03 — ResNet-34 6ch (Dice+CCE, Best ET Global Ep 53) | 6 | 22.22M | 90.84% | 88.15% | 79.53% | 84.21% | 91.84% / 89.02% / 84.48% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Global Ep 9) | 8 | 22.44M | 90.27% | 84.39% | 82.19% | 84.08% | 91.56% / 86.48% / 85.13% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Case Ep 10) | 8 | 22.44M | 90.06% | 85.77% | 82.14% | 84.03% | 91.39% / 87.70% / 85.21% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best TC+ET Ep 11) | 8 | 22.44M | 89.65% | 86.19% | 79.02% | 83.67% | 91.35% / 87.85% / 84.89% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best TC+ET Ep 12) | 8 | 22.44M | 90.56% | 86.56% | 79.32% | 83.99% | 91.87% / 87.77% / 85.23% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Global Ep 14) | 8 | 22.44M | 90.12% | 85.47% | 79.47% | 84.14% | 91.44% / 88.23% / 85.61% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best TC+ET Ep 21) | 8 | 22.44M | 90.88% | 86.18% | 82.97% | 84.91% | 91.72% / 87.50% / 85.42% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Global Ep 23) | 8 | 22.44M | 90.56% | 86.75% | 82.36% | 84.26% | 91.66% / 88.88% / 85.43% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Latest Ep 44) | 8 | 22.44M | 90.93% | 85.60% | 82.42% | 84.33% | 92.02% / 88.09% / 85.60% |

> Chi tiết tổng hợp nằm tại [`comparison/comparison_155slices_summary.json`](comparison/comparison_155slices_summary.json) và từng file CSV theo bệnh nhân nằm trong thư mục `eval/` của từng phiên bản.

## Bảo mật khóa Google Drive

Toàn bộ các notebook trong `experiments/` đã được gỡ sạch hoàn toàn khóa Google Service Account (`GDRIVE_SERVICE_ACCOUNT_INFO = ""`). Để bật đồng bộ Google Drive khi chạy trên Kaggle, hãy tạo Secret mang tên **`GDRIVE_SERVICE_ACCOUNT`** trong `Kaggle Add-ons -> Secrets`.
