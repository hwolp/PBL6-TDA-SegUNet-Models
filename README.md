# PBL6 — TDA-SegUNet: Phân đoạn U não Đa vùng trên ảnh MRI BraTS 2020

Kho lưu trữ tổng hợp toàn bộ **notebook huấn luyện (đã làm sạch hoàn toàn khóa bí mật)**, **mã nguồn tiền xử lý & TDA**, **lịch sử huấn luyện (`history.json`)**, **kết quả đánh giá độc lập toàn khối 155 lát** qua tất cả các phiên bản mô hình, và **liên kết Google Drive** đến trọng số `.pt` cùng bộ dữ liệu đã tiền xử lý.

> **Nhóm thực hiện:** Nhóm 23.10 — Khoa Công nghệ Thông tin, Trường Đại học Bách khoa – Đại học Đà Nẵng (PBL6).  
> **Repository ứng dụng Web (FastAPI + React + AI Worker):** [hwolp/Brain-Tumor-Segmentation](https://github.com/hwolp/Brain-Tumor-Segmentation)  
> **Trọng số mô hình (`.pt`) & Dataset (`.rar`):** Xem chi tiết tại [**DRIVE_LINKS.md**](DRIVE_LINKS.md).

---

## Kiến trúc chính mới nhất (V2): Dual-Branch ResNet-34 (4 MRI) + CoordConv TDA-FiLM

![Kiến trúc Dual-Branch ResNet-34 + CoordConv TDA-FiLM](results/figures/fig_v2_dual_branch_tda_film_architecture.png)

- **Nhánh 1 — Spatial MRI Encoder (`ResNet34MRIEncoder`):** ResNet-34 tiền huấn luyện ImageNet đọc đủ **4 chuỗi MRI** (`FLAIR, T1ce, T1, T2`), cải biến lớp `Stem` thành `Conv 3×3 (stride=1)` giữ nguyên độ phân giải `128×128`, chiếu `1×1` `(64, 64, 128, 256, 512) → (16, 32, 64, 128, 256)`.
- **Nhánh 2 — Topology Encoder (`TDATopologyEncoder`):** Xử lý riêng **4 ảnh bền vững PI** (`FLAIR-H₀/H₁, T1ce-H₀/H₁`) trên lưới gốc `32×32` kèm **2 kênh tọa độ chuẩn hóa CoordConv** `(Birth, Persistence)` + `AdaptiveAvgPool2d(4×4)` + `MLP` → **Topology Vector 64 chiều**.
- **Hợp nhất đa tầng (`Multi-Scale Zero-Init Residual FiLM`):** Điều chế $\tilde{F} = (1 + \gamma)\odot F + \beta$ (khởi tạo $\gamma=0, \beta=0$) tại 3 tầng `Bottleneck (256)`, `Decoder-128`, `Decoder-64` trên nhánh giải mã dùng **GroupNorm** (`22.437.620` tham số, trong đó nhánh `TDA + FiLM` chỉ `222.080` tham số ≈ `0,99%`).
- **Hàm mất mát Region Loss:** `0,30 CCE + 0,50 Region Soft Dice + 0,20 Region BCE` trực tiếp trên 3 vùng lồng nhau BraTS với trọng số **`0,20 WT + 0,45 TC + 0,35 ET`**.
- **Bảo toàn bất biến tô pô:** Tăng cường không gian/cường độ khi huấn luyện và **8× Dihedral TTA** khi suy luận chỉ tác động trên 4 kênh MRI (và nhãn), giữ nguyên 100% 4 kênh TDA.

---

## Tiến độ Validation mới nhất của V2 (đến Epoch 40/60)

| Tiêu chí Validation (74 ca, 4.585 lát) | Epoch | WT Global | TC Global | ET Global | ET/ca |
|---|---:|---:|---:|---:|---:|
| **Best `tc_et_score`** (`0,20 WT + 0,45 TC + 0,35 ET`) | Ep 21 | 92.48% | 89.07% | 86.96% | 73.36% |
| **Best WT Global** | Ep 32 | **92.69%** | 89.00% | 86.29% | 74.05% |
| **Best TC Global** | Ep 36 | 92.58% | **89.10%** | 86.82% | 73.52% |
| **Best ET Global** | Ep 23 | 92.60% | 88.77% | **87.27%** | 73.47% |
| **Best ET/ca** | Ep 14 | 92.42% | 88.59% | 86.93% | **76.71%** |

![So sánh Validation Dice các phiên bản](results/figures/val_comparison_all_versions_latest.png)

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

> Số liệu chi tiết từng bệnh nhân (`.csv`) và tổng hợp (`.json`) được lưu đầy đủ trong [`results/evaluation_155slices/`](results/evaluation_155slices/).

---

## Cấu trúc thư mục

```text
PBL6-TDA-SegUNet-Models/
├── README.md                                        # Tài liệu tổng hợp & bảng so sánh kết quả
├── DRIVE_LINKS.md                                   # Link Google Drive tải trọng số .pt & dataset
├── requirements.txt                                 # Thư viện Python cho tiền xử lý & TDA
├── notebooks/                                       # 6 notebook huấn luyện (ĐÃ GỠ SẠCH SERVICE ACCOUNT KEY)
│   ├── CCE_DICE_LOSS.ipynb                          # Baseline U-Net 2D (2 kênh MRI, CCE + Soft Dice)
│   ├── TDA_CCE_LOSS.ipynb                           # TDA-SegUNet gốc (6 kênh, CCE thuần)
│   ├── TDA_CCE_DICE_LOSS_no_key.ipynb               # TDA-SegUNet gốc (6 kênh, CCE + Soft Dice, bản sạch không key)
│   ├── TDA_SegUNet_ResNet34_ET.ipynb                # ResNet-34 6 kênh (Fix-TDA augmentation)
│   ├── TDA_SegUNet_ResNet34_4MRI_ET.ipynb           # ResNet-34 8 kênh (4 MRI + 4 PI ghép sớm)
│   └── TDA_SegUNet_ResNet34_4MRI_FiLM_V2.ipynb      # Dual-Branch ResNet-34 (4 MRI) + CoordConv TDA-FiLM (V2)
├── src/
│   ├── tda_seg_unet/                                # Mô-đun tiền xử lý Z-score, CCA, GUDHI PI, dataset & U-Net
│   ├── create_demo2.py                              # Script tạo tập 70 lát/ca + cache TDA đa luồng
│   └── visualize_test_slice.py                      # Trực quan hóa lát cắt kiểm thử
└── results/
    ├── histories/                                   # history.json của tất cả 7 phiên bản huấn luyện
    ├── evaluation_155slices/                        # Đánh giá chuẩn 36 ca × 155 lát (JSON + CSV từng ca)
    ├── evaluation_test_patch/                       # Đánh giá test patch 70 lát/ca & benchmark_results.json
    └── figures/                                     # Biểu đồ đường học, ma trận nhầm lẫn, trực quan ca bệnh
```

## Bảo mật khóa đồng bộ Google Drive

Toàn bộ các notebook trong `notebooks/` đã được gỡ bỏ hoàn toàn khóa Google Service Account (`GDRIVE_SERVICE_ACCOUNT_INFO = ""`). Nếu muốn bật đồng bộ checkpoint tự động lên Google Drive trên Kaggle, hãy tạo Secret mang tên **`GDRIVE_SERVICE_ACCOUNT`** trong `Kaggle Add-ons -> Secrets` thay vì ghi trực tiếp vào mã nguồn.
