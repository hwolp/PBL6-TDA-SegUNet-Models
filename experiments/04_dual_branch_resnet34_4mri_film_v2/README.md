# 04 — Dual-Branch ResNet-34 (4 MRI) + CoordConv TDA-FiLM (V2 ⭐)

![Kiến trúc Dual-Branch ResNet-34 + CoordConv TDA-FiLM](figures/fig_v2_dual_branch_tda_film_architecture.png)

- **Kiến trúc (`22.437.620` tham số):**
  - Nhánh MRI (`ResNet34MRIEncoder`, `21.452.672` params): ResNet-34 Pretrained ImageNet đọc 4 chuỗi MRI (`FLAIR, T1ce, T1, T2`) với `Stem 3×3 (s=1)` giữ trọn `128×128`.
  - Nhánh TDA (`TDATopologyEncoder`, `163.840` params): 4 PI lưới `32×32` + 2 kênh tọa độ **CoordConv** `(Birth, Persistence)` → `AdaptiveAvgPool2d(4×4)` → `MLP` → `Topology Vector (64)`.
  - **Multi-Scale Zero-Init Residual FiLM (`58.240` params):** Điều chế `Bottleneck (256)`, `Decoder-128`, `Decoder-64` trên nhánh giải mã **GroupNorm** (`762.868` params).
- **Hàm mất mát:** `0,30 CCE + 0,50 Region Soft Dice + 0,20 Region BCE` với trọng số vùng `0,20 WT + 0,45 TC + 0,35 ET`.
- **Tối ưu & suy luận:** `AdamW` phân tầng (`1e-4 / 3e-4`), Warmup 3 ep + CosineAnnealingLR (60 ep), tăng cường không gian + cường độ chỉ trên 4 MRI (giữ 100% TDA), tích hợp `8× Dihedral TTA`.
- **Tiến độ `history.json`:** **Hoàn tất 60/60 epoch**.

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive: [outputs/resnet34_film_v2](https://drive.google.com/drive/folders/1ctsobiA9fv4LrGYPnU0LU4ygRZbPWTk5)
- Checkpoints mới nhất: [`best_tc_et.pt` (85,8 MB)](https://drive.google.com/file/d/1Csh2NbBuMeY9dyLAlxCivXQDyUegIwQO/view) · [`best_et_global.pt` (85,8 MB)](https://drive.google.com/file/d/12XhEDzglQNZJ9wP2cc0y0WHdXkpOzFCk/view) · [`best_et_case.pt` (85,8 MB)](https://drive.google.com/file/d/1JHGVZ42OPPxxzyfJRlATuxq-c3LhWoYw/view) · [`last.pt` (257 MB)](https://drive.google.com/file/d/1ALDNXTHMsMiHURqyHR0n5UNdDrOW2GuZ/view)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Global Ep 9) | 90.27% | 84.39% | 82.19% | 84.08% | 91.56% / 86.48% / 85.13% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Case Ep 10) | 90.06% | 85.77% | 82.14% | 84.03% | 91.39% / 87.70% / 85.21% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best TC+ET Ep 11) | 89.65% | 86.19% | 79.02% | 83.67% | 91.35% / 87.85% / 84.89% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best TC+ET Ep 12) | 90.56% | 86.56% | 79.32% | 83.99% | 91.87% / 87.77% / 85.23% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Global Ep 14) | 90.12% | 85.47% | 79.47% | 84.14% | 91.44% / 88.23% / 85.61% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best TC+ET Ep 21) | 90.88% | 86.18% | 82.97% | 84.91% | 91.72% / 87.50% / 85.42% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Best ET Global Ep 23) | 90.56% | 86.75% | 82.36% | 84.26% | 91.66% / 88.88% / 85.43% |
| 04 — Dual-Branch TDA-FiLM V2 (4 MRI, Latest Ep 44) | 90.93% | 85.60% | 82.42% | 84.33% | 92.02% / 88.09% / 85.60% |
