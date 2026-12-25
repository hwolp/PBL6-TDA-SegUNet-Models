# Google Drive Links — Checkpoints (`.pt`) & Dataset (BraTS 2020)

Do giới hạn dung lượng tệp lớn của GitHub (`>100 MB`), toàn bộ trọng số mô hình (`.pt`) và bộ dữ liệu tiền xử lý (`prepared_brats2d_70slices.rar`) được lưu trữ trên Google Drive và dẫn liên kết trực tiếp tại đây.

## 1. Dữ liệu đã tiền xử lý (BraTS 2020 — 2D + TDA Cache)

| Tệp / Thư mục | Dung lượng | Mô tả | Liên kết Google Drive |
|---|---:|---|---|
| **Thư mục dữ liệu gốc PBL6** | — | Chứa dataset nén và thư mục `Demo2` | [Mở thư mục Drive](https://drive.google.com/drive/folders/1t0E02fyFtCtZrnynbKq9oyY_QLaRJ4tL) |
| `prepared_brats2d_70slices.rar` | ~1,97 GB | 368 ca BraTS2020 (chia 258/74/36, tối đa 70 lát có u/ca, 4 kênh MRI `128×128` + cache 4 kênh PI) | [Tải tệp RAR](https://drive.google.com/file/d/1zyZQedPW2q3BijIM_wqGXp9AmlvLo874/view) |

## 2. Trọng số các phiên bản mô hình (`.pt`)

| Thư mục trong repo | Phiên bản mô hình | Thư mục Drive | Checkpoints chính |
|---|---|---|---|
| [`experiments/01–03`](experiments/03_tda_segunet_6ch_cce_dice/) | **U-Net 2D / TDA-SegUNet gốc** (`1,94M` params) | [outputs/U-Net](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW) | [`best.pt` (22,3 MB)](https://drive.google.com/file/d/1mkGnpvxaEaKcGIe7d6NYEiVuC8qRFMxw/view) · [`history.json`](https://drive.google.com/file/d/1aaK0mIh8VMlLfEMvDfydt6uk_5GPoL5K/view) |
| [`experiments/05`](experiments/05_resnet34_6ch_fix_tda_50ep/) | **ResNet-34 6ch Fix-TDA** (`22,22M` params) | [outputs/resnet34_6ch](https://drive.google.com/drive/folders/1wrLws23-I2tCt7QhhnhpcZrfJ1EyycQQ) | [`best_et_global.pt` (84,9 MB)](https://drive.google.com/file/d/1j5-ec3EBUvSyPg35KPxJteYPTSNvNauM/view) · [`best_et_case.pt` (84,9 MB)](https://drive.google.com/file/d/1SCyglXK112tP5f88XFzZnms6dwmjUZ3P/view) |
| [`experiments/06`](experiments/06_resnet34_8ch_4mri_concat_50ep/) | **ResNet-34 8ch 4-MRI Concat** (`22,22M` params) | [outputs/resnet34_4mri](https://drive.google.com/drive/folders/1Rn3gozfbZDi7WzpBs5k1xtX_8fxxbZla) | [`best_et_global.pt` (84,9 MB)](https://drive.google.com/file/d/1bkXSDc-NWMSvN7pBZYBlg9SnrkQxqnaO/view) · [`best_et_case.pt` (84,9 MB)](https://drive.google.com/file/d/1U_E8RG4q-TwS6E0kkmsap1bwsPf8Lcb1/view) |
| [`experiments/07`](experiments/07_dual_branch_resnet34_4mri_film_v2/) ⭐ | **Dual-Branch ResNet-34 + CoordConv TDA-FiLM (4 MRI, V2)** (`22,44M` params) | [outputs/resnet34_film_v2](https://drive.google.com/drive/folders/1ctsobiA9fv4LrGYPnU0LU4ygRZbPWTk5) | [`best_tc_et.pt` (85,8 MB)](https://drive.google.com/file/d/1Csh2NbBuMeY9dyLAlxCivXQDyUegIwQO/view) · [`best_et_global.pt` (85,8 MB)](https://drive.google.com/file/d/12XhEDzglQNZJ9wP2cc0y0WHdXkpOzFCk/view) · [`best_et_case.pt` (85,8 MB)](https://drive.google.com/file/d/1JHGVZ42OPPxxzyfJRlATuxq-c3LhWoYw/view) · [`last.pt` (257 MB)](https://drive.google.com/file/d/1ALDNXTHMsMiHURqyHR0n5UNdDrOW2GuZ/view) |

> **Lưu ý về dung lượng `last.pt` (~257 MB) so với `best_*.pt` (~85,8 MB):** các tệp `best_*.pt` chỉ lưu `model.state_dict()` phục vụ suy luận/đánh giá, còn `last.pt` lưu thêm 2 bộ trạng thái moment của AdamW (`exp_avg`, `exp_avg_sq`) để resume huấn luyện trên Kaggle.
