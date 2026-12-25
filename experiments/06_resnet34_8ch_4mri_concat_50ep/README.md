# 06 — ResNet-34 8 kênh (4 MRI + 4 PI ghép sớm, 50 epoch)

- **Kiến trúc:** Encoder ResNet-34 Pretrained (`22.217.844` tham số), mở rộng đầu vào lên đủ **4 chuỗi MRI** (`FLAIR, T1ce, T1, T2`) ghép sớm cùng 4 PI.
- **Tăng cường:** Xoay/lật chỉ trên 4 kênh MRI + nhãn, giữ nguyên 100% 4 kênh PI.

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive: [outputs/resnet34_4mri](https://drive.google.com/drive/folders/1Rn3gozfbZDi7WzpBs5k1xtX_8fxxbZla)
- Checkpoints: [`best_et_global.pt` (84,9 MB)](https://drive.google.com/file/d/1bkXSDc-NWMSvN7pBZYBlg9SnrkQxqnaO/view) · [`best_et_case.pt` (84,9 MB)](https://drive.google.com/file/d/1U_E8RG4q-TwS6E0kkmsap1bwsPf8Lcb1/view)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| TDA-SegUNet + ResNet34 8ch 4-MRI (50 Ep, Best ET Global) Ep 32 | 90.25% | 85.57% | 79.13% | 83.78% | 91.49% / 86.14% / 84.54% |
| TDA-SegUNet + ResNet34 8ch 4-MRI (50 Ep, Best ET Case) Ep 50 | 90.43% | 85.95% | 79.53% | 84.21% | 91.83% / 87.67% / 85.05% |
