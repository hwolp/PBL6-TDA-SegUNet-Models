# 05 — ResNet-34 6 kênh (Fix Augmentation bảo toàn TDA, 50 epoch)

- **Kiến trúc:** Encoder ResNet-34 Pretrained (`22.216.692` tham số), đầu vào 6 kênh ghép sớm (`FLAIR, T1ce + 4 PI`).
- **Cải tiến:** Sửa lỗi tăng cường dữ liệu — chỉ xoay/lật kênh MRI & nhãn, giữ nguyên 100% 4 kênh PI.

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive: [outputs/resnet34_6ch](https://drive.google.com/drive/folders/1wrLws23-I2tCt7QhhnhpcZrfJ1EyycQQ)
- Checkpoints: [`best_et_global.pt` (84,9 MB)](https://drive.google.com/file/d/1j5-ec3EBUvSyPg35KPxJteYPTSNvNauM/view) · [`best_et_case.pt` (84,9 MB)](https://drive.google.com/file/d/1SCyglXK112tP5f88XFzZnms6dwmjUZ3P/view)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| ResNet-34 6ch Fix-TDA (50 Ep, Best ET Case) Ep 45 | 90.80% | 85.91% | 79.03% | 83.68% | 91.66% / 87.89% / 85.72% |
| ResNet-34 6ch Fix-TDA (50 Ep, Best ET Global) Ep 49 | 89.83% | 86.60% | 79.67% | 84.36% | 91.51% / 87.78% / 85.49% |
