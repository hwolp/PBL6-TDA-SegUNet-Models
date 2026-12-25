# 04 — TDA-SegUNet + ResNet-34 (6 kênh, Batch=2, 60 epoch)

- **Kiến trúc:** Encoder ResNet-34 (`22.216.692` tham số), đầu vào 6 kênh ghép sớm (`2 MRI + 4 PI`).
- **Huấn luyện:** 60 epoch, `batch_size = 2`, lưu song song `best_et_global.pt` (Ep 53) và `best_et_case.pt` (Ep 44).

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive ResNet-34: [outputs/resnet34_6ch](https://drive.google.com/drive/folders/1wrLws23-I2tCt7QhhnhpcZrfJ1EyycQQ)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| TDA-SegUNet + ResNet34 (Bat=2, 60 Ep, Best ET Case Ep 44) | 90.10% | 86.86% | 83.11% | 85.05% | 91.54% / 87.73% / 85.05% |
| TDA-SegUNet + ResNet34 (Bat=2, 60 Ep, Best ET Global Ep 53) | 90.84% | 88.15% | 79.53% | 84.21% | 91.84% / 89.02% / 84.48% |
