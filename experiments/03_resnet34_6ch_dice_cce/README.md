# 03 — ResNet-34 6 kênh (Dice + CCE)

- **Kiến trúc:** U-Net nâng cấp Encoder ResNet-34 Pretrained (`22.216.692` tham số), đầu vào **6 kênh ghép sớm** (`FLAIR, T1ce` + 4 PI).
- **Huấn luyện:** 60 epoch, `batch_size = 2`, hàm mất mát `Dice + CCE` (`0,5 CCE + 0,5 Soft Dice`), lưu song song `best_et_global.pt` (Ep 53) và `best_et_case.pt` (Ep 44).
- **Notebook:** `TDA_SegUNet_ResNet34_ET.ipynb` *(kiến trúc ResNet-34 6 kênh ghép sớm, không chứa khóa bí mật)*.

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive ResNet-34 6ch: [outputs/resnet34_6ch](https://drive.google.com/drive/folders/1wrLws23-I2tCt7QhhnhpcZrfJ1EyycQQ)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| 03 — ResNet-34 6ch (Dice+CCE, Best ET Case Ep 44) | 90.10% | 86.86% | 83.11% | 85.05% | 91.54% / 87.73% / 85.05% |
| 03 — ResNet-34 6ch (Dice+CCE, Best ET Global Ep 53) | 90.84% | 88.15% | 79.53% | 84.21% | 91.84% / 89.02% / 84.48% |
