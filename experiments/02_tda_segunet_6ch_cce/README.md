# 02 — TDA-SegUNet gốc (6 kênh ghép sớm, CCE thuần)

- **Kiến trúc:** U-Net 2D 9 khối (`1.943.060` tham số), đầu vào 6 kênh (`FLAIR, T1ce` + 4 PI ghép sớm theo bài báo [1]).
- **Huấn luyện:** 50 epoch, `batch_size = 2`, Adam `lr = 1e-4`, hàm mất mát `CCE` thuần.
- **Notebook:** `TDA_CCE_LOSS.ipynb` *(đã gỡ sạch Google Service Account key)*.

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive chung U-Net: [outputs/U-Net](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| TDA-SegUNet UNet gốc (6 kênh, CCE thuần, Best Ep 49 / 50 Ep) | 90.33% | 86.49% | 78.33% | 82.94% | 91.70% / 88.08% / 83.84% |
