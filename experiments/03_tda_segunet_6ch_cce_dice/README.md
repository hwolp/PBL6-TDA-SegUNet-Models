# 03 — TDA-SegUNet gốc (6 kênh ghép sớm, CCE + Soft Dice, 220 epoch)

- **Kiến trúc:** U-Net 2D 9 khối (`1.943.060` tham số), đầu vào 6 kênh (`FLAIR, T1ce` + 4 PI ghép sớm).
- **Huấn luyện:** 220 epoch, `batch_size = 2`, Adam `lr = 1e-4`, hàm mất mát `0,5 CCE + 0,5 Soft Dice` (checkpoint triển khai web v1 tại Epoch 136).
- **Notebook:** `TDA_CCE_DICE_LOSS_no_key.ipynb` *(bản mới đã gỡ sạch hoàn toàn Google Service Account key)*.

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive: [outputs/U-Net](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW)
- Trọng số triển khai: [`best.pt` (22,3 MB)](https://drive.google.com/file/d/1mkGnpvxaEaKcGIe7d6NYEiVuC8qRFMxw/view) · [`history.json`](https://drive.google.com/file/d/1aaK0mIh8VMlLfEMvDfydt6uk_5GPoL5K/view)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| TDA-SegUNet UNet gốc (6 kênh, CCE+Dice, Best Ep 136 / 220 Ep) | 90.59% | 86.38% | 79.10% | 83.76% | 91.82% / 87.26% / 84.72% |
