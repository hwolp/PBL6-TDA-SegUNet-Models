# 01 — Baseline U-Net 2D (2 kênh MRI, CCE + Soft Dice)

- **Kiến trúc:** U-Net 2D 9 khối (`1.942.484` tham số), đầu vào 2 kênh MRI (`FLAIR, T1ce`), không dùng TDA.
- **Huấn luyện:** 50 epoch, `batch_size = 16`, Adam `lr = 1e-4`, hàm mất mát `0,5 CCE + 0,5 Soft Dice`.
- **Notebook:** `CCE_DICE_LOSS.ipynb` *(đã gỡ sạch Google Service Account key)*.

## Liên kết Google Drive (Trọng số `.pt`)
- Thư mục Drive chung U-Net: [outputs/U-Net](https://drive.google.com/drive/folders/15Hx6_D-yReUuqT414aAmMl7Sos_z52mW)

## Kết quả trên tập Kiểm thử Toàn khối (36 ca × 155 lát = 5.580 lát)

| Checkpoint | WT (36 ca) | TC (36 ca) | ET (36 ca) | ET (34 ca có ET) | Micro 3D (WT / TC / ET) |
|---|---:|---:|---:|---:|---:|
| Baseline SegUNet (2 kênh MRI, CCE+Dice, Best Ep 50 / 50 Ep) | 89.57% | 85.27% | 79.35% | 84.02% | 91.10% / 87.70% / 85.03% |
