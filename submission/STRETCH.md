# Kết quả phần mở rộng · Lab Day 27

Đã triển khai hai bài Stretch theo `docs/STRETCH.md`. Các lệnh chạy:

```powershell
python stretch/tune_trust.py
python stretch/hard_mining.py
```

Kết quả máy đọc được lưu tại `results/stretch_st1.json` và `results/stretch_st2.json`.

## ST1 · Hiệu chỉnh Label Trust

Script quét **392 tổ hợp** ngưỡng (14 mức IoU × 14 mức verifier score × 2 giới hạn ghost) trên 60 mẫu audit. Chọn tổ hợp giữ nhiều mẫu audit nhất với `clean_precision_kept >= 0.98`; tie-break theo precision rồi ngưỡng chặt hơn.

- Ngưỡng chọn: `min_iou=0.75`, `min_score=0.70`, `max_ghosts=0`.
- Tập audit giữ 38/60 mẫu, precision sạch **1.000**.
- Áp lên toàn pool: mặc định giữ 445/640 mẫu, ngưỡng tuned giữ 440/640; sau khử trùng/rò rỉ lần lượt còn 327 và 322.
- So sánh CP5 ở cùng `alpha=0.20` và cùng Targeted DR: Recall `night_rain` **0.9167 → 0.9167**, thay đổi **0.0000**; day-clear F1 cũng giữ **0.9370**.

Ngưỡng tuned đạt mục tiêu audit nhưng chưa tạo khác biệt đo được ở Recall đêm mưa trên validation trong cấu hình này. Audit chỉ có 60 ví dụ nên ngưỡng cần được xác nhận thêm trên tập kiểm tay lớn hơn.

## ST2 · Hard-example mining với ngân sách 50%

Sau Label Trust mặc định và khử leakage/near-duplicates, pool có 327 mẫu. Huấn luyện `det-v1` chỉ trên real train; lấy 163 mẫu có `|p-0.5|` nhỏ nhất cho hard mining. Baseline ngẫu nhiên cũng lấy 163 mẫu không lặp, seed 42. Cả hai so sánh dùng cùng Targeted DR simulator pool, cùng tổng trọng số huấn luyện và cùng lưới α.

| Phương pháp | Mean `|p-0.5|` đã chọn | α được chọn | NR Recall tại α* | Day-clear F1 tại α* |
|---|---:|---:|---:|---:|
| Ngẫu nhiên 50% | 0.2911 | 0.20 | 0.9167 | 0.9370 |
| Hard mining 50% | 0.1526 | 0.20 | 0.9167 | 0.9370 |

Hai đường cong gần nhau: tại α=0.30, hard mining đạt day-clear F1 **0.9315** so với **0.9290** của random, còn NR Recall đều **0.9333**; guard day-clear loại α≥0.30 cho cả hai. Trên bộ dữ liệu này, mining chọn đúng các mẫu gần biên hơn nhưng chưa cải thiện Recall hoặc tỷ lệ trộn được chọn. Đây là kết quả validation của một seed; nên lặp nhiều seed và kiểm tra tập ẩn trước khi kết luận hard mining tốt hơn.
