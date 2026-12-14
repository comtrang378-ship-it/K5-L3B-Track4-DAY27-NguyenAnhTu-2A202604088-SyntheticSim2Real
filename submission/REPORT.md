# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604088
- **Họ và tên:** Nguyễn Anh Tú
- **Lớp:** L3

## 1. Dự đoán

Bảng dưới ghi các dự đoán định hướng để đối chiếu với kết quả thí nghiệm. Hồ sơ không lưu bản dự đoán CP0 có dấu thời gian riêng, vì vậy không xem đây là bằng chứng rằng các câu trả lời đã được ghi trước lần chạy pipeline.

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Chia ngẫu nhiên theo khung thay vì theo cảnh sẽ làm Recall đêm mưa đổi thế nào? | Recall đo được sẽ có vẻ cao hơn do khung cùng cảnh lọt vào cả train và validation; cách chia này không phản ánh khả năng tổng quát sang cảnh mới. |
| 2 | Trộn `gen_pool` chưa kiểm chứng nhãn sẽ ảnh hưởng các nhóm ra sao? | Nhiễu nhãn làm giảm chất lượng chung; nhóm đêm mưa có thể không tăng đáng tin cậy, còn F1/Recall ban ngày có nguy cơ giảm mạnh. |
| 3 | Oversample 24 khung đêm mưa 15 lần có bằng 360 mẫu độc lập không? | Không. Các bản sao không bổ sung đa dạng thông tin; ESS thấp hơn số lượt danh nghĩa. |
| 4 | Nhiễu rộng hay Targeted DR khớp log đêm mưa sẽ tốt hơn? | Targeted DR được kỳ vọng tốt hơn vì mô phỏng có mục tiêu khoảng cách miền quan sát từ log thật. |
| 5 | Chỉ số nào báo quên nhóm cũ khi α lên 85%? | F1/Recall `day_clear` trên validation thật; sự giảm của nhóm ban ngày cảnh báo mô hình thiên lệch về dữ liệu tổng hợp/ca hiếm. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Chia đúng theo cảnh (`honest_split`): Recall `day_clear` = **0.988889**, `night_rain` = **0.600000**, macro Recall = **0.880556**.
- Chia sai theo khung (`leaky_split`): Recall `night_rain` = **0.863636**, optimism gap = **0.263636**.
- Điểm tổng gộp các lát cắt phổ biến có thể che khuất lỗi ở đêm mưa. Chia theo khung còn để cảnh tương tự xuất hiện ở cả train và validation, khiến số đo lạc quan hơn; đánh giá theo `scene_id` cho thấy rõ khoảng cách giữa ban ngày và đêm mưa.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét |
|---|---:|---|
| `gen_pool` ban đầu | 640 | Bắt đầu với 640 mẫu sinh. |
| Lọc Label Trust | Còn 445; loại 195 (65 thiếu vật, 65 hộp IoU thấp, 65 vật ma) | Precision sạch trên tập kiểm tay = **1.00**; dirty rejection recall = **1.00**. |
| Khử rò rỉ và gần trùng | Còn 327; loại 25 rò rỉ validation và 93 mẫu trùng | Tổng loại ở bước này là 118. |
| Chọn mẫu theo ngân sách thông tin | Còn 140 | Chọn mẫu bất định cao, có cân bằng lớp. |
| Oversample ×15 | 852 lượt danh nghĩa; ESS = **215.27** | 24 mẫu gốc lặp lại không tương đương 360 mẫu mới độc lập; ESS giảm đáng kể so với số lượt danh nghĩa. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ phần tử rớt tín hiệu ước lượng `dropout_p` = **0.170759**; khoảng cách chuẩn L2 `mean_l2_gap` = **9.670465**.
- Trên validation thật, `real_only`: NR Recall **0.60**, day-clear F1 **0.972678**; `raw_sim`: **0.70**, **0.564706**; `wide_dr`: **0.70**, **0.956044**; `targeted_dr`: **0.933333**, **0.931507**. Targeted DR cải thiện rõ Recall đêm mưa, trong khi raw sim gây sụt mạnh chỉ số ban ngày.

## 5. Tỷ lệ trộn, hiệu chuẩn và bàn giao `det-v2` (CP5)

- Tỷ lệ được chọn bởi sweep CP5 là **α*=0.20**. Với `max_day_drop=0.04`, α=0.3, 0.45, 0.65 và 0.85 bị loại; các tỷ lệ đủ điều kiện là 0.0, 0.1, 0.2.
- Ngưỡng hiệu chuẩn CP5 là **0.65**; FPR `day_clear` = **0.038889**; ECE tại α được chọn = **0.039162**.
- So sánh trên cùng ngân sách validation:
  - `v1` (α=0): NR Recall **0.60**, day-clear F1 **0.972678**.
  - Trộn dữ liệu sinh thô α=0.30: NR Recall **0.65**, day-clear F1 **0.722372**.
  - `det-v2` đã lọc và dùng Targeted DR tại α*=0.20: NR Recall **0.916667**, day-clear F1 **0.936986**.
- Đường `corrupted_synth_test_recall` không phải thước đo phát hành phù hợp vì tập đó có ảnh tổng hợp bị hỏng, không đại diện phân phối dữ liệu thật vận hành. Tối ưu trên đó có thể khuyến khích mô hình khớp lỗi của dữ liệu tổng hợp thay vì cải thiện trên ảnh thật.
- Bốn lỗi kỹ thuật đã sửa: **B1** tính optimism gap sai dấu/chiều khiến chẩn đoán mức lạc quan không đúng; **B2** diện tích hộp suy biến có thể thành số dương do hai chiều âm nhân nhau; **B3** thống kê gộp toàn ma trận thay vì theo từng kênh làm sai phép biến đổi DR; **B4** cộng sai số hiệu chuẩn mỗi bin không theo trọng số `n_b/N`, làm ECE sai. Kết quả kiểm tra lần lượt khớp gap (+0.320, -0.050), diện tích [80, 0, 0], mean theo kênh [2, 20, -4], và ECE 0.2300.

Thử thách mở `build_v2_recipe` được cải thiện bằng cách quét α trên validation thật, chọn phương án tăng NR F1 trong guard F1 ban ngày 2.5 điểm phần trăm so với baseline, rồi hiệu chuẩn ngưỡng với giới hạn FPR ban ngày 0.04. Evaluator công khai đạt **15/15** (P1: NR_F1 0.94, DC_F1 0.95 so với baseline 0.98, ECE 0.047; P2: NR_F1 0.97, DC_F1 0.96 so với baseline 0.98, ECE 0.043). Đây là kết quả preview P1/P2; chưa có kết quả Release Pack E1–E5.

## 6. Đối chiếu dự đoán và bước tiếp theo (Day 28 · Buổi 13)

- Kết quả phù hợp với các dự đoán định hướng: chia theo khung thổi phồng Recall đêm mưa 0.263636; oversampling có ESS thấp hơn nhiều số lượt danh nghĩa; raw sim làm day-clear F1 giảm; Targeted DR cải thiện NR Recall. α=0.85 làm day-clear F1 giảm từ 0.972678 xuống 0.822581, xác nhận cần theo dõi chỉ số ban ngày để phát hiện quên nhóm cũ.
- Trước khi phát hành `det-v2`, đề xuất chạy Release Pack E1–E5 và bộ test ẩn, sau đó kiểm thử phát lại log theo từng cảnh/điều kiện thời tiết, đo precision/recall và calibration theo lát cắt, đồng thời đặt ngưỡng rollback nếu F1 ban ngày hoặc ECE vượt guard. Ứng viên hiện tại là bàn giao để kiểm thử vòng kín, chưa phải phê duyệt phát hành.
