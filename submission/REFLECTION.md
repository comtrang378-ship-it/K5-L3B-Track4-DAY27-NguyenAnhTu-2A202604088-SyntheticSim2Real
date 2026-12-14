# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng: Codex (OpenAI).
- Mục đích: rà soát pipeline `build_v2_recipe`, đối chiếu kết quả evaluator với các tệp JSON, gợi ý cách chọn tỷ lệ trộn có guard F1 ban ngày, và hỗ trợ biên tập báo cáo. Tôi đã xem lại thay đổi và tự chạy evaluator để kiểm tra.

## 2. Kiểm chứng độc lập

Tôi chạy `python evaluate.py` sau khi cập nhật `build_v2_recipe`. Kết quả công khai là **70.0/70.0**; mục `R5.open_challenge_release` đạt **15.0/15.0** trên preview P1/P2. Các số chi tiết là P1: NR_F1=0.94, DC_F1=0.95 (baseline 0.98), ECE=0.047; P2: NR_F1=0.97, DC_F1=0.96 (baseline 0.98), ECE=0.043. Tôi cũng đối chiếu CP5: guard 4 điểm phần trăm cho F1 ban ngày chỉ cho phép α={0.0, 0.1, 0.2}; α=0.3 bị loại. Điều này cho thấy mặc định α=0.30 và guard FPR rộng hơn trong thử thách ban đầu chưa bảo vệ đủ hiệu năng ban ngày.

Kết quả preview không thay thế kiểm thử Release Pack E1–E5 hoặc bộ test ẩn. Khi có gói phát hành, cần chạy lại `python evaluate.py --pack <đường-dẫn-gói>`.
