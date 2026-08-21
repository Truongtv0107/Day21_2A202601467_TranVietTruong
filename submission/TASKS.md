# Nhiệm vụ Lab 21 — Trần Việt Trường (2A202601467)

- [x] NB1: dữ liệu, template, assistant-only mask và token statistics.
- [x] NB2: đóng băng eval; đo hai baseline trước train.
- [x] NB3: train LoRA đúng trên Tesla T4, 30 optimizer step.
- [x] NB4: chạy `attn_only`, `wrong_lr`, `qlora` cùng số step.
- [x] NB5: target, regression, format, latency, verdict và autopsy.
- [x] Phân tích định tính và hoàn thiện báo cáo bằng số liệu thật.
- [x] Kiểm tra tên và mã học viên đúng yêu cầu.

Kết quả: target LoRA 0.970, format 1.000; verdict FAIL vì regression giảm 0.080. Hướng tiếp theo: thêm 1–5% replay data rồi đánh giá lại.
