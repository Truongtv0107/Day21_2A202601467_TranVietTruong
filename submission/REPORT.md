# Lab 21 — Fine-tuning LLMs

**Họ tên:** Trần Việt Trường

**Mã học viên:** 2A202601467

**Ngày:** 21/08/2026

**Thiết bị:** Tesla T4 14.6 GB, CUDA, FP16

**Mô hình:** `unsloth/Qwen3.5-4B`

## 1. Dữ liệu, template và mask

Corpus 250 ticket CSKH được chia seed 42 thành 225 train và 25 validation. Độ dài trung bình 93.1 token, p95 = 98, p99 = 100. Pipeline giữ `max_length=1024` theo tier T4 để đồng nhất lab, dù 256 đã đủ cho dữ liệu hiện tại.

Chat template giữ khối `<think>`. Với `assistant-only`, 39/94 token (41.49%) được tính loss; câu trả lời được giám sát và câu hỏi bị mask đúng.

## 2. Baseline và fine-tune

| Run | Target | Regression | Format | Latency ms | n |
|---|---:|---:|---:|---:|---:|
| Base + naive prompt | 0.000 | 0.7578 | 0.000 | 3200.2 | 50 |
| Base + optimized prompt | 0.765 | 0.7578 | 1.000 | 1052.9 | 50 |
| LoRA fine-tune | **0.970** | 0.6778 | 1.000 | 1431.4 | 50 |

Prompt tối ưu mạnh hơn rõ rệt: target tăng 0.765, format tăng từ 0 lên 1 và latency giảm khoảng 67%. Prompt được đóng băng trước train (`optimized_prompt_sha=719e74d3b6232053`), nên phép so sánh với LoRA không bị thay đổi baseline sau khi xem kết quả.

## 3. Cấu hình huấn luyện đúng

LoRA gắn vào 12 lớp linear, rank 16, alpha 32, LR `1e-4`, assistant-only mask, 2 epoch và 30 optimizer step. Số tham số trainable là 32,464,896. Final loss 0.6263, thời gian 962.7 giây, peak VRAM 12.01 GB. Loss checkpoint giảm từ 2.163 xuống 1.383, 0.1407, 0.02866, 0.0168 và khoảng 0.025 ở cuối.

## 4. Ablation

| Run | Placement | r | Trainable | LR | Loss | Time s | VRAM GB | Target | Format |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `correct` | all-linear | 16 | 32,464,896 | 1e-4 | 0.6263 | 962.7 | 12.01 | **0.970** | 1.000 |
| `attn_only` | q,v | 283 | 32,456,704 | 1e-4 | **0.5370** | 799.4 | 12.02 | **0.970** | 1.000 |
| `wrong_lr` | all-linear | 16 | 32,464,896 | 1e-5 | 1.5704 | 931.6 | 12.01 | 0.000 | 0.000 |
| `qlora` | all-linear 4-bit | 16 | 32,464,896 | 1e-4 | 0.7058 | 997.7 | **7.09** | 0.940 | 1.000 |

### Placement và rank

`attn_only` dùng rank 283 để khớp ngân sách tham số với `correct` (lệch dưới 0.03%). Hai run hòa target 0.97 dù `attn_only` có train loss thấp hơn. Như vậy loss thấp hơn không bảo đảm target cao hơn; phải so placement trong cùng ngân sách và xếp hạng bằng metric target, không bằng rank hay loss riêng lẻ.

### Learning rate sai

`wrong_lr` chỉ giảm LR từ `1e-4` xuống `1e-5`, còn dữ liệu, rank, placement và step giữ nguyên. Loss tăng lên 1.5704, target và format cùng bằng 0. Nếu không kiểm soát LR, có thể kết luận nhầm kiến trúc hoặc dữ liệu thất bại, trong khi bước cập nhật chỉ quá nhỏ cho 30 step.

### QLoRA

QLoRA giảm VRAM từ 12.01 xuống 7.09 GB, tiết kiệm 4.92 GB (khoảng 41%). Đổi lại, thời gian tăng từ 962.7 lên 997.7 giây, loss tăng lên 0.7058 và target giảm từ 0.97 xuống 0.94. Số đo ủng hộ không dùng QLoRA khi T4 còn đủ VRAM cho 16-bit; nếu giới hạn dưới 8 GB thì mức tiết kiệm có thể đáng để chấp nhận.

## 5. Verdict

**FAIL cổng hồi quy.** Target tăng `+0.205` so với optimized prompt và format vẫn 1.0, nhưng regression giảm `-0.080`, vượt tolerance 0.020. `valid_trace_rate=0.0`. Vì vậy chưa deploy adapter. Hướng khắc phục là thêm 1–5% replay data tổng quát, train lại và chạy nguyên bộ eval đóng băng.

## 6. Định tính

| Ticket rút gọn | Dự đoán chính | Điểm | Nhận xét |
|---|---|---:|---|
| Bình giữ nhiệt, “chưa thấy tiền” | `hoan_tien`, urgency `trung_binh` | 0.75 | Đúng intent/product, sai một trường phụ. |
| Nồi chiên không dầu, “thiếu phụ kiện” | `san_pham_loi`, urgency `trung_binh` | 0.75 | Bắt đúng lỗi sản phẩm, một thuộc tính chưa khớp. |
| Áo khoác gió, “bị lỗi, khi nào tiện” | `san_pham_loi`, urgency `trung_binh` | 0.75 | Đúng intent, lỗi ở trường phụ. |
| Ốp lưng DH936478, shipper không giao đúng | `van_chuyen` | 1.00 | Đủ bốn trường. |
| Ốp lưng DH734695, hỏi giá | `hoi_thong_tin` | 1.00 | Đủ bốn trường. |
| Ốp lưng VN833689, sai màu | `san_pham_loi` | 1.00 | Đủ bốn trường. |

Các ca điểm thấp vẫn xác định đúng intent và product; lỗi tập trung ở urgency/sentiment của câu ngắn, mơ hồ. `wrong_lr` mới là thất bại hệ thống khi cả target và format bằng 0.

## 7. Kết luận

Thí nghiệm cho thấy fine-tuning chỉ có ý nghĩa khi đặt cạnh baseline prompt mạnh và eval đóng băng. Prompt engineering đã đưa target từ 0 lên 0.765, giảm latency và sửa định dạng JSON. LoRA nâng target lên 0.97 nhưng verdict vẫn FAIL vì regression giảm 0.08. Kết quả này quan trọng hơn việc train loss giảm: mô hình giỏi hơn nhiệm vụ chuyên biệt nhưng đánh đổi năng lực tổng quát quá mức. Ablation cho thấy placement/rank không thể đánh giá bằng loss riêng; `attn_only` loss tốt hơn nhưng chỉ hòa target. LR thấp hơn mười lần làm target và format sụp đổ. QLoRA tiết kiệm khoảng 41% VRAM nhưng chậm hơn và giảm 0.03 target. Nếu có thêm thời gian, tôi sẽ thêm 1–5% replay data, giữ nguyên eval seed và prompt hash, quét tỷ lệ replay để tìm điểm đạt target cao mà regression không giảm quá 0.02. Chỉ khi verdict PASS mới cân nhắc deploy.

## 8. Điều học được

1. Phải giải mã token giám sát để chứng minh mask; loss giảm không phát hiện prompt bị tính loss.
2. Baseline optimized prompt phải đóng băng trước train để so sánh công bằng.
3. Deploy phải dựa trên target, regression, format và latency; train loss chỉ là tín hiệu tối ưu hóa.

**Thời gian:** NB1 11 s; NB2 613 s; NB3 1,024 s; NB4 2,904 s; NB5 677 s; tổng 5,230 s (87.2 phút).
