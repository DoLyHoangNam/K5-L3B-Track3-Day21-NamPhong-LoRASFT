# LAB 21 · Báo cáo (1 trang)

Nhóm: Đỗ Lý Hoàng Nam, Hoàng Thế Phong · Máy: Colab T4 (High-RAM, fp16) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX (mặc định) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-NamPhong-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: Adapter (`n21-lora`): https://drive.google.com/drive/folders/1uhjv7I8fGLtK-hFtEm2-CYVYPKHJcytq?usp=sharing · GGUF: [điền link GGUF sau CP4] · Công cụ AI đã dùng: Google Antigravity (hỗ trợ vận hành notebook, đọc log và kiểm tra cấu trúc bài nộp)

## 1 · Mask audit
Ở mẫu kiểm tra `A-0002` (quyết định 3/4, mode `decision`), chỉ 37 / 1,194 token (3.1%) được tính loss — đúng phần `<tool_call>…</tool_call><|im_end|>` của bước hiện tại; toàn bộ system prompt, câu hỏi người dùng, các lượt trước đó và đặc biệt là `<tool_response>` đều bị loại khỏi loss (`tool_results_supervised = False`). Lý do loại tool result là vì đó là observation từ môi trường/SQLite chứ không phải đầu ra của model; nếu tính loss lên nó (như mode `everything` với 1,194 / 1,194 token), model sẽ bị khuyến khích tự bịa kết quả tool và tín hiệu học cho quyết định thật bị loãng. Ngoài ra, việc tách mỗi quyết định thành một dòng giúp prompt lúc inference khớp hoàn toàn prefix với text lúc train (`prompt_alignment_ok = True`), thay vì chỉ khớp 1/4 lượt khi render cả trajectory.

## 2 · Train
Config: LoRA `r=16`, `α=32`, `dropout=0.05`, `target_modules=all-linear`, `lr=2e-4`, `1 epoch`, `effective_batch=8`, `max_length=1536`, `seed=21`, contract `tool` (`fp16` trên Tesla T4) · rows: 1,040 (từ pool 1,058 trajectory → lọc verdict PASS còn 782 → khử trùng 727 → tách 1,040 quyết định, 3.1% token được tính loss; tách split theo `task_id` và `assert_no_leak`) · trainable params: 10,092,544 / 606,142,464 (1.67%) · thời gian: 11.4 phút (684.8s, 130 steps; smoke run 32 rows hết 0.6 phút).
Loss giảm nhanh từ 0.6457 (step 5) xuống 0.0048 (step 130, trung bình 0.0582), cho thấy adapter khớp tốt với phân bố token trên tập train; tuy nhiên không thể dùng train loss để kết luận chất lượng vì loss thấp vẫn có thể đi kèm overfit, sai logic đa bước trên tập dev chưa thấy, hoặc làm suy giảm kỹ năng không được train (SQL) — cần kết quả đánh giá end-to-end ở bước 3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = [số])

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | [điền mode] | [số] | [số] |
| adapted | zero | [số] | [số] |
| regression: contract còn lại | base → adapted | [số] → [số] | |

Kết luận: [viết: train có thắng prompt mạnh nhất không, trên contract nào, đổi lại cái gì]

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | [số] |
| [điền file] | [số] | [số] |

[viết 1–2 câu: export có làm mất gì không? template có nằm trong GGUF không?]

## 5 · Điều chúng tôi chưa chắc
[viết: giới hạn của phép đo: số task, k, một seed, máy khác nhau …]
