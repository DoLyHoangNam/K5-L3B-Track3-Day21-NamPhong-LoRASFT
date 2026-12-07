# LAB 21 · Báo cáo (1 trang)

Nhóm: Đỗ Lý Hoàng Nam, Hoàng Thế Phong · Máy: Colab T4 (High-RAM, fp16) · Adapter: live do nhóm train (`adapters/n21-lora`)
Đường: LogiX (mặc định) · Model: `Qwen/Qwen3-0.6B`
Repo: `K5-L3B-Track3-Day21-NamPhong-LoRASFT` · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: Adapter (`n21-lora`): https://drive.google.com/drive/folders/1uhjv7I8fGLtK-hFtEm2-CYVYPKHJcytq?usp=sharing · GGUF (`n21-f16.gguf`, `n21-Q4_K_M.gguf`): https://drive.google.com/drive/folders/19pU_Y7ikSWd0X4ih6nuClkqguSCreEfn?usp=drive_link · Công cụ AI đã dùng: Google Antigravity (hỗ trợ vận hành notebook, đọc log và kiểm tra cấu trúc bài nộp)

## 1 · Mask audit
Ở mẫu kiểm tra `A-0002` (quyết định 3/4, mode `decision`), chỉ 37 / 1,194 token (3.1%) được tính loss — đúng phần `<tool_call>…</tool_call><|im_end|>` của bước hiện tại; toàn bộ system prompt, câu hỏi người dùng, các lượt trước đó và đặc biệt là `<tool_response>` đều bị loại khỏi loss (`tool_results_supervised = False`). Lý do loại tool result là vì đó là observation từ môi trường/SQLite chứ không phải đầu ra của model; nếu tính loss lên nó (như mode `everything` với 1,194 / 1,194 token), model sẽ bị khuyến khích tự bịa kết quả tool và tín hiệu học cho quyết định thật bị loãng. Ngoài ra, việc tách mỗi quyết định thành một dòng giúp prompt lúc inference khớp hoàn toàn prefix với text lúc train (`prompt_alignment_ok = True`), thay vì chỉ khớp 1/4 lượt khi render cả trajectory.

## 2 · Train
Config: LoRA `r=16`, `α=32`, `dropout=0.05`, `target_modules=all-linear`, `lr=2e-4`, `1 epoch`, `effective_batch=8`, `max_length=1536`, `seed=21`, contract `tool` (`fp16` trên Tesla T4) · rows: 1,040 (từ pool 1,058 trajectory → lọc verdict PASS còn 782 → khử trùng 727 → tách 1,040 quyết định, 3.1% token được tính loss; tách split theo `task_id` và `assert_no_leak`) · trainable params: 10,092,544 / 606,142,464 (1.67%) · thời gian: 11.4 phút (684.8s, 130 steps; smoke run 32 rows hết 0.6 phút).
Loss giảm nhanh từ 0.6457 (step 5) xuống 0.0048 (step 130, trung bình 0.0582), cho thấy adapter khớp tốt với phân bố token trên tập train; tuy nhiên không thể dùng train loss để kết luận chất lượng vì loss thấp vẫn có thể đi kèm overfit, sai logic đa bước trên tập dev chưa thấy, hoặc làm suy giảm kỹ năng không được train (SQL) — cần kết quả đánh giá end-to-end ở bước 3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3, 20 dev tasks/contract)

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few | 0.35 | 10407 |
| adapted | zero | 0.95 | 3024 |
| regression: contract còn lại (`sql`) | base → adapted | 0.15 → 0.10 | 1894 → 2035 |

Kết luận: Fine-tune LoRA thắng áp đảo prompt mạnh nhất của base (`few-shot`) trên contract `tool`, nâng `pass^3` từ `0.35` lên `0.95` (+0.60, `pass^1` từ `0.38` lên `0.97`) đồng thời giảm hơn 3.4× chi phí token mỗi task giải được (`10407` → `3024` tokens/solved) do không cần nhồi ví dụ few-shot vào prompt và tỉ lệ thành công cao hơn nhiều. Đổi lại, trên contract không được train (`sql`, dùng chung prompt `few-shot`), `pass^3` giảm nhẹ từ `0.15` xuống `0.10` (`delta = -0.05`, tương đương 1/20 task; `pass^1` giảm rất nhẹ `0.27 → 0.25`, trong khi tỉ lệ đúng format tăng `0.63 → 0.75`), cho thấy mức suy giảm (regression) nhỏ và chấp nhận được.

## 4 · Export
| file | MB | pass^k |
|---|---|---|
| trước export (HF) | — | 0.95 |
| `n21-f16.gguf` | 1198.2 | 0.95 |
| `n21-Q4_K_M.gguf` | 396.7 | 0.95 |

Export và lượng tử hoá không làm mất điểm `pass^3` trên cùng 20 dev task (`0.95` giữ nguyên ở cả `f16` và `Q4_K_M`, chỉ giảm nhẹ `pass^1` từ `0.9667` xuống `0.95`, `format = 1.0`), trong khi dung lượng `Q4_K_M` giảm hơn 3× so với `f16` (`1198.2 MB → 396.7 MB`). Chat template đã được nhúng đầy đủ trong metadata của file GGUF (`template_in_gguf = true`, 4,168 ký tự) và `llama-server --jinja` đã nhận đúng `enable_thinking=false` (`template_kwargs_sent = true`).

## 5 · Điều chúng tôi chưa chắc
Phép đo CP3 và CP4 chạy trên 20 dev task đầu tiên mỗi contract (`--limit 20`, 60 episodes/run với `k = 3`, một seed train `21` và temperature `0.7`) để phù hợp thời lượng GPU Colab T4, nên phương sai ước lượng lớn hơn so với chạy đủ toàn bộ 60 dev task (mỗi task tương ứng 0.05 điểm `pass^3`). Ngoài ra, CP4 mới đánh giá hai mức `f16` và `Q4_K_M` (chưa đo `Q8_0` hay thử `--no-template-kwargs`), và adapter chỉ mới train trên dữ liệu tổng hợp LogiX-VN với 1 cấu hình LoRA cố định nên chưa kiểm chứng khả năng tổng quát sang schema/tool ngoài bộ LogiX.
