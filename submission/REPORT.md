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
Phép đo CP3 và CP4 chạy trên 20 dev task đầu tiên mỗi contract (`--limit 20`, 60 episodes/run với `k = 3`, một seed train `21` và temperature `0.7`) để phù hợp thời lượng GPU Colab T4, nên phương sai ước lượng lớn hơn so với chạy đủ toàn bộ 60 dev task (mỗi task tương ứng 0.05 điểm `pass^3`). Ngoài ra, CP4 mặc định mới đánh giá hai mức `f16` và `Q4_K_M` (chưa đo `Q8_0`), và adapter chỉ mới train trên dữ liệu tổng hợp LogiX-VN với 1 cấu hình chính nên chưa kiểm chứng khả năng tổng quát sang schema/tool ngoài bộ LogiX.

## Bonus · Thí nghiệm mở rộng (cùng 20 dev task/contract, k = 3)

### B1 · Train cả hai contract (`--contracts tool sql`) (+5)
Train chung `tool` + `sql` (`r=16`, `α=32`, `all-linear`, `lr=2e-4`, `1 epoch`, `1,407` rows, `3.8%` tokens supervised, `10,092,544` tham số trainable, `849.5s` / `14.2 phút`, loss `0.8044 → 0.0009`):

| Cấu hình | Contract / Mode | pass^3 | pass^1 | format | tokens / solved | File kết quả |
|---|---|---|---|---|---|---|
| Base (`few` tốt nhất) | `tool` / `few` | 0.35 | 0.3833 | 1.00 | 10407 | `base-tool-few.json` |
| Adapted (`tool` only) | `tool` / `zero` | 0.95 | 0.9667 | 1.00 | 3024 | `adapted-tool-zero.json` |
| Adapted (`tool + sql`) | `tool` / `zero` | **1.00** | **1.00** | 1.00 | 3052 | `bonus-both-tool-zero.json` |
| Base (`sql` baseline) | `sql` / `few` | 0.15 | 0.2667 | 0.6333 | 1894 | `base-sql-few.json` |
| Adapted (`tool` only) | `sql` / `few` | 0.10 | 0.25 | 0.75 | 2035 | `adapted-sql-few.json` |
| Adapted (`tool + sql`) | `sql` / `zero` | **1.00** | **1.00** | 1.00 | **289** | `bonus-both-sql-zero.json` |
| Adapted (`tool + sql`) | `sql` / `few` | 0.80 | 0.8667 | 1.00 | 586 | `bonus-both-sql-few.json` |

- **Kết quả:** Train cả hai contract không chỉ xoá sạch suy giảm trên `sql` mà còn đẩy cả `tool/zero` và `sql/zero` lên `pass^3 = 1.00` (20/20 task, 0 lỗi). Riêng `sql/few` đạt `0.80` thấp hơn `sql/zero` (`1.00`) vì model được train ở mode `zero`, nên nhồi thêm 4 ví dụ vào prompt dễ làm nhiễu điều kiện lọc SQL (`kết quả lệch`).
- **Đo regression bằng gì khi đã train cả hai contract?** Vì không còn contract nào chưa train trong LogiX, ta phải đo regression bằng **năng lực held-out bên ngoài bộ LogiX**: (1) hội thoại / QA tiếng Việt tổng quát để bắt *format overfitting* (ví dụ model tự chèn `<tool_call>` hoặc ```` ```sql ```` khi được hỏi câu bình thường), (2) benchmark suy luận/toán/code tổng quát để phát hiện *catastrophic forgetting*, và (3) tập tool/schema mới ngoài bộ LogiX hoặc tình huống từ chối an toàn.

### B2 · `--target q_proj,v_proj` vs `all-linear` ở số tham số tương đương (+3)
So sánh trên contract `tool` (`1,040` rows, `lr=2e-4`, `1 epoch`, giữ nguyên `α/r = 2.0`):

| Target modules | r / α | Trainable params | Thời gian train | `tool/zero` pass^3 (pass^1) | `tool/zero` tok/solved | `sql/few` pass^3 (pass^1, fmt) |
|---|---|---|---|---|---|---|
| `all-linear` (chính) | 16 / 32 | 10,092,544 (1.67%) | 11.4 phút (`684.8s`) | 0.95 (0.9667) | 3024 | 0.10 (0.25, 0.75) |
| `q_proj,v_proj` | 70 / 140 | 10,035,200 (1.66%) | 9.1 phút (`548.5s`) | 0.95 (**0.9833**) | 3076 | **0.30** (**0.3833**, **1.00**) |

- **Liên hệ *"LoRA Without Regret"*:** Bài viết gốc chỉ ra LoRA chỉ trên attention thường yếu hơn `all-linear` (attention + MLP) ở cùng ngân sách tham số trên các tác vụ tổng quát vì tầng MLP giữ phần lớn tri thức/năng lực biểu diễn. Tuy nhiên, trên tập LogiX `tool` nhỏ (`1,040` rows) này, `q_proj,v_proj` (`r=70`, bằng 99.4% số tham số của `all-linear`) đạt `pass^3` ngang bằng (`0.95`, `pass^1` nhỉnh hơn `0.9833` vs `0.9667`), train nhanh hơn (`9.1` vs `11.4` phút) và **giữ kỹ năng SQL tốt hơn hẳn** (`0.30` vs `0.10`, thậm chí cao hơn base `0.15` với `format = 1.00`). Việc không động vào các tầng MLP giúp tránh làm xáo trộn tri thức SQL sẵn có khi dữ liệu train chỉ tập trung vào một contract hẹp.

### B3 · Export GGUF với `--no-template-kwargs` (+2)
Chạy lại `steps/4_export.py --adapter adapters/n21-lora --limit 20 --quants Q4_K_M --no-template-kwargs` (không gửi `enable_thinking=false` tới `llama-server`):

| File / Chế độ | `enable_thinking=false` | pass^3 | pass^1 | format | tokens / solved | `avg completion_tokens` |
|---|---|---|---|---|---|---|
| `n21-f16.gguf` (CP4 chuẩn) | Có (`true`) | 0.95 | 0.95 | 1.00 | 3010 | 88.0 |
| `n21-f16.gguf` (`--no-template-kwargs`) | Không (`false`) | **0.30** | 0.3833 | 0.8737 | 4494 | 219.5 |
| `n21-Q4_K_M.gguf` (CP4 chuẩn) | Có (`true`) | 0.95 | 0.95 | 1.00 | 3010 | 88.1 |
| `n21-Q4_K_M.gguf` (`--no-template-kwargs`) | Không (`false`) | **0.25** | 0.3833 | 0.86 | 4703 | 225.9 |

- **Giải thích:** Khi bỏ `enable_thinking=false`, chat template của Qwen3 lưu trong GGUF mặc định bật chế độ suy nghĩ (`<think>…</think>`), làm lệch hoàn toàn prefix so với lúc train (`<think>\n\n</think>\n\n` ở CP1). Do `ServerBackend` giới hạn `max_tokens = 160` mỗi lượt, model đốt sạch token vào phần suy nghĩ trước khi kịp gọi tool hay xuất câu trả lời (`avg completion_tokens` tăng ~2.5× lên `219.5`/`225.9`, gây **34/60 lượt** ở `f16` và **29/60 lượt** ở `Q4_K_M` lỗi `'không có câu trả lời cuối'`), khiến `pass^3` tụt mạnh từ `0.95` xuống `0.30` / `0.25`.
