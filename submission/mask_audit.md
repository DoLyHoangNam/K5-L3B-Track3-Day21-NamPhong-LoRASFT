# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở chế độ `decision`, chỉ có đúng 37 / 1,194 token (3.1%) mang loss, tương ứng với duy nhất quyết định gọi tool cuối cùng `<tool_call>…</tool_call><|im_end|>`; toàn bộ system prompt, câu hỏi người dùng, lịch sử các lượt gọi tool trước đó, thẻ `<tool_response>` và phần `<think>\n\n</think>` đều bị mask (`-100`). Tool result tuyệt đối không được tính loss vì đó là kết quả trả về từ môi trường (cơ sở dữ liệu SQLite) chứ không phải lời nói của model; tính loss lên phần này sẽ dạy model tự bịa observation thay vì đọc dữ liệu thật. Nếu dùng chế độ `everything`, cả 1,194 / 1,194 token (100%, bao gồm system prompt và mọi `<tool_response>`) đều chịu gradient, vừa làm loãng tín hiệu học cho quyết định gọi tool thực sự, vừa khiến model dễ học thuộc ngữ cảnh và sinh ra giả mạo tool output. Ngoài ra, nếu render cả trajectory cùng lúc thì chỉ có 1/4 lượt khớp prefix với prompt inference do Qwen3 chỉ chèn `<think>\n\n</think>` ở lượt cuối, nên tách mỗi quyết định thành một dòng riêng giúp đảm bảo prompt lúc đánh giá luôn là prefix chính xác của văn bản lúc train (`True`).
