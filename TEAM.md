# LAB 21 · Nhóm

Tên nhóm: NamPhong · Lớp: L3B · Repo: K5-L3B-Track3-Day21-NamPhong-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Đỗ Lý Hoàng Nam (trưởng nhóm) | [điền MSSV] | CP3 (So sánh + Regression), CP4 (Export GGUF), tổng hợp & kiểm tra nộp bài | [có / chưa] |
| 2 | Hoàng Thế Phong | 2A202603832 | CP1 (Mask audit), CP2 (Lọc dữ liệu + Train LoRA), lưu & chia sẻ adapter | [có / chưa] |

# Cá nhân

Mỗi thành viên có một mục, đặt tên theo mẫu `## HoVaTen-MSSV` (không dấu).

## DoLyHoangNam-[điền MSSV]

- Checkpoint đã làm: CP3, CP4
- Đã làm gì: [Nam cập nhật 2–3 câu sau khi hoàn thành CP3, CP4 và tổng hợp báo cáo]
- Đóng góp: 50%

## HoangThePhong-2A202603832

- Checkpoint đã làm: CP1, CP2
- Đã làm gì: Chạy kiểm thử môi trường (`pytest`), thực hiện CP1 (`steps/1_mask_audit.py` ở cả mode `decision` và `everything`) và viết phân tích cơ chế mask vào `submission/mask_audit.md`. Thực hiện CP2 trên Colab T4 (`--smoke` và train full LoRA `r=16, α=32, all-linear, lr=2e-4, 1 epoch` cho `Qwen/Qwen3-0.6B` trên 1,040 dòng contract `tool`), lưu adapter `adapters/n21-lora` lên Google Drive bàn giao cho nhóm và hoàn thiện mục §1–§2 của `submission/REPORT.md`.
- Đóng góp: 50%
