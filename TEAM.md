# LAB 21 · Nhóm

Tên nhóm: NamPhong · Lớp: L3B · Repo: K5-L3B-Track3-Day21-NamPhong-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Đỗ Lý Hoàng Nam (trưởng nhóm) | 2A202603777 | CP3 (So sánh + Regression), CP4 (Export GGUF), tổng hợp & kiểm tra nộp bài | chưa |
| 2 | Hoàng Thế Phong | 2A202603832 | CP1 (Mask audit), CP2 (Lọc dữ liệu + Train LoRA), lưu & chia sẻ adapter | chưa |

# Cá nhân

Mỗi thành viên có một mục, đặt tên theo mẫu `## HoVaTen-MSSV` (không dấu).

## DoLyHoangNam-2A202603777

- Checkpoint đã làm: CP3, CP4
- Đã làm gì: Tiếp nhận adapter `adapters/n21-lora` từ Phong và thực hiện CP3 trên Colab T4 (`steps/3_compare.py --limit 20`) để so sánh công bằng base (`zero`/`few`) vs adapted (`zero`) trên cùng dev task IDs cùng regression check trên contract `sql`. Thực hiện CP4 (`steps/4_export.py --limit 20 --quants Q4_K_M`) để merge LoRA, chuyển đổi GGUF (`f16`, `Q4_K_M`), kiểm tra round-trip, tải file GGUF lên Google Drive, hoàn thiện §3–§5 của `submission/REPORT.md`, gộp kết quả, chạy `verify.py` và push bản nộp cuối.
- Đóng góp: 50%

## HoangThePhong-2A202603832

- Checkpoint đã làm: CP1, CP2, Bonus
- Đã làm gì: Chạy kiểm thử môi trường (`pytest`), thực hiện CP1 (`steps/1_mask_audit.py` ở cả mode `decision` và `everything`) và viết phân tích cơ chế mask vào `submission/mask_audit.md`. Thực hiện CP2 trên Colab T4 (`--smoke` và train full LoRA `r=16, α=32, all-linear, lr=2e-4, 1 epoch` cho `Qwen/Qwen3-0.6B` trên 1,040 dòng contract `tool`), lưu adapter `adapters/n21-lora` lên Google Drive bàn giao cho nhóm, hoàn thiện mục §1–§2 của `submission/REPORT.md`, và thực hiện 3 thí nghiệm Bonus (`--contracts tool sql`, `--target q_proj,v_proj` với `r=70`, `--no-template-kwargs`).
- Đóng góp: 50%
