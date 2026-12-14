# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- **Công cụ đã dùng:** Claude Code (Anthropic, model Claude Opus), trợ lý lập trình chạy trong VS Code.
- **Mục đích sử dụng:** Đọc tài liệu lab, cài đặt các hàm trong `starter/` (CP1–CP5, sửa B1–B4, `build_v2_recipe`), chạy `pytest`/`evaluate.py`/`run.py all` và soạn nháp báo cáo từ số liệu trong `results/`.
## 2. Kiểm chứng độc lập

- **ESS:** tính tay trên dữ liệu MSHV. Có 684 khung train, trong đó 12 khung đêm mưa có trọng số 15, còn lại 672 khung trọng số 1. Σw = 672 + 180 = 852 và Σw² = 672 + 12·225 = 3372, nên ESS = 852² / 3372 = 215.27, khớp với `cp3_curation.json` (215.274). Ví dụ trong docstring (980 + 20×10) cũng cho đúng 467.25.
- **B4:** với 9 mẫu p = 0.85 và 1 mẫu p = 0.05 (tất cả y = 1), bản lỗi trung bình đều hai bin cho (0.15 + 0.95) / 2 = 0.55. Bản đúng có trọng số là 0.9·0.15 + 0.1·0.95 = 0.23, khớp test `test_b4_…`.
- **B2:** thử hộp giao của `[0,0,1,1]` và `[5,5,6,6]` là `[5,5,1,1]`. Bản lỗi trả diện tích (−4)·(−4) = 16 > 0, tức là IoU dương giả; bản đã sửa trả 0.
- **Cẩn trọng với `build_v2_recipe`:** điểm preview 14.7/15 trên P1/P2 được tính trên chính tập val dùng để chọn α và ngưỡng, nên có thể lạc quan. Vì vậy hàm mục tiêu tự đặt biên an toàn chặt hơn tiêu chí chấm (ngày tụt ≤ 1.5 điểm % thay vì 2.5, ECE ≤ 0.05) và thêm temperature scaling để giữ ECE thấp.
- **Kết quả kiểm tra:** toàn bộ 25 test công khai đều pass; `evaluate.py` cho 69.71/70 trên P1, P2.
