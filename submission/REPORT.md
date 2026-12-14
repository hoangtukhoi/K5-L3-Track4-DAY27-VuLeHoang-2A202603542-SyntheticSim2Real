# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603542
- **Họ và tên:** Vũ Lê Hoàng
- **Lớp (L3/L4):** L3

## 1. Dự đoán

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Tăng ảo (khoảng +20 điểm %): các khung liền kề của cùng một cảnh gần như giống hệt nhau, nên khi chúng nằm ở cả train lẫn val thì model chỉ cần "nhớ" cảnh, ca hiếm đêm mưa ít cảnh nên bị thổi phồng mạnh nhất. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng rất ít hoặc còn giảm vì nhãn ảo giác (thiếu vật/lệch hộp/vật ma) dạy sai biên quyết định; ban ngày cũng tụt do nhãn nhiễu và mẫu rò rỉ làm lệch head. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại không thêm thông tin mới; ESS Kish bị trần thấp hơn nhiều so với số lượt danh nghĩa, và model dễ overfit vào vài khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê (Targeted DR) tốt hơn rõ rệt; nhiễu quá rộng phá hủy tín hiệu đặc trưng nên sim gần như vô dụng, Recall đêm mưa chỉ nhích nhẹ so với real-only. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` (và Precision/FPR ban ngày) sẽ tụt trước tiên; `day_clear_recall` có thể vẫn cao nên phải theo dõi F1 chứ không chỉ Recall. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0.972, đêm mưa `night_rain` = 0.650, `macro_recall` = 0.889.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0.909, độ thổi phồng `optimism_gap` = +0.259 (+25.9 điểm %).
- **Nhận xét (`results/fig_cp1_slices.png`):** Recall tổng (`overall`) bản honest là 0.908, trông ổn vì `day_clear` chiếm 360/612 mẫu val còn `night_rain` chỉ 120 mẫu; trung bình theo mẫu bị nhóm đông chi phối nên lỗ hổng 0.65 ở đêm mưa bị pha loãng. Bản chia theo khung còn tệ hơn: 216 cảnh dùng chung giữa train và val (`leaked_val_ratio = 1.0`, toàn bộ 432 khung val đều rò rỉ) nên model chỉ cần nhận lại khung gần như trùng của cùng cảnh. Đêm mưa có rất ít cảnh (chỉ 12 khung train), nên "ghi nhớ cảnh" thổi phồng Recall nhóm này mạnh nhất (0.65 → 0.91), trong khi `day_clear` gần như không đổi (0.972 vs 0.965). `group_scene_split` (seed 42) cho `shared_scene_count = 0`, xác nhận chia theo cảnh loại bỏ hoàn toàn rò rỉ.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Toàn bộ là cảnh đêm mưa sinh có điều kiện, chưa kiểm chứng nhãn |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | 217 bị loại (72 thiếu vật + 72 lệch hộp + 73 vật ma), còn 423 (66.1 %) | Precision mẫu sạch trên tập kiểm tay = 1.00 (40/40 mẫu giữ lại đều sạch, `dirty_rejection_recall` = 1.00) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | 107 bị loại (25 rò rỉ val cosine ≥ 0.95 + 82 gần trùng), còn 316 | Chống rò rỉ chạy trước để mẫu "chép" từ val không lọt vào train làm điểm val ảo; dedup tham lam chỉ so với mẫu đã giữ. Ngân sách bất định chọn tiếp 140 mẫu giàu thông tin nhất (cân bằng lớp ≥ 40 %). |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215.3 | So với số lượt danh nghĩa = 852 (672 khung khác + 12 khung đêm mưa × 15). ESS chỉ bằng 25 % số lượt danh nghĩa, trong khi 852 mẫu độc lập có ESS = 852. |

Vì sao oversample bị trần ESS: ESS Kish = (Σw)² / Σw². Khi 12 khung nhận trọng số 15, Σw² tăng theo bình phương (12 × 225 = 2700) trong khi Σw chỉ tăng tuyến tính, nên phương sai ước lượng bị chi phối bởi đúng 12 khung đó. Lặp lại không tạo ra biến thể mới về ánh sáng, mưa, góc nhìn, nên model chỉ học thuộc 12 khung. Thực nghiệm CP5 xác nhận: oversample ×15 chỉ đưa Recall đêm mưa lên 0.85, thấp hơn dữ liệu tổng hợp đã làm sạch (0.98).

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0.172, khoảng cách chuẩn L2 `mean_l2_gap` = 10.64. Bước làm sạch sim loại 13/420 khung lỗi render (9 NaN/Inf, 4 gai |x| > 20).
- So sánh 4 cấu hình (`results/cp4_sim_adapt.json`):

| Cấu hình | Recall `night_rain` | Recall `day_clear` | F1 `day_clear` | `macro_recall` |
|---|---|---|---|---|
| `real_only` | 0.650 | 0.972 | 0.959 | 0.889 |
| `raw_sim` | 0.533 | 0.522 | 0.573 | 0.724 |
| `wide_dr` | 0.667 | 0.944 | 0.939 | 0.886 |
| `targeted_dr` | **1.000** | 0.944 | 0.919 | **0.944** |

  - `raw_sim` thất bại nặng nhất, còn tệ hơn không dùng sim: đặc trưng sim lệch thang đo/tâm so với thật (khoảng cách trung bình L2 = 10.6) và không có hiện tượng rớt tín hiệu (17 % phần tử = 0 ở log thật). Head học biên quyết định trên một miền khác hẳn, nên kéo hỏng cả ban ngày (Recall 0.97 → 0.52).
  - `wide_dr` (dropout 78 %, jitter 3.4) quá rộng: hầu hết đặc trưng bị xoá hoặc nhiễu lấn át tín hiệu, nên mẫu sim gần như không mang thông tin phân lớp. Kết quả chỉ ngang `real_only` (0.667), dữ liệu sim bị lãng phí.
  - `targeted_dr` căn tâm/thang theo `real_active_mean/std` tính trên phần tử chưa rớt rồi mới áp dropout đúng 17.2 %, nên phân phối sim khớp log thật. Recall đêm mưa tăng +46.7 điểm % so với `raw_sim` (0.53 → 1.00), đổi lại day_clear F1 giảm nhẹ 4 điểm % ở trọng số 30 % sim.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0.20; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0.30 (F1 0.914), 0.45 (0.900), 0.65 (0.877), 0.85 (0.831), tất cả dưới mức tối thiểu 0.919 (= 0.959 − 0.04). Các α hợp lệ: 0.0, 0.1, 0.2.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0.70 (FPR ban ngày = 0.044), sai số hiệu chuẩn `ECE` = 0.029.
- So sánh cùng ngân sách trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0.650, F1 ban ngày = 0.959.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0.517, F1 ban ngày = 0.763.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0.983, F1 ban ngày = 0.924 (ngưỡng 0.5). Sau khi hiệu chuẩn ngưỡng 0.70: đêm mưa Recall 0.917 / F1 0.957 (Precision 1.00), `day_clear` Precision 0.953 / F1 0.923.
  - Đối chứng thêm, oversample đêm mưa thật ×15: đêm mưa = 0.850, F1 ban ngày = 0.951.
- **Bẫy tập test sinh (`corrupted_synth_test_recall`, `fig_cp5_mixing.png`):** Tập test bẫy gồm 80 % mẫu sinh, cùng phân phối với dữ liệu ta vừa trộn vào train. Nó thưởng cho việc tăng α một cách đơn điệu (0.71 → 0.97 và giữ nguyên tới α = 0.85), tức là đo mức model học thuộc miền tổng hợp chứ không đo khả năng tổng quát sang dữ liệu thật. Nếu dùng nó, ta sẽ chọn α = 0.30–0.85, đúng vùng mà trên val thật `day_clear_f1` tụt tới 0.83 (catastrophic forgetting, báo động giả tăng). Thước đo phát hành phải là tập thật, chia theo cảnh, không chứa mẫu sinh, và có ràng buộc nhóm bảo vệ.
- **Bốn lỗi cài sẵn `B1`–`B4`:**
  - **B1** `audit.optimism_gap`: trả `honest − leaky` (sai dấu). Hậu quả: báo độ thổi phồng âm (−0.26), khiến ta tưởng chia theo khung còn khắt khe hơn và bỏ qua rò rỉ cảnh. Đã sửa thành `leaky − honest`.
  - **B2** `label_trust.box_area`: không chặn chiều rộng/chiều cao âm. Hai hộp rời nhau cho hộp giao có `x2 < x1, y2 < y1` → tích hai số âm thành diện tích dương, nên IoU dương giả và hộp lệch lọt qua cổng `low_iou`. Đã sửa bằng `np.maximum(…, 0)`.
  - **B3** `sim_adapt.channel_mean_std`: gộp mean/std của toàn ma trận thành một số. Mỗi kênh có thang đo khác nhau, nên chuẩn hoá sai, Targeted DR không căn được từng kênh và gap L2 bị đo sai. Đã sửa sang `axis=0`.
  - **B4** `mixing.expected_calibration_error`: lấy trung bình đều qua các bin. Một bin thưa (1 mẫu) có sai số lớn bị thổi phồng ngang bin đông, ví dụ test cho 0.55 thay vì 0.23. Đã sửa sang trọng số `n_b / N`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- **Đối chiếu dự đoán:**
  1. **Đúng chiều, lệch độ lớn:** dự đoán +20 điểm %, thực tế +25.9 (0.650 → 0.909). Đêm mưa train chỉ có 12 khung từ rất ít cảnh, nên việc ghi nhớ cảnh có tác động lớn hơn ước lượng; `day_clear` gần như không đổi vì vốn đã nhiều dữ liệu.
  2. **Đúng, và mạnh hơn dự đoán:** trộn bừa ở α = 0.30 làm Recall đêm mưa *giảm* từ 0.650 xuống 0.517, còn F1 ban ngày sập từ 0.959 xuống 0.763. Nguyên nhân là 34 % mẫu gen có nhãn ảo giác cộng với sim thô lệch miền.
  3. **Đúng:** với dữ liệu MSHV này là 12 khung (không phải 24) × 15. ESS = 215 so với 852 lượt danh nghĩa (25 %), và Recall đêm mưa chỉ đạt 0.85, so với 0.98 khi dùng dữ liệu tổng hợp sạch.
  4. **Đúng:** `targeted_dr` 1.00 so với `wide_dr` 0.667 (≈ `real_only` 0.65). Dự đoán "nhích nhẹ" của `wide_dr` khớp (+1.7 điểm %). Điều chưa lường trước là `raw_sim` còn tệ hơn real-only (0.53) và kéo sập cả ban ngày.
  5. **Đúng:** ở α = 0.85, `day_clear_recall` chỉ giảm còn 0.844 trong khi `day_clear_f1` giảm còn 0.831 và `macro_recall` giảm từ 0.951 xuống 0.869. Ràng buộc kép (F1 + Recall) loại α ≥ 0.30. Riêng trên dữ liệu này Recall ban ngày cũng tụt khá rõ, không "giữ nguyên" như kịch bản xấu nhất.
- **Đề xuất kiểm định ở Buổi 13 trước khi phát hành `det-v2`:**
  1. Phát lại nhật ký (log replay) đêm mưa thật **mới**, thu sau ngày tạo tập val, chia theo cảnh. Mục đích là xác nhận Recall đêm mưa ≥ 0.85 không phải do chọn α/ngưỡng quá khớp trên chính tập val dùng để chọn.
  2. Kiểm thử vòng kín (closed-loop) với ngưỡng 0.70. Đo tỷ lệ phanh giả ban ngày (FPR ≤ 5 %) và độ trễ phát hiện người đi bộ/xe đạp ở đêm mưa.
  3. Cổng phát hành theo lát cắt: không lát cắt nào (`day_occluded`, `night_clear`) tụt quá 2–4 điểm % so với `v1`. Ở đây `night_clear` Recall tại ngưỡng 0.70 còn 0.833, cần theo dõi. Kiểm tra lại ECE trên log mới, và chạy shadow mode/canary trước khi rollout toàn bộ.
