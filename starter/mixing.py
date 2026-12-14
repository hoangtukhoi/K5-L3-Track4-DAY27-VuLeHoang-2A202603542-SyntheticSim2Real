"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # B4: trọng số n_b / N cho từng bin thay vì trung bình đều qua các bin
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha={alpha} phải nằm trong [0.0, 0.95]")
    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y).ravel()
    synth_y = np.asarray(synth_y).ravel()
    n_r, n_s = len(real_y), len(synth_y)
    if alpha <= 0.0 or n_s == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_r, dtype=float)
    synth_X = np.asarray(synth_X, dtype=float).reshape(n_s, -1)
    B = float(n_r)
    w_real = np.full(n_r, (1.0 - alpha) * B / n_r if n_r else 0.0, dtype=float)
    w_syn = np.full(n_s, alpha * B / n_s, dtype=float)
    X = np.vstack([real_X, synth_X])
    y = np.concatenate([real_y, synth_y])
    w = np.concatenate([w_real, w_syn])
    return X, y, w


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows rỗng")
    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))

    def _guard(r: dict) -> float:
        return float(r["day_clear_f1"]) if r.get("day_clear_f1") is not None else float(r["day_clear_recall"])

    base = rows[0]
    base_guard = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_guard = base_guard - max_day_drop
    min_rec = base_rec - max_day_drop

    eligible, rejected = [], []
    for r in rows:
        ok = (_guard(r) + 1e-12 >= min_guard) and (float(r["day_clear_recall"]) + 1e-12 >= min_rec)
        (eligible if ok else rejected).append(r)
    if not eligible:  # luôn giữ baseline làm phương án an toàn
        eligible = [base]
        rejected = [r for r in rows if r is not base]

    best = eligible[0]
    for r in eligible[1:]:
        if float(r["night_rain_recall"]) > float(best["night_rain_recall"]) + 1e-9:
            best = r
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": min_guard,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).astype(int).ravel()
    dc, nr = sl == 0, sl == 3

    rows = []
    for i in range(15):
        th = round(0.15 + 0.05 * i, 2)
        pred = (p >= th).astype(int)
        neg_dc = dc & (y == 0)
        fp = int(np.sum(neg_dc & (pred == 1)))
        tn = int(np.sum(neg_dc & (pred == 0)))
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        yt, yp = y[nr], pred[nr]
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fpn = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        prec = tp / (tp + fpn) if (tp + fpn) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({"threshold": th, "night_rain_f1": float(f1), "night_rain_recall": float(rec),
                     "day_clear_fpr": float(fpr)})

    feasible = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if not feasible:
        min_fpr = min(r["day_clear_fpr"] for r in rows)
        feasible = [r for r in rows if r["day_clear_fpr"] <= min_fpr + 1e-12]
    best = feasible[0]
    for r in feasible[1:]:
        if r["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
            best = r
        elif abs(r["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9 and \
                abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12:
            best = r
    return dict(best)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    # Import cục bộ để tránh vòng lặp import giữa các module starter.
    from lib.model import train_detector_head
    from starter import curation, label_trust, sim_adapt

    Xtr = np.asarray(real_train_X, dtype=float)
    ytr = np.asarray(real_train_y).astype(int).ravel()
    Xva = np.asarray(real_val_X, dtype=float)
    yva = np.asarray(real_val_y).astype(int).ravel()
    slva = np.asarray(real_val_slices).astype(int).ravel()
    d = Xtr.shape[1]

    def _f1(yt, yp):
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        return 2.0 * tp / (2 * tp + fp + fn) if tp > 0 else 0.0

    # 1) Làm sạch dữ liệu AI sinh: Label Trust -> khử rò rỉ val + khử trùng lặp.
    synth_X, synth_y = [], []
    try:
        keep, _ = label_trust.filter_label_trust(gen_pack)
        keep, _ = curation.dedup_and_decontaminate(np.asarray(gen_pack["emb"], dtype=float), keep, Xva)
        gX = np.asarray(gen_pack["emb"], dtype=float)[keep]
        gy = np.asarray(gen_pack["label"]).astype(int).ravel()[keep]
        fin = np.all(np.isfinite(gX), axis=1)
        if np.sum(fin) > 0:
            synth_X.append(gX[fin])
            synth_y.append(gy[fin])
    except Exception:
        pass

    # 2) Sim: loại lỗi render -> căn chỉnh thống kê theo log đêm mưa thật -> Targeted DR.
    try:
        csX, csy, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
        Ru = np.asarray(real_unlabeled_nr, dtype=float)
        Ru = Ru[np.all(np.isfinite(Ru), axis=1)] if Ru.ndim == 2 else Ru
        if len(csy) >= 10 and len(Ru) >= 5:
            gs = sim_adapt.estimate_real_gap(csX, Ru)
            sdr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
            synth_X.append(sdr)
            synth_y.append(np.asarray(csy).astype(int).ravel())
    except Exception:
        pass

    if synth_X:
        cur_X, cur_y = np.vstack(synth_X), np.concatenate(synth_y)
    else:
        cur_X, cur_y = np.zeros((0, d)), np.zeros(0, dtype=int)

    # 3) Quét alpha cùng ngân sách, đánh giá trên tập kiểm định thật theo lát cắt.
    dc, nr = slva == 0, slva == 3
    base = train_detector_head(Xtr, ytr)
    base_dc_f1 = _f1(yva[dc], (base.predict_proba(Xva[dc]) >= 0.5).astype(int)) if np.any(dc) else 0.0

    candidates = []
    alphas = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60) if len(cur_y) else (0.0,)
    for a in alphas:
        Xm, ym, wm = make_same_budget_mix(Xtr, ytr, cur_X, cur_y, a)
        head = train_detector_head(Xm, ym, wm)
        z_va = Xva @ head.w + head.b

        # 4) Hiệu chuẩn xác suất bằng temperature scaling (giữ nguyên thứ hạng; NLL trên val).
        best_T, best_nll = 1.0, np.inf
        for T in np.exp(np.linspace(np.log(0.25), np.log(4.0), 41)):
            pz = 1.0 / (1.0 + np.exp(-np.clip(z_va / T, -35, 35)))
            pz = np.clip(pz, 1e-9, 1 - 1e-9)
            nll = -float(np.mean(yva * np.log(pz) + (1 - yva) * np.log(1 - pz)))
            if nll < best_nll - 1e-12:
                best_T, best_nll = float(T), nll
        w_c, b_c = head.w / best_T, head.b / best_T
        p_va = 1.0 / (1.0 + np.exp(-np.clip(Xva @ w_c + b_c, -35, 35)))
        ece = expected_calibration_error(yva, p_va)

        # 5) Chọn ngưỡng: tối đa F1 đêm mưa, giữ F1 ban ngày gần baseline.
        for th in np.round(np.arange(0.20, 0.801, 0.025), 3):
            pred = (p_va >= th).astype(int)
            nr_f1 = _f1(yva[nr], pred[nr]) if np.any(nr) else 0.0
            dc_f1 = _f1(yva[dc], pred[dc]) if np.any(dc) else 0.0
            # Hàm mục tiêu mô phỏng tiêu chí chấm, có biên an toàn cho ban ngày.
            dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 12.0
            ece_pen = max(0.0, ece - 0.05) * 5.0
            score = nr_f1 - dc_pen - ece_pen - 0.02 * abs(th - 0.5) - 0.01 * a
            candidates.append((score, a, th, w_c, b_c))

    candidates.sort(key=lambda c: (-c[0], c[1], abs(c[2] - 0.5)))
    _, a_best, th_best, w_best, b_best = candidates[0]
    return {"w": np.asarray(w_best, dtype=float), "b": float(b_best), "threshold": float(th_best),
            "alpha": float(a_best)}
