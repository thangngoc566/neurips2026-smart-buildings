# PPO v4.2 — hướng dẫn train / test / nộp trên Kaggle (nhánh `nghia`)

## v4.2 khác v4.1 thế nào

| Vấn đề thấy trong log v4.1 (405 vòng) | Sửa ở v4.2 |
|---|---|
| Train chỉ trên 6 tòa nhà có sẵn, Validation dùng chính building_train_8 cũng có trong Train | Train = 5 tòa có sẵn + **6 tòa sinh mới** (60 kịch bản); Validation = building_train_8 (đã bỏ khỏi Train) + 2 tòa sinh mới; Test = 2 tòa sinh mới khác × 12 dải thời tiết chưa thấy |
| Fairbanks vọt 0.039 → 0.056–0.094 sau khi mở khóa công tắc (mạng tắt sưởi) | **Rào an toàn vùng lạnh** trong model: TeamV1 đang bật AHU/HWS để sưởi mà có phòng thiếu nhiệt (hoặc trời < 5°C) thì mạng không được tắt |
| 4 worker luôn ở cùng ngày trong tuần → mỗi lần cập nhật chỉ thấy toàn ngày thường hoặc toàn cuối tuần | Worker lệch pha 2 ngày/worker + rollout 576 bước (2 ngày) |
| Validation 2 ngày bắt đầu Chủ nhật 06:00 (8 giờ đầu reward = 0, Chủ nhật gần như không phạt) | Chạy 1 ngày khởi động không chấm, rồi **chấm Thứ Hai + Thứ Ba**; 8 kịch bản, chia động cho worker rảnh |
| Chọn checkpoint theo trung bình → iter 220 thắng nhờ Denver/Minneapolis nhưng Fairbanks tệ hơn 45% | **Cổng an toàn**: phải thắng TeamV1 về trung bình **và** không kịch bản nào tệ hơn TeamV1 quá 5%. TeamV1 được đo lại đầu mỗi phiên |
| Validation không có kịch bản rét/nóng cực đoan, trong khi 6/30 kịch bản (fairbanks_1, phoenix_4/5, singapore_4...) chiếm 47% tổng điểm phạt | (v4.2b) Thêm `fairbanks_1` (tới -42°C) và `phoenix_5` (tới 46°C) trên 2 tòa nhà Validation sinh mới → 10 kịch bản; log in thêm tỷ lệ trên 8 kịch bản cũ để so với phiên 1 |
| Chỉ giữ 2 file .pt | Lưu **mọi** checkpoint Validation `residual_gnn_itNNNN.pt` + `val_history.csv` + `val_summary.json` |
| Dừng ở 6.3h vì hết `--epochs 1` | LR cosine + mở khóa công tắc tính theo **tiến độ thời gian** → dùng trọn `--max-hours 11` |

## 1. Notebook train "SB2026 - Team Model Training (GPU)" (T4×2, Internet bật)

Trong cell clone repo, đổi nhánh sang `nghia` (`git clone -b nghia ...`), rồi chạy lệnh train lưu thẳng vào `/kaggle/working`
(mọi file `residual_gnn*.pt`, `val_history.csv`, `val_summary.json` sẽ thành Output của notebook):

**Cách A — khởi động ấm từ iter 405 của v4.1 (khuyên dùng, tận dụng 6.3h đã train):**
gắn Output của lần train v4.1 làm Input (Add Input → Notebooks), rồi:

```bash
python train_ppo.py --num-workers 4 --max-hours 11.0 --lr 1e-4 \
    --resume-from /kaggle/input/<thu-muc-output-v4.1> \
    --save-path /kaggle/working/residual_gnn.pt
```

**Cách B — train từ đầu:**

```bash
python train_ppo.py --num-workers 4 --max-hours 11.0 --save-path /kaggle/working/residual_gnn.pt
```

Phiên nối tiếp: thêm `"--eval-every", "10"` vào lệnh train trong notebook (kết quả dao động mạnh sau khi mở khóa công tắc, chấm dày hơn để bắt bản tốt).
Đừng truyền `--epochs 1.0` nữa (mặc định 3.0 chỉ là trần; phiên dừng theo `--max-hours`).
Phiên tiếp theo: gắn Output phiên trước làm Input và thêm `--resume-from /kaggle/input/<output-phien-truoc>`.

Đọc log:
- `[Mốc TeamV1] Val MAE = ...` — điểm TeamV1 trên 8 kịch bản Validation (mốc phải thắng).
- `[Val @ Iter N] MAE = ... (TeamV1 ..., 0.9xx)` + `NEW BEST` / `LOẠI ...` — bản nào qua cổng mới thành `residual_gnn.pt`.
- Nếu cả phiên không bản nào qua cổng thì sẽ không có `residual_gnn.pt` mới: xem `val_history.csv` để chọn thủ công.

## 2. Test 30 ngày trên tòa nhà chưa thấy (trước khi nộp)

Notebook CPU riêng (4 nhân, Internet bật để clone), gắn Output notebook train làm Input:

```bash
python eval_test.py --workers 4 --days 30 \
    --ckpts /kaggle/input/<output-train>/residual_gnn.pt \
            /kaggle/input/<output-train>/residual_gnn_latest.pt \
            /kaggle/input/<output-train>/residual_gnn_it0200.pt
```

- Luôn chấm kèm TeamV1. Mỗi job 30 ngày mất khoảng 10–20 phút; 12 kịch bản × 4 policy ≈ 2–3h trên 4 CPU. Muốn nhanh dùng `--days 14`.
- `--guard on` ép bật rào an toàn (thử trên checkpoint v4.1 cũ), `--split val` chấm 30 ngày trên tập Validation.
- Chọn bản có TRUNG BÌNH thấp nhất mà không kịch bản nào tệ hơn TeamV1 rõ rệt.

## 3. Nộp bài ("SB2026 - Team Official Submission", CPU, Internet tắt)

1. Gắn Output notebook train làm Input.
2. Dán `kaggle_submit.py` mới nhất. Ở đầu file sửa 2 dòng:
   - `CKPT_NAME = "residual_gnn.pt"` (bản qua cổng), hoặc `"residual_gnn_latest.pt"`, hoặc `"residual_gnn_it0200.pt"`.
   - `SAFETY_GUARD = None` (theo checkpoint; checkpoint v4.2 = bật, v4.1 = tắt) hoặc `True`/`False` để ép.
3. Save & Run All → log phải có dòng `[SubmissionPolicy v4.1] Loaded ... iter=... safety_guard=... has_weights=True`.
4. Submit.

Nộp ngay iter 405 của lần train v4.1 (đã tốt hơn TeamV1 ở cả 6 thành phố Validation): gắn Output v4.1, đặt
`CKPT_NAME = "residual_gnn_latest.pt"`.

## Chạy thử trên máy cá nhân (8 GB RAM)

```bash
python train_ppo.py --num-workers 2 --iters 4 --rollout-steps 64 --eval-every 2 \
    --val-warmup-steps 96 --val-steps 48 --max-hours 0 --save-path checkpoints/test/residual_gnn.pt
python eval_test.py --workers 2 --days 1 --split val --ckpts checkpoints/test/residual_gnn_latest.pt
```

Tòa nhà sinh mới (`smart_buildings/generated_buildings/`, seed 500–513) và kịch bản (`generated_scenarios/`)
tự sinh lần đầu (~40s), cố định theo seed, nằm trong `.gitignore`.
