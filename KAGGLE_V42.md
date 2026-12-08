# PPO v4.5 / v4.4 / v4.3b / v4.2 — hướng dẫn train / test / chẩn đoán / nộp trên Kaggle

## v4.5 — model học chỉnh thêm trên nền TeamV2

Nhóm đã chốt TeamV2 (`smart_buildings/baselines/team_v2.py`) làm nền. v4.5 cho model học phần chỉnh thêm
quanh TeamV2 thay vì TeamV1:

- `train_ppo.py --base-policy team_v2` (mặc định). Với nền TeamV2, mặc định **chỉ học Continuous**
  (`--discrete-warmup-frac 1.0`: giữ nguyên công tắc bật/tắt của TeamV2) trong biên `--residual-scale 0.30`,
  giống cách GNN v2 (0.05116) đã làm trên TeamV1. Mốc Validation và cổng an toàn so với **TeamV2**.
- Tên nền (`base_policy`) và tham số TeamV2 (`v2_params`, nếu dùng `--v2-params-json`) được ghi vào checkpoint.
  `TeamGNNPolicy`, `eval_test.py` và `kaggle_submit.py` tự dựng lại đúng nền. Checkpoint cũ (v4.4 trở về trước)
  vẫn tự hiểu là nền TeamV1.
- `--resume-from` một checkpoint train trên nền khác sẽ bị bỏ qua (train từ đầu): phần chỉnh thêm quanh TeamV1
  không dùng được cho TeamV2.
- Sửa `compose_env_action`: khi model giữ nguyên công tắc như nền thì giữ nguyên giá trị của nền (TeamV2 đặt
  SAT 305 K khi tắt AHU để chiller = 0 W, ủ nóng nồi hơi khi bơm tắt). Đã kiểm tra: model chưa học (iter 0)
  ra đúng hành động của TeamV2 và TeamV1 (0 lệch / 700 bước); `kaggle_submit.py` ra đúng như `TeamGNNPolicy`.

**Train trên Kaggle GPU (nhánh `nghia`), phiên đầu từ đầu — KHÔNG `--resume-from` output v4.4:**
```bash
python train_ppo.py --num-workers 4 --max-hours 11.0 --eval-every 15 --save-path /kaggle/working/residual_gnn.pt
```
Log phải có `Nền: TeamV2` và `[Mốc TeamV2] Val MAE = ...`. Phiên 2: thêm `--resume-from /kaggle/input/<output-phien-1>`.

**Chấm trước khi nộp** (so với TeamV2 ở dòng "so với TeamV2"):
```bash
python eval_test.py --split calib12 --days 30 --workers 4 --ckpts /kaggle/input/<output>/residual_gnn.pt
```

**Nộp:** dán `kaggle_submit.py`, đặt `CKPT_NAME`; log phải có `[SubmissionPolicy v4.5] Loaded ... | base=team_v2`.
Để `BASE_POLICY = None` (theo checkpoint). Không tìm thấy checkpoint thì file tự chạy thuần TeamV2.
`kaggle_submit.py` chứa bản sao của TeamV2 (`TeamV2Core`): sửa `team_v2.py` thì phải chép lại khối đó.

---

## v4.4 giải quyết triệt để vấn đề gì?
Log 11h của v4.3b và phân tích từng actuator trên [eval_diagnostic.py](eval_diagnostic.py) chỉ ra 2 nguyên nhân gốc rễ tạo hiệu ứng "bập bênh Lạnh ↔ Nóng":
- **Thiên lệch Continuous theo chiều làm mát đè chế độ Sưởi (`dRecirc ≈ -0.41..-0.44`, `dSAT ≈ -0.21..-0.24`):** Trong 60 kịch bản Train chỉ có **8/60 (13.3%)** dưới `0°C` và ~**80%** kịch bản là làm mát/ôn hòa, nên đầu ra `ahu_cont_head` dùng chung học thói quen "giảm nhiệt gió cấp + mở gió tươi (`recirc < 1`)" cho mọi nơi. Khi gặp `-21°C` ở Fairbanks, mở 20–45% gió tươi hút khí Bắc Cực vào AHU khiến tải gas sưởi tăng vọt (làm `v4_iter220` tệ hơn `TeamV1` `1.25x–1.47x` ở Fairbanks dù thắng sâu `0.58x–0.72x` ở Phoenix/Singapore).
- **v4.4 khắc phục ở 4 điểm đồng bộ (`--dual-regime`, `--thermo-guard`, cân bằng lượt Freeze, sàn `log_std=-2.8`):**
  1. **Dual-Regime Physics Experts (`--dual-regime`, mặc định bật):** Tách riêng đầu Sưởi (`ahu_heat_head`, `zone_heat_head`, kèm `ahu_heat_log_std`, `zone_heat_log_std`) và đầu Làm mát (`ahu_cont_head`, `zone_cont_head`), rẽ nhánh theo trạng thái vật lý AHU/Zone tại từng bước — vùng nóng không bao giờ ghi đè trọng số vùng rét. Tương thích 100% khi nạp lại checkpoint v4.1–v4.3b (`dual_regime=False` tự động).
  2. **Thermodynamic Continuous Guard (`--thermo-guard`, mặc định bật):** Tự động khóa không cho giảm `SAT` khi AHU đang ở nhánh Sưởi đầy tải và không cho mở gió tươi (`recirc`) khi trời ngoài quá lạnh (`< 12°C`) hoặc nóng hơn setpoint (`OAT > high_k - 0.5K`), trong khi vẫn thả tự do giảm áp suất quạt & chỉnh van VAV; đồng thời mask đúng các kênh bị khóa khỏi `log_prob` / `entropy` PPO.
  3. **Phân bổ ~25% tải Lạnh sâu (`< 5°C`) vào mọi batch 4 Worker + giữ khám phá cuối phiên (`min_log_std = -2.8`):** Đảm bảo chuyên gia Sưởi luôn nhận đủ gradient sạch từ ngày rét tới cuối 11h.
  4. **Bộ định tuyến theo khí hậu (Climate-Aware Regime Router) trong `TeamGNNPolicy`, `kaggle_submit.py`, `eval_test.py`, `eval_diagnostic.py`:** Chuyển mượt giữa checkpoint ôn hòa/nóng và checkpoint vùng rét (hoặc `TEAMV1`) theo nhiệt độ ngoài trời trung bình trượt 24h (nhân quả, ngưỡng mặc định `< 2°C`), giữ nguyên trạng thái GRU liên tục ở cả 2 mô hình.

**Nộp NGAY từ Output phiên v4.3b hôm nay bằng Climate Router (không cần đợi train lại):**
Trong `kaggle_submit.py`:
```python
CKPT_NAME = "residual_gnn_it0210.pt"       # thắng 0.70x-0.99x trên cả 8 kịch bản ôn hòa-nóng
COLD_CKPT_NAME = "residual_gnn_it0060.pt"  # hoặc "TEAMV1" khi OAT trượt 24h < 2°C
COLD_OAT_THRESHOLD_C = 2.0
THERMO_GUARD = True                        # khóa hút gió lạnh khi nạp checkpoint v4.3b
```
Kiểm tra trước trên 12 kịch bản Test ẩn (30 ngày, 4 CPU Kaggle):
```bash
python eval_test.py --workers 4 --days 30 --guard on --thermo-guard on \
    --cold-ckpt /kaggle/input/<output-v43b>/residual_gnn_it0060.pt \
    --ckpts /kaggle/input/<output-v43b>/residual_gnn_it0210.pt
```

**Lệnh train phiên mới v4.4 trên Kaggle GPU (nhánh `ngot`):**
```bash
# Chuẩn v4.4 (Dual-Regime Experts + Thermo Guard + Freeze-Balanced + EMA 0.95 + Per-worker Adv Norm):
python train_ppo.py --num-workers 4 --max-hours 11.0 --eval-every 15 --save-path /kaggle/working/residual_gnn.pt
```

---

## v4.3b & v4.3 nâng cấp gì thêm trên nền v4.2 (`ngot`)?
- **Sửa bug nghiêm trọng trong `scenario_split.py`:** chuyển vòng lặp tạo `test_pairs` vào đúng nhánh `if use_generated:` để `eval_test.py` chạy được đủ 12 kịch bản held-out (và `--no-generated` không lỗi).
- **Rào an toàn 2 chiều + giới hạn biên Continuous (`residual_scale=0.45`):** `comfort_safety_masks` chặn tắt nhầm AHU cả khi thiếu nhiệt lẫn quá nóng (cộng giữ HWS vùng lạnh), đồng thời giới hạn độ lệch Continuous mặc định ở `0.45` (tương thích 100% checkpoint v4.1/v4.2 cũ).
- **Phân tầng khí hậu theo nhiệt độ 30 ngày thật (`weather_mean_temp_c`):** chia đúng nhóm `Lạnh (<15°C)` / `Nóng (>=25°C)` / `Ôn hòa` (không còn xếp nhầm theo tên thành phố), rải đều cực trị mùa đông/hè qua mọi lượt 4 Worker.
- **Chuẩn hóa Advantage theo từng Worker (v4.3b):** mỗi Worker chuẩn hóa riêng Advantage của quỹ đạo mình (kèm sàn `std >= 0.05` & kẹp `[-5, 5]`), tránh việc 1 kịch bản cực đoan như `fairbanks_1` áp đảo toàn bộ gradient của các Worker khác mà không thổi phồng nhiễu cuối tuần.
- **Weight EMA (`--ema-decay 0.95`, mặc định bật, `0` để tắt):** duy trì bản trung bình trượt trọng số (warmup ấm từ bước đầu), dùng chính EMA để chấm Validation & lưu `residual_gnn.pt` / `*_itNNNN.pt` (chi phí chấm Validation giữ nguyên 1×), trong khi rollout & `residual_gnn_latest.pt` luôn dùng trọng số live đúng chuẩn on-policy PPO (kèm lưu `ema_state_dict` để `--resume-from` nối tiếp mượt).
- **Tầm nhìn `--gamma` & phanh KL chặt hơn (v4.3b):** hạ `--target-kl` mặc định từ `0.025 -> 0.015`; hỗ trợ thử `--gamma 0.99` (tự động nới `v_clip=3.0`, `v_beta=1.0` cho Critic tương thích biên Return cao).
- **Ổn định PPO & BPTT sâu hơn:** phanh `target_kl` ngay sau từng minibatch, mask đúng damper của AHU đang tắt & công tắc bị rào an toàn, tăng `--seq-len 32`, `--seqs-per-minibatch 8`, `--val-steps 864`, `--discrete-warmup-frac 0.45`, và bỏ `weight_decay` lên `gru_gate`/`log_std`/LayerNorm.

**Lệnh train khuyên dùng trên Kaggle GPU (nhánh `ngot`):**
```bash
# 1) Chuẩn v4.3b (Full Hybrid + Per-Worker Adv Norm + EMA 0.95 + gamma=0.98 + eval dày mỗi 15 vòng):
python train_ppo.py --num-workers 4 --max-hours 11.0 --eval-every 15 --save-path /kaggle/working/residual_gnn.pt

# 2) Thử nghiệm tầm nhìn dài (gamma=0.99, tự nới Critic v_clip=3.0) trên phiên riêng để so Validation:
python train_ppo.py --num-workers 4 --max-hours 11.0 --eval-every 15 --gamma 0.99 --save-path /kaggle/working/residual_gnn.pt

# 3) Ablation chỉ tối ưu Continuous (khóa công tắc Bật/Tắt theo TeamV1 như v2 LB 0.05116):
python train_ppo.py --num-workers 4 --max-hours 11.0 --eval-every 15 --discrete-warmup-frac 1.1 --save-path /kaggle/working/residual_gnn.pt
```

**Chẩn đoán Nhóm 1 — "Ai thắng ở đâu" & kiểm đếm lật công tắc (30 ngày trên Kaggle CPU 4 nhân):**
```bash
python eval_diagnostic.py --preset heavy --days 30 --workers 4 --guard ckpt \
    --v2-ckpt /kaggle/input/<thu-muc>/v2_05116.pt \
    --ckpts /kaggle/input/<thu-muc>/v4_iter220.pt /kaggle/input/<thu-muc>/v4_iter405.pt /kaggle/working/residual_gnn.pt \
    --out /kaggle/working/diagnostic_heavy_30d.csv
```

---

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
