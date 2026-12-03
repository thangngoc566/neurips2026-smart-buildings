# Train CMA-ES (TeamV1 tối ưu tham số) trên Kaggle

Hướng này **không cần GPU**: chỉ tối ưu ~27 núm chỉnh vật lý của TeamV1 bằng CMA-ES.
Mục tiêu là trả lời bằng số liệu: *bản tối ưu có tốt hơn TeamV1 (0.05902) và GNN v2 (0.05116) không?*

**Dữ liệu tự sinh khi chạy:** script sinh thêm 10 tòa nhà mới bằng đúng generator của BTC (tòa nhà chấm thi ẩn cũng sinh từ generator này), với kích thước giống 6 tòa có sẵn. Sau đó ghép tùy ý với 48 khung thời tiết (6 thành phố × 8 thời điểm trong năm). 8 tòa mới dùng để train, 2 tòa giữ riêng cho Validation. Các thư mục `generated_buildings/` và `generated_scenarios/` đã nằm trong `.gitignore`.

| File | Vai trò |
|---|---|
| `smart_buildings/baselines/team_tuned.py` | TeamV1 có tham số. Mặc định giống hệt TeamV1 (đã kiểm từng bit). |
| `train_cmaes.py` | Script train: CMA-ES, 4 worker, Validation trên tòa nhà không dùng để train, báo cáo 30 ngày ở cuối. |
| `kaggle_submit_tuned.py` | File nộp bài (offline). Tự tìm `tuned_params.json` trong `/kaggle/input`. |

## 0. Kiểm tra trên máy cá nhân trước (khoảng 3 phút)

```powershell
conda activate smart-buildings
python train_cmaes.py --selftest
```
Phải thấy `SELFTEST PASSED`.

## 1. Notebook train (Kaggle, CPU là đủ)

- Tạo notebook mới (hoặc Copy & Edit notebook Train của nhóm). **Settings:**
  - Accelerator: **None**. CPU có 4 nhân như máy GPU, và không tốn quota GPU 30 giờ/tuần.
  - Internet: **On** (để clone repo).
- Thêm secret `GITHUB_TOKEN` như hướng dẫn chung của nhóm (Add-ons → Secrets).
- Dán ô code dưới đây, rồi **Save Version → Save & Run All**:

```python
import os, shutil, subprocess, sys
from kaggle_secrets import UserSecretsClient

REPO = "thangngoc566/neurips2026-smart-buildings"
BRANCH = "nghia"            # nhánh chứa train_cmaes.py
token = UserSecretsClient().get_secret("GITHUB_TOKEN")

shutil.rmtree("/tmp/sb_repo", ignore_errors=True)
subprocess.run(["git", "clone", "--depth", "1", "-b", BRANCH,
                f"https://x-access-token:{token}@github.com/{REPO}.git", "/tmp/sb_repo"], check=True)

# Cài đúng các bản ghim như máy chấm (nếu notebook Train cũ của nhóm đã có ô cài đặt chạy tốt thì giữ ô đó)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/tmp/sb_repo"], check=True)

# Nếu muốn chạy nối tiếp phiên trước: gắn Output của phiên trước vào Input rồi bỏ comment 2 dòng dưới
RESUME = []
# import glob; RESUME = ["--resume", glob.glob("/kaggle/input/**/cmaes_state.json", recursive=True)[0]]

subprocess.run([sys.executable, "-u", "/tmp/sb_repo/train_cmaes.py",
                "--workers", "4", "--max-hours", "11.0",
                "--out-dir", "/kaggle/working/cmaes", *RESUME], check=True)
```

**Xem log khi đang chạy.** Mỗi thế hệ in một dòng như sau:
```
[Gen 012 | 2.10h | 9.8m] f_def=0.04321 f_mean=0.04102 (+5.07%) ... | VAL mean=0.03950 (TeamV1 0.04180, best 0.03950)
```
- `f_def` / `f_mean`: điểm của TeamV1 gốc và của bản đang tối ưu, chấm trên **cùng** các cửa sổ của thế hệ đó. `(+x%)` > 0 nghĩa là đang tốt hơn TeamV1.
- `VAL`: điểm trên tòa nhà **không dùng để train**. Đây là con số quyết định có lưu `tuned_params.json` hay không.

**Kết quả trong `/kaggle/working/cmaes/`:**
- `tuned_params.json`: bộ tham số tốt nhất theo Validation. Chỉ được tạo khi bản tối ưu tốt hơn TeamV1 trên Validation.
- `final_report.json`: so sánh **trọn 30 ngày** giữa TeamV1 và bản tối ưu trên 10 kịch bản Validation (`building_train_8` × 6 thành phố + 2 tòa nhà sinh mới × 2 thời tiết, đều không dùng để train). Gồm `improvement_pct` và số kịch bản tốt hơn.
- `log.csv`, `cmaes_state.json`: nhật ký từng thế hệ, và trạng thái để chạy tiếp (`--resume`).

**Chạy song song nhiều tài khoản:** mỗi người Copy & Edit và đổi `--seed` (ví dụ `2026`, `7`, `42`). Cuối cùng chọn phiên có `final_report.json` tốt nhất.

## 2. Nộp bài

1. Mở notebook `SB2026 - Team Official Submission` → Edit.
2. Input: gỡ các dataset/notebook chứa `residual_gnn.pt` cũ, rồi **+ Add Input → Notebooks →** chọn notebook train CMA-ES vừa chạy xong.
3. Dán toàn bộ nội dung `kaggle_submit_tuned.py` vào ô code. Đặt Internet **Off**, Accelerator **None**.
4. **Save & Run All.** Log phải có dòng `[TunedSubmission] Params: /kaggle/input/.../tuned_params.json | ... | N/27 tham so khac TeamV1`, kèm danh sách tham số đã đổi.
   - Nếu thấy `KHONG CO tuned_params.json -> TeamV1 nguyen ban` thì Input chưa gắn đúng. Đừng nộp.
5. Submit to Competition.

## 3. Đọc kết quả thế nào

| Tình huống | Kết luận |
|---|---|
| `final_report` cải thiện rõ (ví dụ > 3%) và Public LB < 0.05902 | CMA-ES có tác dụng. Bước tiếp: train lại phần tinh chỉnh liên tục kiểu v2 trên nền TeamV1 mới. |
| Public LB < 0.05116 | Đã tốt hơn bản tốt nhất hiện tại (GNN v2). |
| `final_report` gần 0% hoặc âm | TeamV1 đã gần tối ưu theo các núm này. Quay về hướng GNN/PPO. |

## Tham số hay chỉnh

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--popsize` | 10 | Số ứng viên mỗi thế hệ |
| `--window-days` | 2 | Số ngày mô phỏng mỗi cửa sổ chấm điểm |
| `--wins-per-gen` | 1 | Số cửa sổ mỗi worker chấm mỗi thế hệ (tổng = 4 × 1 = 4) |
| `--refresh-every` | 6 | Đổi bộ kịch bản train sau mỗi N thế hệ (chống khớp quá) |
| `--gen-buildings` / `--gen-val-buildings` | 8 / 2 | Số tòa nhà sinh mới cho train / Validation (kích thước giống 6 tòa có sẵn) |
| `--final-days` | 30 | Số ngày của báo cáo cuối (0 = bỏ qua) |
| `--final-only tuned_params.json` | | Chỉ chạy báo cáo 30 ngày cho một bộ tham số có sẵn |
