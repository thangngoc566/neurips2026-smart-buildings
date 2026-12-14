# NeurIPS 2026 Smart Buildings Competition — Repository Nhóm

Chào mừng các thành viên! Đây là kho mã nguồn chung (**Private Repository**) của nhóm cho cuộc thi **[NeurIPS 2026 Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/)** trên Kaggle.

> **Tài liệu gốc bằng tiếng Anh của Ban tổ chức** đã được giữ nguyên vẹn tại [README_OFFICIAL.md](README_OFFICIAL.md). Hãy đọc kỹ file này trước để cài đặt đúng môi trường và nắm quy chuẩn làm việc chung của nhóm.

Notebook GNN v6 dùng checkpoint vòng 8 và RLS học trực tuyến đã được đóng gói tại
[SUBMIT_GNN_V6_ONLINE_SEPARATE.ipynb](dist/kaggle/gnn_v6_online_separate/SUBMIT_GNN_V6_ONLINE_SEPARATE.ipynb).
Đọc [hướng dẫn gắn dataset trọng số và nộp bài](dist/kaggle/gnn_v6_online_separate/HUONG_DAN_NAP.md).
Trainer `train_hierarchical_ppo.py` đã sửa lỗi chuyển scenario. Kiểm tra bằng
`python -m unittest train_hierarchical_ppo_test -v`.

[V8-C](dist/kaggle/gnn_v8c/SUBMIT_GNN_V8C.ipynb) dùng lại trọng số V6 và học thêm một hệ số bù sai số nhiệt độ cho mỗi phòng.
[Kết quả chạy thử và cách kiểm tra](dist/kaggle/gnn_v8c/KET_QUA_V8C.md) ghi nhận sai số dự báo giảm, nhưng điểm phạt trung bình chưa tốt hơn V6.

---

## 1. Tổng Quan Nhanh Về Bài Toán & Mốc Thời Gian

* **Mục tiêu:** Xây dựng **một thuật toán/mô hình điều khiển hệ thống điều hòa – sưởi ấm (HVAC) duy nhất** có khả năng vận hành *zero-shot* trên các tòa nhà thương mại và vùng thời tiết **chưa từng thấy trước đó**.
* **Chu kỳ điều khiển:** Mỗi kịch bản (episode) kéo dài **30 ngày liên tục = 8,640 bước** (mỗi bước cách nhau **5 phút**).
* **Hệ thống thiết bị trong mỗi tòa nhà** (số lượng `K` cụm AHU và `V` phòng/VAV thay đổi tùy tòa nhà):
  * `1` Hệ thống nước nóng trung tâm (**HWS**): cấp nhiệt sưởi ấm.
  * `K` Cụm xử lý không khí (**AHU**): hút gió trời/gió hồi, làm lạnh và đẩy gió đi.
  * `V` Hộp biến lưu lượng gió tại từng phòng (**VAV / Zone**): chỉnh độ mở cửa gió (`damper`) và van nước nóng sưởi lại (`reheat valve`).
* **Hàm mục tiêu & Điểm Leaderboard:**
  * Mỗi bước 5 phút tính điểm phạt âm: `Reward = 0.6 * Comfort - 0.2 * EnergyCost - 0.2 * Carbon` (`<= 0`).
  * Điểm Leaderboard là trung bình độ lệch tuyệt đối so với `0` trên **30 kịch bản ẩn (6 tòa nhà × 5 vùng thời tiết)**: **Điểm càng thấp (càng gần 0) càng tốt.**
* **Các mốc hạn chót bắt buộc nhớ:**
  * **03/01/2027:** Hạn chót xác minh tài khoản & **gộp nhóm (Team Merger)** trên Kaggle.
  * **15/01/2027:** Hạn chót nộp bài cuối cùng (tối đa **5 lần submit/ngày** cho cả nhóm; Notebook chạy offline **không Internet**, giới hạn **≤ 9 giờ**).

![Sơ đồ thiết bị HVAC trong tòa nhà](images/device_locations.png)

---

## 2. Hướng Dẫn Cài Đặt Lần Đầu (Sau Khi Clone Về Máy)

Dự án chạy trực tiếp trên **Windows, macOS và Linux** (không cần WSL2 hay Docker). Yêu cầu máy đã cài **Git** và **Miniconda / Anaconda**.

### Bước 1: Clone repository về máy
```bash
git clone https://github.com/thangngoc566/neurips2026-smart-buildings.git
cd neurips2026-smart-buildings
```

### Bước 2: Tạo môi trường Conda chuẩn (`Python 3.12`)
> **Lưu ý quan trọng:** Phải dùng đúng file `environment.yml` có sẵn để `conda` cài `Python 3.12` và `pip` ghim đúng phiên bản `numpy==2.0.2` + `numba==0.60.0` khớp với máy chấm của Kaggle (nếu dùng `numpy >= 2.1` hoặc `Python 3.13` sẽ lỗi `numba`!).

```bash
conda env create -f environment.yml
conda activate smart-buildings
```

Kiểm tra cài đặt thành công (kết quả chuẩn phải in ra `2.0.2 0.60.0`):
```bash
python -c "import numpy, numba, smart_buildings; print(numpy.__version__, numba.__version__)"
```

### Bước 3 (Tùy chọn): Cài thêm PyTorch nếu bạn làm mô hình Học máy / RL
`torch` không ghi đè `numpy 2.0.2` nên an toàn để cài thêm vào môi trường `smart-buildings`:
```bash
# Nếu máy không có GPU mạnh (chỉ test/suy luận CPU):
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Hoặc nếu máy có GPU NVIDIA hỗ trợ CUDA:
pip install torch
```

---

## 3. Các Lệnh Chạy Thử & Chấm Điểm Cục Bộ (Local Benchmark)

Luôn kích hoạt môi trường `conda activate smart-buildings` ở thư mục gốc của repo trước khi chạy lệnh.

### 3.1. Xem thông tin không gian trạng thái / hành động của 1 kịch bản
```bash
python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1
```

### 3.2. Chạy thử nhanh (Smoke Test — 1 ngày = 288 bước, chỉ mất vài giây)
Dùng lệnh này mỗi khi vừa viết/sửa code để kiểm tra code không văng lỗi:
```bash
python -m smart_buildings.evaluate --policies transfer pid_water --buildings building_train_1 --weathers fairbanks_1 --steps 288
```
*(Cảnh báo: Kết quả chạy ở `--steps 288` chỉ dùng để test lỗi code, **tuyệt đối không dùng để so điểm tốt/xấu** vì bỏ qua chu kỳ ngày nghỉ và không khớp thang đo 8,640 bước).*

### 3.3. Chấm điểm chuẩn Local Leaderboard (Đủ 30 ngày = 8,640 bước)
Chạy trên 1 kịch bản đủ 8,640 bước và so điểm với 4 bộ điều khiển mẫu của ban tổ chức:
```bash
python -m smart_buildings.evaluate --policies transfer --buildings building_train_1 --weathers fairbanks_1 --results-dir results/dev_run
python score_leaderboard.py results/dev_run --policy transfer
```

Chạy đánh giá đầy đủ trên **toàn bộ 30 kịch bản huấn luyện** (thước đo chuẩn trước khi quyết định submit lên Kaggle):
```bash
python -m smart_buildings.evaluate --policies transfer --results-dir results/full_30
python score_leaderboard.py results/full_30 --policy transfer --expect 30
```

### 3.4. Sinh thêm tòa nhà & kịch bản mới để huấn luyện / chống Overfit
6 tòa nhà có sẵn chỉ là mẫu khởi đầu; các tòa nhà chấm thi ẩn trên Kaggle được sinh ngẫu nhiên từ cùng bộ generator này:
```bash
# Sinh thêm 10 tòa nhà mới từ seed 500-509 (lưu vào smart_buildings/buildings/)
python -m smart_buildings.run_floor_generator --start-seed 500 --count 10 --no-pdf

# Kết hợp tòa nhà mới với thời tiết thành kịch bản chạy được
python -m smart_buildings.run_scenario_generator --buildings building_0500 building_0501 --weathers fairbanks_1 phoenix_6
```

---

## 4. Cấu Trúc Thư Mục Dự Án

```text
.
├── environment.yml              # Cấu hình tạo môi trường Conda Python 3.12 chuẩn
├── pyproject.toml               # Khai báo thư viện ghim khớp 100% với Kaggle Docker Image
├── train_ppo.py                 # [CỦA NHÓM] Script huấn luyện mạng GNN bằng thuật toán PPO
├── kaggle_submit.py             # [CỦA NHÓM] File đóng gói tự động để nộp lên Kaggle Notebook
├── score_leaderboard.py         # Script tính điểm Leaderboard MAE duy nhất từ thư mục kết quả
├── baseline_returns.json        # Điểm chuẩn 8,640 bước của 4 baseline trên 30 kịch bản
├── kaggle_evaluation/           # Bộ thư viện giả lập cổng chấm điểm trên Kaggle Notebook
│   └── smart_buildings_inference_server.py
└── smart_buildings/
    ├── ml/                      # [CỦA NHÓM] Khối AI / Deep Learning đa tòa nhà
    │   ├── feature_extractor.py # Chuyển vector obs bất kỳ thành đồ thị Global-AHU-Zone chuẩn hóa
    │   └── residual_gnn.py      # Mạng Đồ thị Dị thể Phần dư (ResidualHeteroGNN) thuần PyTorch
    ├── baselines/               # Các bộ điều khiển mẫu & các Policy của nhóm
    │   ├── team_v1.py           # [CỦA NHÓM] Bộ điều khiển vật lý nền tảng v1 (đã khử dao động)
    │   ├── team_gnn.py          # [CỦA NHÓM] Policy AI kết hợp TeamV1 + ResidualHeteroGNN
    │   ├── transfer_policy.py   # ĐỌC ĐẦU TIÊN: Chứa tài liệu chi tiết về Action/Obs & các bẫy!
    │   ├── pid_plus.py          # Baseline mạnh nhất của BTC (pid_water)
    │   ├── pid.py               # Điều khiển tỷ lệ cơ bản
    │   ├── fixed_setpoint.py    # Giữ cố định 1 dải nhiệt độ 24/7
    │   └── bang_bang.py         # Bật/tắt đơn giản quanh ngưỡng nhiệt
    ├── smart_control/           # Lõi giả lập nhiệt động lực học tòa nhà, thiết bị & hàm thưởng
    ├── buildings/               # Cấu hình YAML của 6 tòa nhà mẫu (train 1, 2, 4, 5, 7, 8)
    ├── weather/                 # Dữ liệu thời tiết thực tế năm 2023 của 6 trạm khí tượng
    ├── training_scenarios/      # 30 kịch bản (tòa nhà × thời tiết) dựng sẵn file config.gin
    ├── evaluate.py              # Script chạy mô phỏng đánh giá Policy (chứa từ điển POLICY_MAP)
    ├── run_environment.py       # Kiểm tra nhanh cấu trúc 1 kịch bản
    ├── run_floor_generator.py   # Công cụ sinh thêm mặt bằng tòa nhà ngẫu nhiên
    └── run_scenario_generator.py# Công cụ ghép tòa nhà × thời tiết thành kịch bản
```

![Sự biến thiên mặt bằng và phân vùng AHU giữa các tòa nhà](images/floorplan_variability.png)

---

## 5. Hướng Dẫn Viết Policy Mới & 4 "Cái Bẫy" Bắt Buộc Phải Nhớ

### 5.1. Cách viết Policy riêng của bạn (Tránh sửa đè code nhau!)
**Đừng cả 3 người cùng sửa trực tiếp vào `transfer_policy.py`!** Thay vào đó:
1. Tạo 1 file mới trong `smart_buildings/baselines/` (ví dụ `smart_buildings/baselines/my_v1_policy.py`).
2. Viết một class có đúng 2 phương thức `__init__` và `get_action` (không cần kế thừa class nào khi test bằng `evaluate.py`; khi nộp Kaggle chỉ cần bọc nhẹ sang `kaggle_evaluation`):

```python
import numpy as np

class MyV1Policy:
    name = "my_v1"

    def __init__(self, building_meta_data, action_spec):
        # Hàm này chỉ chạy 1 LẦN khi bắt đầu kịch bản mới (tòa nhà mới).
        # Hãy parse toàn bộ chỉ mục (indices), sơ đồ AHU-Zone tại đây!
        self.meta = building_meta_data
        self.action_spec = action_spec
        self.n_discrete = int(building_meta_data["n_discrete_action"])
        self.n_continuous = int(building_meta_data["n_continuous_action"])

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        # Hàm này được gọi 8,640 LẦN mỗi kịch bản (cần chạy nhanh, < 10ms/bước).
        cont = np.zeros(self.n_continuous, dtype=np.float32)  # thuộc [-1.0, 1.0]
        disc = np.ones(self.n_discrete, dtype=np.int32)       # thuộc {0, 1}
        return {
            "continuous_action": cont,
            "discrete_action": disc,
        }
```

3. Mở `smart_buildings/evaluate.py`, import class của bạn và thêm 1 dòng vào `POLICY_MAP`:
   ```python
   POLICY_MAP = {
       "transfer": TransferPolicy,
       "my_v1": MyV1Policy,  # <-- thêm key của bạn để gọi bằng --policies my_v1
       ...
   }
   ```

### 5.2. BỐN "CÁI BẪY" KỸ THUẬT (Đọc kỹ docstring trong `transfer_policy.py`!)
1. **Không gian `continuous_action` xếp đan xen (`interleaved`), KHÔNG gom theo nhóm:**
   * Tuyệt đối không đoán hay gán cứng vị trí mảng! Bắt buộc đọc vị trí từ `building_meta_data["temp_indices"]`, `["pressure_indices"]`, `["recirculation_indices"]`, `["water_indices"]`, và `["zone_action_indices"]` (ánh xạ qua `ahu_zone_assignments`: `room_N` tương ứng `VAV_N`).
   * Tương tự với `obs`: tra tên cảm biến qua `building_meta_data["observation_field_names"]` một lần trong `__init__`.
2. **Giá trị `0.0` trong `continuous_action` KHÔNG PHẢI LÀ TẮT:**
   * Miền liên tục được chuẩn hóa vào `[-1, 1]`, nên `0.0` tương ứng **mở 50% van / nằm chính giữa dải nhiệt**! Muốn đóng van sưởi (`reheat`) phải ghi `-1.0`.
3. **Cụm `AHU` CHỈ LÀM LẠNH, toàn bộ SƯỞI ẤM nằm ở `HWS` + van `reheat` từng phòng:**
   * Nhiệt độ gió ra khỏi AHU tuân theo công thức vật lý: `supply_air = min(mixed_air, setpoint)`. Ở xứ lạnh (như `fairbanks` âm 40°C), gió trộn đã lạnh hơn mức tối thiểu 285 K nên setpoint nhiệt độ AHU hoàn toàn vô tác dụng — lúc này đòn bẩy thật sự là nhiệt độ nước nóng `HWS` và van `reheat` của từng hộp `VAV`!
4. **Phạt bậc hai không giới hạn khi lệch nhiệt độ `> 5 K` & Cấm ăn gian tên kịch bản:**
   * Nếu bỏ mặc 1 phòng có người lệch quá `5°C` khỏi dải thoải mái, điểm phạt tăng theo **bình phương không trần** và phá hỏng điểm cả kịch bản.
   * Trên môi trường chấm ẩn, không có tên trạm thời tiết hay ID tòa nhà — mọi thông tin khí hậu phải tự suy luận từ cảm biến nhiệt độ ngoài trời (`outside_air_temperature_sensor`) và phản hồi nhiệt của tòa nhà.

---

## 6. Kiến Trúc Giải Pháp Hiện Tại Của Nhóm & Cách Huấn Luyện / Nộp Bài

Hệ thống hiện tại của nhóm gồm **3 tầng kết hợp Vật lý + AI Đồ thị** (đã có điểm thực tế trên Leaderboard):

1. **Tầng 1 — Bộ điều khiển Vật lý nền tảng (`smart_buildings/baselines/team_v1.py`):**
   * Đọc trực tiếp cờ `comfort_mode_now` / `comfort_mode_soon` để làm mát/sưởi sớm trước giờ mở cửa.
   * Khử hoàn toàn dao động quá lạnh ở xứ nóng, giảm áp suất quạt tiết kiệm điện và tự ngắt lò hơi `HWS` mùa hè.
2. **Tầng 2 — Bộ trích xuất Đồ thị Đa Tòa Nhà (`smart_buildings/ml/feature_extractor.py`):**
   * Đổi vector `obs` có độ dài thay đổi tùy tòa nhà về 3 tensor chuẩn hóa cố định số cột: `global_feat (12,)`, `ahu_feats (K, 10)`, `zone_feats (V, 10)` và cạnh nối `zone_to_ahu (V,)`.
3. **Tầng 3 — Mạng Đồ thị Phần dư & Huấn luyện PPO (`residual_gnn.py`, `team_gnn.py`, `train_ppo.py`):**
   * Mạng `ResidualHeteroGNN` truyền tin 2 chiều `Zone <-> AHU <-> Global`, xuất lượng tinh chỉnh nhỏ `Delta_a` cộng thêm lên `TeamV1Policy`.

### Các lệnh làm việc với Model của nhóm
```bash
# 1. Chạy thử Policy vật lý (team_v1) và Policy AI (team_gnn) trên máy (Smoke Test 1 ngày):
python -m smart_buildings.evaluate --policies team_v1 team_gnn --buildings building_train_8 --weathers singapore_7 --steps 288

# 2. Chạy thử vòng lặp huấn luyện PPO nhanh trên máy cá nhân (~30 giây):
python train_ppo.py --iters 2 --rollout-steps 72

# 3. Huấn luyện đầy đủ trên GPU Kaggle (Notebook 'SB2026 - Team Model Training (GPU)'):
python train_ppo.py --all-scenarios --iters 60 --rollout-steps 288 --save-path /kaggle/working/residual_gnn.pt

# 4. Kiểm tra file đóng gói nộp bài Kaggle trên máy cá nhân:
python kaggle_submit.py
```
*(Khi tải file `.pt` từ mục Output của Kaggle bằng Chrome/Edge, trình duyệt tự đổi đuôi thành `residual_gnn.zip` — **đừng giải nén**, chỉ cần đổi tên đuôi `.zip` lại thành `.pt` rồi bỏ vào `checkpoints/residual_gnn.pt`!).*

---

## 7. Lộ Trình 45 Phút Nắm Bắt Từ Con Số 0 (Dành Cho Thành Viên Mới)

Nếu bạn vừa vào nhóm và chưa biết gì về đề thi, hãy làm đúng 4 bước theo thứ tự sau:

1. **Bước 1 (10 phút) — Hiểu đề bài & thiết bị:** Đọc Mục 1 của file này + đọc phần giải thích bằng chữ ở đầu file `smart_buildings/baselines/transfer_policy.py` (dòng 1–152).
2. **Bước 2 (15 phút) — Dựng môi trường & chạy thử:** Làm theo Mục 2 để cài Conda `smart-buildings` + `torch`, sau đó chạy lệnh Smoke Test ở Mục 6 để tận mắt thấy biểu đồ nhiệt độ được sinh ra trong thư mục `smart_buildings/results/`.
3. **Bước 3 (15 phút) — Đọc luồng code hiện tại của nhóm theo đúng thứ tự:**
   `team_v1.py` *(hiểu cách điều khiển vật lý)* ➔ `feature_extractor.py` *(hiểu cách gom dữ liệu từng phòng)* ➔ `residual_gnn.py` & `team_gnn.py` *(hiểu cách mạng AI tinh chỉnh)* ➔ `train_ppo.py` *(hiểu cách train)*.
4. **Bước 4 (5 phút) — Kết nối Kaggle của nhóm:**
   * Hoàn tất xác minh SĐT + Danh tính (*Persona*) trên Kaggle và bấm **Accept** lời mời vào Team của nhóm.
   * Xem 2 Notebook dùng chung của nhóm trên Kaggle:
     * `SB2026 - Team Model Training (GPU)`: Dùng để bật GPU + Internet train ra trọng số `.pt`.
     * `SB2026 - Team Official Submission`: Dùng để tắt Internet, gắn trọng số `.pt` và dán `kaggle_submit.py` bấm Submit.

### Gợi ý chia 3 hướng cải tiến độc lập cho 3 thành viên (không đụng code nhau)
* **Hướng A (Tối ưu Điều khiển Vật lý & Năng lượng):** Cải tiến `team_v1.py` (hoặc viết `team_v2.py`) — tối ưu căn sát biên nhiệt độ theo mùa, tối ưu tỷ lệ gió tươi `Economizer` và giảm điện quạt/bơm giờ cao điểm.
* **Hướng B (Nâng cấp Kiến trúc Đồ thị & Chuỗi thời gian):** Nâng cấp `feature_extractor.py` và `residual_gnn.py` — thêm cạnh truyền nhiệt giữa các phòng kề vách nhau từ `zone_map`, thêm lớp nhớ lịch sử `GRU`/`Attention` để tự nhận diện độ dày tường tòa nhà mới.
* **Hướng C (Mở rộng Dữ liệu & Chiến lược Huấn luyện RL):** Nâng cấp `train_ppo.py` — dùng `run_floor_generator.py` sinh thêm 20–50 tòa nhà mới để train chống overfit, thử nghiệm tinh chỉnh cả nhánh làm mát khi train dài 200–500 vòng trên GPU Kaggle.

---

## 8. Quy Tắc Phối Hợp Git Cho Nhóm 3 Người

1. **Tuyệt đối giữ repo ở chế độ `Private`:** Không fork công khai hay copy code sang repo Public (vi phạm luật *Private Sharing* của Kaggle sẽ bị loại cả đội).
2. **Không code thẳng trên nhánh `main`:**
   * Trước khi bắt đầu làm việc mỗi ngày:
     ```bash
     git checkout main
     git pull origin main
     git checkout -b feat/<ten-ban>-<ten-tinh-nang>
     ```
   * Sau khi test chạy mượt bằng Smoke Test (`--steps 288`):
     ```bash
     git add .
     git commit -m "Mo ta ngan gon thay doi va diem local neu co"
     git push -u origin feat/<ten-ban>-<ten-tinh-nang>
     ```
   * Lên GitHub tạo **Pull Request** vào `main` để đồng đội nắm được thay đổi.
3. **Không đẩy file rác / file nặng lên Git:**
   * Các thư mục `results/`, `checkpoints/` và file trọng số `*.pt`, `*.pth`, `*.ckpt`, `*.onnx` đã được chặn trong `.gitignore`.
   * Nếu train ra model weights tốt, hãy đặt tên rõ phiên bản (ví dụ `gnn_v2_score0.041.pt`) và tải lên **Google Drive chung** hoặc **Private Kaggle Dataset** của nhóm.
   * Nếu tự sinh hàng chục tòa nhà mới để train trên máy cá nhân, lưu sang thư mục riêng ngoài vùng track hoặc xóa trước khi `git add` để repo luôn gọn nhẹ.
4. **Cập nhật bản vá từ Ban tổ chức (nếu có):**
   * Repo gốc của ban tổ chức được lưu dưới tên remote `upstream`. Khi cần kéo bản vá lỗi mới từ BTC:
     ```bash
     git fetch upstream
     git merge upstream/main
     ```

---

## 9. Local development and evaluation

Run these commands from the repository root with the project's Python environment.
`training_runs/manifest.json` defines the exact train, validation, and local
holdout scenarios prepared by `prepare_training.py`.

The frozen reference for the thermal/MPC work is
`configs/policies/pid_kp035.json`. It points to a standalone snapshot of the
already-exported PID policy with `kp=0.35`, verified by its SHA-256 hash. Editing
the live PID implementation does not change this reference.

```bash
# Short local smoke test on two train scenarios; this is not a final score.
python -m smart_buildings.run_experiment --split train --steps 288 --scenarios 2 --workers 2 --output training_runs/local_smoke_v1

# Diagnose sensor/action timing on one train scenario before fitting dynamics.
python -m smart_buildings.audit_alignment --output training_runs/alignment_v1

# Full validation: all 15 validation scenarios, 8640 steps per scenario.
python -m smart_buildings.run_experiment --split validation --workers 2 --output training_runs/local_validation_v1
```

The evaluator writes `scores.csv`, `ranking.json`, run fingerprints, progress,
and per-scenario summaries. It measures policy inference separately from
simulator time. Short runs and scenario subsets are restricted to train;
validation and local holdout require complete 8640-step episodes. Every policy
in a comparison must complete exactly the same expected scenarios.

Pass multiple frozen policy JSON files with `--policy` to compare them in one
run. Choose a new output directory whenever code, model artifacts, or inputs
change; completed results are reused only when their fingerprints match.

The alignment audit saves `report.json`, `trace.csv`, and
`diagnostic_trace.npz`. Its physical simulator temperatures are privileged,
diagnostic-only values: they must never be used as deployed policy inputs or
mixed into the normal training dataset. Preserve observation/action history
when preparing thermal-model data, and verify the measured sensor delay first.

Local validation guides development. Kaggle submissions are reserved for
selected candidates after local checks and export parity checks.

### Thermal model and MPC pipeline

The thermal branch uses a shared regularized linear dynamics model and a
small receding-horizon search around the frozen PID. The planner compares
baseline, economy, comfort and preconditioning actions, accounting for the
audited one-step temperature-sensor delay. Models consume public observations,
metadata and history only. Outside weather is held constant within a forecast;
no future weather strip is read at inference.

```bash
# 1. Collect train-only episodes under PID and bounded exploration.
python -m smart_buildings.collect_rollouts --output training_runs/thermal_data_v1 --steps 2016 --scenarios 5 --profiles baseline explore --workers 4

# 2. Fit dynamics and reward-component proxies. Select regularization by
#    holding out whole buildings INSIDE train; competition validation is unused.
python -m smart_buildings.fit_thermal --dataset training_runs/thermal_data_v1 --output training_runs/thermal_v2

# 3. Embed inference source, coefficients and configuration into one policy.
python -m smart_buildings.export_mpc --model training_runs/thermal_v2/model.npz --config configs/mpc.yaml --output training_runs/mpc_v1 --name thermal_mpc

# 4. Smoke-test the EXACT exported artifact beside the frozen PID.
python -m smart_buildings.run_experiment --policy configs/policies/pid_kp035.json training_runs/mpc_v1/policy.json --split train --steps 288 --scenarios 2 --workers 4 --output training_runs/mpc_smoke_v1

# 5. Compare both artifacts on all 15 validation scenarios at full length.
python -m smart_buildings.run_experiment --policy configs/policies/pid_kp035.json training_runs/mpc_v1/policy.json --split validation --workers 4 --output training_runs/mpc_validation_v1
```

Choose fresh output directories when changing code/configuration. Collection
and fitting refuse validation/holdout datasets. Raw collection keeps all
observations and commands; the fitter aligns delayed temperature targets with
the previous command and aligns cost targets with post-action temperatures.
Forecast MAE in the model report is diagnostic, not the competition metric.

The exporter creates `submission_policy.py`, `submission_notebook.ipynb`,
`policy.json` and `export.json`. Weights and configuration are embedded in the
standalone source, so the local runner evaluates the same inference code as
the notebook. Per-scenario summaries include planner fallback/mode counts and
policy latency. The original PID submission remains the reference until a
candidate demonstrates a better complete local validation score.

### V3 adaptive dynamics and independent AHU control

V3 keeps the V2 shared model as a prior. Optional recursive least squares learns
a small residual model for each zone using only already-revealed temperature
transitions. At observation t the update uses action t-2, accounting for the
audited sensor delay. Simulated MPC forecasts never update the adaptive fit;
resetting a policy clears all episode-specific learning.

Optional local search changes one AHU and its zones at a time. It considers
economy, comfort, preconditioning, rest and assist actions, coordinates the
shared water pump, and limits the number of candidate forecasts per step.
The original planner and frozen V2 artifact retain their existing defaults.

The three configurations `configs/mpc_v3_{adaptive,local,combined}.yaml` isolate
adaptation, local search, and their combination. The experiment driver first
runs a train-only leave-building-out forecast diagnostic, compares all three
exports with V2 on five train scenarios, and confirms a qualified winner on all
15 train scenarios. These are seven-day development runs, not final scores.
With `--validate-winner`, only a candidate passing both train gates runs the
complete 15-scenario, 30-day local validation. The driver never submits to Kaggle.

The V3 commands below require the original local scripts in `training_runs/v3_round/`. A fresh clone does not include those scripts.

```powershell
.\.venv\Scripts\python.exe -u training_runs\v3_round\run_v3.py --workers 4 --validate-winner

# In a second terminal, monitor the existing job without starting another run.
powershell -ExecutionPolicy Bypass -File .\training_runs\v3_round\watch_progress.ps1
```

Progress and logs are under `training_runs/v3_round`. Train results go to
`training_runs/mpc_v3_train_screen` and `training_runs/mpc_v3_train_confirmation`;
qualified validation results go to `training_runs/mpc_validation_v3`.
V2 remains the validated reference until a complete comparison supports V3.

### V4 architecture experiments

Run these commands from the repository root with the existing virtual environment.

```powershell
.\.venv\Scripts\python.exe -u .\run_mpc_v4.py --workers 4

# A second terminal only observes the existing run.
.\.venv\Scripts\python.exe .\run_mpc_v4.py --watch
```

The driver verifies the frozen Public30 Fast control, fits bounded Ridge models
on the same 60 public training rollouts with equal building weights, and freezes
seven independent ablations. Existing Fast source, weights and notebook stay
unchanged.

| Variant | Change relative to Fast |
| --- | --- |
| `water` | Demand-based shared water coordination |
| `state` | Global and local candidates use the same delay-corrected state |
| `planner` | Both planner changes |
| `cost` | Constrained reward-component coefficients only |
| `thermal` | Constrained thermal prior only |
| `physical` | Both constrained model parts and both planner changes |
| `guarded` | Physical variant plus a causal per-zone RLS confidence gate |

Smoke checks cover two training scenarios for 288 steps and are execution
checks only. Every policy then runs all 15 generated validation scenarios for
8,640 steps each. Selection requires zero fallbacks and the mean of per-scenario
mean/P95 inference latency at most 1.25 times Fast. Reports include paired
building/climate results. Fast and the selected policy then run the existing
10 local holdout scenarios; if Fast wins, only Fast is run there. Those weather
strips were inspected in earlier experiments, so this is an additional local
check, not a pristine unseen-weather holdout. No Kaggle submission is made.

Results and logs are in `training_runs/mpc_v4_round`. Completed full episodes
can be reused when resuming the same protocol. Incomplete episodes restart.
Keep simulator/evaluator code, dependencies and inputs unchanged during a run;
the frozen policy bundle pins inference separately from the runtime fingerprint.
The evaluator stores exact reward components, action changes and aggregated
causal one-step prediction errors without recomputing reward. Constrained
prior stability checks concern HVAC-off temperature contrast only, not the
stability of the entire adaptive controller. Gateway runtime remains a separate
release check.

### V5 zone-control experiments

Two standalone candidates replace the mean-AHU feedback restriction:

- `zone_v5_demand`: per-zone PI requests, hysteresis, anti-windup and a shared
  demand allocator that can activate every needed AHU. The allocator minimizes
  feasible pressure for its airflow target and coordinates reheat/hot water.
- `zone_v5_adaptive`: the same allocator with a four-parameter model and
  disturbance estimate per zone, learned causally online. A short inverse
  forecast chooses heat requests; PI remains the backup during model warm-up
  or when identification lacks confidence. No offline fitted model is required.

Room area, AHU capacity and coil Kv are engineering priors where the public
metadata omits them. Commanded tank temperature is not treated as immediately
available hot water. Only public metadata, sensor history and applied actions
are used; models reset for every episode.

```powershell
.\.venv\Scripts\python.exe .\run_zone_v5.py --workers 1

# Observe the existing job in a second terminal.
.\.venv\Scripts\python.exe .\run_zone_v5.py --watch
```

The driver waits for V4 holdout to finish and release its lock. It also waits
when Windows commit headroom is below 6 GiB per worker, available RAM below
1.5 GiB, or free disk space below 2 GiB on C / 5 GiB on the workspace drive.
Temporary and compilation caches are directed to `.cache/zone_v5` on D; Windows
still manages its own pagefile separately.

Six new execution smoke episodes cover three TRAIN scenarios for 864 steps.
The two candidates then run 30 new full validation episodes. The existing 15
Fast reference episodes are verified against their original signatures, frozen
inputs, simulator and dependency identity, and reused without rewriting or
rerunning them. Reports include matched scores, climate/building regressions,
reward components and descriptive inference timings. The driver does not use
holdout scores to tune V5 or submit anything to Kaggle.

Artifacts and progress are under `training_runs/zone_v5_round`. Offline
`verify_zone_v5.py` checks frozen/live parity and the 9-AHU counterexample; its
report is diagnostic only and must not be interpreted as a simulator score.
