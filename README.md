# NeurIPS 2026 Smart Buildings Competition — Repository Nhóm

Chào mừng các thành viên! Đây là kho mã nguồn chung (**Private Repository**) của nhóm cho cuộc thi **[NeurIPS 2026 Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/)** trên Kaggle.

> **Tài liệu gốc bằng tiếng Anh của Ban tổ chức** đã được giữ nguyên vẹn tại [README_OFFICIAL.md](README_OFFICIAL.md). Hãy đọc kỹ file này trước để cài đặt đúng môi trường và nắm quy chuẩn làm việc chung của nhóm.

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
├── score_leaderboard.py         # Script tính điểm Leaderboard MAE duy nhất từ thư mục kết quả
├── baseline_returns.json        # Điểm chuẩn 8,640 bước của 4 baseline trên 30 kịch bản
├── kaggle_evaluation/           # Bộ thư viện giả lập cổng chấm điểm trên Kaggle Notebook
│   └── smart_buildings_inference_server.py
└── smart_buildings/
    ├── smart_control/           # Lõi giả lập nhiệt động lực học tòa nhà, thiết bị & hàm thưởng
    ├── baselines/               # Các bộ điều khiển mẫu & nơi đặt các Policy của nhóm
    │   ├── transfer_policy.py   # ĐỌC ĐẦU TIÊN: Chứa tài liệu chi tiết về Action/Obs & các bẫy!
    │   ├── pid_plus.py          # Baseline mạnh nhất có sẵn (pid_water) — nên đọc để học hỏi
    │   ├── pid.py               # Điều khiển tỷ lệ cơ bản
    │   ├── fixed_setpoint.py    # Giữ cố định 1 dải nhiệt độ 24/7
    │   └── bang_bang.py         # Bật/tắt đơn giản quanh ngưỡng nhiệt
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

## 6. Kiểm Thử Luồng Nộp Bài Kaggle (`kaggle_evaluation`)

Khi nộp trên Kaggle Notebook, code của nhóm giao tiếp với container chấm điểm qua `kaggle_evaluation/smart_buildings_inference_server.py`:

```python
from kaggle_evaluation.smart_buildings_inference_server import Policy, SmartBuildingsInferenceServer

class SubmissionPolicy(Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.impl = MyV1Policy(building_meta_data, action_spec)

    def get_action(self, obs):
        return self.impl.get_action(obs)

if __name__ == "__main__":
    server = SmartBuildingsInferenceServer(SubmissionPolicy)
    server.run()
```

---

## 7. Quy Tắc Phối Hợp Git Cho Nhóm 3 Người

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
