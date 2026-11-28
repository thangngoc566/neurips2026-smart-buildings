"""File nộp bài chuẩn lên Kaggle Notebook (tự động tương thích cả máy cá nhân & Kaggle).

Cách nộp trên Kaggle:
1. Vào trang cuộc thi -> tab Code -> bấm 'New Notebook'.
2. Ở cột Settings bên phải: TẮT Internet (Internet off).
3. Xóa code mặc định, dán toàn bộ nội dung file này vào 1 ô code duy nhất.
4. Bấm 'Save Version' -> chọn 'Save & Run All (Commit)' (chỉ mất ~15-30 giây kiểm tra nháp).
5. Khi chạy xong, vào tab Output hoặc mục Submissions bấm 'Submit' để chấm điểm thật!
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _setup_paths() -> Path:
    """Tự động tìm đường dẫn smart_buildings và kaggle_evaluation trên cả Kaggle & Local."""
    candidates: list[Path] = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent)
    candidates.extend(
        [
            Path.cwd(),
            Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
            Path("/kaggle/input/neurips-2026-smart-buildings"),
        ]
    )
    if Path("/kaggle/input").exists():
        for p in Path("/kaggle/input").rglob("smart_buildings_inference_server.py"):
            candidates.append(p.parent.parent)

    for root in candidates:
        if (root / "smart_buildings").is_dir() and (root / "kaggle_evaluation").is_dir():
            for path_to_add in (root, root / "kaggle_evaluation"):
                s = str(path_to_add)
                if s not in sys.path:
                    sys.path.insert(0, s)
            return root

    raise FileNotFoundError(
        "Không tìm thấy thư mục smart_buildings và kaggle_evaluation!"
    )


DATA_ROOT = _setup_paths()

from kaggle_evaluation.smart_buildings_inference_server import (  # noqa: E402
    Policy,
    SmartBuildingsInferenceServer,
)
from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy  # noqa: E402


class TeamV1Core(PIDWaterResetPolicy):
    """Bản sao độc lập của TeamV1Policy để dán 1 ô duy nhất lên Kaggle Notebook."""

    USE_SENSOR_BAND = False
    USE_WORST_ZONE = False

    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        names = list(self.field_names)
        self.cmode_now_idx = (
            names.index("comfort_mode_now") if "comfort_mode_now" in names else None
        )
        self.cmode_soon_idx = (
            names.index("comfort_mode_soon") if "comfort_mode_soon" in names else None
        )
        self.oat_indices = [
            i for i, n in enumerate(names) if "outside_air_temperature_sensor" in n
        ]

    def _active_window(self, obs: np.ndarray):
        if self.cmode_now_idx is not None and self.cmode_soon_idx is not None:
            if obs[self.cmode_now_idx] > 0.5 or obs[self.cmode_soon_idx] > 0.5:
                return self.comfort_temp_window
            return self.eco_temp_window
        hour, day = self._get_hour_and_day(obs)
        if day < 5 and self.morning_start_hour <= hour < self.evening_start_hour:
            return self.comfort_temp_window
        return self.eco_temp_window

    def get_action(self, obs: np.ndarray) -> dict[str, Any]:
        low_temp, high_temp = self._active_window(obs)
        oat = float(obs[self.oat_indices[0]]) if self.oat_indices else 293.0

        continuous = np.zeros(self.n_continuous, dtype=np.float32)
        discrete = np.zeros(self.n_discrete, dtype=np.int32)
        any_heating = False
        any_active = False
        self._last_efforts: list[float] = []

        for idx in self.recirculation_indices:
            continuous[idx] = 1.0

        for i, ctrl in enumerate(self.ahu_controllers):
            if not ctrl["zone_obs_indices"]:
                continue

            temps = [
                self._denormalize_zone_temp(obs[j]) for j in ctrl["zone_obs_indices"]
            ]
            avg_temp = float(np.mean(temps))
            max_temp = float(np.max(temps))

            hot_err = min(0.0, high_temp - max_temp)
            cold_err = max(0.0, low_temp - avg_temp)

            for _, obs_idx, action_indices in ctrl["zones"]:
                if not action_indices:
                    continue
                t_z = self._denormalize_zone_temp(obs[obs_idx])
                z_err = self._deadband_error(t_z, low_temp, high_temp)
                full_k = 3.0 if z_err < 0 else 2.0
                damper = min(1.0, abs(z_err) / full_k)

                d_idx = action_indices.get("supply_air_damper_percentage_command")
                if d_idx is not None:
                    continuous[d_idx] = 2.0 * damper - 1.0
                r_idx = action_indices.get("reheat_valve_percentage_command")
                if r_idx is not None:
                    opening = min(1.0, max(0.0, z_err) / self.REHEAT_FULL_K)
                    continuous[r_idx] = 2.0 * opening - 1.0

            state = self.pid_state[i]

            if cold_err > 0.0 and cold_err >= abs(hot_err):
                error = cold_err
                state["integral"] = float(
                    np.clip(
                        state["integral"] + error,
                        -self.integral_limit,
                        self.integral_limit,
                    )
                )
                derivative = error - state["prev_error"]
                state["prev_error"] = error
                u = float(
                    np.clip(
                        self.kp * error
                        + self.ki * state["integral"]
                        + self.kd * derivative,
                        0.0,
                        1.0,
                    )
                )
                continuous[ctrl["temp_idx"]] = 1.0
                self._last_efforts.append(u)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = float(
                        np.clip(2.0 * abs(u) - 1.0, -1.0, 1.0)
                    )
                discrete[ctrl["run_discrete_idx"]] = 1
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = 1.0
                any_active = True
                any_heating = True

            elif hot_err < 0.0:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                zone_hot_max = -hot_err
                target_sat = max(285.0, (high_temp - 1.0) - 3.0 * zone_hot_max)
                u = float(np.clip((target_sat - 285.0) / 10.0 - 1.0, -1.0, 1.0))
                p_frac = float(np.clip((zone_hot_max - 0.5) / 3.0, 0.0, 1.0))

                continuous[ctrl["temp_idx"]] = u
                self._last_efforts.append(u)
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = 2.0 * p_frac - 1.0
                discrete[ctrl["run_discrete_idx"]] = 1
                if ctrl.get("recirc_idx") is not None:
                    continuous[ctrl["recirc_idx"]] = self._recirculation(
                        obs, ctrl, u, low_temp, high_temp
                    )
                any_active = True

            else:
                state["integral"] *= 0.5
                state["prev_error"] = 0.0
                continuous[ctrl["temp_idx"]] = -1.0
                if ctrl["pressure_idx"] is not None:
                    continuous[ctrl["pressure_idx"]] = -1.0
                discrete[ctrl["run_discrete_idx"]] = 0

        shortfall = self._heating_shortfall(obs, low_temp, high_temp)
        any_zone_cold = any(
            self._denormalize_zone_temp(obs[obs_idx]) < low_temp
            for ctrl in self.ahu_controllers
            for _, obs_idx, _ in ctrl["zones"]
        )

        if not any_heating and not any_zone_cold and oat > 289.0:
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = -1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 0
        elif any_heating or any_zone_cold:
            frac = self._water_fraction(shortfall)
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = np.float32(2.0 * frac - 1.0)
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = 1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1
        else:
            if self.water_temp_idx is not None:
                continuous[self.water_temp_idx] = -1.0
            if self.water_pressure_idx is not None:
                continuous[self.water_pressure_idx] = 1.0 if any_active else -1.0
            if 0 <= self.water_discrete_idx < self.n_discrete:
                discrete[self.water_discrete_idx] = 1 if any_active else 0

        return {
            "continuous_action": np.clip(continuous, -1.0, 1.0).astype(np.float32),
            "discrete_action": discrete.astype(np.int32),
        }


class SubmissionPolicy(Policy):
    """Lớp cầu nối đúng chuẩn giao thức SmartBuildingsInferenceServer của Kaggle."""

    def __init__(self, building_meta_data: dict[str, Any], action_spec: Any):
        super().__init__(building_meta_data, action_spec)
        self.controller = TeamV1Core(building_meta_data, action_spec)

    def get_action(self, obs: np.ndarray) -> dict[str, np.ndarray]:
        return self.controller.get_action(obs)


def _prepare_smoke_mount(src_root: Path) -> Path:
    """Tạo thư mục giả lập nhanh 1 kịch bản cho lúc bấm 'Save & Run All' trên Kaggle."""
    smoke_root = Path(tempfile.gettempdir()) / "sb_kaggle_smoke"
    if smoke_root.exists():
        shutil.rmtree(smoke_root)
    sb_dst = smoke_root / "smart_buildings"
    sb_dst.mkdir(parents=True, exist_ok=True)

    for item in (src_root / "smart_buildings").iterdir():
        if item.name == "evaluation_scenarios":
            continue
        os.symlink(item, sb_dst / item.name, target_is_directory=item.is_dir())

    sample_scen = (
        src_root
        / "smart_buildings"
        / "training_scenarios"
        / "building_train_8"
        / "singapore_7"
    )
    eval_dst = sb_dst / "evaluation_scenarios" / "building_train_8"
    eval_dst.mkdir(parents=True, exist_ok=True)
    os.symlink(sample_scen, eval_dst / "singapore_7", target_is_directory=True)
    return smoke_root


if __name__ == "__main__":
    server = SmartBuildingsInferenceServer(SubmissionPolicy)

    if os.getenv("KAGGLE_IS_COMPETITION_RERUN") is not None:
        # Chế độ chấm điểm thật trên tập test ẩn của Kaggle (chạy đủ 8,640 bước)
        server.run()
    elif Path("/kaggle").exists():
        # Chế độ bấm 'Save & Run All (Commit)' trên Kaggle: test nhanh 12 bước (~15 giây)
        os.environ["HEARTH_HOST_SMART_BUILDINGS_MAX_STEPS"] = "12"
        smoke_dir = _prepare_smoke_mount(DATA_ROOT)
        server.run(competition_data_folder=str(smoke_dir))
        print("Kaggle Commit Smoke Test OK -> Sẵn sàng bấm Submit!")
    else:
        # Chế độ kiểm tra nhanh trên máy Windows cá nhân
        from smart_buildings.evaluate import (
            create_building_meta_data,
            load_hybrid_environment,
        )

        scen = (
            DATA_ROOT
            / "smart_buildings"
            / "training_scenarios"
            / "building_train_8"
            / "singapore_7"
        )
        env = load_hybrid_environment(scen / "config.gin")
        env.metrics_path = None
        meta = create_building_meta_data(env, scen)
        pol = SubmissionPolicy(meta, env.action_spec())
        obs, _ = env.reset()
        for _ in range(5):
            obs, _, _, _, _ = env.step(pol.get_action(obs))
        print("Local SubmissionPolicy check OK!")