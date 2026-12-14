"""Nhận dạng hệ thống nhiệt động lực hai thang thời gian (`OnlineThermalID` — Dual-Timescale Residual RLS).

Kết hợp hai tầng bù trừ chuẩn xác cho bài toán tòa nhà có thông số vật liệu ẩn:
1. Thang thời gian chậm (Prior-Regularized Forgetting-Factor RLS, `lam = 0.992`):
   nhận dạng từ chuỗi thực nghiệm các tham số vật lý cố hữu `[U_ext, U_mass, Q_occ_delta, Q_base]`
   cho từng phòng `z` với hồi quy nhân quả 2 bước (`action_{t-2}` vs `obs_t - obs_{t-1}`).
2. Thang thời gian nhanh (Fast Residual Disturbance Observer, `alpha = 0.40`):
   theo dõi phần nhiễu nhanh chưa mô hình hóa (`q_res`: truyền nhiệt vách ngăn nội thất,
   trộn khí ngẫu nhiên, bức xạ thay đổi), sao cho `q_ext_dual = U_ext*(OAT - Tz) + q_res`
   giữ nguyên độ chính xác 5 phút của `TeamV2 v4.2` nhưng tự động thích nghi theo độ dẫn vỏ `U_ext`.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class OnlineThermalID:
    """Bộ nhận dạng RLS hai thang thời gian cho tham số nhiệt từng phòng."""

    def __init__(
        self,
        zone_area: np.ndarray,
        zone_ext_p: np.ndarray,
        g_air: np.ndarray,
        u_mass_nom: np.ndarray,
        occ_int_w_per_m2: float = 10.0,
        unocc_int_w_per_m2: float = 2.0,
        forgetting_factor: float = 0.992,
        prior_leak: float = 0.002,
        res_alpha: float = 0.40,
    ) -> None:
        self.zone_area = np.asarray(zone_area, dtype=np.float64)
        self.zone_ext_p = np.asarray(zone_ext_p, dtype=np.float64)
        self.g_air = np.asarray(g_air, dtype=np.float64)
        self.u_mass_nom = np.asarray(u_mass_nom, dtype=np.float64)
        self.n_zones = int(len(self.zone_area))
        self.occ_int_w_per_m2 = float(occ_int_w_per_m2)
        self.unocc_int_w_per_m2 = float(unocc_int_w_per_m2)
        self.lam = float(forgetting_factor)
        self.prior_leak = float(prior_leak)
        self.res_alpha = float(res_alpha)

        self.power_scale = np.maximum(1000.0, 100.0 * self.zone_area)
        u_ext_0 = np.maximum(10.0, 9.0 * self.zone_ext_p)
        q_occ_delta_0 = (self.occ_int_w_per_m2 - self.unocc_int_w_per_m2) * self.zone_area
        q_base_0 = self.unocc_int_w_per_m2 * self.zone_area

        if self.n_zones > 0:
            self.theta_0 = np.stack(
                [
                    20.0 * u_ext_0 / self.power_scale,
                    2.0 * self.u_mass_nom / self.power_scale,
                    q_occ_delta_0 / self.power_scale,
                    q_base_0 / self.power_scale,
                ],
                axis=-1,
            ).astype(np.float64)
            p_diag = np.array([0.50, 0.25, 0.20, 0.20], dtype=np.float64)
            self.P_0 = np.broadcast_to(np.diag(p_diag), (self.n_zones, 4, 4)).copy()
        else:
            self.theta_0 = np.zeros((0, 4), dtype=np.float64)
            self.P_0 = np.zeros((0, 4, 4), dtype=np.float64)

        self.reset()

    def reset(self) -> None:
        self.theta = self.theta_0.copy()
        self.P = self.P_0.copy()
        self.q_res = np.zeros(self.n_zones, dtype=np.float64)
        self.n_updates = 0
        self.last_pred_err_k = np.zeros(self.n_zones, dtype=np.float64)
        self.ema_abs_err_k = np.zeros(self.n_zones, dtype=np.float64)

    def get_state(self) -> dict[str, Any]:
        return {
            "theta": self.theta.copy(),
            "P": self.P.copy(),
            "q_res": self.q_res.copy(),
            "n_updates": int(self.n_updates),
            "last_pred_err_k": self.last_pred_err_k.copy(),
            "ema_abs_err_k": self.ema_abs_err_k.copy(),
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self.theta = np.array(state["theta"], dtype=np.float64).copy()
        self.P = np.array(state["P"], dtype=np.float64).copy()
        self.q_res = np.array(state.get("q_res", np.zeros(self.n_zones)), dtype=np.float64).copy()
        self.n_updates = int(state["n_updates"])
        self.last_pred_err_k = np.array(state["last_pred_err_k"], dtype=np.float64).copy()
        self.ema_abs_err_k = np.array(state["ema_abs_err_k"], dtype=np.float64).copy()

    def confidence(self) -> float:
        """Độ tin cậy [0, 1] tăng dần trong ~4 giờ (48 bước cập nhật) đầu episode."""
        return float(np.clip((self.n_updates - 8) / 48.0, 0.0, 1.0))

    def _q_int_nom(self, cmode: bool) -> np.ndarray:
        rate = self.occ_int_w_per_m2 if cmode else self.unocc_int_w_per_m2
        return rate * self.zone_area

    def _physical_params(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.n_zones == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty, empty
        u_ext = np.clip(self.theta[:, 0] * self.power_scale / 20.0, 0.0, 40.0 * self.zone_ext_p + 200.0)
        u_mass = np.clip(
            self.theta[:, 1] * self.power_scale / 2.0,
            0.25 * self.u_mass_nom,
            3.0 * self.u_mass_nom,
        )
        q_delta_nom = (self.occ_int_w_per_m2 - self.unocc_int_w_per_m2) * self.zone_area
        q_occ_delta = np.clip(
            self.theta[:, 2] * self.power_scale,
            -0.5 * q_delta_nom,
            3.0 * q_delta_nom + 500.0,
        )
        q_base = np.clip(
            self.theta[:, 3] * self.power_scale,
            -80.0 * self.zone_area - 500.0,
            80.0 * self.zone_area + 500.0,
        )
        return u_ext, u_mass, q_occ_delta, q_base

    def predict_next_temp(
        self,
        prev_tz: np.ndarray,
        t_mass_prev: np.ndarray,
        oat_k: float,
        c_air: np.ndarray,
        t_sup: np.ndarray,
        reh_w: np.ndarray,
        cmode: bool,
    ) -> np.ndarray:
        """Dự báo 1 bước T_z bằng mô hình Dual-Timescale TRƯỚC khi quan sát `tz_obs`."""
        if self.n_zones == 0:
            return np.empty(0, dtype=np.float64)
        u_ext, _, _, _ = self._physical_params()
        q_ext_dual_pre = np.clip(u_ext * (oat_k - prev_tz) + self.q_res, -120000.0, 120000.0)
        q_int_2 = self._q_int_nom(cmode)
        return (
            self.g_air * prev_tz
            + self.u_mass_nom * t_mass_prev
            + c_air * t_sup
            + reh_w
            + q_ext_dual_pre
            + q_int_2
        ) / (self.g_air + self.u_mass_nom + c_air)

    def update(self, rls_inputs: dict[str, Any]) -> float | None:
        """Cập nhật RLS chậm + phần dư nhanh từ đầu vào 2 bước; trả về sai số dự báo pre-update (K)."""
        step_idx = int(rls_inputs["step_idx"])
        prev_tz = rls_inputs["prev_tz"]
        t_mass_obs = rls_inputs["t_mass_obs"]
        if step_idx < 2 or prev_tz is None or t_mass_obs is None or self.n_zones == 0:
            return None

        tz_obs = np.asarray(rls_inputs["tz_obs"], dtype=np.float64)
        prev_tz_arr = np.asarray(prev_tz, dtype=np.float64)
        t_mass_arr = np.asarray(t_mass_obs, dtype=np.float64)
        oat_prev2 = float(rls_inputs["oat_k_prev2"])
        c_air_2 = np.asarray(rls_inputs["prev2_c_air"], dtype=np.float64)
        t_sup_2 = np.asarray(rls_inputs["prev2_t_sup"], dtype=np.float64)
        reh_w_2 = np.asarray(rls_inputs["prev2_reh_w"], dtype=np.float64)
        cmode_2 = bool(rls_inputs["prev2_cmode"])

        # 1. Đo sai số dự báo 1 bước out-of-sample TRƯỚC khi cập nhật với `tz_obs`
        t_pred_pre = self.predict_next_temp(
            prev_tz_arr, t_mass_arr, oat_prev2, c_air_2, t_sup_2, reh_w_2, cmode_2
        )
        pred_err = tz_obs - t_pred_pre
        self.last_pred_err_k = pred_err
        self.ema_abs_err_k = 0.90 * self.ema_abs_err_k + 0.10 * np.abs(pred_err)
        mean_abs_err = float(np.mean(np.abs(pred_err)))

        # 2. Thang thời gian chậm: cập nhật RLS nhân quả (dùng `prev_tz_arr` làm x1)
        q_hvac_2 = c_air_2 * (t_sup_2 - tz_obs) + reh_w_2
        y_raw = np.clip(self.g_air * (tz_obs - prev_tz_arr) - q_hvac_2, -120000.0, 120000.0)
        y_tilde = y_raw / self.power_scale

        x0 = np.clip((oat_prev2 - prev_tz_arr) / 20.0, -4.0, 4.0)
        x1 = np.clip((t_mass_arr - prev_tz_arr) / 2.0, -4.0, 4.0)
        x2 = np.full(self.n_zones, 1.0 if cmode_2 else 0.0, dtype=np.float64)
        x3 = np.ones(self.n_zones, dtype=np.float64)
        x = np.stack([x0, x1, x2, x3], axis=-1)

        y_hat = np.einsum("zi,zi->z", x, self.theta)
        err_w = np.clip(y_tilde - y_hat, -10.0, 10.0)

        px = np.einsum("zij,zj->zi", self.P, x)
        denom = self.lam + np.einsum("zi,zi->z", x, px)
        k_gain = px / np.maximum(1e-6, denom)[:, None]

        self.theta = self.theta + k_gain * err_w[:, None]
        self.P = (self.P - np.einsum("zi,zj->zij", k_gain, px)) / self.lam

        leak = self.prior_leak
        self.theta = (1.0 - 0.5 * leak) * self.theta + (0.5 * leak) * self.theta_0
        self.P = (1.0 - leak) * self.P + leak * self.P_0
        self.P = 0.5 * (self.P + self.P.swapaxes(-1, -2))

        self.theta[:, 0] = np.clip(self.theta[:, 0], 0.0, 20.0 * (40.0 * self.zone_ext_p + 200.0) / self.power_scale)
        self.theta[:, 1] = np.clip(
            self.theta[:, 1],
            2.0 * (0.25 * self.u_mass_nom) / self.power_scale,
            2.0 * (3.0 * self.u_mass_nom) / self.power_scale,
        )
        q_d_lim = np.maximum(500.0, 3.0 * (self.occ_int_w_per_m2 - self.unocc_int_w_per_m2) * self.zone_area)
        self.theta[:, 2] = np.clip(self.theta[:, 2], -0.5 * q_d_lim / self.power_scale, q_d_lim / self.power_scale)
        q_b_lim = 80.0 * self.zone_area + 500.0
        self.theta[:, 3] = np.clip(self.theta[:, 3], -q_b_lim / self.power_scale, q_b_lim / self.power_scale)

        # 3. Thang thời gian nhanh: cập nhật phần dư `q_res` (alpha = 0.40) sau khi đã tách `U_ext*(OAT - prev_tz)`
        u_ext_new, _, _, _ = self._physical_params()
        q_ext_obs = np.clip(
            self.g_air * (tz_obs - prev_tz_arr)
            + self.u_mass_nom * (tz_obs - t_mass_arr)
            - q_hvac_2
            - self._q_int_nom(cmode_2),
            -120000.0,
            120000.0,
        )
        q_res_obs = q_ext_obs - u_ext_new * (oat_prev2 - prev_tz_arr)
        if self.n_updates == 0:
            self.q_res = q_res_obs.copy()
        else:
            self.q_res = (1.0 - self.res_alpha) * self.q_res + self.res_alpha * q_res_obs

        self.n_updates += 1
        return mean_abs_err

    def estimate_q_ext_only(self, tz_obs: np.ndarray, oat_k: float, cmode_now: bool = False) -> np.ndarray:
        """Trả về tổng ngoại tải `q_ext_dual = U_ext*(OAT - Tz) + q_res` khớp quy ước `TeamV2`."""
        del cmode_now
        if self.n_zones == 0:
            return np.empty(0, dtype=np.float64)
        u_ext, _, _, _ = self._physical_params()
        return np.clip(u_ext * (float(oat_k) - tz_obs) + self.q_res, -120000.0, 120000.0)

    def get_thermal_override(
        self,
        tz_obs: np.ndarray,
        oat_k: float,
        static_q_ext: np.ndarray,
        cmode_now: bool = False,
        blend_max: float = 0.50,
    ) -> dict[str, np.ndarray]:
        """Trộn mượt `q_ext_dual` từ RLS hai thang thời gian với `static_q_ext` theo độ tin cậy."""
        w = float(blend_max) * self.confidence()
        if w <= 1e-6 or self.n_zones == 0:
            return {"q_ext": np.asarray(static_q_ext, dtype=np.float64), "u_mass": self.u_mass_nom.copy()}
        q_ext_dual = self.estimate_q_ext_only(np.asarray(tz_obs, dtype=np.float64), float(oat_k), bool(cmode_now))
        return {
            "q_ext": (1.0 - w) * np.asarray(static_q_ext, dtype=np.float64) + w * q_ext_dual,
            "u_mass": self.u_mass_nom.copy(),
        }

    def get_zone_features(self, tz_obs: np.ndarray, oat_k: float, cmode_now: bool = False) -> np.ndarray:
        """Xuất `(V, 4)` đặc trưng vật lý đã nhận dạng cho `HierarchicalGNN`."""
        if self.n_zones == 0:
            return np.zeros((0, 4), dtype=np.float32)
        u_ext, u_mass_rls, _, _ = self._physical_params()
        q_ext_dual = self.estimate_q_ext_only(np.asarray(tz_obs, dtype=np.float64), float(oat_k), bool(cmode_now))
        area = np.maximum(1.0, self.zone_area)
        conf = float(self.confidence())
        u_ext_per_m2 = u_ext / area
        u_mass_ratio = u_mass_rls / np.maximum(1.0, self.u_mass_nom)
        q_ext_per_m2 = q_ext_dual / area
        feats = np.stack(
            [
                np.clip(u_ext_per_m2 / 5.0, -3.0, 3.0),
                np.clip(u_mass_ratio - 1.0, -3.0, 3.0),
                np.clip(q_ext_per_m2 / 50.0, -3.0, 3.0),
                np.full(self.n_zones, conf, dtype=np.float64),
            ],
            axis=-1,
        ).astype(np.float32)
        return np.nan_to_num(feats, nan=0.0, posinf=3.0, neginf=-3.0)
