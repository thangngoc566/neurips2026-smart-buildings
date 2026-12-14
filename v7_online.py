"""Single-change experiment: compensate TeamV2's delayed forecast with RLS."""


def build(source: str) -> str:
    def insert(anchor, body):
        nonlocal source
        if source.count(anchor) != 1:
            raise ValueError(f"Unexpected TeamV2 state near {anchor}")
        source = source.replace(anchor, body + anchor)

    insert("        self._step_idx = 0", """        self._rls_theta = np.zeros((self.n_zones, 7))
        self._rls_cov = np.tile(2. * np.eye(7), (self.n_zones, 1, 1))
        self._rls_x = None
        self._rls_raw = None
""")
    insert('            "step_idx": int(self._step_idx),', '''            "rls": {k: None if v is None else v.copy() for k, v in (
                ("theta", self._rls_theta), ("cov", self._rls_cov), ("x", self._rls_x), ("raw", self._rls_raw))},
''')
    insert('        self._step_idx = int(state.get("step_idx", 0))', '''        for key in ("theta", "cov", "x", "raw"):
            arr = state["rls"][key]
            setattr(self, "_rls_" + key, None if arr is None else np.array(arr, dtype=float).copy())
''')
    insert("    def _optimize_cool_ahu(", RLS)
    insert("                t_mass_hat = (self.c_mass * self._t_mass_obs", """                t_hat = self._update_pending_forecast(tz_obs, t_hat)
""")
    return source + "\n\nclass TransferPolicy(TeamV2Policy):\n    name = 'v7_online'\n"


RLS = '''
    def _update_pending_forecast(self, measured, raw):
        """Update only the previous forecast whose label has just arrived."""
        error = np.zeros_like(raw)
        if self._rls_x is not None:
            x = self._rls_x
            error = measured - self._rls_raw
            innovation = error - (self._rls_theta * x).sum(axis=1)
            px = np.einsum("nij,nj->ni", self._rls_cov, x)
            # Each step lasts five minutes. Forget at roughly the same
            # wall-clock rate as .995 per 25-minute sample in the probe.
            gain = px / (.999 + (x * px).sum(axis=1, keepdims=True))
            self._rls_theta += gain * np.clip(innovation, -.5, .5)[:, None]
            self._rls_cov = (self._rls_cov - gain[:, :, None] * px[:, None, :]) / .999
        q = (self._prev1_c_air * (self._prev1_t_sup - measured) + self._prev1_reh_w) / self.g_tot
        self._rls_x = np.stack([np.full_like(measured, .1), raw - measured, measured - self._prev_tz,
                                error, np.maximum(0., q), np.minimum(0., q),
                                .25 * (self._t_mass_obs - measured)], axis=1)
        self._rls_raw = raw.copy()
        correction = np.clip((self._rls_theta * self._rls_x).sum(axis=1), -.4, .4)
        return raw + correction

'''
