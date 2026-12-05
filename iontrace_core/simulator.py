import numpy as np
import pandas as pd


def _lfp_ocv_curve(soc: np.ndarray) -> np.ndarray:
    """Smooth realistic LFP Open-Circuit Voltage (V) vs. SOC [0..1]."""
    s = np.clip(soc, 0.0, 1.0)
    return 2.55 + 0.72 * (1.0 / (1.0 + np.exp(-22.0 * (s - 0.08)))) + 0.05 * s + 0.28 * (s ** 12)


def _build_load_profile(profile_name: str, nominal_cap_ah: float, n_parallel: int, duration_s: int, dt: float = 5.0):
    """
    Generates a time vector (s) and pack current vector (A).
    Positive current = Discharge, Negative current = Charge.
    """
    t = np.arange(0.0, duration_s + dt, dt)
    pack_cap_ah = nominal_cap_ah * n_parallel

    if profile_name == "2W/3W Indian Urban + Hill Climb (Dynamic Pulse)":
        # Base 0.8C cruise with periodic 2.5C acceleration / hill-climb surges
        base_i = 0.8 * pack_cap_ah
        i_pack = np.full_like(t, base_i)
        cycle_pos = t % 180.0
        # 25-second hill-climb / overtaking surge every 3 minutes
        surge_mask = (cycle_pos >= 60.0) & (cycle_pos < 85.0)
        # 20-second traffic stop / regen pause
        stop_mask = (cycle_pos >= 150.0) & (cycle_pos < 170.0)
        i_pack[surge_mask] = 2.5 * pack_cap_ah
        i_pack[stop_mask] = -0.15 * pack_cap_ah
        return t, i_pack

    if profile_name == "Constant 2C Heavy Discharge":
        return t, np.full_like(t, 2.0 * pack_cap_ah)

    # 1.5C Fast Charge Stress (starts from 15% SOC)
    return t, np.full_like(t, -1.5 * pack_cap_ah)


def simulate_virtual_pack(
    batch_df: pd.DataFrame | None,
    n_series: int = 16,
    n_parallel: int = 1,
    include_outlier: bool = True,
    profile_name: str = "2W/3W Indian Urban + Hill Climb (Dynamic Pulse)",
    ambient_temp_c: float = 40.0,
    cooling_mode: str = "Passive Air (Sealed Enclosure)",
    uvp_v: float = 2.50,
    ovp_v: float = 3.65,
    otp_c: float = 60.0,
    max_delta_mv: float = 150.0,
) -> dict:
    """
    1D Equivalent Circuit + Lumped Thermal Pack Simulator calibrated directly
    from Tab 1 graded cell capacity and R10s DCIR.
    """
    # Extract healthy vs. outlier cell parameters from Tab 1 (with LFP 32700 fallbacks)
    if batch_df is not None and not batch_df.empty:
        grade_a = batch_df[batch_df["Auto-Grade"].astype(str).str.startswith("Grade A")]
        holds = batch_df[~batch_df["Auto-Grade"].astype(str).str.startswith("Grade A")]

        healthy_pool = grade_a if not grade_a.empty else batch_df
        h_cap_mah = float(pd.to_numeric(healthy_pool["Discharge Capacity (mAh)"], errors="coerce").dropna().mean() or 3205.0)
        h_dcir_series = pd.to_numeric(healthy_pool["DCIR (mΩ)"], errors="coerce").dropna()
        h_dcir_mohm = float(h_dcir_series.mean()) if not h_dcir_series.empty else 14.4

        if not holds.empty:
            o_cap_mah = float(pd.to_numeric(holds["Discharge Capacity (mAh)"], errors="coerce").dropna().iloc[0] or (h_cap_mah * 0.96))
            o_dcir_s = pd.to_numeric(holds["DCIR (mΩ)"], errors="coerce").dropna()
            o_dcir_mohm = float(o_dcir_s.max()) if not o_dcir_s.empty else (h_dcir_mohm * 1.55)
            outlier_label = str(holds["Cell / File ID"].iloc[0])
        else:
            o_cap_mah = h_cap_mah * 0.96
            o_dcir_mohm = h_dcir_mohm * 1.60
            outlier_label = "Simulated_Weak_Cell"
    else:
        h_cap_mah, h_dcir_mohm = 3205.0, 14.4
        o_cap_mah, o_dcir_mohm = 3191.0, 21.8
        outlier_label = "LFP32700_Lot04_Cell04"

    # Build deterministic cell-to-cell array for the N_s series string
    rng = np.random.default_rng(42)
    caps_ah = np.full(n_series, h_cap_mah / 1000.0) * (1.0 + rng.normal(0.0, 0.004, n_series))
    dcir_ohm = np.full(n_series, h_dcir_mohm / 1000.0) * (1.0 + rng.normal(0.0, 0.015, n_series))
    cell_names = [f"C{i:02d}" for i in range(1, n_series + 1)]

    outlier_idx = None
    if include_outlier and n_series >= 2:
        # Place the weak/outlier cell in the thermally insulated center of the pack
        outlier_idx = n_series // 2
        caps_ah[outlier_idx] = max(0.5, o_cap_mah / 1000.0)
        dcir_ohm[outlier_idx] = max(0.002, o_dcir_mohm / 1000.0)
        cell_names[outlier_idx] = f"C{outlier_idx + 1:02d} (Outlier)"

    # Thermal parameters per cell (typical 32700 / small prismatic cell)
    # m * cp ~ 145 J/K; hA ~ 0.14 W/K (passive sealed) vs 0.42 W/K (active fan)
    thermal_mass_j_k = 145.0 * (max(1.0, h_cap_mah / 3200.0))
    ha_w_k = 0.14 if "Passive" in cooling_mode else 0.42
    # Center cells reject slightly less heat in a tightly packed module
    center_factor = 1.0 - 0.18 * np.exp(-((np.arange(n_series) - (n_series - 1) / 2.0) / max(1.0, n_series * 0.25)) ** 2)
    ha_vec = ha_w_k * center_factor

    is_charge_mode = "Charge" in profile_name
    duration_s = 2400 if is_charge_mode else 3600
    dt = 5.0
    t_vec, i_pack_vec = _build_load_profile(profile_name, h_cap_mah / 1000.0, n_parallel, duration_s, dt=dt)
    i_cell_vec = i_pack_vec / float(n_parallel)

    soc = np.full(n_series, 0.15 if is_charge_mode else 0.98, dtype=float)
    temp_c = np.full(n_series, float(ambient_temp_c), dtype=float)

    n_steps = len(t_vec)
    v_hist = np.zeros((n_steps, n_series), dtype=float)
    t_hist = np.zeros((n_steps, n_series), dtype=float)
    pack_v_hist = np.zeros(n_steps, dtype=float)
    delta_mv_hist = np.zeros(n_steps, dtype=float)

    trip_step = None
    trip_reason = "None — Completed Full Profile Safely"
    trip_cell = None
    usable_wh = 0.0

    for k in range(n_steps):
        i_c = i_cell_vec[k]
        # Mild temperature-resistance coupling (higher T slightly lowers R, cold raises R)
        r_eff = dcir_ohm * np.clip(1.0 - 0.004 * (temp_c - 25.0), 0.75, 1.5)
        ocv = _lfp_ocv_curve(soc)
        v_cells = ocv - (i_c * r_eff)

        v_hist[k] = v_cells
        t_hist[k] = temp_c
        pack_v_hist[k] = float(np.sum(v_cells))
        delta_mv_hist[k] = float((np.max(v_cells) - np.min(v_cells)) * 1000.0)

        # Accumulate usable pack energy (Wh)
        if k > 0:
            usable_wh += abs(pack_v_hist[k] * i_pack_vec[k]) * (dt / 3600.0)

        # Check BMS Protection Gates
        min_v_idx = int(np.argmin(v_cells))
        max_v_idx = int(np.argmax(v_cells))
        max_t_idx = int(np.argmax(temp_c))

        if v_cells[min_v_idx] <= uvp_v:
            trip_step = k
            trip_reason = f"BMS UVP Trip ({v_cells[min_v_idx]:.2f}V ≤ {uvp_v:.2f}V)"
            trip_cell = cell_names[min_v_idx]
            break
        if v_cells[max_v_idx] >= ovp_v:
            trip_step = k
            trip_reason = f"BMS OVP Trip ({v_cells[max_v_idx]:.2f}V ≥ {ovp_v:.2f}V)"
            trip_cell = cell_names[max_v_idx]
            break
        if temp_c[max_t_idx] >= otp_c:
            trip_step = k
            trip_reason = f"BMS OTP Thermal Trip ({temp_c[max_t_idx]:.1f}°C ≥ {otp_c:.1f}°C)"
            trip_cell = cell_names[max_t_idx]
            break
        if delta_mv_hist[k] >= max_delta_mv:
            trip_step = k
            trip_reason = f"BMS Imbalance Trip (ΔV = {delta_mv_hist[k]:.0f} mV ≥ {max_delta_mv:.0f} mV)"
            trip_cell = cell_names[min_v_idx if not is_charge_mode else max_v_idx]
            break

        # Advance SOC and Lumped Thermal State
        soc = np.clip(soc - (i_c * (dt / 3600.0)) / caps_ah, 0.0, 1.0)
        q_gen_w = (i_c ** 2) * r_eff
        q_cool_w = ha_vec * (temp_c - ambient_temp_c)
        temp_c = temp_c + ((q_gen_w - q_cool_w) / thermal_mass_j_k) * dt

    end_k = (trip_step + 1) if trip_step is not None else n_steps
    t_min = t_vec[:end_k] / 60.0
    v_hist = v_hist[:end_k]
    t_hist = t_hist[:end_k]
    delta_mv_hist = delta_mv_hist[:end_k]

    nominal_pack_wh = n_series * n_parallel * (h_cap_mah / 1000.0) * 3.25
    usable_pct = min(100.0, (usable_wh / nominal_pack_wh) * 100.0) if nominal_pack_wh > 0 else 0.0

    final_v = v_hist[-1]
    final_t = t_hist[-1]
    peak_t = float(np.max(t_hist))
    min_cell_t = float(np.min(final_t))
    hotspot_delta_c = float(np.max(final_t) - min_cell_t)
    max_delta_v_seen = float(np.max(delta_mv_hist))

    return {
        "passed": trip_step is None,
        "trip_time_min": round(float(t_min[-1]), 1),
        "trip_reason": trip_reason,
        "trip_cell": trip_cell,
        "outlier_label": outlier_label if include_outlier else "None (Matched Grade-A)",
        "outlier_idx": outlier_idx,
        "cell_names": cell_names,
        "t_min": t_min,
        "v_hist": v_hist,
        "t_hist": t_hist,
        "final_v": final_v,
        "final_t": final_t,
        "usable_wh": round(usable_wh, 1),
        "nominal_wh": round(nominal_pack_wh, 1),
        "usable_pct": round(usable_pct, 1),
        "peak_temp_c": round(peak_t, 1),
        "hotspot_delta_c": round(hotspot_delta_c, 1),
        "max_delta_mv": round(max_delta_v_seen, 1),
    }
