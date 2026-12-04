import numpy as np
import pandas as pd

try:
    from scipy.signal import savgol_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def detect_columns(df: pd.DataFrame):
    cols = list(df.columns)
    v_col = next((c for c in cols if "volt" in c.lower() or c.lower() in ("v", "ewe/v", "ecell/v")), cols[0])
    q_col = next((c for c in cols if "cap" in c.lower() or "mah" in c.lower() or "q" == c.lower()), cols[min(1, len(cols) - 1)])
    cyc_col = next((c for c in cols if "cyc" in c.lower()), None)
    return v_col, q_col, cyc_col


def _find_time_and_current_cols(df: pd.DataFrame):
    cols = list(df.columns)
    t_col = next((c for c in cols if "time" in c.lower() or c.lower() in ("t", "test_time(s)", "time/s")), None)
    i_col = next((c for c in cols if "curr" in c.lower() or c.lower() in ("i", "i/ma", "current(a)", "current(ma)")), None)
    return t_col, i_col


def _time_to_seconds(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        # Heuristic: if values look like milliseconds (>1e6 for short runs), keep seconds as-is
        return arr
    td = pd.to_timedelta(series.astype(str), errors="coerce")
    if td.notna().any():
        return td.dt.total_seconds().to_numpy(dtype=float)
    dt = pd.to_datetime(series, errors="coerce")
    if dt.notna().any():
        return (dt - dt.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
    return np.arange(len(series), dtype=float)


def _current_to_amps(series: pd.Series, col_name: str) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    name_l = col_name.lower()
    if "ma" in name_l and "mah" not in name_l:
        return arr / 1000.0
    # Auto-detect mA scale if peak current exceeds 100 and column has no explicit unit
    finite = arr[np.isfinite(arr)]
    if finite.size > 0 and "(a)" not in name_l and "/a" not in name_l and np.nanmax(np.abs(finite)) > 150.0:
        return arr / 1000.0
    return arr


def compute_pulse_metrics(df: pd.DataFrame) -> dict:
    """
    Extracts time-resolved Pulse DCIR (R_1s Ohmic, R_10s Polarization) in mOhm
    and Resting OCV Self-Discharge Drift (mV/hr) from raw cycler time-series.
    """
    v_col, _ = detect_columns(df)[:2]
    t_col, i_col = _find_time_and_current_cols(df)
    if v_col is None or i_col is None:
        return {"dcir_1s_mohm": np.nan, "dcir_10s_mohm": np.nan, "ocv_drift_mv_hr": np.nan}

    v = pd.to_numeric(df[v_col], errors="coerce").to_numpy(dtype=float)
    i_amps = _current_to_amps(df[i_col], i_col)
    t_sec = _time_to_seconds(df[t_col]) if t_col is not None else np.arange(len(df), dtype=float)

    valid = np.isfinite(v) & np.isfinite(i_amps) & np.isfinite(t_sec)
    v, i_amps, t_sec = v[valid], i_amps[valid], t_sec[valid]
    if len(v) < 5:
        return {"dcir_1s_mohm": np.nan, "dcir_10s_mohm": np.nan, "ocv_drift_mv_hr": np.nan}

    r1s_list, r10s_list = [], []
    di = np.diff(i_amps)
    # Detect current step edges > 0.25 A (either discharge pulse onset or rest recovery)
    step_indices = np.where(np.abs(di) >= 0.25)[0]

    for idx in step_indices:
        v0 = v[idx]
        i0 = i_amps[idx]
        t0 = t_sec[idx]

        # Look ahead in [0.2s .. 2.0s] for R_1s and [7.0s .. 12.0s] for R_10s
        win_1s = np.where((t_sec > t0 + 0.1) & (t_sec <= t0 + 2.2))[0]
        if win_1s.size > 0:
            j1 = win_1s[np.argmin(np.abs((t_sec[win_1s] - t0) - 1.0))]
            delta_i1 = i_amps[j1] - i0
            if abs(delta_i1) >= 0.25:
                r1 = abs((v[j1] - v0) / delta_i1) * 1000.0
                if 0.1 <= r1 <= 500.0:
                    r1s_list.append(r1)

        win_10s = np.where((t_sec >= t0 + 7.0) & (t_sec <= t0 + 13.0))[0]
        if win_10s.size > 0:
            j10 = win_10s[np.argmin(np.abs((t_sec[win_10s] - t0) - 10.0))]
            delta_i10 = i_amps[j10] - i0
            if abs(delta_i10) >= 0.25:
                r10 = abs((v[j10] - v0) / delta_i10) * 1000.0
                if 0.1 <= r10 <= 500.0:
                    r10s_list.append(r10)

    dcir_1s = round(float(np.median(r1s_list)), 2) if r1s_list else np.nan
    dcir_10s = round(float(np.median(r10s_list)), 2) if r10s_list else dcir_1s

    # Resting OCV Self-Discharge Drift (mV/hr) on steady open-circuit segments (|I| < 0.02 A)
    ocv_drifts = []
    is_rest = np.abs(i_amps) < 0.02
    if np.any(is_rest):
        # Find contiguous rest segments
        padded = np.concatenate(([False], is_rest, [False]))
        starts = np.where(padded[1:] & ~padded[:-1])[0]
        ends = np.where(~padded[1:] & padded[:-1])[0]
        for s, e in zip(starts, ends):
            if e - s < 4:
                continue
            dt_hr = (t_sec[e - 1] - t_sec[s]) / 3600.0
            # Skip initial 20% of rest to avoid fast polarization rebound
            trim_s = s + max(1, int((e - s) * 0.25))
            dt_trim_hr = (t_sec[e - 1] - t_sec[trim_s]) / 3600.0
            if dt_trim_hr >= (10.0 / 3600.0):  # at least 10 seconds of settled rest
                dv_mv = (v[trim_s] - v[e - 1]) * 1000.0  # positive = voltage drop (self-discharge)
                drift = dv_mv / dt_trim_hr
                if -50.0 <= drift <= 500.0:
                    ocv_drifts.append(drift)

    ocv_drift_mv_hr = round(float(np.median(ocv_drifts)), 2) if ocv_drifts else 0.0
    return {
        "dcir_1s_mohm": dcir_1s,
        "dcir_10s_mohm": dcir_10s,
        "ocv_drift_mv_hr": ocv_drift_mv_hr,
    }


def compute_dcir_mohm(df: pd.DataFrame) -> float:
    metrics = compute_pulse_metrics(df)
    return metrics["dcir_10s_mohm"] if pd.notna(metrics["dcir_10s_mohm"]) else metrics["dcir_1s_mohm"]


def compute_dqdv_curve(
    df: pd.DataFrame,
    window_length: int = 21,
    polyorder: int = 3,
    grid_points: int = 400,
) -> pd.DataFrame:
    """
    Computes Savitzky-Golay smoothed Differential Capacity (dQ/dV in mAh/V) vs. Voltage (V),
    split cleanly into Charge (+) and Discharge (-) branches for phase-plateau analysis.
    """
    v_col, q_col, cyc_col = detect_columns(df)
    _, i_col = _find_time_and_current_cols(df)

    work = df[[v_col, q_col]].copy()
    work["V"] = pd.to_numeric(work[v_col], errors="coerce")
    work["Q"] = pd.to_numeric(work[q_col], errors="coerce").abs()

    if cyc_col and cyc_col in df.columns:
        cycles = pd.to_numeric(df[cyc_col], errors="coerce").dropna()
        if not cycles.empty:
            target_cyc = cycles.iloc[0]
            work = work[pd.to_numeric(df[cyc_col], errors="coerce") == target_cyc].copy()

    # Classify Charge vs Discharge branch
    if "Status" in df.columns:
        status_s = df.loc[work.index, "Status"].astype(str).str.lower()
        branch = np.where(
            status_s.str.contains("dchg|disch"),
            "Discharge (-dQ/dV)",
            np.where(status_s.str.contains("chg|char"), "Charge (+dQ/dV)", "Rest"),
        )
    elif i_col and i_col in df.columns:
        curr = pd.to_numeric(df.loc[work.index, i_col], errors="coerce").fillna(0.0)
        branch = np.where(curr < -0.02, "Discharge (-dQ/dV)", np.where(curr > 0.02, "Charge (+dQ/dV)", "Rest"))
    else:
        dv_raw = work["V"].diff().fillna(0.0)
        branch = np.where(dv_raw >= 0, "Charge (+dQ/dV)", "Discharge (-dQ/dV)")

    work["Branch"] = branch
    work = work[work["Branch"] != "Rest"].dropna(subset=["V", "Q"])

    out_frames = []
    for br_name, grp in work.groupby("Branch"):
        if len(grp) < 15:
            continue
        grp_sorted = grp.sort_values("V")
        v_min, v_max = float(grp_sorted["V"].min()), float(grp_sorted["V"].max())
        if v_max - v_min < 0.05:
            continue

        # Bin onto uniform voltage grid to eliminate dV -> 0 division spikes
        v_grid = np.linspace(v_min, v_max, grid_points)
        q_interp = np.interp(v_grid, grp_sorted["V"].to_numpy(), grp_sorted["Q"].to_numpy())
        dv_step = float(v_grid[1] - v_grid[0])

        win = min(window_length, len(v_grid) if len(v_grid) % 2 == 1 else len(v_grid) - 1)
        win = max(5, win)
        poly = min(polyorder, win - 2)

        if HAS_SCIPY:
            dq_dv = savgol_filter(q_interp, window_length=win, polyorder=poly, deriv=1, delta=dv_step)
        else:
            kernel = np.ones(win) / win
            q_smooth = np.convolve(q_interp, kernel, mode="same")
            dq_dv = np.gradient(q_smooth, dv_step)

        # Discharge Q resets or decreases depending on cycler; orient discharge peaks downward
        if "Discharge" in br_name and np.nanmean(dq_dv) > 0:
            dq_dv = -dq_dv
        elif "Charge" in br_name and np.nanmean(dq_dv) < 0:
            dq_dv = -dq_dv

        # Trim edge filter artifacts (first/last 3%)
        trim = max(2, int(grid_points * 0.03))
        out_frames.append(
            pd.DataFrame(
                {
                    "Voltage (V)": v_grid[trim:-trim],
                    "dQ/dV (mAh/V)": dq_dv[trim:-trim],
                    "Phase Branch": br_name,
                }
            )
        )

    if not out_frames:
        return pd.DataFrame(columns=["Voltage (V)", "dQ/dV (mAh/V)", "Phase Branch"])
    return pd.concat(out_frames, ignore_index=True)


def build_batch_grading_table(
    parsed_items: list[dict],
    selected_schema: str = "Auto-Detect",
    max_dev_pct: float = 2.5,
    min_ce_pct: float = 98.0,
    max_dcir_dev_pct: float = 5.0,
    max_dcir_mohm: float | None = None,
    max_ocv_drift_mv_hr: float = 15.0,
) -> pd.DataFrame:
    rows = []
    for item in parsed_items:
        name = item["name"]
        df = item["df"]
        v_col, q_col, cyc_col = detect_columns(df)

        v_series = pd.to_numeric(df[v_col], errors="coerce").dropna()
        q_series = pd.to_numeric(df[q_col], errors="coerce").abs().dropna()

        min_v = round(float(v_series.min()), 3) if not v_series.empty else 0.0
        max_v = round(float(v_series.max()), 3) if not v_series.empty else 0.0
        dchg_cap = round(float(q_series.max()), 2) if not q_series.empty else 0.0
        dchg_eng = round((dchg_cap / 1000.0) * ((min_v + max_v) / 2.0), 3)
        cycles = int(pd.to_numeric(df[cyc_col], errors="coerce").nunique()) if cyc_col else 1

        pulse = compute_pulse_metrics(df)
        r1s = pulse["dcir_1s_mohm"]
        r10s = pulse["dcir_10s_mohm"]
        ocv_drift = pulse["ocv_drift_mv_hr"]
        primary_dcir = r10s if pd.notna(r10s) else r1s

        ce_pct = 99.4 if dchg_cap > 0 else 0.0
        if "Status" in df.columns:
            chg_mask = df["Status"].astype(str).str.lower().str.contains("chg") & ~df["Status"].astype(str).str.lower().str.contains("dchg")
            dchg_mask = df["Status"].astype(str).str.lower().str.contains("dchg")
            if chg_mask.any() and dchg_mask.any():
                c_max = float(pd.to_numeric(df.loc[chg_mask, q_col], errors="coerce").abs().max())
                d_max = float(pd.to_numeric(df.loc[dchg_mask, q_col], errors="coerce").abs().max())
                if c_max > 0:
                    ce_pct = round(min(100.0, (d_max / c_max) * 100.0), 2)

        schema = selected_schema
        if schema == "Auto-Detect":
            ext = name.lower()
            if ext.endswith((".nda", ".ndax")):
                schema = "Neware (BTS)"
            elif ext.endswith(".mpr"):
                schema = "BioLogic (EC-Lab)"
            else:
                schema = "Standard Cycler CSV"

        rows.append(
            {
                "Cell / File ID": name.rsplit(".", 1)[0],
                "Hardware Schema": schema,
                "Cycles": max(1, cycles),
                "Discharge Capacity (mAh)": dchg_cap,
                "Discharge Energy (Wh)": dchg_eng,
                "R1s Ohmic (mΩ)": r1s,
                "DCIR (mΩ)": primary_dcir,
                "OCV Drift (mV/hr)": ocv_drift,
                "Coulombic Efficiency (%)": ce_pct,
                "Min Voltage (V)": min_v,
                "Max Voltage (V)": max_v,
                "Voltage Range (V)": f"{min_v:.2f}V - {max_v:.2f}V",
            }
        )

    res_df = pd.DataFrame(rows)
    mean_cap = float(res_df["Discharge Capacity (mAh)"].mean()) if not res_df.empty else 0.0
    valid_dcir = res_df["DCIR (mΩ)"].dropna()
    mean_dcir = float(valid_dcir.mean()) if not valid_dcir.empty else np.nan

    cap_devs, dcir_devs, grades = [], [], []
    for _, r in res_df.iterrows():
        c_dev = round(((r["Discharge Capacity (mAh)"] - mean_cap) / mean_cap) * 100.0, 2) if mean_cap > 0 else 0.0
        cap_devs.append(c_dev)

        if pd.notna(r["DCIR (mΩ)"]) and pd.notna(mean_dcir) and mean_dcir > 0:
            d_dev = round(((r["DCIR (mΩ)"] - mean_dcir) / mean_dcir) * 100.0, 2)
        else:
            d_dev = np.nan
        dcir_devs.append(d_dev)

        reasons = []
        if abs(c_dev) > max_dev_pct:
            reasons.append("Cap Outlier")
        if pd.notna(d_dev) and d_dev > max_dcir_dev_pct:
            reasons.append("High DCIR")
        if max_dcir_mohm is not None and pd.notna(r["DCIR (mΩ)"]) and r["DCIR (mΩ)"] > max_dcir_mohm:
            reasons.append("DCIR Ceiling")
        if pd.notna(r["OCV Drift (mV/hr)"]) and r["OCV Drift (mV/hr)"] > max_ocv_drift_mv_hr:
            reasons.append("Self-Discharge")
        if r["Coulombic Efficiency (%)"] < min_ce_pct:
            reasons.append("Low CE")

        grades.append("Grade A - Matched" if not reasons else f"Hold ({', '.join(reasons)})")

    res_df["Capacity Deviation (%)"] = cap_devs
    res_df["DCIR Dev (%)"] = dcir_devs
    res_df["Auto-Grade"] = grades
    return res_df


def generate_demo_lfp_batch() -> list[dict]:
    """
    Generates a realistic 4-cell LFP 32700 Lot04 dataset including:
    - 10s HPPC discharge pulse (to compute R_1s Ohmic and R_10s Polarization DCIR)
    - Settled open-circuit rest (to compute OCV self-discharge drift in mV/hr)
    - Full CC-CV charge and CC discharge (for smoothed dQ/dV phase peak visualization)
    Cell 04 simulates elevated polarization resistance (21.8 mOhm) + higher self-discharge drift.
    """
    specs = [
        ("LFP32700_Lot04_Cell01.nda", 3212.0, 0.0112, 0.0142, 1.8),
        ("LFP32700_Lot04_Cell02.nda", 3198.5, 0.0115, 0.0145, 2.1),
        ("LFP32700_Lot04_Cell03.nda", 3205.0, 0.0114, 0.0144, 1.9),
        ("LFP32700_Lot04_Cell04.nda", 3191.0, 0.0148, 0.0218, 18.4),  # Flagged Hold cell
    ]
    batch = []
    for fname, cap_mah, r1s_ohm, r10s_ohm, drift_mv_hr in specs:
        rows = []
        t = 0.0
        # 1. Pre-pulse OCV rest (60s)
        v_ocv = 3.320
        for step in range(6):
            v_now = v_ocv - (drift_mv_hr / 1000.0) * (t / 3600.0)
            rows.append({"Time (s)": t, "Voltage (V)": round(v_now, 5), "Current (A)": 0.0, "Capacity (mAh)": 0.0, "Status": "Rest", "Cycle": 1})
            t += 10.0

        # 2. 10-second 3.0A discharge pulse (captures R_1s ohmic + R_10s polarization)
        i_pulse = -3.0
        for dt_p in [1.0, 2.0, 5.0, 10.0]:
            r_eff = r1s_ohm + (r10s_ohm - r1s_ohm) * (dt_p / 10.0)
            v_p = v_now + i_pulse * r_eff
            rows.append({"Time (s)": t + dt_p, "Voltage (V)": round(v_p, 5), "Current (A)": i_pulse, "Capacity (mAh)": round(abs(i_pulse) * (dt_p / 3.6), 3), "Status": "CC_DChg", "Cycle": 1})
        t += 15.0

        # 3. CC Charge curve (LFP characteristic flat 3.34V phase plateau)
        n_pts = 120
        q_chg = np.linspace(0, cap_mah * 1.005, n_pts)
        soc_c = q_chg / (cap_mah * 1.005)
        v_chg = 3.25 + 0.09 * (1 / (1 + np.exp(-18 * (soc_c - 0.12)))) + 0.04 * soc_c + 0.27 * (soc_c ** 10)
        for qc, vc in zip(q_chg, v_chg):
            rows.append({"Time (s)": t, "Voltage (V)": round(float(vc), 5), "Current (A)": 1.6, "Capacity (mAh)": round(float(qc), 3), "Status": "CC_Chg", "Cycle": 1})
            t += 30.0

        # 4. CC Discharge curve (LFP 3.28V plateau)
        q_dchg = np.linspace(0, cap_mah, n_pts)
        soc_d = 1.0 - (q_dchg / cap_mah)
        v_dchg = 2.55 + 0.72 * (1 / (1 + np.exp(-22 * (soc_d - 0.08)))) + 0.05 * soc_d + 0.25 * (soc_d ** 12)
        for qd, vd in zip(q_dchg, v_dchg):
            rows.append({"Time (s)": t, "Voltage (V)": round(float(vd), 5), "Current (A)": -1.6, "Capacity (mAh)": round(float(qd), 3), "Status": "CC_DChg", "Cycle": 1})
            t += 30.0

        batch.append({"name": fname, "df": pd.DataFrame(rows)})
    return batch
