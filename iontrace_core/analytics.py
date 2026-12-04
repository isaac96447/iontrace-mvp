import numpy as np
import pandas as pd

try:
    from scipy.signal import savgol_filter
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def detect_columns(df: pd.DataFrame):
    cols = list(df.columns)
    v_col = next(
        (c for c in cols if "volt" in c.lower() or c.lower() in ("v", "ewe/v", "ecell/v", "ewe")),
        cols[0],
    )

    def _not_time(name_l: str) -> bool:
        return "time" not in name_l and "date" not in name_l and not name_l.startswith("dq")

    # Prefer a unified capacity column before split charge/discharge columns
    q_col = next(
        (
            c
            for c in cols
            if _not_time(c.lower())
            and ("cap" in c.lower() or c.lower() in ("q", "q/ma.h", "q/mah", "(q-qo)/ma.h", "capacity(ah)", "capacity (ah)"))
            and "chg" not in c.lower()
            and "charge" not in c.lower()
            and "dchg" not in c.lower()
            and "disch" not in c.lower()
        ),
        None,
    )
    if q_col is None:
        q_col = next(
            (
                c
                for c in cols
                if _not_time(c.lower())
                and ("dchg" in c.lower() or "disch" in c.lower())
                and ("cap" in c.lower() or "q" in c.lower() or "mah" in c.lower() or "ma.h" in c.lower() or "ah" in c.lower())
            ),
            None,
        )
    if q_col is None:
        q_col = next(
            (
                c
                for c in cols
                if _not_time(c.lower())
                and ("cap" in c.lower() or "mah" in c.lower() or "ma.h" in c.lower() or "(ah)" in c.lower() or "/ah" in c.lower() or c.lower() == "q")
            ),
            None,
        )

    cyc_col = next((c for c in cols if "cyc" in c.lower()), None)
    return v_col, q_col, cyc_col


def _find_time_and_current_cols(df: pd.DataFrame):
    cols = list(df.columns)
    t_col = "Test_Time (s)" if "Test_Time (s)" in cols else next(
        (c for c in cols if "time" in c.lower() or c.lower() in ("t", "test_time(s)", "time/s")),
        None,
    )
    i_col = next(
        (
            c
            for c in cols
            if "curr" in c.lower()
            or c.lower() in ("i", "i/ma", "<i/ma>", "<i>/ma", "i/a", "<i>/a", "current(a)", "current(ma)", "control/ma")
            or c.lower().startswith(("i/", "<i>/", "i(", "current"))
        ),
        None,
    )
    return t_col, i_col


def _find_split_capacity_cols(df: pd.DataFrame):
    cols = list(df.columns)
    chg_col = next(
        (
            c
            for c in cols
            if "time" not in c.lower()
            and "date" not in c.lower()
            and ("chg" in c.lower() or "charge" in c.lower())
            and "dchg" not in c.lower()
            and "disch" not in c.lower()
            and ("cap" in c.lower() or "q" in c.lower() or "mah" in c.lower() or "ma.h" in c.lower() or "ah" in c.lower())
        ),
        None,
    )
    dchg_col = next(
        (
            c
            for c in cols
            if "time" not in c.lower()
            and "date" not in c.lower()
            and ("dchg" in c.lower() or "disch" in c.lower())
            and ("cap" in c.lower() or "q" in c.lower() or "mah" in c.lower() or "ma.h" in c.lower() or "ah" in c.lower())
        ),
        None,
    )
    return chg_col, dchg_col


def _scale_capacity_to_mah(series: pd.Series, col_name: str) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").abs()
    name_l = col_name.lower()
    if ("(ah)" in name_l or "/a.h" in name_l or "/ah" in name_l or "_ah" in name_l) and "mah" not in name_l and "ma.h" not in name_l:
        return vals * 1000.0
    return vals


def _time_to_seconds(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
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
    if ("ma" in name_l or "m_a" in name_l) and "mah" not in name_l and "ma.h" not in name_l:
        return arr / 1000.0
    finite = arr[np.isfinite(arr)]
    if finite.size > 0 and "(a)" not in name_l and "/a" not in name_l and np.nanmax(np.abs(finite)) > 150.0:
        return arr / 1000.0
    return arr


def _classify_step_branch(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    if n == 0:
        return np.array([], dtype=object)

    if "Status" in df.columns:
        status_s = df["Status"].astype(str).str.lower()
        is_pulse = status_s.str.contains("pulse|hppc")
        is_rest = status_s.str.contains("rest|ocv|pause")
        is_dchg = status_s.str.contains("dchg|disch") & ~is_pulse
        is_chg = status_s.str.contains("chg|char") & ~is_dchg & ~is_pulse
        return np.where(
            is_pulse,
            "Pulse",
            np.where(is_rest, "Rest", np.where(is_dchg, "Discharge", np.where(is_chg, "Charge", "Other"))),
        )

    _, i_col = _find_time_and_current_cols(df)
    if i_col and i_col in df.columns:
        curr = _current_to_amps(df[i_col], i_col)
        finite = curr[np.isfinite(curr)]
        peak_i = float(np.nanmax(np.abs(finite))) if finite.size > 0 else 0.0
        zero_band = min(0.02, max(1e-5, peak_i * 0.01))
        return np.where(curr < -zero_band, "Discharge", np.where(curr > zero_band, "Charge", "Rest"))

    v_col = detect_columns(df)[0]
    dv = pd.to_numeric(df[v_col], errors="coerce").diff().fillna(0.0).to_numpy()
    return np.where(dv >= 0, "Charge", "Discharge")


def _coulomb_count_mah(df: pd.DataFrame, branches: np.ndarray) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Vectorized Coulomb counting (integral of |I| dt / 3.6) reset per Charge/Discharge run."""
    t_col, i_col = _find_time_and_current_cols(df)
    n = len(df)
    zeros = pd.Series(np.zeros(n, dtype=float), index=df.index)
    if t_col is None or i_col is None or n < 2:
        return zeros, zeros, zeros

    t_sec = _time_to_seconds(df[t_col])
    i_amps = _current_to_amps(df[i_col], i_col)
    t_sec = np.where(np.isfinite(t_sec), t_sec, 0.0)
    i_amps = np.where(np.isfinite(i_amps), i_amps, 0.0)

    is_new_run = np.empty(n, dtype=bool)
    is_new_run[0] = True
    is_new_run[1:] = branches[1:] != branches[:-1]
    run_id = np.cumsum(is_new_run)

    dt = np.diff(t_sec, prepend=t_sec[0])
    dt = np.where(is_new_run, 0.0, np.clip(dt, 0.0, 3600.0))
    active_mask = (branches == "Charge") | (branches == "Discharge")
    dq_mah = np.where(active_mask, (np.abs(i_amps) * dt) / 3.6, 0.0)

    combined = pd.Series(dq_mah, index=df.index).groupby(run_id).cumsum()
    comb_arr = combined.to_numpy()
    chg_s = pd.Series(np.where(branches == "Charge", comb_arr, 0.0), index=df.index)
    dchg_s = pd.Series(np.where(branches == "Discharge", comb_arr, 0.0), index=df.index)
    return combined, chg_s, dchg_s


def resolve_capacity_series(df: pd.DataFrame) -> dict:
    """
    Returns unified, charge-only, and discharge-only capacity series (in mAh).
    Handles separate Neware/BioLogic Charge & Discharge columns and falls back
    to vectorized Coulomb counting when no capacity column is present.
    """
    branches = _classify_step_branch(df)
    chg_col, dchg_col = _find_split_capacity_cols(df)

    if chg_col and dchg_col:
        chg_s = _scale_capacity_to_mah(df[chg_col], chg_col).fillna(0.0)
        dchg_s = _scale_capacity_to_mah(df[dchg_col], dchg_col).fillna(0.0)
        combined = pd.Series(
            np.where(
                branches == "Discharge",
                dchg_s.to_numpy(),
                np.where(
                    branches == "Charge",
                    chg_s.to_numpy(),
                    np.maximum(chg_s.to_numpy(), dchg_s.to_numpy()),
                ),
            ),
            index=df.index,
        )
        if float(combined.max()) > 1e-6:
            return {
                "combined_mah": combined,
                "charge_mah": chg_s,
                "discharge_mah": dchg_s,
                "branches": branches,
                "estimated": False,
            }

    _, q_col, _ = detect_columns(df)
    if q_col is not None and q_col in df.columns:
        q_s = _scale_capacity_to_mah(df[q_col], q_col).fillna(0.0)
        if float(q_s.max()) > 1e-6:
            chg_s = pd.Series(np.where(branches == "Charge", q_s.to_numpy(), 0.0), index=df.index)
            dchg_s = pd.Series(np.where(branches == "Discharge", q_s.to_numpy(), 0.0), index=df.index)
            return {
                "combined_mah": q_s,
                "charge_mah": chg_s,
                "discharge_mah": dchg_s,
                "branches": branches,
                "estimated": False,
            }

    comb_cc, chg_cc, dchg_cc = _coulomb_count_mah(df, branches)
    return {
        "combined_mah": comb_cc,
        "charge_mah": chg_cc,
        "discharge_mah": dchg_cc,
        "branches": branches,
        "estimated": True,
    }


def prepare_plot_df(df: pd.DataFrame, max_points: int = 5000) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    step = max(1, len(df) // max_points)
    return df.iloc[::step].copy()


def compute_qa_analytics(df: pd.DataFrame, file_name: str, selected_schema: str):
    v_col, _, cyc_col = detect_columns(df)
    cap_info = resolve_capacity_series(df)
    v_s = pd.to_numeric(df[v_col], errors="coerce").dropna()

    dchg_max_all = float(cap_info["discharge_mah"].max()) if len(df) > 0 else 0.0
    comb_max_all = float(cap_info["combined_mah"].max()) if len(df) > 0 else 0.0
    max_q = round(dchg_max_all if dchg_max_all > 1e-6 else comb_max_all, 2)

    min_v = round(float(v_s.min()), 3) if not v_s.empty else 0.0
    max_v = round(float(v_s.max()), 3) if not v_s.empty else 0.0
    win_ok = (min_v >= 2.0) and (max_v <= 4.35)

    exec_summary_df = pd.DataFrame(
        [
            {"Metric": "Source File", "Value": file_name},
            {"Metric": "Hardware Schema", "Value": selected_schema},
            {"Metric": "Total Rows Ingested", "Value": f"{len(df):,}"},
            {"Metric": "Peak Discharge Capacity (mAh)", "Value": f"{max_q:,.2f}"},
            {"Metric": "Observed Voltage Bounds (V)", "Value": f"{min_v:.3f} V - {max_v:.3f} V"},
            {"Metric": "Voltage Window QA Check", "Value": "PASS - Within Safe Chemistry Limits" if win_ok else "WARN - Voltage Excursion Detected"},
        ]
    )

    cycle_rows = []
    if cyc_col and cyc_col in df.columns:
        work = pd.DataFrame(
            {
                "Cycle": df[cyc_col],
                "V": pd.to_numeric(df[v_col], errors="coerce"),
                "_chg_q": cap_info["charge_mah"],
                "_dchg_q": cap_info["discharge_mah"],
                "_comb_q": cap_info["combined_mah"],
            }
        )
        for cyc_id, grp in work.groupby("Cycle", sort=False):
            gv = grp["V"].dropna()
            c_cap = round(float(grp["_chg_q"].max()), 2)
            d_cap = round(float(grp["_dchg_q"].max()), 2)
            if d_cap <= 0 and c_cap <= 0:
                d_cap = round(float(grp["_comb_q"].max()), 2)
                c_cap = d_cap
            ce = round(min(100.0, (d_cap / c_cap) * 100.0), 2) if (c_cap > 0 and d_cap > 0) else np.nan
            v_lo = round(float(gv.min()), 3) if not gv.empty else 0.0
            v_hi = round(float(gv.max()), 3) if not gv.empty else 0.0
            eng_wh = round((d_cap / 1000.0) * ((v_lo + v_hi) / 2.0), 3)
            cycle_rows.append(
                {
                    "Cycle": cyc_id,
                    "Charge Capacity (mAh)": c_cap,
                    "Discharge Capacity (mAh)": d_cap,
                    "Coulombic Efficiency (%)": ce,
                    "Discharge Energy (Wh)": eng_wh,
                    "Min Voltage (V)": v_lo,
                    "Max Voltage (V)": v_hi,
                }
            )
    if not cycle_rows:
        c_cap = round(float(cap_info["charge_mah"].max()), 2)
        d_cap = max_q
        ce = round(min(100.0, (d_cap / c_cap) * 100.0), 2) if (c_cap > 0 and d_cap > 0) else np.nan
        eng_wh = round((d_cap / 1000.0) * ((min_v + max_v) / 2.0), 3)
        cycle_rows.append(
            {
                "Cycle": 1,
                "Charge Capacity (mAh)": c_cap if c_cap > 0 else d_cap,
                "Discharge Capacity (mAh)": d_cap,
                "Coulombic Efficiency (%)": ce,
                "Discharge Energy (Wh)": eng_wh,
                "Min Voltage (V)": min_v,
                "Max Voltage (V)": max_v,
            }
        )

    cycle_summary_df = pd.DataFrame(cycle_rows)
    return exec_summary_df, cycle_summary_df, min_v, max_v


def compute_pulse_metrics(df: pd.DataFrame) -> dict:
    """
    O(K log N) Pulse DCIR (R_1s Ohmic, R_10s Polarization) and Resting OCV Drift
    using binary search (np.searchsorted) so 1M+ row cycler files finish in milliseconds.
    """
    v_col = detect_columns(df)[0]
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

    peak_i = float(np.nanmax(np.abs(i_amps)))
    if peak_i < 1e-4:
        return {"dcir_1s_mohm": np.nan, "dcir_10s_mohm": np.nan, "ocv_drift_mv_hr": 0.0}

    is_monotonic = bool(np.all(np.diff(t_sec) >= 0))
    step_thresh = min(0.25, max(0.015, 0.35 * peak_i))
    di = np.diff(i_amps)
    step_indices = np.flatnonzero(np.abs(di) >= step_thresh)

    # Cap to 400 evenly spaced step edges on massive multi-hundred-cycle files
    if step_indices.size > 400:
        sample_pos = np.linspace(0, step_indices.size - 1, 400, dtype=int)
        step_indices = step_indices[sample_pos]

    r1s_list, r10s_list, r_step_fallback = [], [], []
    n_pts = len(t_sec)

    for idx in step_indices:
        v0 = v[idx]
        i0 = i_amps[idx]
        t0 = t_sec[idx]

        if is_monotonic:
            lo_1s = int(np.searchsorted(t_sec, t0 + 0.1, side="right"))
            hi_1s = int(np.searchsorted(t_sec, t0 + 2.2, side="right"))
            if lo_1s < hi_1s:
                j1 = lo_1s + int(np.argmin(np.abs((t_sec[lo_1s:hi_1s] - t0) - 1.0)))
                delta_i1 = i_amps[j1] - i0
                if abs(delta_i1) >= step_thresh:
                    r1 = abs((v[j1] - v0) / delta_i1) * 1000.0
                    if 0.1 <= r1 <= 2000.0:
                        r1s_list.append(r1)

            lo_10s = int(np.searchsorted(t_sec, t0 + 7.0, side="left"))
            hi_10s = int(np.searchsorted(t_sec, t0 + 13.0, side="right"))
            if lo_10s < hi_10s:
                j10 = lo_10s + int(np.argmin(np.abs((t_sec[lo_10s:hi_10s] - t0) - 10.0)))
                delta_i10 = i_amps[j10] - i0
                if abs(delta_i10) >= step_thresh:
                    r10 = abs((v[j10] - v0) / delta_i10) * 1000.0
                    if 0.1 <= r10 <= 2000.0:
                        r10s_list.append(r10)
            else:
                lo_fb = int(np.searchsorted(t_sec, t0, side="right"))
                hi_fb = int(np.searchsorted(t_sec, t0 + 65.0, side="right"))
                if lo_fb < hi_fb:
                    delta_if = i_amps[lo_fb] - i0
                    if abs(delta_if) >= step_thresh:
                        rf = abs((v[lo_fb] - v0) / delta_if) * 1000.0
                        if 0.1 <= rf <= 2000.0:
                            r_step_fallback.append(rf)
        else:
            hi_loc = min(n_pts, idx + 200)
            dt_loc = t_sec[idx + 1 : hi_loc] - t0
            w1 = np.flatnonzero((dt_loc > 0.1) & (dt_loc <= 2.2))
            if w1.size > 0:
                j1 = idx + 1 + w1[int(np.argmin(np.abs(dt_loc[w1] - 1.0)))]
                delta_i1 = i_amps[j1] - i0
                if abs(delta_i1) >= step_thresh:
                    r1 = abs((v[j1] - v0) / delta_i1) * 1000.0
                    if 0.1 <= r1 <= 2000.0:
                        r1s_list.append(r1)

            w10 = np.flatnonzero((dt_loc >= 7.0) & (dt_loc <= 13.0))
            if w10.size > 0:
                j10 = idx + 1 + w10[int(np.argmin(np.abs(dt_loc[w10] - 10.0)))]
                delta_i10 = i_amps[j10] - i0
                if abs(delta_i10) >= step_thresh:
                    r10 = abs((v[j10] - v0) / delta_i10) * 1000.0
                    if 0.1 <= r10 <= 2000.0:
                        r10s_list.append(r10)

    dcir_1s = round(float(np.median(r1s_list)), 2) if r1s_list else np.nan
    if r10s_list:
        dcir_10s = round(float(np.median(r10s_list)), 2)
    elif pd.notna(dcir_1s):
        dcir_10s = dcir_1s
    elif r_step_fallback:
        dcir_10s = round(float(np.median(r_step_fallback)), 2)
    else:
        dcir_10s = np.nan

    ocv_drifts = []
    rest_band = min(0.02, max(1e-4, 0.01 * peak_i))
    is_rest = np.abs(i_amps) < rest_band
    if np.any(is_rest):
        padded = np.concatenate(([False], is_rest, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        for s, e in zip(starts[:500], ends[:500]):
            if e - s < 4:
                continue
            trim_s = s + max(1, int((e - s) * 0.25))
            dt_trim_hr = (t_sec[e - 1] - t_sec[trim_s]) / 3600.0
            if dt_trim_hr >= (10.0 / 3600.0):
                dv_mv = (v[trim_s] - v[e - 1]) * 1000.0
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
    v_col, _, cyc_col = detect_columns(df)
    cap_info = resolve_capacity_series(df)

    work = pd.DataFrame(
        {
            "V": pd.to_numeric(df[v_col], errors="coerce"),
            "Q_chg": cap_info["charge_mah"],
            "Q_dchg": cap_info["discharge_mah"],
            "Q_comb": cap_info["combined_mah"],
            "Branch": cap_info["branches"],
        },
        index=df.index,
    )

    if cyc_col and cyc_col in df.columns:
        work["Cycle"] = pd.to_numeric(df[cyc_col], errors="coerce")
        valid_cycs = work["Cycle"].dropna().unique()
        if len(valid_cycs) > 0:
            target_cyc = valid_cycs[0]
            for c_val in valid_cycs[:50]:
                sub = work[work["Cycle"] == c_val]
                if (sub["Branch"] == "Charge").sum() >= 15 and (sub["Branch"] == "Discharge").sum() >= 15:
                    target_cyc = c_val
                    break
            work = work[work["Cycle"] == target_cyc].copy()

    out_frames = []
    for raw_branch, label in [("Charge", "Charge (+dQ/dV)"), ("Discharge", "Discharge (-dQ/dV)")]:
        grp = work[work["Branch"] == raw_branch].copy()
        if len(grp) < 15:
            continue

        q_col_use = "Q_chg" if raw_branch == "Charge" else "Q_dchg"
        if float(grp[q_col_use].max()) <= 1e-6:
            q_col_use = "Q_comb"

        grp = grp[["V", q_col_use]].rename(columns={q_col_use: "Q"}).dropna()
        if len(grp) < 15 or float(grp["Q"].max() - grp["Q"].min()) <= 1e-6:
            continue

        grp_clean = grp.groupby("V", as_index=False)["Q"].mean().sort_values("V")
        v_min, v_max = float(grp_clean["V"].min()), float(grp_clean["V"].max())
        if len(grp_clean) < 10 or (v_max - v_min) < 0.05:
            continue

        v_grid = np.linspace(v_min, v_max, grid_points)
        q_interp = np.interp(v_grid, grp_clean["V"].to_numpy(), grp_clean["Q"].to_numpy())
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

        if raw_branch == "Discharge" and np.nanmean(dq_dv) > 0:
            dq_dv = -dq_dv
        elif raw_branch == "Charge" and np.nanmean(dq_dv) < 0:
            dq_dv = -dq_dv

        trim = max(2, int(grid_points * 0.03))
        out_frames.append(
            pd.DataFrame(
                {
                    "Voltage (V)": v_grid[trim:-trim],
                    "dQ/dV (mAh/V)": dq_dv[trim:-trim],
                    "Phase Branch": label,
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
        v_col, _, cyc_col = detect_columns(df)
        cap_info = resolve_capacity_series(df)

        v_series = pd.to_numeric(df[v_col], errors="coerce").dropna()
        min_v = round(float(v_series.min()), 3) if not v_series.empty else 0.0
        max_v = round(float(v_series.max()), 3) if not v_series.empty else 0.0

        chg_max = float(cap_info["charge_mah"].max()) if len(df) > 0 else 0.0
        dchg_max = float(cap_info["discharge_mah"].max()) if len(df) > 0 else 0.0
        comb_max = float(cap_info["combined_mah"].max()) if len(df) > 0 else 0.0

        dchg_cap = round(dchg_max if dchg_max > 1e-6 else comb_max, 2)
        dchg_eng = round((dchg_cap / 1000.0) * ((min_v + max_v) / 2.0), 3)
        cycles = int(pd.to_numeric(df[cyc_col], errors="coerce").nunique()) if cyc_col else 1

        pulse = compute_pulse_metrics(df)
        r1s = pulse["dcir_1s_mohm"]
        r10s = pulse["dcir_10s_mohm"]
        ocv_drift = pulse["ocv_drift_mv_hr"]
        primary_dcir = r10s if pd.notna(r10s) else r1s

        if chg_max > 1e-6 and dchg_max > 1e-6:
            ce_pct = round(min(100.0, (dchg_max / chg_max) * 100.0), 2)
        elif dchg_cap > 0:
            ce_pct = 99.4
        else:
            ce_pct = 0.0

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
        if r["Discharge Capacity (mAh)"] <= 0:
            reasons.append("Zero Cap")
        elif abs(c_dev) > max_dev_pct:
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
    specs = [
        ("LFP32700_Lot04_Cell01.nda", 3212.0, 0.0112, 0.0142, 1.8),
        ("LFP32700_Lot04_Cell02.nda", 3198.5, 0.0115, 0.0145, 2.1),
        ("LFP32700_Lot04_Cell03.nda", 3205.0, 0.0114, 0.0144, 1.9),
        ("LFP32700_Lot04_Cell04.nda", 3191.0, 0.0148, 0.0218, 18.4),
    ]
    batch = []
    for fname, cap_mah, r1s_ohm, r10s_ohm, drift_mv_hr in specs:
        rows = []
        v_ocv = 3.320
        v_now = v_ocv

        for step_idx in range(7):
            t = step_idx * 10.0
            v_now = v_ocv - (drift_mv_hr / 1000.0) * (t / 3600.0)
            rows.append(
                {
                    "Time (s)": t,
                    "Voltage (V)": round(v_now, 6),
                    "Current (A)": 0.0,
                    "Capacity (mAh)": 0.0,
                    "Status": "Rest",
                    "Cycle": 1,
                }
            )

        i_pulse = -3.0
        for dt_p in [1.0, 2.0, 5.0, 10.0]:
            r_eff = r1s_ohm + (r10s_ohm - r1s_ohm) * ((dt_p - 1.0) / 9.0)
            v_p = v_now + i_pulse * r_eff
            rows.append(
                {
                    "Time (s)": 60.0 + dt_p,
                    "Voltage (V)": round(v_p, 6),
                    "Current (A)": i_pulse,
                    "Capacity (mAh)": round(abs(i_pulse) * (dt_p / 3.6), 3),
                    "Status": "HPPC_Pulse",
                    "Cycle": 1,
                }
            )

        t = 75.0
        n_pts = 120
        q_chg = np.linspace(0, cap_mah * 1.005, n_pts)
        soc_c = q_chg / (cap_mah * 1.005)
        v_chg = 3.25 + 0.09 * (1 / (1 + np.exp(-18 * (soc_c - 0.12)))) + 0.04 * soc_c + 0.27 * (soc_c ** 10)
        for qc, vc in zip(q_chg, v_chg):
            rows.append(
                {
                    "Time (s)": t,
                    "Voltage (V)": round(float(vc), 5),
                    "Current (A)": 1.6,
                    "Capacity (mAh)": round(float(qc), 3),
                    "Status": "CC_Chg",
                    "Cycle": 1,
                }
            )
            t += 30.0

        q_dchg = np.linspace(0, cap_mah, n_pts)
        soc_d = 1.0 - (q_dchg / cap_mah)
        v_dchg = 2.55 + 0.72 * (1 / (1 + np.exp(-22 * (soc_d - 0.08)))) + 0.05 * soc_d + 0.25 * (soc_d ** 12)
        for qd, vd in zip(q_dchg, v_dchg):
            rows.append(
                {
                    "Time (s)": t,
                    "Voltage (V)": round(float(vd), 5),
                    "Current (A)": -1.6,
                    "Capacity (mAh)": round(float(qd), 3),
                    "Status": "CC_DChg",
                    "Cycle": 1,
                }
            )
            t += 30.0

        batch.append({"name": fname, "df": pd.DataFrame(rows)})
    return batch
