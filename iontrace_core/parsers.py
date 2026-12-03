import datetime
import io
import os
import tempfile
import zipfile
import numpy as np
import pandas as pd


def strip_timezones(df: pd.DataFrame) -> pd.DataFrame:
    """Removes timezone info from datetime columns so SQLite/Excel exports never fail."""
    clean_df = df.copy()
    for col in clean_df.columns:
        if isinstance(clean_df[col].dtype, pd.DatetimeTZDtype):
            clean_df[col] = clean_df[col].dt.tz_localize(None)
        elif clean_df[col].dtype == "object":
            sample = clean_df[col].dropna().head(5)
            if not sample.empty and any(getattr(val, "tzinfo", None) is not None for val in sample):
                clean_df[col] = pd.to_datetime(clean_df[col], errors="coerce").dt.tz_localize(None)
    return clean_df


def normalize_ah_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Converts capacity columns expressed in Ah (e.g., Arbin Discharge_Capacity(Ah)) into mAh."""
    out = df.copy()
    for col in list(out.columns):
        low = str(col).lower()
        if (
            ("cap" in low or "q " in low or "(q" in low)
            and ("(ah)" in low or "/ah" in low or "_ah" in low)
            and "mah" not in low
        ):
            numeric_vals = pd.to_numeric(out[col], errors="coerce")
            if numeric_vals.notna().any():
                new_col = (
                    str(col)
                    .replace("(Ah)", "(mAh)")
                    .replace("(ah)", "(mAh)")
                    .replace("/Ah", "/mAh")
                    .replace("_Ah", "_mAh")
                )
                out[new_col] = numeric_vals * 1000.0
    return out


def extract_text_bytes(file_bytes: bytes) -> bytes:
    """Unwraps ZIP archives even when saved with a .txt extension."""
    if file_bytes.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            members = [
                name
                for name in zf.namelist()
                if not name.startswith("__MACOSX")
                and not name.endswith("/")
                and name.lower().endswith((".txt", ".csv"))
            ]
            if not members:
                raise ValueError("ZIP archive does not contain a .txt or .csv data file.")
            members.sort(key=lambda n: (0 if ("data" in n.lower() or "capacity" in n.lower()) else 1, len(n)))
            return zf.read(members[0])
    return file_bytes


def parse_biologic_txt(file_bytes: bytes) -> pd.DataFrame:
    raw_bytes = extract_text_bytes(file_bytes)
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    lines = text.splitlines()
    header_idx = 0
    for i, line in enumerate(lines[:150]):
        low = line.lower()
        has_time_or_cycle = ("time/s" in low) or ("cycle number" in low) or ("freq/hz" in low)
        has_signal = (
            ("ecell/v" in low)
            or ("ewe/v" in low)
            or ("<i >/ma" in low)
            or ("<i>/ma" in low)
            or ("i/ma" in low)
            or ("q discharge" in low)
            or ("(q-qo)" in low)
        )
        if has_time_or_cycle and has_signal:
            header_idx = i
            break

    df = pd.read_csv(io.StringIO("\n".join(lines[header_idx:])), sep="\t", engine="c", low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    col_map = {
        "time/s": "Time (s)",
        "Ecell/V": "Voltage (V)",
        "Ewe/V": "Voltage (V)",
        "<Ewe>/V": "Voltage (V)",
        "I/mA": "Current (mA)",
        "<I>/mA": "Current (mA)",
        "<I >/mA": "Current (mA)",
        "Q discharge/mA.h": "Discharge_Capacity (mAh)",
        "Q charge/mA.h": "Charge_Capacity (mAh)",
        "(Q-Qo)/mA.h": "Capacity (mAh)",
        "Capacity/mA.h": "Capacity (mAh)",
        "cycle number": "Cycle_Index",
        "ox/red": "ox_red",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    for col in [
        "Time (s)",
        "Voltage (V)",
        "Current (mA)",
        "Discharge_Capacity (mAh)",
        "Charge_Capacity (mAh)",
        "Capacity (mAh)",
        "Cycle_Index",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return strip_timezones(df)


def parse_neware_nda(file_bytes: bytes, suffix: str = ".nda") -> pd.DataFrame:
    """Parses proprietary binary Neware .nda and .ndax files via NewareNDA."""
    import NewareNDA

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        df = NewareNDA.read(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    df.columns = [str(c).strip() for c in df.columns]
    col_map = {
        "Time": "Time (s)",
        "Voltage": "Voltage (V)",
        "Current(mA)": "Current (mA)",
        "Discharge_Capacity(mAh)": "Discharge_Capacity (mAh)",
        "Charge_Capacity(mAh)": "Charge_Capacity (mAh)",
        "Cycle": "Cycle_Index",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    for col in [
        "Time (s)",
        "Voltage (V)",
        "Current (mA)",
        "Discharge_Capacity (mAh)",
        "Charge_Capacity (mAh)",
        "Cycle_Index",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Capacity (mAh)" not in df.columns:
        d_cap = df["Discharge_Capacity (mAh)"].fillna(0) if "Discharge_Capacity (mAh)" in df.columns else 0
        c_cap = df["Charge_Capacity (mAh)"].fillna(0) if "Charge_Capacity (mAh)" in df.columns else 0
        if "Discharge_Capacity (mAh)" in df.columns or "Charge_Capacity (mAh)" in df.columns:
            df["Capacity (mAh)"] = d_cap + c_cap

    return strip_timezones(df)


def parse_biologic_mpr(file_bytes: bytes) -> pd.DataFrame:
    """Parses proprietary binary BioLogic .mpr files via galvani."""
    from galvani import BioLogic

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mpr") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        mpr = BioLogic.MPRfile(tmp_path)
        df = pd.DataFrame(mpr.data)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    df.columns = [str(c).strip() for c in df.columns]
    col_map = {
        "time/s": "Time (s)",
        "Ecell/V": "Voltage (V)",
        "Ewe/V": "Voltage (V)",
        "<Ewe>/V": "Voltage (V)",
        "I/mA": "Current (mA)",
        "<I>/mA": "Current (mA)",
        "<I >/mA": "Current (mA)",
        "Q discharge/mA.h": "Discharge_Capacity (mAh)",
        "Q charge/mA.h": "Charge_Capacity (mAh)",
        "(Q-Qo)/mA.h": "Capacity (mAh)",
        "Capacity/mA.h": "Capacity (mAh)",
        "cycle number": "Cycle_Index",
        "ox/red": "ox_red",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    for col in [
        "Time (s)",
        "Voltage (V)",
        "Current (mA)",
        "Discharge_Capacity (mAh)",
        "Charge_Capacity (mAh)",
        "Capacity (mAh)",
        "Cycle_Index",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return strip_timezones(df)


def parse_cycler_file(raw_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Unified multi-vendor parser dispatcher for single, batch, and daemon ingestion."""
    ext = os.path.splitext(file_name)[1].lower()
    if ext in (".nda", ".ndax"):
        df = parse_neware_nda(raw_bytes, suffix=ext)
    elif ext == ".mpr":
        df = parse_biologic_mpr(raw_bytes)
    elif ext in (".xlsx", ".xls"):
        df = normalize_ah_columns(strip_timezones(pd.read_excel(io.BytesIO(raw_bytes))))
    elif ext == ".csv" and not raw_bytes.startswith(b"PK\x03\x04"):
        df = normalize_ah_columns(strip_timezones(pd.read_csv(io.BytesIO(raw_bytes))))
    elif ext == ".txt" or raw_bytes.startswith(b"PK\x03\x04"):
        df = parse_biologic_txt(raw_bytes)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    if df is None or df.empty or len(df.columns) == 0:
        raise ValueError("Parsed file contains no tabular data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def prepare_plot_df(df: pd.DataFrame, max_points: int = 5000) -> pd.DataFrame:
    if len(df) <= max_points:
        return df
    stride = max(1, len(df) // max_points)
    return df.iloc[::stride].copy()


def detect_columns(df: pd.DataFrame):
    cols = list(df.columns)
    if not cols:
        raise ValueError("File contains no columns.")
    lower_map = {str(c).strip().lower(): c for c in cols}

    voltage_priority = ["voltage (v)", "voltage(v)", "voltage_v", "ewe/v", "<ewe>/v", "ecell/v", "voltage"]
    voltage_col = next((lower_map[k] for k in voltage_priority if k in lower_map), None)
    if voltage_col is None:
        voltage_col = next(
            (c for c in cols if any(k in str(c).lower() for k in ("volt", "ewe", "ecell")) and "time" not in str(c).lower()),
            cols[0],
        )

    capacity_priority = [
        "capacity (mah)",
        "capacity(mah)",
        "capacity_mah",
        "discharge_capacity (mah)",
        "discharge_capacity(mah)",
        "charge_capacity (mah)",
        "charge_capacity(mah)",
        "q discharge/ma.h",
        "(q-qo)/ma.h",
        "capacity/ma.h",
    ]
    capacity_col = next((lower_map[k] for k in capacity_priority if k in lower_map), None)
    if capacity_col is None:
        capacity_col = next(
            (
                c
                for c in cols
                if any(k in str(c).lower() for k in ("discharge_cap", "q-qo", "mah", "ah", "cap"))
                and "ox/red" not in str(c).lower()
                and "time" not in str(c).lower()
            ),
            cols[1] if len(cols) > 1 else cols[0],
        )

    cycle_priority = ["cycle_index", "cycle index", "cycle number", "cycle_number", "cycle_id", "cycle_idx", "cyc#", "cycle"]
    cycle_col = next((lower_map[k] for k in cycle_priority if k in lower_map), None)
    if cycle_col is None:
        cycle_col = next((c for c in cols if "cycl" in str(c).lower() and "time" not in str(c).lower()), None)

    return voltage_col, capacity_col, cycle_col


def detect_hardware_schema(file_name: str, df: pd.DataFrame, selected_schema: str = "Auto-Detect") -> str:
    if selected_schema != "Auto-Detect":
        return selected_schema
    ext = os.path.splitext(file_name)[1].lower()
    cols_lower = " ".join(str(c).lower() for c in df.columns)
    if ext == ".mpr" or "ewe" in cols_lower or "ecell" in cols_lower or "ox_red" in cols_lower:
        return "BioLogic (EC-Lab)"
    if ext in (".nda", ".ndax") or "discharge_capacity (mah)" in cols_lower or "discharge_capacity(mah)" in cols_lower:
        return "Neware (BTS)"
    if ext == ".res" or "step_index" in cols_lower or "test_time(s)" in cols_lower:
        return "Arbin Instruments"
    if "cyc#" in cols_lower or "step#" in cols_lower:
        return "Maccor"
    return "Standardized CSV / Tabular Schema"


def compute_dcir_mohm(df: pd.DataFrame, min_delta_i_amp: float = 0.05, max_step_dt_sec: float = 5.0) -> float:
    """Calculates median cell DC Internal Resistance (DCIR in mOhm) from current-step transitions."""
    if df is None or len(df) < 3:
        return np.nan

    voltage_col, _, _ = detect_columns(df)
    cols_lower = {str(c).strip().lower(): c for c in df.columns}
    current_col = next(
        (
            cols_lower[k]
            for k in [
                "current (ma)", "current_ma", "i/ma", "<i >/ma", "<i>/ma",
                "current(ma)", "current (a)", "current_a", "current(a)", "current",
            ]
            if k in cols_lower
        ),
        next((c for c in df.columns if "curr" in str(c).lower() or str(c).lower().startswith("i/")), None),
    )
    time_col = next(
        (cols_lower[k] for k in ["time (s)", "time_s", "time/s", "test_time(s)", "time"] if k in cols_lower),
        next((c for c in df.columns if "time" in str(c).lower() and "date" not in str(c).lower()), None),
    )

    if voltage_col not in df.columns or current_col is None or current_col not in df.columns:
        return np.nan

    sub_cols = [voltage_col, current_col] + ([time_col] if time_col and time_col in df.columns else [])
    work = df[sub_cols].copy()
    work[voltage_col] = pd.to_numeric(work[voltage_col], errors="coerce")
    work[current_col] = pd.to_numeric(work[current_col], errors="coerce")
    if time_col and time_col in work.columns:
        work[time_col] = pd.to_numeric(work[time_col], errors="coerce")

    work = work.dropna(subset=[voltage_col, current_col])
    if len(work) < 3:
        return np.nan

    v = work[voltage_col].to_numpy(dtype=float)
    i_raw = work[current_col].to_numpy(dtype=float)
    curr_low = str(current_col).lower()
    is_ma = ("ma" in curr_low) and ("(a)" not in curr_low) and ("_a" not in curr_low)
    i_amp = (i_raw / 1000.0) if is_ma else i_raw

    has_time = time_col and time_col in work.columns and work[time_col].notna().sum() >= 3
    t = work[time_col].ffill().bfill().to_numpy(dtype=float) if has_time else np.arange(len(work), dtype=float)

    di = np.diff(i_amp)
    step_indices = np.where(np.abs(di) >= min_delta_i_amp)[0]
    if len(step_indices) == 0:
        return np.nan

    dcir_samples = []
    for idx in step_indices:
        if abs(i_amp[idx + 1]) <= abs(i_amp[idx]):
            continue
        if has_time and (t[idx + 1] - t[idx]) > max_step_dt_sec:
            continue
        delta_i = abs(i_amp[idx + 1] - i_amp[idx])
        delta_v = abs(v[idx + 1] - v[idx])
        if delta_i >= min_delta_i_amp and delta_v > 0:
            r_mohm = (delta_v / delta_i) * 1000.0
            if 0.1 <= r_mohm <= 500.0:
                dcir_samples.append(r_mohm)

    return round(float(np.median(dcir_samples)), 2) if dcir_samples else np.nan


def compute_qa_analytics(df: pd.DataFrame, file_name: str, selected_schema: str = "Auto-Detect"):
    """Computes Executive Summary metrics and Cycle-by-Cycle QA diagnostics."""
    voltage_col, capacity_col, cycle_col = detect_columns(df)
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    current_col = next(
        (
            cols_lower[k]
            for k in ["current (ma)", "current_ma", "i/ma", "<i >/ma", "<i>/ma", "current(ma)", "current (a)", "current(a)", "current"]
            if k in cols_lower
        ),
        next((c for c in df.columns if "curr" in str(c).lower() or str(c).lower().startswith("i/")), None),
    )
    time_col = next(
        (cols_lower[k] for k in ["time (s)", "time_s", "time/s", "test_time(s)", "time"] if k in cols_lower),
        next((c for c in df.columns if "time" in str(c).lower() and "date" not in str(c).lower()), None),
    )
    chg_cap_col = next(
        (cols_lower[k] for k in ["charge_capacity (mah)", "charge_capacity_mah", "q charge/ma.h", "charge_capacity(mah)"] if k in cols_lower),
        next((c for c in df.columns if "charge" in str(c).lower() and "dis" not in str(c).lower() and "cap" in str(c).lower()), None),
    )
    dchg_cap_col = next(
        (cols_lower[k] for k in ["discharge_capacity (mah)", "discharge_capacity_mah", "q discharge/ma.h", "discharge_capacity(mah)"] if k in cols_lower),
        next((c for c in df.columns if "discharge" in str(c).lower() and "cap" in str(c).lower()), None),
    )
    dchg_energy_col = next(
        (c for c in df.columns if "discharge" in str(c).lower() and ("energy" in str(c).lower() or "wh" in str(c).lower())),
        None,
    )

    v_series = pd.to_numeric(df[voltage_col], errors="coerce") if voltage_col in df.columns else pd.Series(dtype=float)
    min_v = float(v_series.min()) if not v_series.dropna().empty else 0.0
    max_v = float(v_series.max()) if not v_series.dropna().empty else 0.0
    avg_v = float(v_series.mean()) if not v_series.dropna().empty else 0.0

    dcir_mohm = compute_dcir_mohm(df)
    dcir_str = f"{dcir_mohm:.2f} mOhm" if pd.notna(dcir_mohm) else "N/A (No Current Step)"

    if v_series.dropna().empty:
        voltage_status = "WARNING - No numeric voltage signal detected"
    elif min_v < 1.50 or max_v > 4.50 or max_v > 10.0:
        voltage_status = f"WARNING - Out of nominal window ({min_v:.3f} V to {max_v:.3f} V)"
    else:
        voltage_status = f"PASS - Within safe nominal window ({min_v:.3f} V to {max_v:.3f} V)"

    detected_schema = detect_hardware_schema(file_name, df, selected_schema)
    generated_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    work_df = df.copy()
    if cycle_col and cycle_col in df.columns:
        work_df["_cycle_grp"] = pd.to_numeric(work_df[cycle_col], errors="coerce").fillna(1).astype(int)
    else:
        work_df["_cycle_grp"] = 1

    cycle_records = []
    for cyc_id, grp in work_df.groupby("_cycle_grp", sort=True):
        gv = pd.to_numeric(grp[voltage_col], errors="coerce")
        c_min_v = float(gv.min()) if not gv.dropna().empty else np.nan
        c_max_v = float(gv.max()) if not gv.dropna().empty else np.nan
        gi = pd.to_numeric(grp[current_col], errors="coerce") if (current_col and current_col in grp.columns) else None

        if chg_cap_col and chg_cap_col in grp.columns:
            max_chg = float(pd.to_numeric(grp[chg_cap_col], errors="coerce").abs().max())
        elif gi is not None and capacity_col in grp.columns:
            chg_mask = gi > 0
            max_chg = float(pd.to_numeric(grp.loc[chg_mask, capacity_col], errors="coerce").abs().max()) if chg_mask.any() else 0.0
        elif capacity_col in grp.columns:
            max_chg = float(pd.to_numeric(grp[capacity_col], errors="coerce").abs().max())
        else:
            max_chg = 0.0

        if dchg_cap_col and dchg_cap_col in grp.columns:
            max_dchg = float(pd.to_numeric(grp[dchg_cap_col], errors="coerce").abs().max())
        elif gi is not None and capacity_col in grp.columns:
            dchg_mask = gi < 0
            max_dchg = float(pd.to_numeric(grp.loc[dchg_mask, capacity_col], errors="coerce").abs().max()) if dchg_mask.any() else 0.0
        elif capacity_col in grp.columns:
            max_dchg = float(pd.to_numeric(grp[capacity_col], errors="coerce").abs().max())
        else:
            max_dchg = 0.0

        max_chg = 0.0 if pd.isna(max_chg) else max_chg
        max_dchg = 0.0 if pd.isna(max_dchg) else max_dchg

        if max_chg > 0 and max_dchg > 0:
            ce_pct = round((max_dchg / max_chg) * 100.0, 2)
        elif max_dchg > 0 and max_chg == 0:
            ce_pct = 100.0
        else:
            ce_pct = np.nan

        dchg_energy_wh = np.nan
        if dchg_energy_col and dchg_energy_col in grp.columns:
            val = pd.to_numeric(grp[dchg_energy_col], errors="coerce").abs().max()
            if pd.notna(val):
                raw_e = float(val)
                col_low = str(dchg_energy_col).lower()
                v_ceil = max(c_max_v if pd.notna(c_max_v) else 5.0, 5.0)
                max_phys_wh = (max_dchg / 1000.0) * v_ceil * 1.2 if max_dchg > 0 else np.inf
                dchg_energy_wh = (raw_e / 1000.0) if (("mwh" in col_low) or ("mw.h" in col_low) or (raw_e > max_phys_wh)) else raw_e

        if pd.isna(dchg_energy_wh) and max_dchg > 0 and not gv.dropna().empty:
            v_dchg_mean = float(gv[gi < 0].mean()) if (gi is not None and (gi < 0).any()) else float(gv.mean())
            dchg_energy_wh = float((max_dchg / 1000.0) * v_dchg_mean)

        clean_energy_wh = round(abs(dchg_energy_wh), 4) if pd.notna(dchg_energy_wh) else 0.0

        cycle_records.append(
            {
                "Cycle_Index": int(cyc_id),
                "Max_Charge_Capacity (mAh)": round(max_chg, 3),
                "Max_Discharge_Capacity (mAh)": round(max_dchg, 3),
                "Coulombic_Efficiency (%)": round(ce_pct, 2) if pd.notna(ce_pct) else None,
                "Discharge_Energy (Wh)": clean_energy_wh,
                "Min_Voltage (V)": round(c_min_v, 4) if pd.notna(c_min_v) else None,
                "Max_Voltage (V)": round(c_max_v, 4) if pd.notna(c_max_v) else None,
            }
        )

    cycle_summary_df = pd.DataFrame(cycle_records)
    exec_summary_df = pd.DataFrame(
        [
            ("Source File Name", file_name),
            ("Report Generated (Local)", generated_ts),
            ("Detected Hardware Schema", detected_schema),
            ("Total Data Points Ingested", f"{len(df):,}"),
            ("Total Cycles Detected", f"{len(cycle_summary_df):,}"),
            ("Min Voltage (V)", round(min_v, 4)),
            ("Max Voltage (V)", round(max_v, 4)),
            ("Average Voltage (V)", round(avg_v, 4)),
            ("DC Internal Resistance (DCIR)", dcir_str),
            ("Voltage Window QA Check", voltage_status),
        ],
        columns=["Metric", "Value"],
    )
    return exec_summary_df, cycle_summary_df, voltage_status, detected_schema


def build_batch_grading_table(
    parsed_items: list[dict],
    selected_schema: str = "Auto-Detect",
    max_dev_pct: float = 2.5,
    min_ce_pct: float = 98.0,
    max_dcir_dev_pct: float = 5.0,
    max_dcir_mohm: float | None = None,
) -> pd.DataFrame:
    """Computes Multi-Cell Batch Grading KPIs across Capacity & DCIR and assigns Grade A vs. Hold."""
    records = []
    for item in parsed_items:
        fname = item["name"]
        df = item["df"]
        _, cyc_df, _, detected_schema = compute_qa_analytics(df, fname, selected_schema)

        dchg_cap = float(cyc_df["Max_Discharge_Capacity (mAh)"].max()) if not cyc_df.empty else 0.0
        dchg_eng = float(cyc_df["Discharge_Energy (Wh)"].max()) if not cyc_df.empty else 0.0
        dcir_val = compute_dcir_mohm(df)

        valid_ce = cyc_df["Coulombic_Efficiency (%)"].dropna() if not cyc_df.empty else pd.Series(dtype=float)
        ce_val = min(float(valid_ce.mean()) if not valid_ce.empty else 100.0, 100.0)

        min_v = float(cyc_df["Min_Voltage (V)"].min()) if (not cyc_df.empty and cyc_df["Min_Voltage (V)"].notna().any()) else 0.0
        max_v = float(cyc_df["Max_Voltage (V)"].max()) if (not cyc_df.empty and cyc_df["Max_Voltage (V)"].notna().any()) else 0.0

        records.append(
            {
                "Cell / File ID": os.path.splitext(fname)[0],
                "Hardware Schema": detected_schema,
                "Cycles": int(len(cyc_df)),
                "Discharge Capacity (mAh)": round(dchg_cap, 2),
                "Discharge Energy (Wh)": round(dchg_eng, 3),
                "DCIR (mΩ)": dcir_val,
                "Coulombic Efficiency (%)": round(ce_val, 2),
                "Min Voltage (V)": round(min_v, 3),
                "Max Voltage (V)": round(max_v, 3),
                "Voltage Range (V)": f"{min_v:.3f} - {max_v:.3f}",
            }
        )

    batch_df = pd.DataFrame(records)
    mean_cap = float(batch_df["Discharge Capacity (mAh)"].mean()) if not batch_df.empty else 0.0
    batch_df["Capacity Deviation (%)"] = (
        (((batch_df["Discharge Capacity (mAh)"] - mean_cap) / mean_cap) * 100.0).round(2) if mean_cap > 0 else 0.0
    )

    valid_dcir = batch_df["DCIR (mΩ)"].dropna() if not batch_df.empty else pd.Series(dtype=float)
    mean_dcir = float(valid_dcir.mean()) if not valid_dcir.empty else np.nan
    batch_df["DCIR Dev (%)"] = (
        (((batch_df["DCIR (mΩ)"] - mean_dcir) / mean_dcir) * 100.0).round(2)
        if (pd.notna(mean_dcir) and mean_dcir > 0)
        else np.nan
    )

    def classify_cell(row):
        cap_ok = abs(row["Capacity Deviation (%)"]) <= max_dev_pct
        ce_ok = row["Coulombic Efficiency (%)"] >= min_ce_pct
        dcir_ok = True
        if pd.notna(row["DCIR (mΩ)"]):
            if pd.notna(row["DCIR Dev (%)"]) and row["DCIR Dev (%)"] > max_dcir_dev_pct:
                dcir_ok = False
            if max_dcir_mohm is not None and row["DCIR (mΩ)"] > max_dcir_mohm:
                dcir_ok = False
        if cap_ok and ce_ok and dcir_ok:
            return "Grade A - Matched"
        if (not (cap_ok and ce_ok)) and (not dcir_ok):
            return "Dual Outlier - Hold"
        if not dcir_ok:
            return "High DCIR - Hold"
        return "Outlier / Hold"

    batch_df["Auto-Grade"] = batch_df.apply(classify_cell, axis=1)
    return batch_df


def generate_demo_lfp_batch() -> list[dict]:
    """Generates a 4-Cell 3.2V LFP (3,200 mAh) Neware batch preset (3 Matched + 1 High-DCIR Outlier)."""
    specs = [
        ("LFP32700_Lot04_Cell01.nda", 3212.0, 14.20),
        ("LFP32700_Lot04_Cell02.nda", 3198.5, 14.50),
        ("LFP32700_Lot04_Cell03.nda", 3205.0, 14.35),
        ("LFP32700_Lot04_Cell04.nda", 3191.0, 21.80),
    ]
    items = []
    i_amp = 1.6
    for fname, dchg_cap_mah, dcir_mohm in specs:
        chg_cap_mah = round(dchg_cap_mah / 0.994, 2)
        ir_drop = i_amp * (dcir_mohm / 1000.0)

        t_rest1, v_rest1, i_rest1 = np.array([0.0, 1.0, 2.0]), np.full(3, 3.280), np.zeros(3)
        n_chg = 60
        soc = np.linspace(0.0, 1.0, n_chg)
        t_chg = 3.0 + np.arange(n_chg) * 60.0
        v_chg_start = 3.280 + ir_drop
        v_chg = v_chg_start + (3.650 - v_chg_start) * (0.38 * (soc ** 0.35) + 0.62 * (soc ** 8))
        i_chg = np.full(n_chg, i_amp * 1000.0)

        t_rest2, v_rest2, i_rest2 = t_chg[-1] + np.array([1.0, 2.0, 3.0]), np.full(3, 3.350), np.zeros(3)
        n_dchg = 60
        dod = np.linspace(0.0, 1.0, n_dchg)
        t_dchg = t_rest2[-1] + 1.0 + np.arange(n_dchg) * 60.0
        v_dchg_start = 3.350 - ir_drop
        v_dchg = v_dchg_start - (v_dchg_start - 2.500) * (0.22 * (dod ** 0.45) + 0.78 * (dod ** 9))
        i_dchg = np.full(n_dchg, -i_amp * 1000.0)

        total_len = 3 + n_chg + 3 + n_dchg
        df_cell = pd.DataFrame(
            {
                "Time (s)": np.concatenate([t_rest1, t_chg, t_rest2, t_dchg]),
                "Voltage (V)": np.round(np.concatenate([v_rest1, v_chg, v_rest2, v_dchg]), 4),
                "Current (mA)": np.concatenate([i_rest1, i_chg, i_rest2, i_dchg]),
                "Charge_Capacity (mAh)": np.round(
                    np.concatenate([np.zeros(3), soc * chg_cap_mah, np.full(3, chg_cap_mah), np.full(n_dchg, chg_cap_mah)]), 2
                ),
                "Discharge_Capacity (mAh)": np.round(
                    np.concatenate([np.zeros(3), np.zeros(n_chg), np.zeros(3), dod * dchg_cap_mah]), 2
                ),
                "Capacity (mAh)": np.round(
                    np.concatenate([np.zeros(3), soc * chg_cap_mah, np.zeros(3), dod * dchg_cap_mah]), 2
                ),
                "Cycle_Index": np.ones(total_len, dtype=int),
                "Status": ["Rest"] * 3 + ["CC_Chg"] * n_chg + ["Rest"] * 3 + ["CC_DChg"] * n_dchg,
            }
        )
        items.append({"name": fname, "df": df_cell})
    return items
