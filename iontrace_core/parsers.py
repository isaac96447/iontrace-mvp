import datetime
import io
import os
import re
import tempfile
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

_HEADER_KEYWORDS = (
    "volt",
    "ewe",
    "ecell",
    "curr",
    "cap",
    "mah",
    "ma.h",
    "time",
    "cycle",
    "step",
    "status",
    "state",
    "energy",
    "power",
    "temp",
    "freq",
    "z'",
    "re(z)",
)

_SUMMARY_SHEET_TOKENS = (
    "info",
    "global",
    "unit",
    "test",
    "stat",
    "summary",
    "cycle",
    "step",
    "log",
    "memo",
    "config",
)

_DETAIL_SHEET_TOKENS = (
    "record",
    "detail",
    "channel",
    "data",
    "sheet1",
    "raw",
    "timeseries",
    "profile",
)

_RE_DAYS_COLON = re.compile(r"^:?(\d+):(\d{1,2}):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
_RE_DAYS_DASH = re.compile(r"^(\d+)[-\s]+(\d{1,2}):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
_RE_DAYS_WORD = re.compile(
    r"^(\d+)\s*days?\s*,?\s*(\d{1,2}):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$",
    re.IGNORECASE,
)
_RE_HMS = re.compile(r"^(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
_RE_MS = re.compile(r"^(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")


def strip_timezones(df: pd.DataFrame) -> pd.DataFrame:
    """Removes timezone info from datetime columns so Excel writers never crash."""
    out = df.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            out[col] = out[col].dt.tz_localize(None)
        elif out[col].dtype == object:
            sample = out[col].dropna().head(20)
            if not sample.empty and any(
                isinstance(v, (datetime.datetime, pd.Timestamp)) and v.tzinfo is not None
                for v in sample
            ):
                out[col] = out[col].apply(
                    lambda v: v.replace(tzinfo=None)
                    if isinstance(v, (datetime.datetime, pd.Timestamp)) and v.tzinfo is not None
                    else v
                )
    return out


def _score_header_cells(cells: list) -> int:
    cleaned = [str(c).strip().lower() for c in cells if pd.notna(c) and str(c).strip() != ""]
    if len(cleaned) < 2:
        return 0

    hits = 0
    has_electrical = False
    for text in cleaned:
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text):
            continue
        if any(k in text for k in _HEADER_KEYWORDS) or text in ("v", "i", "q", "t"):
            hits += 1
            if (
                any(k in text for k in ("volt", "ewe", "ecell", "curr", "cap", "mah", "ma.h", "freq", "re(z)"))
                or text in ("v", "i", "q")
            ):
                has_electrical = True

    return hits if (hits >= 2 and has_electrical) else 0


def _find_header_row_in_frame(preview_df: pd.DataFrame) -> tuple[int, int]:
    best_idx = 0
    best_score = 0
    for idx in range(len(preview_df)):
        score = _score_header_cells(preview_df.iloc[idx].tolist())
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx, best_score


def _clean_column_names(cols) -> list[str]:
    seen: dict[str, int] = {}
    cleaned = []
    for idx, raw in enumerate(cols):
        name = re.sub(r"\s+", " ", str(raw).replace("\ufeff", "").strip())
        if not name or name.lower().startswith("unnamed:"):
            name = f"Col_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cleaned.append(name)
    return cleaned


def _time_unit_multiplier(col_name: str) -> float:
    name_l = col_name.lower()
    if any(tok in name_l for tok in ("(ms)", "/ms", "_ms", "msec", "millisec")):
        return 1e-3
    if any(tok in name_l for tok in ("(min)", "/min", "_min", "minute")):
        return 60.0
    if any(tok in name_l for tok in ("(h)", "(hr)", "(hrs)", "/h", "/hr", "_hr", "hour")):
        return 3600.0
    return 1.0


def parse_duration_value(val, unit_mult: float = 1.0) -> tuple[float, bool]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan, False
    if pd.isna(val):
        return np.nan, False

    if isinstance(val, (datetime.timedelta, pd.Timedelta)):
        return float(val.total_seconds()), False
    if isinstance(val, datetime.time) and not isinstance(val, datetime.datetime):
        secs = val.hour * 3600.0 + val.minute * 60.0 + val.second + (val.microsecond / 1e6)
        return secs, False
    if isinstance(val, (datetime.datetime, pd.Timestamp)):
        dt = val.to_pydatetime() if isinstance(val, pd.Timestamp) else val
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        if dt.year in (1899, 1900):
            epoch = datetime.datetime(1899, 12, 31) if dt < datetime.datetime(1900, 3, 1) else datetime.datetime(1899, 12, 30)
            return float((dt - epoch).total_seconds()), False
        return float(dt.timestamp()), True

    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        return (fval * unit_mult if np.isfinite(fval) else np.nan), False

    text = str(val).strip()
    if not text:
        return np.nan, False

    try:
        fval = float(text.replace(",", ".")) if ("," in text and "." not in text and text.count(",") == 1) else float(text)
        if np.isfinite(fval):
            return fval * unit_mult, False
    except ValueError:
        pass

    m = _RE_DAYS_COLON.match(text) or _RE_DAYS_DASH.match(text) or _RE_DAYS_WORD.match(text)
    if m:
        days, hrs, mins, secs = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
        return days * 86400.0 + hrs * 3600.0 + mins * 60.0 + secs, False

    m = _RE_HMS.match(text)
    if m:
        hrs, mins, secs = int(m.group(1)), int(m.group(2)), float(m.group(3))
        return hrs * 3600.0 + mins * 60.0 + secs, False

    m = _RE_MS.match(text)
    if m:
        mins, secs = int(m.group(1)), float(m.group(2))
        return mins * 60.0 + secs, False

    try:
        ts = pd.to_datetime(text, errors="coerce")
        if pd.notna(ts):
            dt = ts.to_pydatetime()
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            if dt.year in (1899, 1900):
                epoch = datetime.datetime(1899, 12, 31) if dt < datetime.datetime(1900, 3, 1) else datetime.datetime(1899, 12, 30)
                return float((dt - epoch).total_seconds()), False
            return float(dt.timestamp()), True
    except Exception:
        pass

    try:
        td = pd.to_timedelta(text, errors="coerce")
        if pd.notna(td):
            return float(td.total_seconds()), False
    except Exception:
        pass

    return np.nan, False


def parse_time_series_to_seconds(series: pd.Series, col_name: str = "") -> np.ndarray:
    """Fast vectorized parser converting numeric, >24h duration, or datetime columns to seconds."""
    unit_mult = _time_unit_multiplier(col_name)

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float) * unit_mult

    if pd.api.types.is_timedelta64_dtype(series):
        return series.dt.total_seconds().to_numpy(dtype=float)

    if pd.api.types.is_datetime64_any_dtype(series):
        clean_dt = series.dt.tz_localize(None) if isinstance(series.dtype, pd.DatetimeTZDtype) else series
        valid = clean_dt.dropna()
        if valid.empty:
            return np.full(len(series), np.nan, dtype=float)
        if valid.dt.year.isin([1899, 1900]).all():
            epoch = pd.Timestamp("1899-12-30")
            secs = (clean_dt - epoch).dt.total_seconds().to_numpy(dtype=float)
            early = clean_dt < pd.Timestamp("1900-03-01")
            secs[early.to_numpy()] -= 86400.0
            return secs
        return (clean_dt - valid.iloc[0]).dt.total_seconds().to_numpy(dtype=float)

    # Fast path 1: string-encoded numbers (common in CSVs)
    num_try = pd.to_numeric(series, errors="coerce")
    non_null_cnt = int(series.notna().sum())
    if non_null_cnt > 0 and int(num_try.notna().sum()) >= int(non_null_cnt * 0.9):
        return num_try.to_numpy(dtype=float) * unit_mult

    # Check sample to pick a vectorized parser for large string series
    sample = series.dropna().head(50)
    if not sample.empty and all(isinstance(v, str) for v in sample):
        str_s = series.astype(str).str.strip()
        sample_s = sample.astype(str).str.strip()

        # Fast path 2: D:HH:MM:SS or D-HH:MM:SS or HHH:MM:SS
        if sample_s.str.match(r"^:?\d+[:\-\s]+\d{1,2}:\d{1,2}:\d{1,2}").mean() > 0.7:
            ext = str_s.str.extract(r"^:?(\d+)[:\-\s]+(\d{1,2}):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
            if ext.notna().all(axis=1).mean() > 0.7:
                return (
                    pd.to_numeric(ext[0], errors="coerce").to_numpy(dtype=float) * 86400.0
                    + pd.to_numeric(ext[1], errors="coerce").to_numpy(dtype=float) * 3600.0
                    + pd.to_numeric(ext[2], errors="coerce").to_numpy(dtype=float) * 60.0
                    + pd.to_numeric(ext[3], errors="coerce").to_numpy(dtype=float)
                )

        if sample_s.str.match(r"^\d+:\d{1,2}:\d{1,2}").mean() > 0.7:
            ext = str_s.str.extract(r"^(\d+):(\d{1,2}):(\d{1,2}(?:\.\d+)?)$")
            if ext.notna().all(axis=1).mean() > 0.7:
                return (
                    pd.to_numeric(ext[0], errors="coerce").to_numpy(dtype=float) * 3600.0
                    + pd.to_numeric(ext[1], errors="coerce").to_numpy(dtype=float) * 60.0
                    + pd.to_numeric(ext[2], errors="coerce").to_numpy(dtype=float)
                )

        # Fast path 3: vectorized wall-clock timestamps
        dt_try = pd.to_datetime(str_s, errors="coerce")
        if int(dt_try.notna().sum()) >= int(non_null_cnt * 0.85):
            clean_dt = dt_try.dt.tz_localize(None) if isinstance(dt_try.dtype, pd.DatetimeTZDtype) else dt_try
            valid = clean_dt.dropna()
            if not valid.empty:
                return (clean_dt - valid.iloc[0]).dt.total_seconds().to_numpy(dtype=float)

    # Fallback: mixed object column (e.g., openpyxl datetime.time + 1900 dates)
    n = len(series)
    secs = np.full(n, np.nan, dtype=float)
    wall_flags = np.zeros(n, dtype=bool)
    for idx, val in enumerate(series):
        s_val, is_wall = parse_duration_value(val, unit_mult)
        secs[idx] = s_val
        wall_flags[idx] = is_wall

    if np.any(wall_flags):
        valid_wall = secs[wall_flags & np.isfinite(secs)]
        if valid_wall.size > 0:
            secs[wall_flags] = secs[wall_flags] - valid_wall[0]

    return secs


def stitch_monotonic_time(t_sec: np.ndarray) -> np.ndarray:
    """
    Vectorized reconstruction of a monotonically non-decreasing timeline when a cycler
    resets time to 0 at step boundaries or rolls back after a pause.
    """
    arr = np.asarray(t_sec, dtype=float)
    if arr.size < 2:
        return arr.copy()

    finite_idx = np.flatnonzero(np.isfinite(arr))
    if finite_idx.size < 2:
        return arr.copy()

    vals = arr[finite_idx]
    diffs = np.diff(vals)
    neg_pos = np.flatnonzero(diffs < -1e-9)
    if neg_pos.size == 0:
        return arr.copy()

    pos_diffs = diffs[diffs > 1e-6]
    median_dt = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
    reset_window = max(30.0, median_dt * 5.0)

    deltas = np.zeros(vals.size, dtype=float)
    for p in neg_pos:
        prev_raw = vals[p]
        cur = vals[p + 1]
        if cur <= reset_window:
            deltas[p + 1] = prev_raw
        else:
            deltas[p + 1] = (prev_raw - cur) + median_dt

    out = arr.copy()
    out[finite_idx] = vals + np.cumsum(deltas)
    return out


def _select_best_time_column(df: pd.DataFrame) -> str | None:
    cols = list(df.columns)
    time_candidates = [
        c
        for c in cols
        if ("time" in c.lower() or "date" in c.lower() or c.lower() in ("t", "t/s", "time/s"))
        and "step" not in c.lower()
    ]
    for pref in ("test_time", "test time", "total time", "total_time", "time/s", "time(s)", "time (s)"):
        for c in time_candidates:
            if pref in c.lower():
                return c
    if time_candidates:
        return time_candidates[0]

    for c in cols:
        if "time" in c.lower() or c.lower() == "t":
            return c
    return None


def _clean_telemetry_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()
    out.columns = _clean_column_names(out.columns)
    out = out.dropna(axis=1, how="all").dropna(axis=0, how="all")
    if out.empty:
        return out

    first_col = out.columns[0]
    if out[first_col].dtype == object:
        repeated_hdr = out[first_col].astype(str).str.strip().str.lower() == first_col.strip().lower()
        if repeated_hdr.any():
            out = out[~repeated_hdr].copy()

    numeric_tokens = ("volt", "ewe", "ecell", "curr", "cap", "mah", "ma.h", "energy", "power", "temp", "freq", "z'", "re(z)", "cycle", "step")
    for col in out.columns:
        col_l = col.lower()
        if any(tok in col_l for tok in numeric_tokens) and "status" not in col_l and "state" not in col_l and "time" not in col_l and "date" not in col_l:
            if out[col].dtype == object:
                coerced = pd.to_numeric(out[col], errors="coerce")
                if coerced.notna().sum() < len(out) * 0.5:
                    sample_str = out[col].dropna().head(50).astype(str)
                    if sample_str.str.contains(",").any():
                        coerced_eu = pd.to_numeric(out[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
                        if coerced_eu.notna().sum() > coerced.notna().sum():
                            coerced = coerced_eu
                if coerced.notna().sum() >= max(1, int(len(out) * 0.4)):
                    out[col] = coerced

    v_col = next(
        (c for c in out.columns if "volt" in c.lower() or c.lower() in ("v", "ewe/v", "ecell/v", "ewe")),
        None,
    )
    if v_col is not None and pd.api.types.is_numeric_dtype(out[v_col]):
        v_vals = out[v_col].to_numpy(dtype=float)
        finite_v = v_vals[np.isfinite(v_vals)]
        if finite_v.size >= 10:
            q01, med_v, q99 = np.percentile(finite_v, [1, 50, 99])
            if 0.0 <= q01 and q99 <= 6.5:
                bad_v = np.isfinite(v_vals) & ((v_vals > 50.0) | (v_vals < -10.0))
            else:
                span = max(50.0, abs(med_v) * 5.0)
                bad_v = np.isfinite(v_vals) & (np.abs(v_vals - med_v) > span)
            if bad_v.any() and bad_v.sum() < max(5, int(len(out) * 0.02)):
                out.loc[bad_v, v_col] = np.nan

    t_col = _select_best_time_column(out)
    if t_col is not None:
        t_raw_sec = parse_time_series_to_seconds(out[t_col], t_col)
        finite_t = t_raw_sec[np.isfinite(t_raw_sec)]
        if finite_t.size >= max(2, int(len(out) * 0.3)):
            t_monotonic = stitch_monotonic_time(t_raw_sec)
            first_valid = t_monotonic[np.isfinite(t_monotonic)][0]
            if first_valid < 0:
                t_monotonic = t_monotonic - first_valid
            if "Test_Time (s)" in out.columns:
                out["Test_Time (s)"] = np.round(t_monotonic, 4)
            else:
                out.insert(0, "Test_Time (s)", np.round(t_monotonic, 4))

    return strip_timezones(out).reset_index(drop=True)


def _parse_excel_bytes(raw_bytes: bytes, ext: str) -> pd.DataFrame:
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        xl = pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine)
    except ImportError as exc:
        if ext == ".xls":
            raise ValueError("Legacy `.xls` files require `xlrd` or re-saving the workbook as `.xlsx`.") from exc
        raise

    candidates = []
    for sheet_idx, sheet_name in enumerate(xl.sheet_names):
        try:
            preview = pd.read_excel(xl, sheet_name=sheet_name, header=None, nrows=40)
        except Exception:
            continue
        if preview.empty:
            continue

        hdr_row, score = _find_header_row_in_frame(preview)
        if score == 0:
            continue

        name_l = sheet_name.lower()
        is_detail_name = any(tok in name_l for tok in _DETAIL_SHEET_TOKENS)
        is_summary_name = any(tok in name_l for tok in _SUMMARY_SHEET_TOKENS) and not is_detail_name
        cols_sig = tuple(_clean_column_names(preview.iloc[hdr_row].tolist()))
        preview_rows = max(0, len(preview) - hdr_row - 1)

        candidates.append(
            {
                "sheet_idx": sheet_idx,
                "sheet_name": sheet_name,
                "hdr_row": hdr_row,
                "score": score,
                "is_detail": is_detail_name,
                "is_summary": is_summary_name,
                "cols_sig": cols_sig,
                "preview_rows": preview_rows,
            }
        )

    if not candidates:
        for sheet_name in xl.sheet_names:
            df_fb = pd.read_excel(xl, sheet_name=sheet_name)
            if not df_fb.empty:
                return _clean_telemetry_df(df_fb)
        raise ValueError("Excel workbook contains no readable telemetry sheets.")

    non_summary = [c for c in candidates if not c["is_summary"]]
    pool = non_summary if non_summary else candidates
    pool.sort(key=lambda c: (c["is_detail"], c["preview_rows"] >= 10, c["score"], c["preview_rows"]), reverse=True)
    primary = pool[0]

    matching_sheets = [c for c in pool if c["cols_sig"] == primary["cols_sig"]]
    matching_sheets.sort(key=lambda c: c["sheet_idx"])

    frames = []
    for item in matching_sheets:
        df_sheet = pd.read_excel(xl, sheet_name=item["sheet_name"], header=item["hdr_row"])
        if not df_sheet.empty:
            frames.append(df_sheet)

    if not frames:
        raise ValueError("Matched Excel telemetry sheet(s) contained no rows.")

    combined = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return _clean_telemetry_df(combined)


def _decode_header_preview(raw_bytes: bytes, max_bytes: int = 65_536) -> tuple[list[str], str]:
    """Decodes only the first 64 KB to locate the header without loading 100MB+ text into RAM."""
    chunk = raw_bytes[:max_bytes]
    # Trim up to 3 trailing bytes in case a multi-byte UTF-8 char was split at max_bytes
    chosen_enc = "latin-1"
    preview_text = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "cp1252", "latin-1"):
        try:
            preview_text = chunk.decode(enc)
            chosen_enc = enc
            break
        except UnicodeDecodeError:
            if len(raw_bytes) > max_bytes:
                try:
                    preview_text = chunk[:-4].decode(enc)
                    chosen_enc = enc
                    break
                except UnicodeDecodeError:
                    continue
            continue

    if preview_text is None:
        preview_text = chunk.decode("latin-1", errors="replace")
        chosen_enc = "latin-1"

    lines = preview_text.splitlines()
    if len(raw_bytes) > max_bytes and len(lines) > 1:
        lines = lines[:-1]
    return lines, chosen_enc


def _detect_delimiter(line: str) -> str:
    counts = {sep: line.count(sep) for sep in ("\t", ",", ";", "|")}
    best_sep, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    return best_sep if best_cnt > 0 else ","


def _parse_delimited_bytes(raw_bytes: bytes) -> pd.DataFrame:
    lines, encoding = _decode_header_preview(raw_bytes)
    if not lines:
        raise ValueError("File is empty.")

    header_idx = None
    for idx, line in enumerate(lines[:25]):
        m = re.search(r"nb\s+header\s+lines\s*:\s*(\d+)", line, re.IGNORECASE)
        if m:
            nb_hdr = int(m.group(1))
            if 1 <= nb_hdr <= len(lines):
                header_idx = nb_hdr - 1
            break

    if header_idx is None:
        best_score = 0
        best_idx = 0
        for idx, line in enumerate(lines[:60]):
            if not line.strip():
                continue
            sep = _detect_delimiter(line)
            tokens = [tok.strip().strip('"').strip("'") for tok in line.split(sep)]
            score = _score_header_cells(tokens)
            if score > best_score:
                best_score = score
                best_idx = idx
        header_idx = best_idx

    sep = _detect_delimiter(lines[header_idx])
    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        sep=sep,
        skiprows=header_idx,
        encoding=encoding,
        on_bad_lines="skip",
        low_memory=True,
    )
    return _clean_telemetry_df(df)


def _parse_neware_binary(raw_bytes: bytes, ext: str) -> pd.DataFrame:
    try:
        import NewareNDA
    except ImportError as exc:
        raise ImportError("NewareNDA is required to parse `.nda` / `.ndax` files.") from exc

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        df = NewareNDA.read(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return _clean_telemetry_df(df)


def _parse_biologic_mpr(raw_bytes: bytes) -> pd.DataFrame:
    try:
        from galvani import BioLogic
    except ImportError as exc:
        raise ImportError("galvani is required to parse BioLogic `.mpr` files.") from exc

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mpr", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name
        mpr = BioLogic.MPRfile(tmp_path)
        df = pd.DataFrame(mpr.data)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return _clean_telemetry_df(df)


def parse_cycler_file(
    file_input: Union[bytes, bytearray, str, Path, io.IOBase],
    file_name: str | None = None,
) -> pd.DataFrame:
    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        raw_bytes = path.read_bytes()
        resolved_name = file_name or path.name
    elif isinstance(file_input, (bytes, bytearray)):
        raw_bytes = bytes(file_input)
        resolved_name = file_name or "uploaded.csv"
    elif hasattr(file_input, "read"):
        raw_bytes = file_input.read()
        if isinstance(raw_bytes, str):
            raw_bytes = raw_bytes.encode("utf-8")
        resolved_name = file_name or getattr(file_input, "name", "uploaded.csv")
    else:
        raise TypeError(f"Unsupported file input type: {type(file_input).__name__}")

    ext = os.path.splitext(str(resolved_name).lower())[1]

    if ext in (".nda", ".ndax"):
        df = _parse_neware_binary(raw_bytes, ext)
    elif ext == ".mpr":
        df = _parse_biologic_mpr(raw_bytes)
    elif ext in (".xlsx", ".xls"):
        df = _parse_excel_bytes(raw_bytes, ext)
    else:
        df = _parse_delimited_bytes(raw_bytes)

    if df.empty:
        raise ValueError(f"No valid battery telemetry rows could be extracted from `{resolved_name}`.")
    return df
