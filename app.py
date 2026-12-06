import datetime
import hashlib
import io
import json
import os
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

from iontrace_core import (
    BMS_VARIANT_PROFILES,
    GenealogyStore,
    build_batch_grading_table,
    compute_dqdv_curve,
    compute_pulse_metrics,
    compute_qa_analytics,
    decode_rs485_bms_packet,
    detect_columns,
    generate_demo_lfp_batch,
    parse_cycler_file,
    prepare_plot_df,
    simulate_rs485_bms_packet,
    simulate_virtual_pack,
)
from iontrace_core.analytics import resolve_capacity_series
from iontrace_core.simulator import build_pack_canvas_html

try:
    from iontrace_core.parsers import strip_timezones
except ImportError:
    def strip_timezones(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for col in out.columns:
            if isinstance(out[col].dtype, pd.DatetimeTZDtype):
                out[col] = out[col].dt.tz_localize(None)
        return out


# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Iontrace | Battery Data & EOL Pipeline",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- CLEAN ENTERPRISE STYLING ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem !important;
        padding-bottom: 2rem !important;
    }
    .stMetric {
        background-color: #161B26;
        padding: 16px;
        border-radius: 10px;
        border: 1px solid #3B4252;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] div {
        color: #E5E9F0 !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricDelta"] {
        background-color: #1E293B !important;
        border: 1px solid #334155 !important;
        border-radius: 999px !important;
        padding: 2px 10px !important;
        width: fit-content !important;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] div {
        color: #93C5FD !important;
        font-weight: 500 !important;
    }
    [data-testid="stMetricDelta"] svg {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

store = GenealogyStore("iontrace_genealogy.db")


# --- SAFE FORMATTING & CACHED PARSING / EXPORT HELPERS ---
def _safe_filename(text: str, fallback: str = "export") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip()).strip("_")
    return cleaned or fallback


def _is_valid_num(val) -> bool:
    if val is None or pd.isna(val):
        return False
    if isinstance(val, (float, int, np.floating, np.integer)):
        return bool(np.isfinite(val))
    return True


def _fmt_num(val, fmt: str = ".2f", suffix: str = "", default: str = "N/A") -> str:
    try:
        num = float(val)
        if not np.isfinite(num):
            return default
        return f"{num:{fmt}}{suffix}"
    except (TypeError, ValueError):
        return default


def _pdf_safe(text: str) -> str:
    cleaned = (
        str(text)
        .replace("mΩ", "mOhm")
        .replace("Ω", "Ohm")
        .replace("±", "+/-")
        .replace("≥", ">=")
        .replace("≤", "<=")
        .replace("—", "-")
        .replace("–", "-")
        .replace("•", "*")
    )
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _finalize_pdf_bytes(pdf: "FPDF") -> bytes:
    try:
        out = pdf.output()
    except TypeError:
        out = pdf.output(dest="S")
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")


@st.cache_data(show_spinner=False, max_entries=6)
def cached_parse_cycler_file(raw_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, str]:
    df_parsed = parse_cycler_file(raw_bytes, file_name)
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    return df_parsed, file_sha


@st.cache_data(show_spinner=False, max_entries=6)
def cached_df_to_csv(_df: pd.DataFrame, file_sha: str) -> bytes:
    return _df.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner=False, max_entries=6)
def generate_qa_excel(_df: pd.DataFrame, file_sha: str, file_name: str, selected_schema: str) -> bytes:
    exec_summary_df, cycle_summary_df, _, _ = compute_qa_analytics(_df, file_name, selected_schema)
    normalized_capped_df = strip_timezones(_df.head(100_000))

    output = io.BytesIO()
    with pd.ExcelWriter(
        output,
        engine="xlsxwriter",
        engine_kwargs={"options": {"nan_inf_to_errors": True}},
    ) as writer:
        workbook = writer.book
        title_fmt = workbook.add_format({"bold": True, "font_size": 14, "font_color": "#FFFFFF", "bg_color": "#1E293B", "valign": "vcenter"})
        subtitle_fmt = workbook.add_format({"italic": True, "font_size": 10, "font_color": "#475569", "bg_color": "#F8FAFC", "valign": "vcenter"})
        header_fmt = workbook.add_format({"bold": True, "font_size": 11, "font_color": "#FFFFFF", "bg_color": "#0F172A", "border": 1, "align": "center", "valign": "vcenter"})
        cell_fmt = workbook.add_format({"border": 1, "valign": "vcenter", "font_size": 10})
        bold_key_fmt = workbook.add_format({"bold": True, "border": 1, "bg_color": "#F1F5F9", "valign": "vcenter"})
        pass_fmt = workbook.add_format({"bold": True, "border": 1, "font_color": "#065F46", "bg_color": "#D1FAE5", "valign": "vcenter"})
        warn_fmt = workbook.add_format({"bold": True, "border": 1, "font_color": "#991B1B", "bg_color": "#FEE2E2", "valign": "vcenter"})

        exec_summary_df.to_excel(writer, sheet_name="QA_Executive_Summary", index=False, startrow=3)
        ws_exec = writer.sheets["QA_Executive_Summary"]
        ws_exec.merge_range("A1:B1", "IONTRACE | BATTERY CELL QA EXECUTIVE SUMMARY", title_fmt)
        ws_exec.merge_range("A2:B2", "Automated Electrochemical Ingestion & Hardware Schema Verification Certificate", subtitle_fmt)
        for col_idx, col_name in enumerate(exec_summary_df.columns):
            ws_exec.write(3, col_idx, col_name, header_fmt)
        for row_num, (_, row_data) in enumerate(exec_summary_df.iterrows()):
            ws_exec.write(row_num + 4, 0, row_data["Metric"], bold_key_fmt)
            val = row_data["Value"]
            if row_data["Metric"] == "Voltage Window QA Check":
                fmt = pass_fmt if str(val).startswith("PASS") else warn_fmt
                ws_exec.write(row_num + 4, 1, val, fmt)
            else:
                ws_exec.write(row_num + 4, 1, val if _is_valid_num(val) else "N/A", cell_fmt)
        ws_exec.set_column("A:A", 34)
        ws_exec.set_column("B:B", 68)

        cycle_summary_df.to_excel(writer, sheet_name="Cycle_Summary", index=False, startrow=3)
        ws_cyc = writer.sheets["Cycle_Summary"]
        ws_cyc.merge_range(0, 0, 0, max(1, len(cycle_summary_df.columns) - 1), "IONTRACE | CYCLE-BY-CYCLE PERFORMANCE SUMMARY", title_fmt)
        ws_cyc.merge_range(1, 0, 1, max(1, len(cycle_summary_df.columns) - 1), "Charge/Discharge Capacity, Coulombic Efficiency (%), Discharge Energy (Wh), and Voltage Bounds", subtitle_fmt)
        for col_idx, col_name in enumerate(cycle_summary_df.columns):
            ws_cyc.write(3, col_idx, col_name, header_fmt)
        for r_idx in range(len(cycle_summary_df)):
            for c_idx in range(len(cycle_summary_df.columns)):
                val = cycle_summary_df.iloc[r_idx, c_idx]
                ws_cyc.write(r_idx + 4, c_idx, val if _is_valid_num(val) else "N/A", cell_fmt)
        ws_cyc.set_column(0, max(1, len(cycle_summary_df.columns) - 1), 24)

        normalized_capped_df.to_excel(writer, sheet_name="Normalized_Data", index=False, startrow=1)
        ws_norm = writer.sheets["Normalized_Data"]
        ws_norm.merge_range(0, 0, 0, max(1, len(normalized_capped_df.columns) - 1), f"Normalized Time-Series Data ({len(normalized_capped_df):,} rows)", subtitle_fmt)
        for col_idx, col_name in enumerate(normalized_capped_df.columns):
            ws_norm.write(1, col_idx, col_name, header_fmt)
        ws_norm.set_column(0, max(1, len(normalized_capped_df.columns) - 1), 20)

    return output.getvalue()


def generate_batch_qa_excel(
    batch_df: pd.DataFrame,
    client_header: str,
    chemistry_label: str,
    max_dev_pct: float,
    min_ce_pct: float,
    max_dcir_dev_pct: float = 5.0,
    max_dcir_mohm: float | None = None,
) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(
        output,
        engine="xlsxwriter",
        engine_kwargs={"options": {"nan_inf_to_errors": True}},
    ) as writer:
        workbook = writer.book
        title_fmt = workbook.add_format({"bold": True, "font_size": 14, "font_color": "#FFFFFF", "bg_color": "#0F172A", "valign": "vcenter"})
        subtitle_fmt = workbook.add_format({"italic": True, "font_size": 10, "font_color": "#334155", "bg_color": "#F1F5F9", "valign": "vcenter"})
        header_fmt = workbook.add_format({"bold": True, "font_size": 10, "font_color": "#FFFFFF", "bg_color": "#1E293B", "border": 1, "align": "center", "valign": "vcenter"})
        cell_fmt = workbook.add_format({"border": 1, "valign": "vcenter", "align": "center", "font_size": 10})
        pass_fmt = workbook.add_format({"bold": True, "border": 1, "font_color": "#065F46", "bg_color": "#D1FAE5", "align": "center", "valign": "vcenter"})
        hold_fmt = workbook.add_format({"bold": True, "border": 1, "font_color": "#991B1B", "bg_color": "#FEE2E2", "align": "center", "valign": "vcenter"})

        export_cols = [
            "Cell / File ID", "Hardware Schema", "Cycles", "Discharge Capacity (mAh)",
            "Capacity Deviation (%)", "R1s Ohmic (mΩ)", "DCIR (mΩ)", "DCIR Dev (%)",
            "OCV Drift (mV/hr)", "Discharge Energy (Wh)", "Coulombic Efficiency (%)",
            "Voltage Range (V)", "Auto-Grade",
        ]
        available_cols = [c for c in export_cols if c in batch_df.columns]
        clean_batch = batch_df[available_cols].copy()
        clean_batch.to_excel(writer, sheet_name="Batch_Cell_Grading", index=False, startrow=3)
        ws = writer.sheets["Batch_Cell_Grading"]
        ceiling_note = f" (Max {max_dcir_mohm:.1f} mΩ)" if max_dcir_mohm is not None else ""
        ws.merge_range(0, 0, 0, max(1, len(available_cols) - 1), f"{client_header.upper()} - BATCH CELL-GRADING & QA REPORT (VERIFIED BY IONTRACE)", title_fmt)
        ws.merge_range(1, 0, 1, max(1, len(available_cols) - 1), f"Chemistry: {chemistry_label} | Gates: +/-{max_dev_pct:.1f}% Cap Dev, <=+{max_dcir_dev_pct:.1f}% DCIR Dev{ceiling_note}, >={min_ce_pct:.1f}% CE", subtitle_fmt)
        for col_idx, col_name in enumerate(available_cols):
            ws.write(3, col_idx, col_name, header_fmt)
        for r_idx in range(len(clean_batch)):
            for c_idx, col_name in enumerate(available_cols):
                val = clean_batch.iloc[r_idx, c_idx]
                if not _is_valid_num(val):
                    ws.write(r_idx + 4, c_idx, "N/A", cell_fmt)
                elif col_name == "Auto-Grade":
                    fmt = pass_fmt if str(val).startswith("Grade A") else hold_fmt
                    ws.write(r_idx + 4, c_idx, val, fmt)
                else:
                    ws.write(r_idx + 4, c_idx, val, cell_fmt)
        ws.set_column(0, max(1, len(available_cols) - 1), 20)
    return output.getvalue()


def generate_client_batch_qa_pdf(
    batch_df: pd.DataFrame,
    client_header: str,
    chemistry_label: str,
    max_dev_pct: float = 2.5,
    min_ce_pct: float = 98.0,
    max_dcir_dev_pct: float = 5.0,
    max_dcir_mohm: float | None = None,
) -> bytes:
    if not HAS_FPDF:
        raise ImportError("fpdf2 is not installed.")
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(left=12, top=12, right=12)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 32, style="F")
    pdf.set_xy(12, 8)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(186, 8, _pdf_safe(f"{client_header.upper()} - QUALITY ASSURANCE CERTIFICATE"), ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(186, 6, "Cell & Pack Batch Qualification Certificate  |  Verified by IONTRACE", ln=True)
    pdf.ln(10)

    cert_id = f"QA-{datetime.datetime.now().strftime('%Y%m%d-%H%M')}"
    test_date = datetime.datetime.now().strftime("%d %b %Y")
    total_cells = len(batch_df)
    passed_cells = int((batch_df["Auto-Grade"] == "Grade A - Matched").sum()) if total_cells > 0 else 0
    overall_pass = (passed_cells == total_cells) and (total_cells > 0)
    dcir_gate_str = f"<=+{max_dcir_dev_pct:.1f}% DCIR" + (f" (<={max_dcir_mohm:.1f}mOhm)" if max_dcir_mohm is not None else "")

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(248, 250, 252)
    pdf.cell(93, 7, _pdf_safe(f" Certificate ID: {cert_id}"), border=1, fill=True)
    pdf.cell(93, 7, _pdf_safe(f" Inspection Date: {test_date}"), border=1, ln=True, fill=True)
    pdf.cell(93, 7, _pdf_safe(f" Chemistry / Window: {chemistry_label}"), border=1, fill=True)
    pdf.cell(93, 7, _pdf_safe(f" Gates: +/-{max_dev_pct:.1f}% Cap | {dcir_gate_str} | >={min_ce_pct:.1f}% CE"), border=1, ln=True, fill=True)
    pdf.ln(5)

    cap_s = pd.to_numeric(batch_df["Discharge Capacity (mAh)"], errors="coerce").dropna() if total_cells > 0 else pd.Series(dtype=float)
    eng_s = pd.to_numeric(batch_df["Discharge Energy (Wh)"], errors="coerce").dropna() if total_cells > 0 else pd.Series(dtype=float)
    valid_dcir = pd.to_numeric(batch_df["DCIR (mΩ)"], errors="coerce").dropna() if (total_cells > 0 and "DCIR (mΩ)" in batch_df.columns) else pd.Series(dtype=float)
    ce_s = pd.to_numeric(batch_df["Coulombic Efficiency (%)"], errors="coerce").dropna() if total_cells > 0 else pd.Series(dtype=float)
    vmin_s = pd.to_numeric(batch_df["Min Voltage (V)"], errors="coerce").dropna() if total_cells > 0 else pd.Series(dtype=float)
    vmax_s = pd.to_numeric(batch_df["Max Voltage (V)"], errors="coerce").dropna() if total_cells > 0 else pd.Series(dtype=float)

    mean_cap_str = f"{float(cap_s.mean()):,.2f} mAh" if not cap_s.empty else "N/A"
    mean_eng_str = f"{float(eng_s.mean()):,.3f} Wh" if not eng_s.empty else "N/A"
    mean_dcir_str = f"{float(valid_dcir.mean()):.2f} mOhm" if not valid_dcir.empty else "N/A"
    mean_ce_str = f"{float(ce_s.mean()):.2f} %" if not ce_s.empty else "N/A"
    v_win_str = f"{float(vmin_s.min()):.3f}V - {float(vmax_s.max()):.3f}V" if (not vmin_s.empty and not vmax_s.empty) else "N/A"

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(186, 7, "1. Verified Electrochemical Batch KPIs", ln=True)
    kpi_headers = ["Mean Capacity", "Mean Energy", "Mean DCIR", "Mean CE", "Voltage Window"]
    kpi_vals = [mean_cap_str, mean_eng_str, mean_dcir_str, mean_ce_str, v_win_str]
    kpi_widths = [38, 34, 34, 32, 48]

    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    for h, w in zip(kpi_headers, kpi_widths):
        pdf.cell(w, 6.5, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(15, 23, 42)
    for v, w in zip(kpi_vals, kpi_widths):
        pdf.cell(w, 7.5, _pdf_safe(v), border=1, align="C")
    pdf.ln(11)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(186, 7, _pdf_safe(f"2. Cell / Pack Batch Grading Breakdown ({passed_cells} of {total_cells} Matched)"), ln=True)
    headers = ["Cell / File ID", "Cap (mAh)", "Cap Dev", "DCIR (mOhm)", "OCV Drift", "CE (%)", "Auto-Grade"]
    widths = [40, 22, 19, 24, 23, 18, 40]

    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(30, 41, 59)
    pdf.set_text_color(255, 255, 255)
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, h, border=1, align="C", fill=True)
    pdf.ln()

    pdf.set_font("Helvetica", "", 7.8)
    for row_num, (_, row) in enumerate(batch_df.head(35).iterrows()):
        fill = (row_num % 2) == 1
        pdf.set_fill_color(248, 250, 252)
        pdf.set_text_color(15, 23, 42)
        drift_str = _fmt_num(row.get("OCV Drift (mV/hr)", np.nan), ".1f", "mV/h")
        pdf.cell(widths[0], 6.5, _pdf_safe(str(row.get("Cell / File ID", ""))[:21]), border=1, align="L", fill=fill)
        pdf.cell(widths[1], 6.5, _pdf_safe(_fmt_num(row.get("Discharge Capacity (mAh)"), ".1f")), border=1, align="C", fill=fill)
        pdf.cell(widths[2], 6.5, _pdf_safe(_fmt_num(row.get("Capacity Deviation (%)"), "+.2f", "%")), border=1, align="C", fill=fill)
        pdf.cell(widths[3], 6.5, _pdf_safe(_fmt_num(row.get("DCIR (mΩ)"), ".2f")), border=1, align="C", fill=fill)
        pdf.cell(widths[4], 6.5, _pdf_safe(drift_str), border=1, align="C", fill=fill)
        pdf.cell(widths[5], 6.5, _pdf_safe(_fmt_num(row.get("Coulombic Efficiency (%)"), ".1f", "%")), border=1, align="C", fill=fill)

        grade_str = str(row.get("Auto-Grade", "N/A"))
        if grade_str.startswith("Grade A"):
            pdf.set_text_color(6, 95, 70)
        else:
            pdf.set_text_color(153, 27, 27)
        pdf.set_font("Helvetica", "B", 7.5)
        pdf.cell(widths[6], 6.5, _pdf_safe(grade_str[:22]), border=1, align="C", fill=fill)
        pdf.set_font("Helvetica", "", 7.8)
        pdf.ln()

    pdf.ln(8)
    if overall_pass:
        pdf.set_fill_color(209, 250, 229)
        pdf.set_text_color(6, 95, 70)
        stamp_text = "BATCH QA VERDICT: PASS - APPROVED FOR PACK ASSEMBLY & DISPATCH"
    else:
        pdf.set_fill_color(254, 226, 226)
        pdf.set_text_color(153, 27, 27)
        stamp_text = "BATCH QA VERDICT: HOLD - OUTLIER / HIGH-DCIR CELL(S) FLAGGED FOR REVIEW"

    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(186, 9.5, _pdf_safe(stamp_text), border=1, ln=True, align="C", fill=True)
    pdf.ln(12)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(93, 6, "Battery Test Engineer: ________________________", ln=False)
    pdf.cell(93, 6, "QA Manager / MD Approval: ____________________", ln=True)
    return _finalize_pdf_bytes(pdf)


def generate_eol_bms_pdf(
    pack_serial: str,
    cell_batch_id: str,
    bms_variant: str,
    bms_fw_version: str,
    decoded: dict,
    raw_hex: str,
    uv_v: float = 3.00,
    ov_v: float = 3.65,
) -> bytes:
    if not HAS_FPDF:
        raise ImportError("fpdf2 is not installed.")
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(left=12, top=12, right=12)
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 13.5)
    pdf.set_xy(12, 8)
    pdf.cell(186, 8, "END-OF-LINE (EOL) BMS TEST & TRACEABILITY CERTIFICATE", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(186, 6, _pdf_safe(f"Pack Serial: {pack_serial}   |   BMS Variant: {bms_variant}"), ln=True)

    pdf.set_text_color(30, 41, 59)
    pdf.set_xy(12, 38)
    pdf.set_font("Helvetica", "B", 9.5)
    ts_str = datetime.datetime.now().strftime("%d %b %Y, %H:%M:%S IST")
    pdf.cell(93, 6, _pdf_safe(f"Timestamp: {ts_str}"))
    pdf.cell(93, 6, _pdf_safe(f"Cell Lot / Batch ID: {cell_batch_id}"), ln=True)
    pdf.cell(93, 6, _pdf_safe(f"BMS Firmware: {bms_fw_version}"))
    pdf.cell(93, 6, _pdf_safe(f"Pack Voltage: {decoded['pack_v']:.2f} V  |  CRC16: {decoded['crc_hex']}"), ln=True)
    pdf.cell(93, 6, _pdf_safe(f"SOC Readback: {decoded['soc']}%   |   Max Temp: {decoded['temp_c']} C"))
    pdf.cell(93, 6, _pdf_safe(f"Max Delta-V: {decoded['delta_mv']} mV   |   Fault Register: {decoded['fault_code']}"), ln=True)

    pdf.ln(3)
    status_upper = str(decoded.get("status", "")).upper()
    is_pass = ("PASS" in status_upper) and ("FAIL" not in status_upper)
    if is_pass:
        pdf.set_fill_color(209, 250, 229)
        pdf.set_text_color(6, 95, 70)
    else:
        pdf.set_fill_color(254, 226, 226)
        pdf.set_text_color(153, 27, 27)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(186, 8.5, _pdf_safe(f"  EOL RESULT: {decoded['status']}"), border=1, ln=True, fill=True)

    pdf.ln(5)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(186, 6, "Captured Raw RS485 Frame (Hex):", ln=True)
    pdf.set_font("Courier", "", 7.8)
    pdf.multi_cell(186, 4.8, _pdf_safe(raw_hex), border=1)

    pdf.ln(4)
    cell_voltages = decoded.get("cell_voltages", [])
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(186, 6, f"Individual Cell Voltage Telemetry ({len(cell_voltages)}S):", ln=True)
    pdf.set_font("Helvetica", "", 8)
    for idx, v in enumerate(cell_voltages, start=1):
        if v < uv_v or v > ov_v:
            pdf.set_fill_color(254, 226, 226)
            pdf.set_text_color(153, 27, 27)
        else:
            pdf.set_fill_color(248, 250, 252)
            pdf.set_text_color(15, 23, 42)
        pdf.cell(46.5, 6, f" Cell {idx:02d}: {v:.3f} V", border=1, fill=True)
        if idx % 4 == 0:
            pdf.ln()
    if len(cell_voltages) % 4 != 0:
        pdf.ln()

    pdf.ln(10)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(93, 6, "EOL Line Operator: ______________________")
    pdf.cell(93, 6, "QA Sign-Off: ______________________", ln=True)
    return _finalize_pdf_bytes(pdf)


# ==============================================================================
# SIDEBAR: DRAG & DROP + QA GATES
# ==============================================================================
st.sidebar.title("🔋 IONTRACE")
st.sidebar.caption("Universal Battery Data & EOL Pipeline")
st.sidebar.markdown("---")

st.sidebar.subheader("1. Ingest Hardware Data")
input_mode = st.sidebar.radio(
    "Select Input Source:",
    ("📁 Drag & Drop Cycler Files (Single or Batch)", "⚡ Instant Demo (4-Cell LFP Lot04 Preset)"),
)

uploaded_files = []
if input_mode == "📁 Drag & Drop Cycler Files (Single or Batch)":
    uploaded_files = st.sidebar.file_uploader(
        "Drop 1 or multiple raw cycler files (.nda, .ndax, .mpr, .csv, .xlsx, .txt)",
        type=["csv", "xlsx", "xls", "mpr", "nda", "ndax", "txt"],
        accept_multiple_files=True,
    )

st.sidebar.markdown("---")
st.sidebar.subheader("2. Batch & QA Grading Gates")
lot_tag = st.sidebar.text_input("Upstream Cell Lot / Batch Tag", value="LOT04").strip() or "LOT04"
cycler_type = st.sidebar.selectbox(
    "Hardware Schema",
    ["Auto-Detect", "Neware (BTS)", "BioLogic (EC-Lab)", "Arbin Instruments", "Maccor"],
)

client_preset = st.sidebar.selectbox(
    "Client QA Certificate Branding",
    [
        "TRASAL BATTERIES PRIVATE LIMITED",
        "JASCON ENERGY PRIVATE LIMITED",
        "IONTRACE BATTERY LABS",
        "Custom Client Name...",
    ],
)
if client_preset == "Custom Client Name...":
    raw_client_name = st.sidebar.text_input("Enter Client Company Name", value="CLIENT BATTERY LAB")
    client_header = raw_client_name.strip() or "CLIENT BATTERY LAB"
else:
    client_header = client_preset

chemistry_label = st.sidebar.text_input("Chemistry / Voltage Window", value="LFP 3.2V (2.50V - 3.65V)").strip() or "LFP 3.2V"
max_dev_pct = st.sidebar.slider("Max Capacity Deviation from Mean (%)", 0.5, 10.0, 2.5, 0.5)
max_dcir_dev_pct = st.sidebar.slider("Max DCIR Spread Above Mean (%)", 1.0, 20.0, 5.0, 0.5)
max_ocv_drift_mv_hr = st.sidebar.slider("Max OCV Self-Discharge Drift (mV/hr)", 1.0, 30.0, 15.0, 0.5)
use_dcir_ceiling = st.sidebar.checkbox("Enforce Hard DCIR Ceiling (mΩ)", value=False)
max_dcir_mohm = (
    st.sidebar.number_input("Max Allowed DCIR (mΩ)", min_value=1.0, max_value=200.0, value=20.0, step=0.5)
    if use_dcir_ceiling
    else None
)
min_ce_pct = st.sidebar.slider("Min Coulombic Efficiency (%)", 90.0, 100.0, 98.0, 0.5)

# ==============================================================================
# MAIN WORKSPACE: 3 WORKFLOW TABS
# ==============================================================================
st.title("Universal Battery Ingestion & EOL QA Pipeline")
st.caption("Drag-and-Drop Multi-Vendor Cycler Grading, Virtual Pack Stress Simulation & Live BMS End-of-Line Verification")

tab_cycler, tab_sim, tab_bms = st.tabs([
    "📊 Cycler & Batch Cell Grading",
    "🔥 Virtual Pack & BMS Stress Simulator",
    "🔌 Live BMS EOL Test (RS485 / CAN)",
])

# ==============================================================================
# TAB 1: DRAG-AND-DROP BATCH GRADING + SILENT GENEALOGY SYNC
# ==============================================================================
with tab_cycler:
    if input_mode == "📁 Drag & Drop Cycler Files (Single or Batch)" and not uploaded_files:
        st.session_state.pop("latest_batch_df", None)
        st.session_state.pop("latest_batch_source", None)
        st.info(
            r"👋 **Welcome to Iontrace.** Drag & drop **one or multiple** raw cycler files (`.nda`, `.mpr`, `.csv`, `.xlsx`) on the left sidebar—or switch to **Instant Demo**—to run Multi-Cell Batch Grading (Pulse $R_{1\text{s}}/R_{10\text{s}}$ DCIR + OCV Self-Discharge) and Smoothed $dQ/dV$ phase analysis."
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Pipeline Status", "Ready", "Pulse DCIR + OCV Drift Active", delta_color="off")
        col2.metric("Supported Hardware", "4 Major Vendors", "Neware, BioLogic, Arbin, Maccor", delta_color="off")
        col3.metric("Electrochemistry", "Smoothed dQ/dV", "Savitzky-Golay Phase Peaks", delta_color="off")
    else:
        parsed_items = []
        if input_mode == "⚡ Instant Demo (4-Cell LFP Lot04 Preset)":
            for item in generate_demo_lfp_batch():
                sha = hashlib.sha256(item["name"].encode("utf-8")).hexdigest()
                parsed_items.append({"name": item["name"], "df": item["df"], "sha": sha})
        else:
            with st.spinner(f"⚡ Parsing {len(uploaded_files)} file(s) and computing Pulse DCIR, OCV Drift & Capacity KPIs..."):
                for f in uploaded_files:
                    try:
                        df_p, sha = cached_parse_cycler_file(f.getvalue(), f.name)
                        parsed_items.append({"name": f.name, "df": df_p, "sha": sha})
                    except Exception as err:
                        st.warning(f"Skipped **{f.name}**: {err}")

        if not parsed_items:
            st.session_state.pop("latest_batch_df", None)
            st.session_state.pop("latest_batch_source", None)
        else:
            batch_df = build_batch_grading_table(
                parsed_items=parsed_items,
                selected_schema=cycler_type,
                max_dev_pct=max_dev_pct,
                min_ce_pct=min_ce_pct,
                max_dcir_dev_pct=max_dcir_dev_pct,
                max_dcir_mohm=max_dcir_mohm,
                max_ocv_drift_mv_hr=max_ocv_drift_mv_hr,
            )
            st.session_state["latest_batch_df"] = batch_df
            st.session_state["latest_batch_source"] = (
                f"Instant Demo ({lot_tag})"
                if input_mode.startswith("⚡")
                else f"{len(parsed_items)} uploaded file(s) ({lot_tag})"
            )

            batch_sync_sig = (
                lot_tag,
                cycler_type,
                max_dev_pct,
                max_dcir_dev_pct,
                max_dcir_mohm,
                max_ocv_drift_mv_hr,
                min_ce_pct,
                tuple(item["sha"] for item in parsed_items),
            )
            if st.session_state.get("last_batch_sync_sig") != batch_sync_sig:
                for item, (_, row) in zip(parsed_items, batch_df.iterrows()):
                    dcir_clean = None if pd.isna(row["DCIR (mΩ)"]) else float(row["DCIR (mΩ)"])
                    store.record_cell_run(
                        cell_id=row["Cell / File ID"],
                        lot_id=lot_tag,
                        hardware_schema=row["Hardware Schema"],
                        source_file=item["name"],
                        file_sha256=item["sha"],
                        cycles_count=int(row["Cycles"]),
                        discharge_cap_mah=float(row["Discharge Capacity (mAh)"]),
                        discharge_energy_wh=float(row["Discharge Energy (Wh)"]),
                        dcir_mohm=dcir_clean,
                        coulombic_eff_pct=float(row["Coulombic Efficiency (%)"]),
                        min_voltage_v=float(row["Min Voltage (V)"]),
                        max_voltage_v=float(row["Max Voltage (V)"]),
                        grade_status=row["Auto-Grade"],
                    )
                st.session_state["last_batch_sync_sig"] = batch_sync_sig

            if len(parsed_items) > 1:
                st.subheader(f"📊 Batch Cell-Grading Comparison ({len(batch_df)} Cells — `{lot_tag}`)")

                cap_series = pd.to_numeric(batch_df["Discharge Capacity (mAh)"], errors="coerce").dropna()
                pos_caps = cap_series[cap_series > 0]
                mixed_schemas = batch_df["Hardware Schema"].nunique() > 1
                huge_cap_spread = (len(pos_caps) >= 2) and (float(pos_caps.max()) / float(pos_caps.min()) > 2.0)
                has_zero_cap = (cap_series <= 0).any()
                if mixed_schemas or huge_cap_spread or has_zero_cap:
                    st.warning(
                        "⚠️ **Mixed cell capacities or test formats detected across uploaded files.** "
                        "Batch-relative deviations (`Cap Dev %` and `DCIR Dev %`) are most meaningful when comparing cells from the same lot and test protocol."
                    )

                matched_count = int((batch_df["Auto-Grade"] == "Grade A - Matched").sum())
                outlier_count = len(batch_df) - matched_count
                mean_batch_cap = float(cap_series.mean()) if not cap_series.empty else 0.0
                valid_dcir_series = pd.to_numeric(batch_df["DCIR (mΩ)"], errors="coerce").dropna()
                mean_batch_dcir_val = float(valid_dcir_series.mean()) if not valid_dcir_series.empty else np.nan
                mean_batch_dcir = f"{mean_batch_dcir_val:.2f} mΩ" if pd.notna(mean_batch_dcir_val) else "N/A"

                bm1, bm2, bm3, bm4 = st.columns(4)
                bm1.metric("Batch Mean Capacity", f"{mean_batch_cap:,.2f} mAh", f"{len(batch_df)} cells graded", delta_color="off")
                bm2.metric("Batch Mean DCIR (10s)", mean_batch_dcir, f"Gate ≤ +{max_dcir_dev_pct:.1f}%", delta_color="off")
                bm3.metric("Grade A - Matched", f"{matched_count} / {len(batch_df)}", "Approved for Pack", delta_color="off")
                bm4.metric(
                    "Hold / Flagged Cells",
                    f"{outlier_count}",
                    "Review Required" if outlier_count > 0 else "Zero Outliers",
                    delta_color="off",
                )

                display_cols = [
                    "Cell / File ID",
                    "Discharge Capacity (mAh)",
                    "Capacity Deviation (%)",
                    "R1s Ohmic (mΩ)",
                    "DCIR (mΩ)",
                    "DCIR Dev (%)",
                    "OCV Drift (mV/hr)",
                    "Coulombic Efficiency (%)",
                    "Auto-Grade",
                ]
                available_display = [c for c in display_cols if c in batch_df.columns]
                st.dataframe(
                    batch_df[available_display],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Cell / File ID": st.column_config.TextColumn("Cell ID", width="medium"),
                        "Discharge Capacity (mAh)": st.column_config.NumberColumn("Cap (mAh)", format="%.1f"),
                        "Capacity Deviation (%)": st.column_config.NumberColumn("Cap Dev", format="%.2f%%"),
                        "R1s Ohmic (mΩ)": st.column_config.NumberColumn("R1s (mΩ)", format="%.2f"),
                        "DCIR (mΩ)": st.column_config.NumberColumn("R10s (mΩ)", format="%.2f"),
                        "DCIR Dev (%)": st.column_config.NumberColumn("DCIR Dev", format="%.2f%%"),
                        "OCV Drift (mV/hr)": st.column_config.NumberColumn("Drift (mV/h)", format="%.2f"),
                        "Coulombic Efficiency (%)": st.column_config.NumberColumn("CE (%)", format="%.1f%%"),
                        "Auto-Grade": st.column_config.TextColumn("Auto-Grade", width="medium"),
                    },
                )

                bar_colors = ["#00CC96" if str(g).startswith("Grade A") else "#EF4444" for g in batch_df["Auto-Grade"]]
                y_max_cap = float(cap_series.max()) if not cap_series.empty else 0.0
                y_upper_cap = y_max_cap * 1.25 if y_max_cap > 0 else 100.0

                fig_cap = go.Figure(
                    data=[
                        go.Bar(
                            x=batch_df["Cell / File ID"],
                            y=batch_df["Discharge Capacity (mAh)"],
                            marker_color=bar_colors,
                            text=[f"{c:,.1f}\n({d:+.2f}%)" for c, d in zip(batch_df["Discharge Capacity (mAh)"], batch_df["Capacity Deviation (%)"])],
                            textposition="outside",
                            cliponaxis=False,
                        )
                    ]
                )
                fig_cap.add_hline(y=mean_batch_cap, line_dash="dash", line_color="#3B82F6")
                fig_cap.add_annotation(
                    xref="paper",
                    yref="paper",
                    x=1.0,
                    y=1.09,
                    text=f"- - - Mean: {mean_batch_cap:,.1f} mAh",
                    showarrow=False,
                    xanchor="right",
                    font=dict(color="#2563EB", size=12),
                )
                fig_cap.update_layout(
                    title="Discharge Capacity (Green = Grade A, Red = Hold)",
                    xaxis_title="Cell / File ID",
                    yaxis_title="Discharge Capacity (mAh)",
                    yaxis_range=[0, y_upper_cap],
                    margin=dict(t=70),
                    height=390,
                )

                if not valid_dcir_series.empty:
                    chart_c1, chart_c2 = st.columns(2)
                    with chart_c1:
                        st.plotly_chart(fig_cap, use_container_width=True)

                    y_max_dcir = float(valid_dcir_series.max())
                    y_upper_dcir = max(y_max_dcir, max_dcir_mohm or 0.0) * 1.32
                    fig_dcir = go.Figure(
                        data=[
                            go.Bar(
                                x=batch_df["Cell / File ID"],
                                y=batch_df["DCIR (mΩ)"],
                                marker_color=bar_colors,
                                text=[
                                    f"{r:.1f} mΩ ({d:+.1f}%)" if (_is_valid_num(r) and _is_valid_num(d)) else "N/A"
                                    for r, d in zip(batch_df["DCIR (mΩ)"], batch_df["DCIR Dev (%)"])
                                ],
                                textposition="outside",
                                cliponaxis=False,
                            )
                        ]
                    )
                    fig_dcir.add_hline(y=mean_batch_dcir_val, line_dash="dash", line_color="#3B82F6")
                    fig_dcir.add_annotation(
                        xref="paper",
                        yref="paper",
                        x=1.0,
                        y=1.09,
                        text=f"- - - Mean DCIR: {mean_batch_dcir_val:.2f} mΩ",
                        showarrow=False,
                        xanchor="right",
                        font=dict(color="#2563EB", size=12),
                    )
                    if max_dcir_mohm is not None:
                        fig_dcir.add_hline(y=max_dcir_mohm, line_dash="dot", line_color="#DC2626")
                    fig_dcir.update_layout(
                        title="Pulse DCIR — R10s Resistance Spread (mΩ)",
                        xaxis_title="Cell / File ID",
                        yaxis_title="DCIR (mΩ)",
                        yaxis_range=[0, y_upper_dcir if y_upper_dcir > 0 else 25.0],
                        margin=dict(t=70),
                        height=390,
                    )
                    with chart_c2:
                        st.plotly_chart(fig_dcir, use_container_width=True)
                else:
                    st.plotly_chart(fig_cap, use_container_width=True)

                st.markdown(f"### 📋 1-Click Client QA Certificate — {client_header}")
                client_slug = _safe_filename(client_header.split()[0], fallback="Client").capitalize()
                batch_excel_bytes = generate_batch_qa_excel(
                    batch_df, client_header, chemistry_label, max_dev_pct, min_ce_pct, max_dcir_dev_pct, max_dcir_mohm
                )
                batch_pdf_bytes = (
                    generate_client_batch_qa_pdf(
                        batch_df, client_header, chemistry_label, max_dev_pct, min_ce_pct, max_dcir_dev_pct, max_dcir_mohm
                    )
                    if HAS_FPDF
                    else None
                )

                b_col1, b_col2 = st.columns(2)
                with b_col1:
                    if batch_pdf_bytes is not None:
                        st.download_button(
                            label="📄 Download Client QA Certificate (.pdf)",
                            data=batch_pdf_bytes,
                            file_name=f"{client_slug}_Batch_QA_Certificate.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                with b_col2:
                    st.download_button(
                        label="📊 Download Batch Grading Workbook (.xlsx)",
                        data=batch_excel_bytes,
                        file_name=f"{client_slug}_Batch_Grading_Report.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )

                st.markdown("---")
                selected_idx = st.selectbox(
                    "🔬 Inspect Individual Cell Electrochemical Curve:",
                    options=range(len(parsed_items)),
                    format_func=lambda idx: parsed_items[idx]["name"],
                )
                active_item = parsed_items[selected_idx]
            else:
                active_item = parsed_items[0]

            df = active_item["df"]
            active_name = active_item["name"]
            active_sha = active_item["sha"]
            base_name = _safe_filename(os.path.splitext(active_name)[0], fallback="cell_data")
            voltage_col = detect_columns(df)[0]
            cap_info = resolve_capacity_series(df)

            pulse_kpi = compute_pulse_metrics(df)
            dchg_max = float(cap_info["discharge_mah"].max()) if len(df) > 0 else 0.0
            comb_max = float(cap_info["combined_mah"].max()) if len(df) > 0 else 0.0
            active_cap = dchg_max if dchg_max > 1e-6 else comb_max
            r1s_val = pulse_kpi.get("dcir_1s_mohm", np.nan)
            r10s_val = pulse_kpi.get("dcir_10s_mohm", np.nan)
            drift_val = pulse_kpi.get("ocv_drift_mv_hr", np.nan)

            cap_sub = f"{len(df):,} pts (Coulomb est.)" if cap_info["estimated"] else f"{len(df):,} telemetry pts"
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Discharge Capacity", f"{active_cap:,.2f} mAh", cap_sub, delta_color="off")
            m2.metric("R1s Ohmic DCIR", _fmt_num(r1s_val, ".2f", " mΩ"), "Pure Electronic/Ionic", delta_color="off")
            m3.metric("R10s Polarization DCIR", _fmt_num(r10s_val, ".2f", " mΩ"), "10s Pulse Total", delta_color="off")
            m4.metric("OCV Self-Discharge", _fmt_num(drift_val, ".2f", " mV/hr", default="0.00 mV/hr"), "Resting OCV Drift", delta_color="off")

            ctrl_col1, ctrl_col2 = st.columns([2, 1])
            with ctrl_col1:
                curve_view = st.radio(
                    "Electrochemical Plot Mode:",
                    ("📈 Voltage vs. Capacity (V-Q)", "🧬 Smoothed Differential Capacity (dQ/dV vs. V)"),
                    horizontal=True,
                )
            with ctrl_col2:
                sg_window = (
                    st.slider("Savitzky-Golay Smoothing Window", min_value=7, max_value=51, value=21, step=2)
                    if "dQ/dV" in curve_view
                    else 21
                )

            if "dQ/dV" in curve_view:
                dqdv_df = compute_dqdv_curve(df, window_length=sg_window, polyorder=3)
                if not dqdv_df.empty:
                    fig_dqdv = px.line(
                        dqdv_df,
                        x="Voltage (V)",
                        y="dQ/dV (mAh/V)",
                        color="Phase Branch",
                        title=f"Savitzky-Golay Smoothed Differential Capacity (dQ/dV) — {active_name}",
                        color_discrete_map={
                            "Charge (+dQ/dV)": "#10B981",
                            "Discharge (-dQ/dV)": "#3B82F6",
                        },
                    )
                    fig_dqdv.add_hline(y=0, line_dash="dot", line_color="#94A3B8")
                    fig_dqdv.update_traces(line=dict(width=2.5))
                    st.plotly_chart(fig_dqdv, use_container_width=True)
                else:
                    st.warning("Insufficient voltage-capacity resolution in this file to compute a dQ/dV curve.")
            else:
                vq_source = pd.DataFrame(
                    {
                        "Voltage (V)": pd.to_numeric(df[voltage_col], errors="coerce"),
                        "Capacity (mAh)": cap_info["combined_mah"],
                        "Phase": cap_info["branches"],
                    },
                    index=df.index,
                )
                if "Status" in df.columns:
                    vq_source["Status"] = df["Status"].astype(str)

                vq_source = vq_source.dropna(subset=["Voltage (V)", "Capacity (mAh)"])
                active_vq = vq_source[~vq_source["Phase"].isin(["Rest", "Pulse"])]
                if not active_vq.empty:
                    vq_source = active_vq

                if not vq_source.empty:
                    plot_df = prepare_plot_df(vq_source, max_points=5000)
                    color_col = (
                        "Status"
                        if ("Status" in plot_df.columns and plot_df["Status"].nunique() <= 20)
                        else "Phase"
                    )
                    fig_v_cap = px.line(
                        plot_df,
                        x="Capacity (mAh)",
                        y="Voltage (V)",
                        color=color_col,
                        title=f"Voltage vs. Capacity Profile ({active_name})",
                    )
                    fig_v_cap.update_traces(line=dict(width=2.5))
                    st.plotly_chart(fig_v_cap, use_container_width=True)
                else:
                    st.warning("No numeric Voltage / Capacity data points found in this file.")

            export_key = (active_sha, cycler_type)
            exports_ready = (len(df) <= 50_000) or (st.session_state.get("large_export_ready_key") == export_key)

            if not exports_ready:
                if st.button(f"⚙️ Prepare Large-File Exports ({len(df):,} rows)", use_container_width=True):
                    st.session_state["large_export_ready_key"] = export_key
                    exports_ready = True

            if exports_ready:
                with st.spinner("Preparing Excel QA report and normalized CSV..."):
                    single_excel_bytes = generate_qa_excel(df, active_sha, active_name, cycler_type)
                    single_csv_bytes = cached_df_to_csv(df, active_sha)
                c_exp1, c_exp2 = st.columns(2)
                with c_exp1:
                    st.download_button(
                        label=f"📊 Download Single-Cell Excel QA ({base_name}.xlsx)",
                        data=single_excel_bytes,
                        file_name=f"Iontrace_QA_Report_{base_name}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        use_container_width=True,
                    )
                with c_exp2:
                    st.download_button(
                        label=f"📥 Download Normalized CSV ({base_name}.csv)",
                        data=single_csv_bytes,
                        file_name=f"Iontrace_Normalized_{base_name}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

# ==============================================================================
# TAB 2 (MIDDLE): LIVE 60FPS VIRTUAL PACK & BMS STRESS SIMULATOR
# ==============================================================================
with tab_sim:
    st.subheader("🔥 Data-Calibrated Virtual Pack & BMS Stress Simulator")
    st.caption(
        "Watch real-time current flow, I²R heat-flux vectors, voltage sag, and BMS contactor trips "
        "calibrated directly from your graded cell data — before spending lakhs welding a physical prototype."
    )

    sim_batch_df = st.session_state.get("latest_batch_df", None)
    sim_source_label = st.session_state.get("latest_batch_source", None)
    if sim_batch_df is None:
        st.info(
            "Using default **LFP 32700 Lot04** cell parameters (`14.4 mΩ` Grade-A vs. `21.8 mΩ` Hold outlier). "
            "Upload your own cycler files or run **Instant Demo** in Tab 1 to calibrate the simulator to your cells."
        )
    else:
        st.caption(f"Calibrated from Tab 1 active dataset: **{sim_source_label}**")

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        n_series = st.selectbox("Series String (S)", [4, 16, 20, 24], index=1)
        n_parallel = st.number_input("Parallel Cells (P)", min_value=1, max_value=10, value=1, step=1)
    with sc2:
        sim_profile = st.selectbox(
            "Stress / Drive Profile",
            [
                "2W/3W Indian Urban + Hill Climb (Dynamic Pulse)",
                "Constant 2C Heavy Discharge",
                "1.5C Fast Charge Stress",
            ],
        )
        cooling_mode = st.selectbox("Thermal Cooling", ["Passive Air (Sealed Enclosure)", "Active Fan Cooling"])
    with sc3:
        ambient_temp_c = st.slider("Ambient Temp (°C)", 20, 50, 42, 1)
        otp_c = st.slider("BMS OTP Cutoff (°C)", 45, 70, 60, 1)
    with sc4:
        max_delta_mv = st.slider("BMS Max ΔV Gate (mV)", 50, 300, 150, 10)
        include_outlier = st.checkbox("⚠️ Include Flagged Outlier Cell in Pack", value=True)

    sim_res = simulate_virtual_pack(
        batch_df=sim_batch_df,
        n_series=n_series,
        n_parallel=int(n_parallel),
        include_outlier=include_outlier,
        profile_name=sim_profile,
        ambient_temp_c=float(ambient_temp_c),
        cooling_mode=cooling_mode,
        otp_c=float(otp_c),
        max_delta_mv=float(max_delta_mv),
    )

    if sim_res["passed"]:
        st.success(
            f"✅ **VIRTUAL PROTOTYPE PASS** — {n_series}S{n_parallel}P pack completed `{sim_profile}` "
            f"at `{ambient_temp_c}°C` with zero BMS faults (Peak Temp: `{sim_res['peak_temp_c']}°C`, Max ΔV: `{sim_res['max_delta_mv']} mV`)."
        )
    else:
        st.error(
            f"🛑 **PREMATURE BMS TRIP at {sim_res['trip_time_min']} min** — `{sim_res['trip_cell']}` triggered "
            f"**{sim_res['trip_reason']}**. Uncheck *Include Flagged Outlier Cell* above to see the matched Grade-A pack recovery."
        )

    km1, km2, km3, km4 = st.columns(4)
    km1.metric("Usable Pack Energy", f"{sim_res['usable_wh']:,.1f} Wh", f"{sim_res['usable_pct']:.1f}% of {sim_res['nominal_wh']:,.0f} Wh", delta_color="off")
    km2.metric("Peak Cell Temp", f"{sim_res['peak_temp_c']:.1f} °C", f"Hot-Spot ΔT: +{sim_res['hotspot_delta_c']:.1f} °C", delta_color="off")
    km3.metric("Max Cell Imbalance", f"{sim_res['max_delta_mv']:.1f} mV", f"Gate ≤ {max_delta_mv} mV", delta_color="off")
    km4.metric("Run Duration to Cutoff", f"{sim_res['trip_time_min']:.1f} min", sim_res["outlier_label"][:22], delta_color="off")

    # Hero 60fps HTML5 Physics Canvas
    canvas_html, canvas_height = build_pack_canvas_html(sim_res)
    components.html(canvas_html, height=canvas_height, scrolling=False)

    # Detailed Engineering Trajectories Below
    p_col1, p_col2 = st.columns(2)

    fig_v = go.Figure()
    t_min = sim_res["t_min"]
    v_hist = sim_res["v_hist"]
    o_idx = sim_res["outlier_idx"]
    first_healthy_idx = next((i for i in range(len(sim_res["cell_names"])) if i != o_idx), 0)
    for idx, cname in enumerate(sim_res["cell_names"]):
        is_out = (o_idx is not None) and (idx == o_idx)
        show_leg = is_out or (idx == first_healthy_idx)
        legend_label = cname if is_out else "Grade-A Matched Cells"
        fig_v.add_trace(
            go.Scatter(
                x=t_min,
                y=v_hist[:, idx],
                mode="lines",
                name=legend_label if show_leg else cname,
                hovertemplate=f"{cname}: %{{y:.3f}} V<extra></extra>",
                showlegend=show_leg,
                line=dict(color="#EF4444" if is_out else "#3B82F6", width=3.0 if is_out else 1.2),
                opacity=1.0 if is_out else 0.45,
            )
        )
    fig_v.add_hline(y=2.50, line_dash="dash", line_color="#DC2626", annotation_text="UVP (2.50V)", annotation_position="bottom right")
    fig_v.add_hline(y=3.65, line_dash="dash", line_color="#F59E0B", annotation_text="OVP (3.65V)", annotation_position="top right")
    fig_v.update_layout(
        title="Per-Cell Voltage Sag & BMS Cutoff",
        xaxis_title="Time (min)",
        yaxis_title="Cell Voltage (V)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=390,
        margin=dict(t=75),
    )
    with p_col1:
        st.plotly_chart(fig_v, use_container_width=True)

    fig_t = go.Figure()
    t_hist = sim_res["t_hist"]
    for idx, cname in enumerate(sim_res["cell_names"]):
        is_out = (o_idx is not None) and (idx == o_idx)
        show_leg = is_out or (idx == first_healthy_idx)
        legend_label = cname if is_out else "Grade-A Matched Cells"
        fig_t.add_trace(
            go.Scatter(
                x=t_min,
                y=t_hist[:, idx],
                mode="lines",
                name=legend_label if show_leg else cname,
                hovertemplate=f"{cname}: %{{y:.1f}} °C<extra></extra>",
                showlegend=show_leg,
                line=dict(color="#EF4444" if is_out else "#10B981", width=3.0 if is_out else 1.2),
                opacity=1.0 if is_out else 0.45,
            )
        )
    fig_t.add_hline(y=otp_c, line_dash="dash", line_color="#DC2626", annotation_text=f"BMS OTP ({otp_c}°C)", annotation_position="top right")
    fig_t.update_layout(
        title="Per-Cell I²R Thermal Rise & Hot-Spot",
        xaxis_title="Time (min)",
        yaxis_title="Cell Temperature (°C)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=390,
        margin=dict(t=75),
    )
    with p_col2:
        st.plotly_chart(fig_t, use_container_width=True)

    with st.expander("📐 Physics Model Parameters & Governing Equations (Expert View)"):
        st.markdown(
            r"""
            * **Electrical ECM:** $V_i(t) = \text{OCV}(\text{SOC}_i) - I_{\text{cell}}(t) \cdot R_{\text{eff},i}(T_i)$ with mild thermal resistance coupling ($-0.4\%/\text{K}$ around $25^\circ\text{C}$).
            * **Lumped Thermal Balance:** $C_{\text{th}} \frac{dT_i}{dt} = I_{\text{cell}}^2 R_{\text{eff},i} - hA_i (T_i - T_{\text{amb}})$, with center-cell thermal trapping ($-18\%$ convective rejection at module center).
            """
        )
        st.markdown(
            f"* **Calibrated Inputs:** Grade-A Cell = `{sim_res['healthy_cap_mah']:.1f} mAh` / "
            f"`{sim_res['healthy_dcir_mohm']:.2f} mΩ` | Outlier Cell = `{sim_res['outlier_cap_mah']:.1f} mAh` / "
            f"`{sim_res['outlier_dcir_mohm']:.2f} mΩ` | Thermal Mass = `{sim_res['thermal_mass_j_k']:.1f} J/K` | "
            f"Cooling hA = `{sim_res['ha_w_k']:.3f} W/K`."
        )

# ==============================================================================
# TAB 3: LIVE BMS EOL TEST + PACK TRACEABILITY & EU BATTERY PASSPORT
# ==============================================================================
with tab_bms:
    st.subheader("End-of-Line (EOL) BMS Frame Decoder & Pack Traceability")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        pack_serial = st.text_input("Scan / Enter Pack Barcode", value="JAS-48V100AH-2026-0084").strip() or "PACK-UNLABELED"
        cell_batch_id = st.text_input("Upstream Cell Lot / Batch ID", value=lot_tag).strip() or lot_tag
    with col_b:
        bms_variant = st.selectbox("BMS Variant Profile", list(BMS_VARIANT_PROFILES.keys()))
        variant_cfg = BMS_VARIANT_PROFILES[bms_variant]
        bms_fw_version = st.text_input("Flashed BMS Firmware", value=variant_cfg["default_fw"]).strip() or variant_cfg["default_fw"]
    with col_c:
        port_mode = st.selectbox("Connection Port", ["Simulator (Demo RS485 Stream)", "COM3", "COM4", "COM5"])
        inject_fault = st.checkbox("Simulate Cell 12 Imbalance / Fault Frame", value=False)

    capture_clicked = st.button("⚡ Capture & Decode Live RS485 Frame", use_container_width=True)
    current_bms_cfg_sig = (bms_variant, port_mode, inject_fault)
    serial_error = None

    if (
        "bms_raw_pkt" not in st.session_state
        or st.session_state.get("bms_cfg_sig") != current_bms_cfg_sig
        or capture_clicked
    ):
        if port_mode.startswith("COM"):
            frame_len = 3 + (variant_cfg["num_cells"] * 2) + 6 + 2
            try:
                import serial

                with serial.Serial(port_mode, baudrate=9600, timeout=2.0) as ser:
                    raw_pkt_live = ser.read(frame_len)
                if len(raw_pkt_live) != frame_len:
                    serial_error = (
                        f"Timed out reading `{port_mode}`: expected {frame_len} bytes, received {len(raw_pkt_live)} bytes. "
                        "Check RS485 wiring/baud rate or switch to **Simulator**."
                    )
                else:
                    st.session_state["bms_raw_pkt"] = raw_pkt_live
                    st.session_state["bms_cfg_sig"] = current_bms_cfg_sig
            except Exception as exc:
                serial_error = (
                    f"Could not open serial port `{port_mode}` ({exc}). "
                    "Hardware COM ports require running locally on Windows; switch to **Simulator** on Streamlit Cloud."
                )
        else:
            st.session_state["bms_raw_pkt"] = simulate_rs485_bms_packet(
                variant_cfg["num_cells"],
                variant_cfg["nom_mv"],
                inject_fault=inject_fault,
            )
            st.session_state["bms_cfg_sig"] = current_bms_cfg_sig

    if serial_error:
        st.error(f"🔌 {serial_error}")

    if "bms_raw_pkt" in st.session_state and not serial_error:
        raw_pkt = st.session_state["bms_raw_pkt"]
        raw_hex_str = " ".join(f"{b:02X}" for b in raw_pkt)
        decoded = decode_rs485_bms_packet(
            raw_pkt,
            num_cells=variant_cfg["num_cells"],
            uv_mv=variant_cfg["uv_mv"],
            ov_mv=variant_cfg["ov_mv"],
            max_delta_mv=variant_cfg["max_delta_mv"],
        )

        eol_sync_sig = (pack_serial, cell_batch_id, bms_variant, bms_fw_version, port_mode, raw_hex_str)
        if st.session_state.get("last_eol_sync_sig") != eol_sync_sig:
            store.record_eol_frame(
                pack_serial=pack_serial,
                lot_id=cell_batch_id,
                bms_variant=bms_variant,
                bms_firmware=bms_fw_version,
                port_source=port_mode,
                decoded=decoded,
                raw_hex=raw_hex_str,
            )
            st.session_state["last_eol_sync_sig"] = eol_sync_sig

        status_upper = str(decoded.get("status", "")).upper()
        eol_passed = ("PASS" in status_upper) and ("FAIL" not in status_upper)
        if eol_passed:
            st.success(f"✅ **{decoded['status']}** — Pack `{pack_serial}` verified (Pack: `{decoded['pack_v']} V`, CRC16: `{decoded['crc_hex']}`).")
        else:
            st.error(f"🛑 **{decoded['status']}** — Pack `{pack_serial}` tripped EOL gate (`Delta-V = {decoded['delta_mv']} mV`, Fault: `{decoded['fault_code']}`).")

        st.code(f"RX [{port_mode}]: {raw_hex_str}", language="text")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("SOC Readback", f"{decoded['soc']}%", f"Pack {decoded['pack_v']:.2f} V", delta_color="off")
        m2.metric("Max Cell Delta-V", f"{decoded['delta_mv']} mV", f"Gate ≤ {variant_cfg['max_delta_mv']:.0f} mV", delta_color="off")
        m3.metric("Fault Register", decoded["fault_code"], f"CRC16 {decoded['crc_hex']}", delta_color="off")
        m4.metric("EOL Status", "PASS" if eol_passed else "FAIL", f"Max Temp {decoded['temp_c']}°C", delta_color="off")

        uv_v = variant_cfg["uv_mv"] / 1000.0
        ov_v = variant_cfg["ov_mv"] / 1000.0
        cell_voltages = decoded["cell_voltages"]
        cell_labels = [f"C{i:02d}" for i in range(1, len(cell_voltages) + 1)]
        cell_colors = ["#EF4444" if (v < uv_v or v > ov_v) else "#2563EB" for v in cell_voltages]
        min_cv = min(cell_voltages) if cell_voltages else 0.0
        max_cv = max(cell_voltages) if cell_voltages else 4.0

        fig_cells = go.Figure(
            data=[
                go.Bar(
                    x=cell_labels,
                    y=cell_voltages,
                    marker_color=cell_colors,
                    text=[f"{v:.3f}V" for v in cell_voltages],
                    textposition="outside",
                    cliponaxis=False,
                )
            ]
        )
        fig_cells.update_layout(
            title=f"Individual Cell Voltages ({len(cell_voltages)}S) — Safe Window: {uv_v:.2f}V to {ov_v:.2f}V",
            xaxis_title="Cell Index",
            yaxis_title="Voltage (V)",
            yaxis_range=[max(0.0, min_cv - 0.15), max_cv + 0.15],
            height=340,
            margin=dict(t=55),
        )
        st.plotly_chart(fig_cells, use_container_width=True)

        st.markdown("### 📋 Pack QA Certificate & EU Digital Battery Passport")
        trace_df = pd.DataFrame(
            [
                {
                    "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Pack_Serial": pack_serial,
                    "Cell_Batch_ID": cell_batch_id,
                    "BMS_Variant": bms_variant,
                    "BMS_Firmware": bms_fw_version,
                    "Pack_V": decoded["pack_v"],
                    "SOC_Pct": decoded["soc"],
                    "Delta_mV": decoded["delta_mv"],
                    "Fault_Register": decoded["fault_code"],
                    "EOL_Status": decoded["status"],
                }
            ]
        )

        if hasattr(store, "export_battery_passport"):
            passport_payload = store.export_battery_passport(pack_serial, manufacturer_name=client_header)
        else:
            passport_payload = {
                "regulationReference": "Regulation (EU) 2023/1542",
                "batteryPackSerial": pack_serial,
                "manufacturer": client_header,
                "upstreamCellLotId": cell_batch_id,
                "bmsHardwareVariant": bms_variant,
                "bmsFirmwareVersion": bms_fw_version,
                "eolQualificationStatus": decoded["status"],
                "verifiedPackVoltageV": decoded["pack_v"],
                "maxCellVoltageSpreadMv": decoded["delta_mv"],
                "modbusCrc16Checksum": decoded["crc_hex"],
            }

        safe_pack_slug = _safe_filename(pack_serial, fallback="PACK")
        trace_csv_bytes = trace_df.to_csv(index=False).encode("utf-8")
        passport_json_bytes = json.dumps(passport_payload, indent=2).encode("utf-8")
        eol_pdf_bytes = (
            generate_eol_bms_pdf(
                pack_serial,
                cell_batch_id,
                bms_variant,
                bms_fw_version,
                decoded,
                raw_hex_str,
                uv_v=uv_v,
                ov_v=ov_v,
            )
            if HAS_FPDF
            else None
        )

        eol_cols = st.columns(3 if eol_pdf_bytes is not None else 2)
        with eol_cols[0]:
            st.download_button(
                label="📊 Download Traceability Log (.csv)",
                data=trace_csv_bytes,
                file_name=f"EOL_Traceability_{safe_pack_slug}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        if eol_pdf_bytes is not None:
            with eol_cols[1]:
                st.download_button(
                    label="📄 Download EOL QA Certificate (.pdf)",
                    data=eol_pdf_bytes,
                    file_name=f"EOL_QA_{safe_pack_slug}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
        with eol_cols[-1]:
            st.download_button(
                label="🌐 Download EU Battery Passport (.json)",
                data=passport_json_bytes,
                file_name=f"EU_Battery_Passport_{safe_pack_slug}.json",
                mime="application/json",
                use_container_width=True,
            )

        with st.expander("🧬 View Upstream Cell Genealogy & Lot Root-Cause History"):
            trace = store.trace_pack_root_cause(pack_serial)
            lot_cells = trace.get("lot_cells") if isinstance(trace, dict) else None
            if isinstance(trace, dict) and trace.get("found") and isinstance(lot_cells, pd.DataFrame) and not lot_cells.empty:
                lot_label = trace.get("pack", {}).get("lot_id", cell_batch_id)
                st.caption(f"Showing all cells linked to upstream lot `{lot_label}` (ranked by DCIR):")
                trace_cols = [
                    c
                    for c in [
                        "cell_id",
                        "hardware_schema",
                        "discharge_cap_mah",
                        "dcir_mohm",
                        "coulombic_eff_pct",
                        "grade_status",
                    ]
                    if c in lot_cells.columns
                ]
                st.dataframe(lot_cells[trace_cols], use_container_width=True, hide_index=True)
            else:
                st.info("Ingest cells under the same Lot ID in Tab 1 to see upstream cell-level genealogy linked to this pack.")
