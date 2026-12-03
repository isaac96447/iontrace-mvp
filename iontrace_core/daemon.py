"""
Iontrace Headless Ingestion & Genealogy Daemon ("Pipes, Not Screens")
Runs silently on the factory/lab Windows IPC:
  1. Watches a cycler drop folder for new .nda/.ndax/.mpr/.csv/.xlsx/.txt files
  2. Auto-parses, computes Capacity + DCIR, classifies Grade A vs. Hold, and commits to SQLite
  3. Optionally polls a live USB-to-RS485 COM port and logs BMS EOL frames with traceability
"""

import argparse
import os
import re
import time
from pathlib import Path

from .bms_rs485 import BMS_VARIANT_PROFILES, decode_rs485_bms_packet
from .genealogy import GenealogyStore
from .parsers import compute_dcir_mohm, compute_qa_analytics, parse_cycler_file

SUPPORTED_EXTS = {".nda", ".ndax", ".mpr", ".csv", ".xlsx", ".xls", ".txt"}


def infer_lot_id(file_name: str, default_lot: str = "LOT-UNASSIGNED") -> str:
    match = re.search(r"(lot[-_]?\d+[a-z0-9]*)", file_name, flags=re.IGNORECASE)
    return match.group(1).upper() if match else default_lot


def wait_for_file_unlock(path: Path, retries: int = 10, delay: float = 0.5) -> bool:
    """Ensures cycler software has finished flushing the file before reading."""
    last_size = -1
    for _ in range(retries):
        try:
            size = path.stat().st_size
            if size > 0 and size == last_size:
                with open(path, "rb"):
                    return True
            last_size = size
        except OSError:
            pass
        time.sleep(delay)
    return False


def ingest_single_path(
    file_path: Path,
    store: GenealogyStore,
    default_lot: str = "LOT-AUTO",
    max_dcir_mohm: float = 20.0,
    min_ce_pct: float = 98.0,
) -> bool:
    if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_EXTS:
        return False
    if not wait_for_file_unlock(file_path):
        return False

    raw_bytes = file_path.read_bytes()
    sha = store.compute_sha256(raw_bytes)
    if store.is_file_ingested(sha):
        return False

    df = parse_cycler_file(raw_bytes, file_path.name)
    _, cyc_df, _, schema = compute_qa_analytics(df, file_path.name)
    dcir_val = compute_dcir_mohm(df)

    dchg_cap = float(cyc_df["Max_Discharge_Capacity (mAh)"].max()) if not cyc_df.empty else 0.0
    dchg_eng = float(cyc_df["Discharge_Energy (Wh)"].max()) if not cyc_df.empty else 0.0
    valid_ce = cyc_df["Coulombic_Efficiency (%)"].dropna() if not cyc_df.empty else None
    ce_val = min(float(valid_ce.mean()) if (valid_ce is not None and not valid_ce.empty) else 100.0, 100.0)
    min_v = float(cyc_df["Min_Voltage (V)"].min()) if (not cyc_df.empty and cyc_df["Min_Voltage (V)"].notna().any()) else 0.0
    max_v = float(cyc_df["Max_Voltage (V)"].max()) if (not cyc_df.empty and cyc_df["Max_Voltage (V)"].notna().any()) else 0.0

    dcir_ok = True if (dcir_val is None or dcir_val != dcir_val) else (dcir_val <= max_dcir_mohm)
    ce_ok = ce_val >= min_ce_pct
    if dcir_ok and ce_ok:
        grade = "Grade A - Matched"
    elif not dcir_ok:
        grade = "High DCIR - Hold"
    else:
        grade = "Outlier / Hold"

    cell_id = file_path.stem
    lot_id = infer_lot_id(file_path.name, default_lot=default_lot)

    store.record_cell_run(
        cell_id=cell_id,
        lot_id=lot_id,
        hardware_schema=schema,
        source_file=file_path.name,
        file_sha256=sha,
        cycles_count=len(cyc_df),
        discharge_cap_mah=dchg_cap,
        discharge_energy_wh=dchg_eng,
        dcir_mohm=dcir_val,
        coulombic_eff_pct=ce_val,
        min_voltage_v=min_v,
        max_voltage_v=max_v,
        grade_status=grade,
    )
    print(f"[PIPE:INGEST] {file_path.name} -> Cell={cell_id} | Lot={lot_id} | Cap={dchg_cap:.1f}mAh | DCIR={dcir_val}mOhm | {grade}")
    return True


def run_folder_watcher(
    watch_dir: str,
    db_path: str = "iontrace_genealogy.db",
    poll_interval: float = 2.0,
    max_dcir_mohm: float = 20.0,
):
    target = Path(watch_dir)
    target.mkdir(parents=True, exist_ok=True)
    store = GenealogyStore(db_path=db_path)

    print(f"[IONTRACE DAEMON] Watching '{target.resolve()}' -> SQLite '{db_path}' (Ctrl+C to stop)")
    while True:
        for entry in sorted(target.iterdir()):
            try:
                ingest_single_path(entry, store=store, max_dcir_mohm=max_dcir_mohm)
            except Exception as exc:
                print(f"[PIPE:ERROR] {entry.name}: {exc}")
        time.sleep(poll_interval)


def run_rs485_listener(
    com_port: str,
    pack_serial: str,
    lot_id: str,
    variant_name: str = "48V 16S LFP Telecom BMS (RS485)",
    bms_fw: str = "v4.12.8-LFP",
    db_path: str = "iontrace_genealogy.db",
    baudrate: int = 9600,
):
    import serial

    store = GenealogyStore(db_path=db_path)
    cfg = BMS_VARIANT_PROFILES[variant_name]
    frame_len = 3 + (cfg["num_cells"] * 2) + 6 + 2

    print(f"[IONTRACE RS485] Listening on {com_port} @ {baudrate} bps for Pack '{pack_serial}'...")
    with serial.Serial(com_port, baudrate=baudrate, timeout=2.0) as ser:
        while True:
            raw = ser.read(frame_len)
            if len(raw) == frame_len:
                decoded = decode_rs485_bms_packet(
                    raw,
                    num_cells=cfg["num_cells"],
                    uv_mv=cfg["uv_mv"],
                    ov_mv=cfg["ov_mv"],
                    max_delta_mv=cfg["max_delta_mv"],
                )
                raw_hex = " ".join(f"{b:02X}" for b in raw)
                store.record_eol_frame(
                    pack_serial=pack_serial,
                    lot_id=lot_id,
                    bms_variant=variant_name,
                    bms_firmware=bms_fw,
                    port_source=com_port,
                    decoded=decoded,
                    raw_hex=raw_hex,
                )
                print(f"[PIPE:EOL] {pack_serial} | V={decoded['pack_v']}V | dV={decoded['delta_mv']}mV | {decoded['status']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Iontrace Headless Ingestion & Genealogy Daemon")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_watch = sub.add_parser("watch", help="Watch a cycler output folder and auto-ingest into SQLite")
    p_watch.add_argument("--dir", default="./cycler_drop", help="Directory to watch for raw cycler files")
    p_watch.add_argument("--db", default="iontrace_genealogy.db", help="Path to SQLite genealogy database")
    p_watch.add_argument("--max-dcir", type=float, default=20.0, help="Hard DCIR ceiling (mOhm) for Grade A")

    p_rs485 = sub.add_parser("rs485", help="Listen to a live USB-RS485 COM port and log EOL frames")
    p_rs485.add_argument("--port", required=True, help="COM port (e.g., COM5)")
    p_rs485.add_argument("--pack", default="JAS-48V100AH-2026-0084", help="Pack serial barcode")
    p_rs485.add_argument("--lot", default="LOT04", help="Upstream Cell Lot ID")
    p_rs485.add_argument("--db", default="iontrace_genealogy.db", help="Path to SQLite genealogy database")

    args = parser.parse_args()
    if args.cmd == "watch":
        run_folder_watcher(watch_dir=args.dir, db_path=args.db, max_dcir_mohm=args.max_dcir)
    elif args.cmd == "rs485":
        run_rs485_listener(com_port=args.port, pack_serial=args.pack, lot_id=args.lot, db_path=args.db)
