import datetime
import hashlib
import json
import os
import sqlite3
import pandas as pd


class GenealogyStore:
    """
    Local SQLite Cell-Genealogy & Traceability Engine (WAL mode for concurrent daemon + UI reads).
    Links upstream Material Lots -> Individual Cells -> Formation/Grading Runs -> Pack Assemblies -> EOL Frames.
    """

    def __init__(self, db_path: str = "iontrace_genealogy.db"):
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self):
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS material_lots (
                    lot_id TEXT PRIMARY KEY,
                    slurry_batch TEXT,
                    coating_line TEXT,
                    supplier_name TEXT,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS cells (
                    cell_id TEXT PRIMARY KEY,
                    lot_id TEXT,
                    hardware_schema TEXT,
                    source_file TEXT,
                    file_sha256 TEXT UNIQUE,
                    cycles_count INTEGER,
                    discharge_cap_mah REAL,
                    discharge_energy_wh REAL,
                    dcir_mohm REAL,
                    coulombic_eff_pct REAL,
                    min_voltage_v REAL,
                    max_voltage_v REAL,
                    grade_status TEXT,
                    ingested_at TEXT,
                    FOREIGN KEY (lot_id) REFERENCES material_lots(lot_id)
                );

                CREATE TABLE IF NOT EXISTS pack_assemblies (
                    pack_serial TEXT PRIMARY KEY,
                    lot_id TEXT,
                    bms_variant TEXT,
                    bms_firmware TEXT,
                    assembled_at TEXT,
                    FOREIGN KEY (lot_id) REFERENCES material_lots(lot_id)
                );

                CREATE TABLE IF NOT EXISTS pack_cell_map (
                    pack_serial TEXT,
                    slot_index INTEGER,
                    cell_id TEXT,
                    PRIMARY KEY (pack_serial, slot_index),
                    FOREIGN KEY (pack_serial) REFERENCES pack_assemblies(pack_serial),
                    FOREIGN KEY (cell_id) REFERENCES cells(cell_id)
                );

                CREATE TABLE IF NOT EXISTS eol_bms_frames (
                    frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    pack_serial TEXT,
                    port_source TEXT,
                    pack_v REAL,
                    soc_pct REAL,
                    max_temp_c REAL,
                    delta_mv REAL,
                    fault_register TEXT,
                    crc16_hex TEXT,
                    eol_status TEXT,
                    raw_hex TEXT,
                    cell_voltages_json TEXT,
                    captured_at TEXT,
                    FOREIGN KEY (pack_serial) REFERENCES pack_assemblies(pack_serial)
                );
                """
            )

    @staticmethod
    def compute_sha256(raw_bytes: bytes) -> str:
        return hashlib.sha256(raw_bytes).hexdigest()

    def is_file_ingested(self, file_sha256: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM cells WHERE file_sha256 = ?", (file_sha256,)).fetchone()
            return row is not None

    def upsert_lot(
        self,
        lot_id: str,
        slurry_batch: str = "SLURRY-DEFAULT",
        coating_line: str = "COATER-01",
        supplier_name: str = "INTERNAL-LINE",
    ):
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO material_lots (lot_id, slurry_batch, coating_line, supplier_name, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(lot_id) DO NOTHING
                """,
                (lot_id, slurry_batch, coating_line, supplier_name, now),
            )

    def record_cell_run(
        self,
        cell_id: str,
        lot_id: str,
        hardware_schema: str,
        source_file: str,
        file_sha256: str,
        cycles_count: int,
        discharge_cap_mah: float,
        discharge_energy_wh: float,
        dcir_mohm: float | None,
        coulombic_eff_pct: float,
        min_voltage_v: float,
        max_voltage_v: float,
        grade_status: str,
    ):
        self.upsert_lot(lot_id)
        now = datetime.datetime.now().isoformat(timespec="seconds")
        clean_dcir = None if (dcir_mohm is None or pd.isna(dcir_mohm)) else float(dcir_mohm)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cells (
                    cell_id, lot_id, hardware_schema, source_file, file_sha256,
                    cycles_count, discharge_cap_mah, discharge_energy_wh, dcir_mohm,
                    coulombic_eff_pct, min_voltage_v, max_voltage_v, grade_status, ingested_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cell_id) DO UPDATE SET
                    lot_id=excluded.lot_id,
                    hardware_schema=excluded.hardware_schema,
                    source_file=excluded.source_file,
                    file_sha256=excluded.file_sha256,
                    cycles_count=excluded.cycles_count,
                    discharge_cap_mah=excluded.discharge_cap_mah,
                    discharge_energy_wh=excluded.discharge_energy_wh,
                    dcir_mohm=excluded.dcir_mohm,
                    coulombic_eff_pct=excluded.coulombic_eff_pct,
                    min_voltage_v=excluded.min_voltage_v,
                    max_voltage_v=excluded.max_voltage_v,
                    grade_status=excluded.grade_status,
                    ingested_at=excluded.ingested_at
                """,
                (
                    cell_id,
                    lot_id,
                    hardware_schema,
                    source_file,
                    file_sha256,
                    int(cycles_count),
                    float(discharge_cap_mah),
                    float(discharge_energy_wh),
                    clean_dcir,
                    float(coulombic_eff_pct),
                    float(min_voltage_v),
                    float(max_voltage_v),
                    grade_status,
                    now,
                ),
            )

    def bind_pack_cells(
        self,
        pack_serial: str,
        lot_id: str,
        bms_variant: str,
        bms_firmware: str,
        cell_ids: list[str] | None = None,
    ):
        self.upsert_lot(lot_id)
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pack_assemblies (pack_serial, lot_id, bms_variant, bms_firmware, assembled_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(pack_serial) DO UPDATE SET
                    lot_id=excluded.lot_id,
                    bms_variant=excluded.bms_variant,
                    bms_firmware=excluded.bms_firmware,
                    assembled_at=excluded.assembled_at
                """,
                (pack_serial, lot_id, bms_variant, bms_firmware, now),
            )
            if cell_ids:
                for slot_idx, cid in enumerate(cell_ids, start=1):
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO pack_cell_map (pack_serial, slot_index, cell_id)
                        VALUES (?, ?, ?)
                        """,
                        (pack_serial, slot_idx, cid),
                    )

    def record_eol_frame(
        self,
        pack_serial: str,
        lot_id: str,
        bms_variant: str,
        bms_firmware: str,
        port_source: str,
        decoded: dict,
        raw_hex: str,
    ):
        self.bind_pack_cells(pack_serial, lot_id, bms_variant, bms_firmware)
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eol_bms_frames (
                    pack_serial, port_source, pack_v, soc_pct, max_temp_c,
                    delta_mv, fault_register, crc16_hex, eol_status, raw_hex,
                    cell_voltages_json, captured_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pack_serial,
                    port_source,
                    float(decoded["pack_v"]),
                    float(decoded["soc"]),
                    float(decoded["temp_c"]),
                    float(decoded["delta_mv"]),
                    decoded["fault_code"],
                    decoded["crc_hex"],
                    decoded["status"],
                    raw_hex,
                    json.dumps(decoded["cell_voltages"]),
                    now,
                ),
            )

    def get_cells_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT * FROM cells ORDER BY ingested_at DESC", conn)

    def get_eol_history_df(self) -> pd.DataFrame:
        with self._connect() as conn:
            query = """
                SELECT
                    e.frame_id, e.captured_at, e.pack_serial, p.lot_id,
                    p.bms_variant, p.bms_firmware, e.port_source,
                    e.pack_v, e.soc_pct, e.max_temp_c, e.delta_mv,
                    e.fault_register, e.crc16_hex, e.eol_status
                FROM eol_bms_frames e
                LEFT JOIN pack_assemblies p ON e.pack_serial = p.pack_serial
                ORDER BY e.frame_id DESC
            """
            return pd.read_sql_query(query, conn)

    def trace_pack_root_cause(self, pack_serial: str) -> dict:
        """
        Root-Cause Linking Query:
        Walks Pack Serial -> EOL Frames -> BMS Firmware -> Material Lot -> Constituent Cells (DCIR & Capacity).
        """
        with self._connect() as conn:
            pack = conn.execute("SELECT * FROM pack_assemblies WHERE pack_serial = ?", (pack_serial,)).fetchone()
            if not pack:
                return {"found": False, "pack_serial": pack_serial}

            lot = conn.execute("SELECT * FROM material_lots WHERE lot_id = ?", (pack["lot_id"],)).fetchone()
            eol_frames = pd.read_sql_query(
                "SELECT * FROM eol_bms_frames WHERE pack_serial = ? ORDER BY frame_id DESC LIMIT 10",
                conn,
                params=(pack_serial,),
            )
            mapped_cells = pd.read_sql_query(
                """
                SELECT m.slot_index, c.*
                FROM pack_cell_map m
                JOIN cells c ON m.cell_id = c.cell_id
                WHERE m.pack_serial = ?
                ORDER BY m.slot_index ASC
                """,
                conn,
                params=(pack_serial,),
            )
            lot_cells = pd.read_sql_query(
                "SELECT * FROM cells WHERE lot_id = ? ORDER BY dcir_mohm DESC",
                conn,
                params=(pack["lot_id"],),
            )
            return {
                "found": True,
                "pack": dict(pack),
                "lot": dict(lot) if lot else {},
                "eol_frames": eol_frames,
                "mapped_cells": mapped_cells,
                "lot_cells": lot_cells,
            }
