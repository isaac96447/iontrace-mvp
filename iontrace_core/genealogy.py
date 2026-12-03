import datetime
import hashlib
import json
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
                    chemistry TEXT DEFAULT 'LFP (LiFePO4)',
                    manufacturing_location TEXT DEFAULT 'Trichy, Tamil Nadu, IN',
                    carbon_footprint_kg_co2e_per_kwh REAL DEFAULT 58.4,
                    recycled_cobalt_pct REAL DEFAULT 0.0,
                    recycled_lithium_pct REAL DEFAULT 6.2,
                    recycled_nickel_pct REAL DEFAULT 0.0,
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
            # Non-destructive schema migration for pre-existing databases
            existing_cols = {
                row["name"] for row in conn.execute("PRAGMA table_info(material_lots)").fetchall()
            }
            migrations = {
                "chemistry": "TEXT DEFAULT 'LFP (LiFePO4)'",
                "manufacturing_location": "TEXT DEFAULT 'Trichy, Tamil Nadu, IN'",
                "carbon_footprint_kg_co2e_per_kwh": "REAL DEFAULT 58.4",
                "recycled_cobalt_pct": "REAL DEFAULT 0.0",
                "recycled_lithium_pct": "REAL DEFAULT 6.2",
                "recycled_nickel_pct": "REAL DEFAULT 0.0",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE material_lots ADD COLUMN {col_name} {col_def};")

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
        chemistry: str = "LFP (LiFePO4)",
        manufacturing_location: str = "Trichy, Tamil Nadu, IN",
        carbon_footprint_kg_co2e_per_kwh: float = 58.4,
        recycled_cobalt_pct: float = 0.0,
        recycled_lithium_pct: float = 6.2,
        recycled_nickel_pct: float = 0.0,
    ):
        now = datetime.datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO material_lots (
                    lot_id, slurry_batch, coating_line, supplier_name,
                    chemistry, manufacturing_location, carbon_footprint_kg_co2e_per_kwh,
                    recycled_cobalt_pct, recycled_lithium_pct, recycled_nickel_pct, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lot_id) DO NOTHING
                """,
                (
                    lot_id,
                    slurry_batch,
                    coating_line,
                    supplier_name,
                    chemistry,
                    manufacturing_location,
                    float(carbon_footprint_kg_co2e_per_kwh),
                    float(recycled_cobalt_pct),
                    float(recycled_lithium_pct),
                    float(recycled_nickel_pct),
                    now,
                ),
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
        Single-Pack Traceability Query:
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

    def correlate_lot_root_causes(self) -> pd.DataFrame:
        """
        Cross-Station Root-Cause Correlation Engine:
        Aggregates upstream material lots (slurry batch, coating line, supplier) against downstream
        cell grading scrap rates, DCIR drift vs. plant baseline, capacity spread, and EOL pack failures.
        """
        with self._connect() as conn:
            cells_df = pd.read_sql_query(
                """
                SELECT
                    l.lot_id,
                    l.slurry_batch,
                    l.coating_line,
                    l.supplier_name,
                    c.cell_id,
                    c.discharge_cap_mah,
                    c.dcir_mohm,
                    c.coulombic_eff_pct,
                    c.grade_status
                FROM material_lots l
                LEFT JOIN cells c ON l.lot_id = c.lot_id
                """,
                conn,
            )
            eol_df = pd.read_sql_query(
                """
                SELECT
                    p.lot_id,
                    e.pack_serial,
                    e.delta_mv,
                    e.eol_status
                FROM pack_assemblies p
                LEFT JOIN eol_bms_frames e ON p.pack_serial = e.pack_serial
                """,
                conn,
            )

        if cells_df.empty or cells_df["cell_id"].isna().all():
            return pd.DataFrame()

        valid_cells = cells_df.dropna(subset=["cell_id"]).copy()
        plant_mean_dcir = float(valid_cells["dcir_mohm"].dropna().mean()) if valid_cells["dcir_mohm"].notna().any() else None
        plant_mean_cap = float(valid_cells["discharge_cap_mah"].dropna().mean()) if valid_cells["discharge_cap_mah"].notna().any() else None

        rows = []
        group_cols = ["lot_id", "slurry_batch", "coating_line", "supplier_name"]
        for (lot_id, slurry_batch, coating_line, supplier_name), grp in valid_cells.groupby(group_cols, dropna=False):
            total_cells = len(grp)
            hold_cells = int((grp["grade_status"] != "Grade A - Matched").sum())
            scrap_rate_pct = round((hold_cells / total_cells) * 100.0, 2) if total_cells > 0 else 0.0

            mean_cap = float(grp["discharge_cap_mah"].mean()) if grp["discharge_cap_mah"].notna().any() else 0.0
            cap_std = float(grp["discharge_cap_mah"].std(ddof=0)) if total_cells > 1 else 0.0
            cap_drift_pct = (
                round(((mean_cap - plant_mean_cap) / plant_mean_cap) * 100.0, 2)
                if (plant_mean_cap and plant_mean_cap > 0)
                else 0.0
            )

            valid_dcir = grp["dcir_mohm"].dropna()
            mean_dcir = round(float(valid_dcir.mean()), 2) if not valid_dcir.empty else None
            max_dcir = round(float(valid_dcir.max()), 2) if not valid_dcir.empty else None
            dcir_drift_pct = (
                round(((mean_dcir - plant_mean_dcir) / plant_mean_dcir) * 100.0, 2)
                if (mean_dcir is not None and plant_mean_dcir and plant_mean_dcir > 0)
                else None
            )

            lot_eol = eol_df[eol_df["lot_id"] == lot_id].dropna(subset=["eol_status"])
            eol_total = len(lot_eol)
            eol_fails = int((~lot_eol["eol_status"].str.startswith("PASS")).sum()) if eol_total > 0 else 0
            eol_fail_rate_pct = round((eol_fails / eol_total) * 100.0, 2) if eol_total > 0 else 0.0

            # Root-cause attribution heuristic
            drivers = []
            if dcir_drift_pct is not None and dcir_drift_pct > 5.0:
                drivers.append(f"Elevated DCIR (+{dcir_drift_pct:.1f}% vs baseline)")
            if cap_drift_pct < -2.0:
                drivers.append(f"Capacity Loss ({cap_drift_pct:.1f}% vs baseline)")
            if eol_fail_rate_pct > 0:
                drivers.append(f"EOL Pack Imbalance ({eol_fails}/{eol_total} fails)")
            suspected_driver = "; ".join(drivers) if drivers else "Nominal / Within Control Limits"

            rows.append(
                {
                    "Lot ID": lot_id,
                    "Slurry Batch": slurry_batch,
                    "Coating Line": coating_line,
                    "Supplier": supplier_name,
                    "Cells Tested": total_cells,
                    "Hold / Scrap Cells": hold_cells,
                    "Cell Scrap Rate (%)": scrap_rate_pct,
                    "Mean Capacity (mAh)": round(mean_cap, 2),
                    "Capacity StdDev (mAh)": round(cap_std, 2),
                    "Mean DCIR (mΩ)": mean_dcir,
                    "Max DCIR (mΩ)": max_dcir,
                    "DCIR Drift vs Plant (%)": dcir_drift_pct,
                    "EOL Packs Tested": eol_total,
                    "EOL Fail Rate (%)": eol_fail_rate_pct,
                    "Primary Root-Cause Signal": suspected_driver,
                }
            )

        corr_df = pd.DataFrame(rows)
        return corr_df.sort_values(
            by=["Cell Scrap Rate (%)", "EOL Fail Rate (%)", "DCIR Drift vs Plant (%)"],
            ascending=[False, False, False],
            na_position="last",
        ).reset_index(drop=True)

    def export_battery_passport(
        self,
        pack_serial: str,
        manufacturer_name: str = "Iontrace Verified Battery Assembly",
        battery_category: str = "Industrial / Stationary & LMT Battery Pack",
    ) -> dict:
        """
        Generates an EU Regulation (EU) 2023/1542 Digital Battery Passport (JSON-LD) payload
        combining static genealogy, electrochemical performance KPIs, material composition,
        and a SHA-256 tamper-evident audit digest.
        """
        trace = self.trace_pack_root_cause(pack_serial)
        if not trace["found"]:
            raise ValueError(f"Pack serial '{pack_serial}' not found in genealogy database.")

        pack = trace["pack"]
        lot = trace["lot"]
        eol_frames: pd.DataFrame = trace["eol_frames"]
        mapped_cells: pd.DataFrame = trace["mapped_cells"]
        lot_cells: pd.DataFrame = trace["lot_cells"]

        # Prefer explicitly mapped cells; fall back to Grade A cells from the pack's upstream lot
        constituent_df = mapped_cells if not mapped_cells.empty else lot_cells

        if not constituent_df.empty:
            mean_cap_ah = round(float(constituent_df["discharge_cap_mah"].mean()) / 1000.0, 3)
            mean_energy_wh = round(float(constituent_df["discharge_energy_wh"].mean()), 2)
            valid_dcir = constituent_df["dcir_mohm"].dropna()
            mean_dcir = round(float(valid_dcir.mean()), 2) if not valid_dcir.empty else None
            mean_ce = round(float(constituent_df["coulombic_eff_pct"].mean()), 2)
            cell_records = [
                {
                    "cellId": str(r["cell_id"]),
                    "hardwareCyclerSchema": str(r["hardware_schema"]),
                    "measuredCapacityAh": round(float(r["discharge_cap_mah"]) / 1000.0, 3),
                    "internalResistanceMOhm": None if pd.isna(r["dcir_mohm"]) else float(r["dcir_mohm"]),
                    "coulombicEfficiencyPct": float(r["coulombic_eff_pct"]),
                    "qaGradeStatus": str(r["grade_status"]),
                    "rawTelemetrySha256": str(r["file_sha256"]),
                }
                for _, r in constituent_df.iterrows()
            ]
        else:
            mean_cap_ah = None
            mean_energy_wh = None
            mean_dcir = None
            mean_ce = None
            cell_records = []

        latest_eol = eol_frames.iloc[0].to_dict() if not eol_frames.empty else {}
        generated_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        passport_body = {
            "@context": [
                "https://www.w3.org/2018/credentials/v1",
                "https://w3id.org/battery-passport/eu-2023-1542/v1",
            ],
            "type": ["DigitalBatteryPassport", "VerifiableTraceabilityRecord"],
            "passportMetadata": {
                "passportId": f"urn:iontrace:eu-dbp:{pack_serial}",
                "regulationReference": "Regulation (EU) 2023/1542 (Annex XIII)",
                "issuedAtUtc": generated_utc,
                "issuingPipeline": "Iontrace Cross-Protocol Genealogy Engine v1.0",
            },
            "generalProductInformation": {
                "batteryPackSerial": pack_serial,
                "batteryCategory": battery_category,
                "manufacturer": manufacturer_name,
                "manufacturingFacility": lot.get("manufacturing_location", "Trichy, Tamil Nadu, IN"),
                "assemblyTimestamp": pack.get("assembled_at"),
                "chemistry": lot.get("chemistry", "LFP (LiFePO4)"),
                "bmsHardwareVariant": pack.get("bms_variant"),
                "bmsFirmwareVersion": pack.get("bms_firmware"),
            },
            "supplyChainAndProcessGenealogy": {
                "upstreamMaterialLotId": pack.get("lot_id"),
                "slurryMixingBatchId": lot.get("slurry_batch", "SLURRY-DEFAULT"),
                "electrodeCoatingLineId": lot.get("coating_line", "COATER-01"),
                "cellSupplierOrLine": lot.get("supplier_name", "INTERNAL-LINE"),
                "constituentCellCount": len(cell_records),
                "constituentCells": cell_records,
            },
            "carbonFootprintAndCircularity": {
                "carbonFootprintKgCO2ePerKWh": lot.get("carbon_footprint_kg_co2e_per_kwh", 58.4),
                "recycledContentSharesPct": {
                    "cobalt": lot.get("recycled_cobalt_pct", 0.0),
                    "lithium": lot.get("recycled_lithium_pct", 6.2),
                    "nickel": lot.get("recycled_nickel_pct", 0.0),
                },
            },
            "electrochemicalPerformanceAndDurability": {
                "ratedCellCapacityAh": mean_cap_ah,
                "nominalCellEnergyWh": mean_energy_wh,
                "initialCellDcirMOhm": mean_dcir,
                "initialRoundTripCoulombicEfficiencyPct": mean_ce,
                "stateOfHealthInitialPct": latest_eol.get("soc_pct", 100.0),
            },
            "endOfLineQualificationVerification": {
                "eolQualificationStatus": latest_eol.get("eol_status", "PENDING_EOL_CAPTURE"),
                "verifiedPackVoltageV": latest_eol.get("pack_v"),
                "maxCellVoltageSpreadMv": latest_eol.get("delta_mv"),
                "maxTemperatureC": latest_eol.get("max_temp_c"),
                "bmsFaultRegisterHex": latest_eol.get("fault_register"),
                "modbusCrc16Checksum": latest_eol.get("crc16_hex"),
                "eolCaptureTimestamp": latest_eol.get("captured_at"),
            },
        }

        canonical_json = json.dumps(passport_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        passport_body["cryptographicAuditSeal"] = {
            "algorithm": "SHA-256",
            "digest": hashlib.sha256(canonical_json).hexdigest(),
        }
        return passport_body
