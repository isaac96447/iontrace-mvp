from pathlib import Path
import pandas as pd
import streamlit as st

from iontrace_core import (
    BMS_VARIANT_PROFILES,
    GenealogyStore,
    build_batch_grading_table,
    decode_rs485_bms_packet,
    generate_demo_lfp_batch,
    parse_cycler_file,
    simulate_rs485_bms_packet,
)
from iontrace_core.daemon import ingest_single_path

st.set_page_config(page_title="Iontrace | Cell Genealogy & Data Pipe", page_icon="🔋", layout="wide")

store = GenealogyStore("iontrace_genealogy.db")

st.sidebar.title("🔋 IONTRACE PIPE")
st.sidebar.caption("Cross-Protocol Cell Genealogy Engine")
st.sidebar.markdown("---")

watch_folder = st.sidebar.text_input("Watched Cycler Drop Folder", value="./cycler_drop")
if st.sidebar.button("⚡ Seed Demo Lot04 into Genealogy DB", use_container_width=True):
    drop_path = Path(watch_folder)
    drop_path.mkdir(parents=True, exist_ok=True)
    for item in generate_demo_lfp_batch():
        csv_name = item["name"].replace(".nda", ".csv")
        out_file = drop_path / csv_name
        item["df"].to_csv(out_file, index=False)
        ingest_single_path(out_file, store=store, default_lot="LOT04", max_dcir_mohm=18.0)
    st.sidebar.success("Seeded 4 cells (LOT04) into SQLite!")

st.title("Iontrace Cell Genealogy & Root-Cause Engine")
st.caption("Headless Machine Ingestion Pipe (`iontrace_core`) -> Persistent SQLite Graph (`iontrace_genealogy.db`)")

tab_genealogy, tab_ingest, tab_eol = st.tabs(
    ["🧬 Cell-to-Pack Genealogy & Root Cause", "📥 Zero-Touch Pipe Ingestion", "🔌 Live BMS EOL Capture"]
)

# ==============================================================================
# TAB 1: CELL GENEALOGY & ROOT-CAUSE LINKING
# ==============================================================================
with tab_genealogy:
    cells_df = store.get_cells_df()
    eol_df = store.get_eol_history_df()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Cells Tracked in DB", f"{len(cells_df):,}")
    k2.metric(
        "Grade A Cells",
        f"{int((cells_df['grade_status'] == 'Grade A - Matched').sum()) if not cells_df.empty else 0}",
    )
    k3.metric(
        "High-DCIR / Hold Cells",
        f"{int((cells_df['grade_status'] != 'Grade A - Matched').sum()) if not cells_df.empty else 0}",
    )
    k4.metric("EOL Pack Frames Logged", f"{len(eol_df):,}")

    st.markdown("---")
    st.subheader("🔍 Root-Cause Traceability Query (Pack Serial -> Lot -> Upstream Cells)")
    pack_options = sorted(eol_df["pack_serial"].dropna().unique().tolist()) if not eol_df.empty else []
    query_pack = st.selectbox(
        "Select Pack Serial to trace upstream genealogy:",
        options=pack_options if pack_options else ["JAS-48V100AH-2026-0084"],
    )

    trace = store.trace_pack_root_cause(query_pack)
    if not trace["found"]:
        st.info("No pack assembly logged yet. Capture an EOL frame in Tab 3 or run the daemon to link a pack.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Pack Serial", trace["pack"]["pack_serial"])
        c2.metric("Upstream Cell Lot", trace["pack"]["lot_id"], trace["lot"].get("coating_line", "COATER-01"))
        c3.metric("Flashed BMS Firmware", trace["pack"]["bms_firmware"], trace["pack"]["bms_variant"])

        if not trace["lot_cells"].empty:
            st.markdown(f"**Upstream Cells in `{trace['pack']['lot_id']}` (Ranked by DCIR Outlier Risk):**")
            st.dataframe(
                trace["lot_cells"][
                    [
                        "cell_id",
                        "hardware_schema",
                        "discharge_cap_mah",
                        "dcir_mohm",
                        "coulombic_eff_pct",
                        "grade_status",
                        "ingested_at",
                    ]
                ],
                use_container_width=True,
            )

    st.markdown("---")
    st.subheader("All Ingested Cells in Genealogy Store")
    if cells_df.empty:
        st.info(
            "Database is empty. Drop cycler files into `./cycler_drop` with the daemon running or click **Seed Demo Lot04** in the sidebar."
        )
    else:
        st.dataframe(cells_df.drop(columns=["file_sha256"]), use_container_width=True)

# ==============================================================================
# TAB 2: ZERO-TOUCH PIPE INGESTION (MANUAL TRIGGER OR BATCH DROP)
# ==============================================================================
with tab_ingest:
    st.subheader("Direct Pipe Ingestion into `iontrace_genealogy.db`")
    st.code(
        "python -m iontrace_core.daemon watch --dir ./cycler_drop --db iontrace_genealogy.db --max-dcir 18.0",
        language="powershell",
    )

    lot_override = st.text_input("Assign Upstream Lot ID", value="LOT04")
    uploaded = st.file_uploader(
        "Drop raw cycler files (.nda, .ndax, .mpr, .csv, .xlsx, .txt) to push through the pipe:",
        type=["nda", "ndax", "mpr", "csv", "xlsx", "xls", "txt"],
        accept_multiple_files=True,
    )
    if uploaded:
        parsed_items = []
        for f in uploaded:
            raw = f.getvalue()
            df = parse_cycler_file(raw, f.name)
            parsed_items.append({"name": f.name, "df": df, "sha": store.compute_sha256(raw)})

        batch_df = build_batch_grading_table(parsed_items, max_dcir_mohm=18.0)
        for item, (_, row) in zip(parsed_items, batch_df.iterrows()):
            store.record_cell_run(
                cell_id=row["Cell / File ID"],
                lot_id=lot_override,
                hardware_schema=row["Hardware Schema"],
                source_file=item["name"],
                file_sha256=item["sha"],
                cycles_count=int(row["Cycles"]),
                discharge_cap_mah=float(row["Discharge Capacity (mAh)"]),
                discharge_energy_wh=float(row["Discharge Energy (Wh)"]),
                dcir_mohm=row["DCIR (mΩ)"],
                coulombic_eff_pct=float(row["Coulombic Efficiency (%)"]),
                min_voltage_v=float(row["Min Voltage (V)"]),
                max_voltage_v=float(row["Max Voltage (V)"]),
                grade_status=row["Auto-Grade"],
            )
        st.success(f"Committed {len(parsed_items)} cell run(s) to `iontrace_genealogy.db` under `{lot_override}`.")
        st.dataframe(batch_df, use_container_width=True)

# ==============================================================================
# TAB 3: LIVE BMS EOL CAPTURE (COM PORT OR SIMULATOR -> GENEALOGY DB)
# ==============================================================================
with tab_eol:
    st.subheader("Live RS485 / CAN BMS EOL Capture -> Pack Genealogy Binding")
    st.code(
        "python -m iontrace_core.daemon rs485 --port COM5 --pack JAS-48V100AH-2026-0084 --lot LOT04",
        language="powershell",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        pack_serial = st.text_input("Pack Barcode", value="JAS-48V100AH-2026-0084")
        lot_id = st.text_input("Cell Lot ID", value="LOT04")
    with c2:
        bms_variant = st.selectbox("BMS Variant", list(BMS_VARIANT_PROFILES.keys()))
        cfg = BMS_VARIANT_PROFILES[bms_variant]
        bms_fw = st.text_input("BMS Firmware", value=cfg["default_fw"])
    with c3:
        com_port = st.text_input("Serial Port (leave blank for simulator)", value="")
        inject_fault = st.checkbox("Inject Cell 12 Imbalance Fault (Simulator)", value=False)

    if st.button("⚡ Capture Frame & Commit to Genealogy DB", use_container_width=True):
        if com_port.strip():
            import serial

            frame_len = 3 + (cfg["num_cells"] * 2) + 6 + 2
            with serial.Serial(com_port.strip(), baudrate=9600, timeout=2.0) as ser:
                raw_pkt = ser.read(frame_len)
            source_label = com_port.strip()
        else:
            raw_pkt = simulate_rs485_bms_packet(cfg["num_cells"], cfg["nom_mv"], inject_fault=inject_fault)
            source_label = "SIMULATOR-RS485"

        decoded = decode_rs485_bms_packet(
            raw_pkt,
            num_cells=cfg["num_cells"],
            uv_mv=cfg["uv_mv"],
            ov_mv=cfg["ov_mv"],
            max_delta_mv=cfg["max_delta_mv"],
        )
        raw_hex = " ".join(f"{b:02X}" for b in raw_pkt)
        store.record_eol_frame(
            pack_serial=pack_serial,
            lot_id=lot_id,
            bms_variant=bms_variant,
            bms_firmware=bms_fw,
            port_source=source_label,
            decoded=decoded,
            raw_hex=raw_hex,
        )
        st.session_state["last_eol"] = (decoded, raw_hex)

    if "last_eol" in st.session_state:
        decoded, raw_hex = st.session_state["last_eol"]
        if "PASS" in decoded["status"]:
            st.success(f"✅ {decoded['status']} | Pack: {decoded['pack_v']}V | Delta-V: {decoded['delta_mv']}mV")
        else:
            st.error(f"🛑 {decoded['status']} | Pack: {decoded['pack_v']}V | Delta-V: {decoded['delta_mv']}mV")
        st.code(raw_hex, language="text")
