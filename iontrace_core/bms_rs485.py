import re
import struct
import time
import numpy as np

# ==============================================================================
# BMS VARIANT PROFILES (RS485 + CAN 2.0B)
# ==============================================================================
BMS_VARIANT_PROFILES = {
    "Daly Smart BMS — 16S LFP 48V (RS485 0xA5)": {
        "protocol": "daly_rs485",
        "num_cells": 16,
        "nom_mv": 3280,
        "uv_mv": 2800,
        "ov_mv": 3650,
        "max_delta_mv": 50.0,
        "baudrate": 9600,
        "default_fw": "DALY-16S-RS485-V1.2",
    },
    "Daly Smart BMS — 24S LFP 72V (RS485 0xA5)": {
        "protocol": "daly_rs485",
        "num_cells": 24,
        "nom_mv": 3280,
        "uv_mv": 2800,
        "ov_mv": 3650,
        "max_delta_mv": 50.0,
        "baudrate": 9600,
        "default_fw": "DALY-24S-RS485-V1.2",
    },
    "JBD / Jiabaida Smart BMS — 16S LFP 48V (RS485 0xDD)": {
        "protocol": "jbd_rs485",
        "num_cells": 16,
        "nom_mv": 3280,
        "uv_mv": 2800,
        "ov_mv": 3650,
        "max_delta_mv": 50.0,
        "baudrate": 9600,
        "default_fw": "JBD-SP16S-V4.2",
    },
    "JBD / Jiabaida Smart BMS — 20S NMC 72V (RS485 0xDD)": {
        "protocol": "jbd_rs485",
        "num_cells": 20,
        "nom_mv": 3720,
        "uv_mv": 3000,
        "ov_mv": 4200,
        "max_delta_mv": 60.0,
        "baudrate": 9600,
        "default_fw": "JBD-SP20S-V4.2",
    },
    "Daly EV Pack BMS — 16S LFP (CAN 2.0B 250kbps)": {
        "protocol": "daly_can",
        "num_cells": 16,
        "nom_mv": 3280,
        "uv_mv": 2800,
        "ov_mv": 3650,
        "max_delta_mv": 50.0,
        "baudrate": 250000,
        "default_fw": "DALY-CAN2B-V1.2",
    },
    "Daly EV Pack BMS — 20S NMC (CAN 2.0B 250kbps)": {
        "protocol": "daly_can",
        "num_cells": 20,
        "nom_mv": 3720,
        "uv_mv": 3000,
        "ov_mv": 4200,
        "max_delta_mv": 60.0,
        "baudrate": 250000,
        "default_fw": "DALY-CAN2B-V1.2",
    },
    "Generic Modbus RTU BMS — 16S LFP (RS485)": {
        "protocol": "modbus_rtu",
        "num_cells": 16,
        "nom_mv": 3280,
        "uv_mv": 2800,
        "ov_mv": 3650,
        "max_delta_mv": 50.0,
        "baudrate": 9600,
        "default_fw": "MODBUS-16S-V1.0",
    },
}

_JBD_FAULT_BITS = [
    (0, "Cell Over-Voltage (OVP)"),
    (1, "Cell Under-Voltage (UVP)"),
    (2, "Pack Over-Voltage"),
    (3, "Pack Under-Voltage"),
    (4, "Charge Over-Temp (OTP)"),
    (5, "Charge Under-Temp (UTP)"),
    (6, "Discharge Over-Temp (OTP)"),
    (7, "Discharge Under-Temp (UTP)"),
    (8, "Charge Over-Current (OCP)"),
    (9, "Discharge Over-Current (OCP)"),
    (10, "Short-Circuit Protection"),
    (11, "Front-End IC Fault"),
    (12, "Software MOS Lock"),
]

_DALY_FAULT_MAP = {
    (0, 0): "Cell Volt High L1",
    (0, 1): "Cell Volt High L2 (OVP)",
    (0, 2): "Cell Volt Low L1",
    (0, 3): "Cell Volt Low L2 (UVP)",
    (0, 4): "Pack Volt High L1",
    (0, 5): "Pack Volt High L2",
    (0, 6): "Pack Volt Low L1",
    (0, 7): "Pack Volt Low L2",
    (1, 0): "Chg Temp High L1",
    (1, 1): "Chg Temp High L2",
    (1, 4): "Dchg Temp High L1",
    (1, 5): "Dchg Temp High L2 (OTP)",
    (2, 0): "Chg Over-Current L1",
    (2, 2): "Dchg Over-Current L1",
    (2, 4): "SOC High Warning",
    (2, 6): "SOC Low Warning",
    (3, 0): "Cell Imbalance L1 (dV)",
    (3, 1): "Cell Imbalance L2 (dV)",
    (3, 2): "Temp Spread L1",
    (3, 3): "Temp Spread L2",
    (4, 0): "Chg MOS Over-Temp",
    (4, 1): "Dchg MOS Over-Temp",
    (4, 4): "AFE Collect Drop",
}


# ==============================================================================
# PORT DISCOVERY & SHARED HELPERS
# ==============================================================================
def list_available_com_ports() -> list[dict]:
    """Detects live USB-to-RS485 / Serial COM ports on Windows, Linux, or macOS."""
    try:
        from serial.tools import list_ports

        found = []
        for p in list_ports.comports():
            desc = p.description or "Serial Port"
            found.append({"device": p.device, "label": f"{p.device} — {desc}"})
        return found
    except Exception:
        return []


def _parse_hex_bytes(text: str) -> bytes:
    cleaned = re.sub(r"0x", "", str(text or ""), flags=re.IGNORECASE)
    hex_pairs = re.findall(r"[0-9A-Fa-f]{2}", cleaned)
    return bytes(int(h, 16) for h in hex_pairs)


def _modbus_crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def _evaluate_eol_verdict(
    cell_voltages: list[float],
    uv_mv: int,
    ov_mv: int,
    max_delta_mv: float,
    checksum_ok: bool,
    fault_flags: list[str],
    temp_c: float,
) -> tuple[float, str, str]:
    if cell_voltages:
        delta_mv = round((max(cell_voltages) - min(cell_voltages)) * 1000.0, 1)
    else:
        delta_mv = 0.0

    uv_v = uv_mv / 1000.0
    ov_v = ov_mv / 1000.0
    fail_reasons = []
    if not checksum_ok:
        fail_reasons.append("Checksum Mismatch")
    if not cell_voltages:
        fail_reasons.append("No Cell Telemetry")
    else:
        if min(cell_voltages) < uv_v:
            fail_reasons.append(f"Cell UV ({min(cell_voltages):.3f}V)")
        if max(cell_voltages) > ov_v:
            fail_reasons.append(f"Cell OV ({max(cell_voltages):.3f}V)")
        if delta_mv > max_delta_mv:
            fail_reasons.append(f"Imbalance {delta_mv:.0f}mV")
    if fault_flags:
        fail_reasons.append(fault_flags[0])
    if temp_c >= 60.0:
        fail_reasons.append(f"Over-Temp {temp_c:.1f}C")

    if not fail_reasons:
        status = "PASS — Approved for Dispatch"
    else:
        status = f"FAIL — {', '.join(fail_reasons[:2])}"

    fault_code_str = "0x0000 (OK)" if not fault_flags else f"FAULT ({'; '.join(fault_flags[:2])})"
    return delta_mv, status, fault_code_str


def _generate_cell_mvs(num_cells: int, nom_mv: int, inject_fault: bool) -> list[int]:
    rng = np.random.default_rng()
    cells = [int(nom_mv + rng.integers(-6, 7)) for _ in range(num_cells)]
    if inject_fault and num_cells >= 2:
        fault_idx = min(11, num_cells - 1)
        cells[fault_idx] = max(2100, nom_mv - 520)
    return cells


# ==============================================================================
# PROTOCOL 1: DALY SMART BMS RS485 / UART (0xA5 13-BYTE FRAMES, 9600 8N1)
# ==============================================================================
def build_daly_request(cmd_id: int, host_addr: int = 0x40) -> bytes:
    """Builds a valid 13-byte Daly RS485/UART host request frame."""
    header = bytes([0xA5, host_addr & 0xFF, cmd_id & 0xFF, 0x08]) + bytes(8)
    chk = sum(header) & 0xFF
    return header + bytes([chk])


def _make_daly_frame(cmd_id: int, payload_8: bytes, bms_addr: int = 0x01) -> bytes:
    body = bytes([0xA5, bms_addr & 0xFF, cmd_id & 0xFF, 0x08]) + payload_8[:8].ljust(8, b"\x00")
    return body + bytes([sum(body) & 0xFF])


def simulate_daly_rs485_stream(num_cells: int = 16, nom_mv: int = 3280, inject_fault: bool = False) -> bytes:
    """Simulates a real multi-frame Daly RS485 response burst (0x90, 0x92, 0x95[], 0x98)."""
    cell_mvs = _generate_cell_mvs(num_cells, nom_mv, inject_fault)
    pack_v_01 = int(round(sum(cell_mvs) / 100.0))  # 0.1 V units
    current_raw = 30000 - (125 if inject_fault else 45)  # 0.1 A with 30000 offset (negative = discharge)
    soc_01 = 682 if inject_fault else 845  # 0.1% units

    # 0x90: Cumulative Pack V, Gather V, Current (30000 offset), SOC
    p90 = struct.pack(">HHHH", pack_v_01, pack_v_01, current_raw, soc_01)
    # 0x92: Max Temp (+40 offset), Max Cell, Min Temp (+40 offset), Min Cell
    max_t_c = 54 if inject_fault else 31
    min_t_c = 30
    p92 = bytes([max_t_c + 40, min(12, num_cells), min_t_c + 40, 1, 0, 0, 0, 0])

    frames = [_make_daly_frame(0x90, p90), _make_daly_frame(0x92, p92)]

    # 0x95: Multi-frame cell voltages (3 cells per 13-byte frame)
    n_v_frames = (num_cells + 2) // 3
    for f_idx in range(n_v_frames):
        c_slice = cell_mvs[f_idx * 3 : (f_idx + 1) * 3]
        while len(c_slice) < 3:
            c_slice.append(0)
        p95 = struct.pack(">BHHHB", f_idx + 1, c_slice[0], c_slice[1], c_slice[2], 0)
        frames.append(_make_daly_frame(0x95, p95))

    # 0x98: 8-byte protection alarm bitfield
    f_bytes = bytearray(8)
    if inject_fault:
        f_bytes[0] |= (1 << 3)  # Cell Volt Low L2 (UVP)
        f_bytes[3] |= (1 << 1)  # Cell Imbalance L2 (dV)
    frames.append(_make_daly_frame(0x98, bytes(f_bytes)))
    return b"".join(frames)


def _decode_daly_payloads(
    p90: bytes | None,
    p92: bytes | None,
    p95_map: dict[int, bytes],
    p98: bytes | None,
    num_cells: int,
    uv_mv: int,
    ov_mv: int,
    max_delta_mv: float,
    checksum_ok: bool,
    checksum_tag: str,
    protocol_label: str,
) -> dict:
    pack_v = 0.0
    current_a = 0.0
    soc = 0.0
    if p90 is not None and len(p90) == 8:
        v_cum, v_gather, i_raw, soc_raw = struct.unpack(">HHHH", p90)
        pack_v = round((v_cum if v_cum > 0 else v_gather) / 10.0, 2)
        current_a = round((i_raw - 30000) / 10.0, 2)
        soc = round(min(100.0, soc_raw / 10.0), 1)

    temp_c = 28.0
    if p92 is not None and len(p92) == 8:
        temp_c = round(float(p92[0] - 40), 1)

    cell_voltages = []
    for f_no in sorted(p95_map.keys()):
        payload = p95_map[f_no]
        if len(payload) == 8:
            c1, c2, c3 = struct.unpack(">HHH", payload[1:7])
            for mv in (c1, c2, c3):
                if mv > 0 and len(cell_voltages) < num_cells:
                    cell_voltages.append(round(mv / 1000.0, 3))

    if pack_v <= 0 and cell_voltages:
        pack_v = round(sum(cell_voltages), 2)

    fault_flags = []
    if p98 is not None and len(p98) == 8:
        for b_idx in range(8):
            val = p98[b_idx]
            if val:
                for bit in range(8):
                    if val & (1 << bit):
                        fault_flags.append(_DALY_FAULT_MAP.get((b_idx, bit), f"Daly Alarm B{b_idx}.b{bit}"))

    delta_mv, status, fault_code = _evaluate_eol_verdict(
        cell_voltages, uv_mv, ov_mv, max_delta_mv, checksum_ok, fault_flags, temp_c
    )
    return {
        "protocol": protocol_label,
        "pack_v": pack_v,
        "current_a": current_a,
        "soc": soc,
        "temp_c": temp_c,
        "cell_voltages": cell_voltages,
        "delta_mv": delta_mv,
        "fault_code": fault_code,
        "fault_flags": fault_flags,
        "crc_hex": checksum_tag,
        "checksum_ok": checksum_ok,
        "status": status,
    }


def decode_daly_rs485_stream(
    raw_bytes: bytes,
    num_cells: int = 16,
    uv_mv: int = 2800,
    ov_mv: int = 3650,
    max_delta_mv: float = 50.0,
) -> dict:
    """Scans a byte stream for valid 13-byte Daly 0xA5 frames and decodes telemetry."""
    p90 = None
    p92 = None
    p95_map: dict[int, bytes] = {}
    p98 = None
    valid_frames = 0
    bad_checksums = 0
    last_chk = 0

    i = 0
    n = len(raw_bytes)
    while i <= n - 13:
        if raw_bytes[i] == 0xA5 and raw_bytes[i + 3] == 0x08:
            frame = raw_bytes[i : i + 13]
            expected_chk = sum(frame[:12]) & 0xFF
            if frame[12] == expected_chk:
                valid_frames += 1
                last_chk = expected_chk
                cmd = frame[2]
                payload = frame[4:12]
                if cmd == 0x90:
                    p90 = payload
                elif cmd == 0x92:
                    p92 = payload
                elif cmd == 0x95:
                    f_no = payload[0]
                    if 1 <= f_no <= 16:
                        p95_map[f_no] = payload
                elif cmd == 0x98:
                    p98 = payload
                i += 13
                continue
            bad_checksums += 1
        i += 1

    checksum_ok = (valid_frames > 0) and (bad_checksums == 0)
    chk_tag = f"SUM8 0x{last_chk:02X} ({valid_frames} frames)" if valid_frames else "NO 0xA5 FRAMES"
    return _decode_daly_payloads(
        p90, p92, p95_map, p98, num_cells, uv_mv, ov_mv, max_delta_mv, checksum_ok, chk_tag, "Daly RS485 (0xA5)"
    )


def poll_daly_rs485_live(port: str, num_cells: int = 16, baudrate: int = 9600, timeout: float = 1.2) -> bytes:
    """Polls a physical Daly BMS over USB-RS485 with proper multi-frame buffer draining."""
    import serial

    collected = bytearray()
    with serial.Serial(port, baudrate=baudrate, bytesize=8, parity="N", stopbits=1, timeout=timeout) as ser:
        for cmd, wait_s in [(0x90, 0.18), (0x92, 0.18), (0x95, 0.45), (0x98, 0.18)]:
            ser.reset_input_buffer()
            ser.write(build_daly_request(cmd))
            ser.flush()
            time.sleep(wait_s)
            avail = ser.in_waiting
            if avail > 0:
                collected.extend(ser.read(avail))
            else:
                expected = 13 * (((num_cells + 2) // 3) if cmd == 0x95 else 1)
                collected.extend(ser.read(expected))
    return bytes(collected)


# ==============================================================================
# PROTOCOL 2: JBD / JIABAIDA SMART BMS RS485 (0xDD ... 0x77, 9600 8N1)
# ==============================================================================
def build_jbd_request(cmd_id: int) -> bytes:
    """Builds a valid JBD/Xiaoxiang RS485 read request (e.g. 0x03 basic, 0x04 cells)."""
    chk = (0x10000 - (cmd_id & 0xFF)) & 0xFFFF
    return bytes([0xDD, 0xA5, cmd_id & 0xFF, 0x00, (chk >> 8) & 0xFF, chk & 0xFF, 0x77])


def _make_jbd_response(cmd_id: int, data: bytes, status: int = 0x00) -> bytes:
    body = bytes([status & 0xFF, len(data) & 0xFF]) + data
    chk = (0x10000 - sum(body)) & 0xFFFF
    return bytes([0xDD, cmd_id & 0xFF]) + body + bytes([(chk >> 8) & 0xFF, chk & 0xFF, 0x77])


def simulate_jbd_rs485_stream(num_cells: int = 16, nom_mv: int = 3280, inject_fault: bool = False) -> bytes:
    """Simulates authentic JBD 0x03 (Basic Info) + 0x04 (Cell Voltages) responses."""
    cell_mvs = _generate_cell_mvs(num_cells, nom_mv, inject_fault)
    total_v_10mv = int(round(sum(cell_mvs) / 10.0))
    curr_10ma = -1250 if inject_fault else -420  # negative = discharge
    rem_cap_10mah = 6800 if inject_fault else 8450
    nom_cap_10mah = 10000
    cycles = 14
    prod_date = (26 << 9) | (12 << 5) | 8
    bal_lo, bal_hi = 0x0000, 0x0000
    prot_bits = (1 << 1) if inject_fault else 0x0000  # Bit 1 = Single Cell UVP
    sw_ver = 0x42
    rsoc = 68 if inject_fault else 85
    fet_state = 0x01 if inject_fault else 0x03  # Discharge MOS off on fault
    ntc1 = int(round(2731 + (53.5 if inject_fault else 31.2) * 10))
    ntc2 = int(round(2731 + (46.0 if inject_fault else 30.4) * 10))

    d03 = struct.pack(
        ">HhHHHHHHHBBBBBHH",
        total_v_10mv,
        curr_10ma,
        rem_cap_10mah,
        nom_cap_10mah,
        cycles,
        prod_date,
        bal_lo,
        bal_hi,
        prot_bits,
        sw_ver,
        rsoc,
        fet_state,
        num_cells,
        2,
        ntc1,
        ntc2,
    )
    d04 = b"".join(struct.pack(">H", mv) for mv in cell_mvs)
    return _make_jbd_response(0x03, d03) + _make_jbd_response(0x04, d04)


def decode_jbd_rs485_stream(
    raw_bytes: bytes,
    num_cells: int = 16,
    uv_mv: int = 2800,
    ov_mv: int = 3650,
    max_delta_mv: float = 50.0,
) -> dict:
    """Parses JBD 0xDD ... 0x77 response frames and validates 16-bit two's-complement checksums."""
    d03 = None
    d04 = None
    valid_frames = 0
    bad_checksums = 0
    last_chk = 0

    i = 0
    n = len(raw_bytes)
    while i <= n - 7:
        if raw_bytes[i] == 0xDD:
            cmd = raw_bytes[i + 1]
            status_b = raw_bytes[i + 2]
            length = raw_bytes[i + 3]
            end_idx = i + 4 + length + 3
            if end_idx <= n and raw_bytes[end_idx - 1] == 0x77:
                body = raw_bytes[i + 2 : i + 4 + length]
                rx_chk = (raw_bytes[i + 4 + length] << 8) | raw_bytes[i + 5 + length]
                calc_chk = (0x10000 - sum(body)) & 0xFFFF
                if rx_chk == calc_chk and status_b == 0x00:
                    valid_frames += 1
                    last_chk = calc_chk
                    data = raw_bytes[i + 4 : i + 4 + length]
                    if cmd == 0x03:
                        d03 = data
                    elif cmd == 0x04:
                        d04 = data
                    i = end_idx
                    continue
                bad_checksums += 1
        i += 1

    pack_v = 0.0
    current_a = 0.0
    soc = 0.0
    temp_c = 28.0
    fault_flags = []

    if d03 is not None and len(d03) >= 23:
        total_v_10mv = struct.unpack(">H", d03[0:2])[0]
        curr_10ma = struct.unpack(">h", d03[2:4])[0]
        prot_bits = struct.unpack(">H", d03[16:18])[0]
        soc = float(d03[19])
        n_ntc = d03[22]

        pack_v = round(total_v_10mv / 100.0, 2)
        current_a = round(curr_10ma / 100.0, 2)
        ntc_temps = []
        for t_idx in range(n_ntc):
            off = 23 + t_idx * 2
            if off + 2 <= len(d03):
                raw_k = struct.unpack(">H", d03[off : off + 2])[0]
                ntc_temps.append(round((raw_k - 2731) / 10.0, 1))
        if ntc_temps:
            temp_c = max(ntc_temps)

        for bit, label in _JBD_FAULT_BITS:
            if prot_bits & (1 << bit):
                fault_flags.append(label)

    cell_voltages = []
    if d04 is not None:
        n_parsed = len(d04) // 2
        for c_idx in range(min(n_parsed, num_cells)):
            mv = struct.unpack(">H", d04[c_idx * 2 : c_idx * 2 + 2])[0]
            cell_voltages.append(round(mv / 1000.0, 3))

    if pack_v <= 0 and cell_voltages:
        pack_v = round(sum(cell_voltages), 2)

    checksum_ok = (valid_frames > 0) and (bad_checksums == 0)
    chk_tag = f"CHK16 0x{last_chk:04X} ({valid_frames} frames)" if valid_frames else "NO 0xDD FRAMES"
    delta_mv, status, fault_code = _evaluate_eol_verdict(
        cell_voltages, uv_mv, ov_mv, max_delta_mv, checksum_ok, fault_flags, temp_c
    )
    return {
        "protocol": "JBD RS485 (0xDD)",
        "pack_v": pack_v,
        "current_a": current_a,
        "soc": soc,
        "temp_c": temp_c,
        "cell_voltages": cell_voltages,
        "delta_mv": delta_mv,
        "fault_code": fault_code,
        "fault_flags": fault_flags,
        "crc_hex": chk_tag,
        "checksum_ok": checksum_ok,
        "status": status,
    }


def poll_jbd_rs485_live(port: str, baudrate: int = 9600, timeout: float = 1.2) -> bytes:
    """Polls a physical JBD/Xiaoxiang BMS over USB-RS485 for 0x03 Basic Info and 0x04 Cell Voltages."""
    import serial

    collected = bytearray()
    with serial.Serial(port, baudrate=baudrate, bytesize=8, parity="N", stopbits=1, timeout=timeout) as ser:
        for cmd in (0x03, 0x04):
            ser.reset_input_buffer()
            ser.write(build_jbd_request(cmd))
            ser.flush()
            time.sleep(0.25)
            avail = ser.in_waiting
            if avail > 0:
                collected.extend(ser.read(avail))
            else:
                collected.extend(ser.read(80))
    return bytes(collected)


# ==============================================================================
# PROTOCOL 3: DALY EV BMS CAN 2.0B (29-BIT EXTENDED ID, 250 KBPS)
# ==============================================================================
def simulate_daly_can_log(num_cells: int = 16, nom_mv: int = 3280, inject_fault: bool = False) -> str:
    """Generates a realistic Daly CAN 2.0B (29-bit) candump frame burst (ID#DATA)."""
    raw_rs485 = simulate_daly_rs485_stream(num_cells=num_cells, nom_mv=nom_mv, inject_fault=inject_fault)
    lines = []
    for i in range(0, len(raw_rs485), 13):
        frame = raw_rs485[i : i + 13]
        if len(frame) == 13 and frame[0] == 0xA5:
            cmd = frame[2]
            payload_hex = frame[4:12].hex().upper()
            # Daly CAN 2.0B BMS->PC Extended ID: 0x18<CMD>4001
            can_id = f"18{cmd:02X}4001"
            lines.append(f"{can_id}#{payload_hex}")
    return "\n".join(lines)


def decode_daly_can_log(
    can_text: str,
    num_cells: int = 16,
    uv_mv: int = 2800,
    ov_mv: int = 3650,
    max_delta_mv: float = 50.0,
) -> dict:
    """
    Parses CAN 2.0B frame dumps in candump (`18904001#0215...`) or space-separated
    CANtest / SavvyCAN (`0x18904001 02 15 00 00 75 30 03 52`) formats.
    """
    p90 = None
    p92 = None
    p95_map: dict[int, bytes] = {}
    p98 = None
    parsed_frames = 0

    for line in str(can_text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        m_hash = re.search(r"([0-9A-Fa-f]{7,8})#([0-9A-Fa-f]{16})", line)
        if m_hash:
            arb_id = int(m_hash.group(1), 16)
            payload = bytes.fromhex(m_hash.group(2))
        else:
            m_space = re.search(r"(?:0x)?([0-9A-Fa-f]{8})\s+((?:[0-9A-Fa-f]{2}\s*){8})", line)
            if not m_space:
                continue
            arb_id = int(m_space.group(1), 16)
            payload = _parse_hex_bytes(m_space.group(2))[:8]

        cmd = (arb_id >> 16) & 0xFF
        parsed_frames += 1
        if cmd == 0x90:
            p90 = payload
        elif cmd == 0x92:
            p92 = payload
        elif cmd == 0x95:
            f_no = payload[0]
            if 1 <= f_no <= 16:
                p95_map[f_no] = payload
        elif cmd == 0x98:
            p98 = payload

    checksum_ok = parsed_frames > 0
    tag = f"CAN 2.0B ({parsed_frames} frames)" if parsed_frames else "NO CAN FRAMES"
    return _decode_daly_payloads(
        p90, p92, p95_map, p98, num_cells, uv_mv, ov_mv, max_delta_mv, checksum_ok, tag, "Daly CAN 2.0B (29-bit)"
    )


# ==============================================================================
# PROTOCOL 4: GENERIC MODBUS RTU RS485 (BACKWARD-COMPATIBLE)
# ==============================================================================
def simulate_rs485_bms_packet(num_cells: int = 16, nom_mv: int = 3280, inject_fault: bool = False) -> bytes:
    """Legacy/Generic Modbus RTU frame builder preserved for backward compatibility."""
    cell_mvs = _generate_cell_mvs(num_cells, nom_mv, inject_fault)
    soc = 68 if inject_fault else 86
    temp_c = 54 if inject_fault else 31
    fault_reg = 0x0002 if inject_fault else 0x0000

    payload = b"".join(struct.pack(">H", mv) for mv in cell_mvs)
    payload += struct.pack(">HHH", soc, temp_c, fault_reg)
    header = bytes([0x01, 0x03, len(payload)])
    body = header + payload
    crc = _modbus_crc16(body)
    return body + struct.pack("<H", crc)


def decode_rs485_bms_packet(
    raw_pkt: bytes,
    num_cells: int = 16,
    uv_mv: int = 2800,
    ov_mv: int = 3650,
    max_delta_mv: float = 50.0,
) -> dict:
    """Legacy/Generic Modbus RTU frame decoder preserved for backward compatibility."""
    expected_len = 3 + (num_cells * 2) + 6 + 2
    if len(raw_pkt) < expected_len:
        return {
            "protocol": "Modbus RTU (RS485)",
            "pack_v": 0.0,
            "current_a": 0.0,
            "soc": 0.0,
            "temp_c": 0.0,
            "cell_voltages": [],
            "delta_mv": 0.0,
            "fault_code": "ERR_SHORT_FRAME",
            "fault_flags": ["Incomplete RS485 Frame"],
            "crc_hex": "INVALID",
            "checksum_ok": False,
            "status": "FAIL — Incomplete RS485 Frame",
        }

    frame = raw_pkt[:expected_len]
    rx_crc = struct.unpack("<H", frame[-2:])[0]
    calc_crc = _modbus_crc16(frame[:-2])
    checksum_ok = rx_crc == calc_crc

    cell_voltages = []
    for idx in range(num_cells):
        mv = struct.unpack(">H", frame[3 + idx * 2 : 5 + idx * 2])[0]
        cell_voltages.append(round(mv / 1000.0, 3))

    tail_off = 3 + (num_cells * 2)
    soc, temp_c, fault_reg = struct.unpack(">HHH", frame[tail_off : tail_off + 6])
    pack_v = round(sum(cell_voltages), 2)
    fault_flags = [f"Modbus Fault 0x{fault_reg:04X}"] if fault_reg != 0 else []

    delta_mv, status, fault_code = _evaluate_eol_verdict(
        cell_voltages, uv_mv, ov_mv, max_delta_mv, checksum_ok, fault_flags, float(temp_c)
    )
    return {
        "protocol": "Modbus RTU (RS485)",
        "pack_v": pack_v,
        "current_a": 0.0,
        "soc": float(soc),
        "temp_c": float(temp_c),
        "cell_voltages": cell_voltages,
        "delta_mv": delta_mv,
        "fault_code": fault_code,
        "fault_flags": fault_flags,
        "crc_hex": f"0x{calc_crc:04X}",
        "checksum_ok": checksum_ok,
        "status": status,
    }


# ==============================================================================
# UNIFIED DISPATCHER FOR TAB 3 (SIMULATOR, LIVE COM PORT, OR PASTED HEX/CAN)
# ==============================================================================
def simulate_bms_capture(variant_cfg: dict, inject_fault: bool = False) -> tuple[bytes | str, str]:
    """Generates a realistic simulated frame payload and displayable hex/CAN string."""
    proto = variant_cfg.get("protocol", "modbus_rtu")
    n_cells = int(variant_cfg["num_cells"])
    nom_mv = int(variant_cfg["nom_mv"])

    if proto == "daly_rs485":
        raw = simulate_daly_rs485_stream(n_cells, nom_mv, inject_fault=inject_fault)
        return raw, " ".join(f"{b:02X}" for b in raw)
    if proto == "jbd_rs485":
        raw = simulate_jbd_rs485_stream(n_cells, nom_mv, inject_fault=inject_fault)
        return raw, " ".join(f"{b:02X}" for b in raw)
    if proto == "daly_can":
        log_str = simulate_daly_can_log(n_cells, nom_mv, inject_fault=inject_fault)
        return log_str, log_str
    raw = simulate_rs485_bms_packet(n_cells, nom_mv, inject_fault=inject_fault)
    return raw, " ".join(f"{b:02X}" for b in raw)


def poll_live_bms_port(port: str, variant_cfg: dict) -> tuple[bytes, str]:
    """Polls a live USB-RS485 COM port using the selected BMS protocol."""
    proto = variant_cfg.get("protocol", "modbus_rtu")
    baud = int(variant_cfg.get("baudrate", 9600))
    n_cells = int(variant_cfg["num_cells"])

    if proto == "daly_rs485":
        raw = poll_daly_rs485_live(port, num_cells=n_cells, baudrate=baud)
    elif proto == "jbd_rs485":
        raw = poll_jbd_rs485_live(port, baudrate=baud)
    elif proto == "daly_can":
        raise RuntimeError(
            "CAN 2.0B requires a USB-CAN adapter (PCAN / Kvaser / SLCAN) or pasting a CAN log dump in 'Paste Raw Hex / CAN Dump' mode."
        )
    else:
        import serial

        frame_len = 3 + (n_cells * 2) + 6 + 2
        with serial.Serial(port, baudrate=baud, timeout=2.0) as ser:
            raw = ser.read(frame_len)

    if not raw:
        raise TimeoutError(f"No response bytes received on `{port}` at {baud} baud. Check A/B RS485 wiring and BMS wake-up.")
    return raw, " ".join(f"{b:02X}" for b in raw)


def decode_bms_capture(raw_payload: bytes | str, variant_cfg: dict) -> dict:
    """Dispatches raw bytes or pasted hex/CAN text to the matching protocol decoder."""
    proto = variant_cfg.get("protocol", "modbus_rtu")
    n_cells = int(variant_cfg["num_cells"])
    uv_mv = int(variant_cfg["uv_mv"])
    ov_mv = int(variant_cfg["ov_mv"])
    max_delta_mv = float(variant_cfg["max_delta_mv"])

    if proto == "daly_can":
        text = raw_payload.decode("utf-8", errors="ignore") if isinstance(raw_payload, (bytes, bytearray)) else str(raw_payload)
        return decode_daly_can_log(text, n_cells, uv_mv, ov_mv, max_delta_mv)

    raw_bytes = raw_payload if isinstance(raw_payload, (bytes, bytearray)) else _parse_hex_bytes(str(raw_payload))
    if proto == "daly_rs485":
        return decode_daly_rs485_stream(raw_bytes, n_cells, uv_mv, ov_mv, max_delta_mv)
    if proto == "jbd_rs485":
        return decode_jbd_rs485_stream(raw_bytes, n_cells, uv_mv, ov_mv, max_delta_mv)
    return decode_rs485_bms_packet(raw_bytes, n_cells, uv_mv, ov_mv, max_delta_mv)
