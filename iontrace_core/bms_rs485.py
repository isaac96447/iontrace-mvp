import random
import struct

BMS_VARIANT_PROFILES = {
    "48V 16S LFP Telecom BMS (RS485)": {
        "num_cells": 16,
        "nom_mv": 3288,
        "uv_mv": 3000,
        "ov_mv": 3650,
        "max_delta_mv": 30.0,
        "default_fw": "v4.12.8-LFP",
    },
    "72V 24S LFP EV BMS (CAN/RS485)": {
        "num_cells": 24,
        "nom_mv": 3292,
        "uv_mv": 3000,
        "ov_mv": 3650,
        "max_delta_mv": 30.0,
        "default_fw": "v5.02.1-EV",
    },
    "51.2V 16S ESS Master-Slave": {
        "num_cells": 16,
        "nom_mv": 3305,
        "uv_mv": 3000,
        "ov_mv": 3600,
        "max_delta_mv": 25.0,
        "default_fw": "v4.14.2-ESS",
    },
}


def crc16_modbus(data: bytes) -> int:
    """Computes standard 16-bit Modbus RTU CRC over RS485 frame bytes."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc >> 1) ^ 0xA001) if (crc & 0x0001) else (crc >> 1)
    return crc & 0xFFFF


def simulate_rs485_bms_packet(num_cells: int = 16, nom_mv: int = 3288, inject_fault: bool = False) -> bytes:
    """Generates a realistic Modbus/RS485 binary frame for a 16S or 24S LFP BMS with valid CRC-16."""
    slave_addr = 0x01
    func_code = 0x03
    byte_count = num_cells * 2 + 6
    payload = bytearray([slave_addr, func_code, byte_count])

    for idx in range(num_cells):
        mv = 2910 if (inject_fault and idx == 11) else random.randint(nom_mv - 6, nom_mv + 6)
        payload.extend(struct.pack(">H", mv))

    soc_pct = 64 if inject_fault else 98
    max_temp_c = 46.8 if inject_fault else 29.4
    fault_mask = 0x0004 if inject_fault else 0x0000

    payload.extend(struct.pack(">H", soc_pct))
    payload.extend(struct.pack(">H", int(max_temp_c * 10)))
    payload.extend(struct.pack(">H", fault_mask))
    payload.extend(struct.pack("<H", crc16_modbus(bytes(payload))))
    return bytes(payload)


def decode_rs485_bms_packet(
    raw_bytes: bytes,
    num_cells: int = 16,
    uv_mv: int = 3000,
    ov_mv: int = 3650,
    max_delta_mv: float = 30.0,
) -> dict:
    """Decodes raw RS485 hex frame into engineering values, CRC verification, and pass/fail flags."""
    expected_len = 3 + (num_cells * 2) + 6 + 2
    if len(raw_bytes) < expected_len:
        raise ValueError(f"Incomplete RS485 frame: expected {expected_len} bytes, got {len(raw_bytes)}.")

    frame = raw_bytes[:expected_len]
    body = frame[:-2]
    rx_crc = struct.unpack("<H", frame[-2:])[0]
    crc_ok = rx_crc == crc16_modbus(body)

    cell_voltages = []
    offset = 3
    for _ in range(num_cells):
        mv = struct.unpack(">H", frame[offset : offset + 2])[0]
        cell_voltages.append(round(mv / 1000.0, 3))
        offset += 2

    soc = struct.unpack(">H", frame[offset : offset + 2])[0]
    temp_c = struct.unpack(">H", frame[offset + 2 : offset + 4])[0] / 10.0
    fault_code = struct.unpack(">H", frame[offset + 4 : offset + 6])[0]

    v_max = max(cell_voltages)
    v_min = min(cell_voltages)
    delta_mv = round((v_max - v_min) * 1000.0, 1)

    passed = (
        crc_ok
        and (fault_code == 0)
        and (delta_mv <= max_delta_mv)
        and (v_min >= (uv_mv / 1000.0))
        and (v_max <= (ov_mv / 1000.0))
    )
    return {
        "cell_voltages": cell_voltages,
        "pack_v": round(sum(cell_voltages), 2),
        "soc": soc,
        "temp_c": temp_c,
        "fault_code": f"0x{fault_code:04X}",
        "crc_hex": f"0x{rx_crc:04X}",
        "crc_ok": crc_ok,
        "delta_mv": delta_mv,
        "status": "PASS - EOL APPROVED" if passed else "FAIL - CELL IMBALANCE / FAULT",
    }
