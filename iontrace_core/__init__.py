"""Iontrace Core: Protocol-Agnostic Battery Data Plumbing & Cell Genealogy Engine."""

from .parsers import (
    parse_cycler_file,
    compute_dcir_mohm,
    compute_qa_analytics,
    build_batch_grading_table,
    generate_demo_lfp_batch,
    detect_columns,
    prepare_plot_df,
)
from .bms_rs485 import (
    BMS_VARIANT_PROFILES,
    crc16_modbus,
    simulate_rs485_bms_packet,
    decode_rs485_bms_packet,
)
from .genealogy import GenealogyStore

__all__ = [
    "parse_cycler_file",
    "compute_dcir_mohm",
    "compute_qa_analytics",
    "build_batch_grading_table",
    "generate_demo_lfp_batch",
    "detect_columns",
    "prepare_plot_df",
    "BMS_VARIANT_PROFILES",
    "crc16_modbus",
    "simulate_rs485_bms_packet",
    "decode_rs485_bms_packet",
    "GenealogyStore",
]
