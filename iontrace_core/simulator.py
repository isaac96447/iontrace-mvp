import json
import numpy as np
import pandas as pd


def _lfp_ocv_curve(soc: np.ndarray) -> np.ndarray:
    """Smooth realistic LFP Open-Circuit Voltage (V) vs. SOC [0..1]."""
    s = np.clip(soc, 0.0, 1.0)
    return 2.55 + 0.72 * (1.0 / (1.0 + np.exp(-22.0 * (s - 0.08)))) + 0.05 * s + 0.28 * (s ** 12)


def _build_load_profile(profile_name: str, nominal_cap_ah: float, n_parallel: int, duration_s: int, dt: float = 5.0):
    """
    Generates a time vector (s) and pack current vector (A).
    Positive current = Discharge, Negative current = Charge.
    """
    t = np.arange(0.0, duration_s + dt, dt)
    pack_cap_ah = nominal_cap_ah * n_parallel

    if profile_name == "2W/3W Indian Urban + Hill Climb (Dynamic Pulse)":
        base_i = 0.8 * pack_cap_ah
        i_pack = np.full_like(t, base_i)
        cycle_pos = t % 180.0
        surge_mask = (cycle_pos >= 60.0) & (cycle_pos < 85.0)
        stop_mask = (cycle_pos >= 150.0) & (cycle_pos < 170.0)
        i_pack[surge_mask] = 2.5 * pack_cap_ah
        i_pack[stop_mask] = -0.15 * pack_cap_ah
        return t, i_pack

    if profile_name == "Constant 2C Heavy Discharge":
        return t, np.full_like(t, 2.0 * pack_cap_ah)

    # 1.5C Fast Charge Stress (starts from 15% SOC)
    return t, np.full_like(t, -1.5 * pack_cap_ah)


def simulate_virtual_pack(
    batch_df: pd.DataFrame | None,
    n_series: int = 16,
    n_parallel: int = 1,
    include_outlier: bool = True,
    profile_name: str = "2W/3W Indian Urban + Hill Climb (Dynamic Pulse)",
    ambient_temp_c: float = 40.0,
    cooling_mode: str = "Passive Air (Sealed Enclosure)",
    uvp_v: float = 2.50,
    ovp_v: float = 3.65,
    otp_c: float = 60.0,
    max_delta_mv: float = 150.0,
) -> dict:
    """
    1D Equivalent Circuit + Lumped Thermal Pack Simulator calibrated directly
    from Tab 1 graded cell capacity and R10s DCIR.
    """
    if batch_df is not None and not batch_df.empty:
        grade_a = batch_df[batch_df["Auto-Grade"].astype(str).str.startswith("Grade A")]
        holds = batch_df[~batch_df["Auto-Grade"].astype(str).str.startswith("Grade A")]

        healthy_pool = grade_a if not grade_a.empty else batch_df
        h_cap_s = pd.to_numeric(healthy_pool["Discharge Capacity (mAh)"], errors="coerce").dropna()
        h_cap_mah = float(h_cap_s.mean()) if (not h_cap_s.empty and float(h_cap_s.mean()) > 0) else 3205.0
        h_dcir_series = pd.to_numeric(healthy_pool["DCIR (mΩ)"], errors="coerce").dropna()
        h_dcir_mohm = float(h_dcir_series.mean()) if (not h_dcir_series.empty and float(h_dcir_series.mean()) > 0) else 14.4

        if not holds.empty:
            o_cap_s = pd.to_numeric(holds["Discharge Capacity (mAh)"], errors="coerce").dropna()
            o_cap_mah = float(o_cap_s.iloc[0]) if (not o_cap_s.empty and float(o_cap_s.iloc[0]) > 0) else (h_cap_mah * 0.96)
            o_dcir_s = pd.to_numeric(holds["DCIR (mΩ)"], errors="coerce").dropna()
            o_dcir_mohm = float(o_dcir_s.max()) if (not o_dcir_s.empty and float(o_dcir_s.max()) > 0) else (h_dcir_mohm * 1.55)
            outlier_label = str(holds["Cell / File ID"].iloc[0])
        else:
            o_cap_mah = h_cap_mah * 0.96
            o_dcir_mohm = h_dcir_mohm * 1.60
            outlier_label = "Simulated_Weak_Cell"
    else:
        h_cap_mah, h_dcir_mohm = 3205.0, 14.4
        o_cap_mah, o_dcir_mohm = 3191.0, 21.8
        outlier_label = "LFP32700_Lot04_Cell04"

    rng = np.random.default_rng(42)
    caps_ah = np.full(n_series, h_cap_mah / 1000.0) * (1.0 + rng.normal(0.0, 0.004, n_series))
    dcir_ohm = np.full(n_series, h_dcir_mohm / 1000.0) * (1.0 + rng.normal(0.0, 0.015, n_series))
    cell_names = [f"C{i:02d}" for i in range(1, n_series + 1)]

    outlier_idx = None
    if include_outlier and n_series >= 2:
        outlier_idx = n_series // 2
        caps_ah[outlier_idx] = max(0.5, o_cap_mah / 1000.0)
        dcir_ohm[outlier_idx] = max(0.002, o_dcir_mohm / 1000.0)
        cell_names[outlier_idx] = f"C{outlier_idx + 1:02d} (Outlier)"

    thermal_mass_j_k = 145.0 * max(1.0, h_cap_mah / 3200.0)
    ha_w_k = 0.14 if "Passive" in cooling_mode else 0.42
    center_factor = 1.0 - 0.18 * np.exp(-((np.arange(n_series) - (n_series - 1) / 2.0) / max(1.0, n_series * 0.25)) ** 2)
    ha_vec = ha_w_k * center_factor

    is_charge_mode = "Charge" in profile_name
    duration_s = 2400 if is_charge_mode else 3600
    dt = 5.0
    t_vec, i_pack_vec = _build_load_profile(profile_name, h_cap_mah / 1000.0, n_parallel, duration_s, dt=dt)
    i_cell_vec = i_pack_vec / float(n_parallel)

    soc = np.full(n_series, 0.15 if is_charge_mode else 0.98, dtype=float)
    temp_c = np.full(n_series, float(ambient_temp_c), dtype=float)

    n_steps = len(t_vec)
    v_hist = np.zeros((n_steps, n_series), dtype=float)
    t_hist = np.zeros((n_steps, n_series), dtype=float)
    soc_hist = np.zeros((n_steps, n_series), dtype=float)
    q_gen_hist = np.zeros((n_steps, n_series), dtype=float)
    v_sag_mv_hist = np.zeros((n_steps, n_series), dtype=float)
    pack_v_hist = np.zeros(n_steps, dtype=float)
    i_pack_hist = np.zeros(n_steps, dtype=float)
    delta_mv_hist = np.zeros(n_steps, dtype=float)

    trip_step = None
    trip_reason = "None — Completed Full Profile Safely"
    trip_cell = None
    trip_cell_idx = None
    usable_wh = 0.0

    for k in range(n_steps):
        i_c = i_cell_vec[k]
        r_eff = dcir_ohm * np.clip(1.0 - 0.004 * (temp_c - 25.0), 0.75, 1.5)
        ocv = _lfp_ocv_curve(soc)
        v_cells = ocv - (i_c * r_eff)
        q_gen_w = (i_c ** 2) * r_eff
        v_sag_mv = np.abs(i_c * r_eff) * 1000.0

        v_hist[k] = v_cells
        t_hist[k] = temp_c
        soc_hist[k] = soc
        q_gen_hist[k] = q_gen_w
        v_sag_mv_hist[k] = v_sag_mv
        pack_v_hist[k] = float(np.sum(v_cells))
        i_pack_hist[k] = float(i_pack_vec[k])
        delta_mv_hist[k] = float((np.max(v_cells) - np.min(v_cells)) * 1000.0)

        if k > 0:
            usable_wh += abs(pack_v_hist[k] * i_pack_vec[k]) * (dt / 3600.0)

        min_v_idx = int(np.argmin(v_cells))
        max_v_idx = int(np.argmax(v_cells))
        max_t_idx = int(np.argmax(temp_c))

        if v_cells[min_v_idx] <= uvp_v:
            trip_step = k
            trip_reason = f"BMS UVP Trip ({v_cells[min_v_idx]:.2f}V <= {uvp_v:.2f}V)"
            trip_cell = cell_names[min_v_idx]
            trip_cell_idx = min_v_idx
            break
        if v_cells[max_v_idx] >= ovp_v:
            trip_step = k
            trip_reason = f"BMS OVP Trip ({v_cells[max_v_idx]:.2f}V >= {ovp_v:.2f}V)"
            trip_cell = cell_names[max_v_idx]
            trip_cell_idx = max_v_idx
            break
        if temp_c[max_t_idx] >= otp_c:
            trip_step = k
            trip_reason = f"BMS OTP Thermal Trip ({temp_c[max_t_idx]:.1f}C >= {otp_c:.1f}C)"
            trip_cell = cell_names[max_t_idx]
            trip_cell_idx = max_t_idx
            break
        if delta_mv_hist[k] >= max_delta_mv:
            trip_step = k
            offending_idx = min_v_idx if not is_charge_mode else max_v_idx
            trip_reason = f"BMS Imbalance Trip (dV = {delta_mv_hist[k]:.0f} mV >= {max_delta_mv:.0f} mV)"
            trip_cell = cell_names[offending_idx]
            trip_cell_idx = offending_idx
            break

        soc = np.clip(soc - (i_c * (dt / 3600.0)) / caps_ah, 0.0, 1.0)
        q_cool_w = ha_vec * (temp_c - ambient_temp_c)
        temp_c = temp_c + ((q_gen_w - q_cool_w) / thermal_mass_j_k) * dt

    end_k = (trip_step + 1) if trip_step is not None else n_steps
    t_min = t_vec[:end_k] / 60.0
    v_hist = v_hist[:end_k]
    t_hist = t_hist[:end_k]
    soc_hist = soc_hist[:end_k]
    q_gen_hist = q_gen_hist[:end_k]
    v_sag_mv_hist = v_sag_mv_hist[:end_k]
    pack_v_hist = pack_v_hist[:end_k]
    i_pack_hist = i_pack_hist[:end_k]
    delta_mv_hist = delta_mv_hist[:end_k]

    nominal_pack_wh = n_series * n_parallel * (h_cap_mah / 1000.0) * 3.25
    usable_pct = min(100.0, (usable_wh / nominal_pack_wh) * 100.0) if nominal_pack_wh > 0 else 0.0

    final_v = v_hist[-1]
    final_t = t_hist[-1]
    peak_t = float(np.max(t_hist))
    hotspot_delta_c = float(np.max(final_t) - np.min(final_t))
    max_delta_v_seen = float(np.max(delta_mv_hist))

    return {
        "passed": trip_step is None,
        "trip_time_min": round(float(t_min[-1]), 1),
        "trip_reason": trip_reason,
        "trip_cell": trip_cell,
        "trip_cell_idx": trip_cell_idx,
        "outlier_label": outlier_label if include_outlier else "None (Matched Grade-A)",
        "outlier_idx": outlier_idx,
        "cell_names": cell_names,
        "n_series": int(n_series),
        "n_parallel": int(n_parallel),
        "profile_name": profile_name,
        "cooling_mode": cooling_mode,
        "ambient_temp_c": float(ambient_temp_c),
        "uvp_v": float(uvp_v),
        "ovp_v": float(ovp_v),
        "otp_c": float(otp_c),
        "max_delta_mv_gate": float(max_delta_mv),
        "healthy_cap_mah": round(h_cap_mah, 1),
        "healthy_dcir_mohm": round(h_dcir_mohm, 2),
        "outlier_cap_mah": round(o_cap_mah, 1),
        "outlier_dcir_mohm": round(o_dcir_mohm, 2),
        "thermal_mass_j_k": round(thermal_mass_j_k, 1),
        "ha_w_k": round(ha_w_k, 3),
        "t_min": t_min,
        "v_hist": v_hist,
        "t_hist": t_hist,
        "soc_hist": soc_hist,
        "q_gen_hist": q_gen_hist,
        "v_sag_mv_hist": v_sag_mv_hist,
        "pack_v_hist": pack_v_hist,
        "i_pack_hist": i_pack_hist,
        "delta_mv_hist": delta_mv_hist,
        "final_v": final_v,
        "final_t": final_t,
        "usable_wh": round(usable_wh, 1),
        "nominal_wh": round(nominal_pack_wh, 1),
        "usable_pct": round(usable_pct, 1),
        "peak_temp_c": round(peak_t, 1),
        "hotspot_delta_c": round(hotspot_delta_c, 1),
        "max_delta_mv": round(max_delta_v_seen, 1),
    }


def build_pack_canvas_html(sim_res: dict) -> tuple[str, int]:
    """
    Builds a self-contained, 60fps HTML5 <canvas> electro-thermal pack physics
    animation inspired by myPhysicsLab (serpentine linked cells, animated
    busbar current pulses, live I^2R heat-flux vectors, voltage-sag indicators,
    and BMS contactor trip animation). Returns (html_string, recommended_height_px).
    """
    n_steps = len(sim_res["t_min"])
    max_keyframes = 240
    if n_steps > max_keyframes:
        idx_arr = np.unique(np.linspace(0, n_steps - 1, max_keyframes, dtype=int))
        if idx_arr[-1] != n_steps - 1:
            idx_arr = np.append(idx_arr, n_steps - 1)
    else:
        idx_arr = np.arange(n_steps, dtype=int)

    n_series = int(sim_res["n_series"])
    two_rows = n_series > 8
    canvas_logical_h = 435 if two_rows else 310
    iframe_height = 565 if two_rows else 440

    payload = {
        "nSeries": n_series,
        "nParallel": int(sim_res["n_parallel"]),
        "twoRows": two_rows,
        "canvasH": canvas_logical_h,
        "passed": bool(sim_res["passed"]),
        "tripReason": str(sim_res["trip_reason"]),
        "tripCell": sim_res["trip_cell"],
        "tripCellIdx": sim_res["trip_cell_idx"],
        "outlierIdx": sim_res["outlier_idx"],
        "cellNames": sim_res["cell_names"],
        "ambientC": float(sim_res["ambient_temp_c"]),
        "otpC": float(sim_res["otp_c"]),
        "uvpV": float(sim_res["uvp_v"]),
        "ovpV": float(sim_res["ovp_v"]),
        "maxDeltaGate": float(sim_res["max_delta_mv_gate"]),
        "maxQGen": max(0.5, float(np.max(sim_res["q_gen_hist"]))),
        "maxSagMv": max(20.0, float(np.max(sim_res["v_sag_mv_hist"]))),
        "maxAbsI": max(1.0, float(np.max(np.abs(sim_res["i_pack_hist"])))),
        "tMin": [round(float(x), 2) for x in sim_res["t_min"][idx_arr]],
        "packV": [round(float(x), 2) for x in sim_res["pack_v_hist"][idx_arr]],
        "iPack": [round(float(x), 2) for x in sim_res["i_pack_hist"][idx_arr]],
        "deltaMv": [round(float(x), 1) for x in sim_res["delta_mv_hist"][idx_arr]],
        "v": np.round(sim_res["v_hist"][idx_arr], 3).tolist(),
        "t": np.round(sim_res["t_hist"][idx_arr], 1).tolist(),
        "soc": np.round(sim_res["soc_hist"][idx_arr], 3).tolist(),
        "qGen": np.round(sim_res["q_gen_hist"][idx_arr], 2).tolist(),
        "vSag": np.round(sim_res["v_sag_mv_hist"][idx_arr], 1).tolist(),
    }
    payload_json = json.dumps(payload).replace("<", "\\u003c")

    template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { background: transparent; color: #E2E8F0; overflow: hidden; }
  .shell {
    background: #0B1120;
    border: 1px solid #263248;
    border-radius: 12px;
    padding: 12px 14px 10px 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 10px;
  }
  .btn-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  button, select {
    background: #162033;
    color: #F1F5F9;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 5px 11px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }
  button:hover, select:hover { background: #1E293B; border-color: #60A5FA; }
  button.primary { background: #2563EB; border-color: #3B82F6; color: #FFFFFF; }
  button.primary:hover { background: #1D4ED8; }
  .toggle-lbl {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: #CBD5E1;
    background: #162033;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 4px 9px;
    cursor: pointer;
    user-select: none;
  }
  .hud-strip {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 12px;
  }
  .pill {
    background: #111A2E;
    border: 1px solid #2A3852;
    border-radius: 999px;
    padding: 3px 10px;
    color: #CBD5E1;
    white-space: nowrap;
  }
  .pill strong { color: #FFFFFF; }
  .pill.ok { border-color: #059669; color: #6EE7B7; background: rgba(6, 95, 70, 0.25); }
  .pill.trip { border-color: #DC2626; color: #FCA5A5; background: rgba(153, 27, 27, 0.35); }
  .pill.surge { border-color: #F59E0B; color: #FCD34D; background: rgba(180, 83, 9, 0.28); }
  .canvas-wrap {
    width: 100%;
    position: relative;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid #1E293B;
    background: #070C18;
  }
  canvas { display: block; width: 100%; height: auto; }
  .scrub-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 8px;
    font-size: 12px;
    color: #94A3B8;
  }
  input[type="range"] {
    flex: 1;
    accent-color: #3B82F6;
    cursor: pointer;
  }
  .legend-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 6px;
    font-size: 11.5px;
    color: #94A3B8;
  }
  .legend-items { display: flex; gap: 14px; flex-wrap: wrap; }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
<div class="shell">
  <div class="toolbar">
    <div class="btn-group">
      <button id="playBtn" class="primary">⏸ Pause</button>
      <button id="resetBtn">⏮ Reset</button>
      <button id="stepBtn">⏭ Step</button>
      <select id="speedSel" title="Playback Speed">
        <option value="0.22">1x Slow</option>
        <option value="0.55" selected>4x Live</option>
        <option value="1.35">10x Fast</option>
      </select>
      <label class="toggle-lbl">
        <input type="checkbox" id="vecToggle" checked />
        Physics Vectors (I²R Heat &amp; Sag)
      </label>
    </div>
    <div class="hud-strip">
      <span class="pill" id="hudMode">Load: <strong>0.0 A</strong></span>
      <span class="pill" id="hudPackV">Pack: <strong>0.0 V</strong></span>
      <span class="pill" id="hudDelta">ΔV: <strong>0 mV</strong></span>
      <span class="pill ok" id="hudStatus">BMS: ACTIVE</span>
    </div>
  </div>

  <div class="canvas-wrap">
    <canvas id="packCanvas"></canvas>
  </div>

  <div class="scrub-row">
    <span id="timeNow">0.0 min</span>
    <input type="range" id="scrubber" min="0" max="100" value="0" step="1" />
    <span id="timeEnd">0.0 min</span>
  </div>

  <div class="legend-row">
    <div class="legend-items">
      <span><span class="dot" style="background:#10B981;"></span>Cool Cell</span>
      <span><span class="dot" style="background:#F59E0B;"></span>Warming</span>
      <span><span class="dot" style="background:#EF4444;"></span>Thermal Hot-Spot / I²R Heat Vector</span>
      <span><span class="dot" style="background:#38BDF8;"></span>Busbar Current Flow</span>
    </div>
    <span>Client-side 60fps Electro-Thermal Physics Engine</span>
  </div>
</div>

<script>
const SIM = __SIM_DATA__;
const LOGICAL_W = 1080;
const LOGICAL_H = SIM.canvasH;
const canvas = document.getElementById("packCanvas");
const ctx = canvas.getContext("2d");

const playBtn = document.getElementById("playBtn");
const resetBtn = document.getElementById("resetBtn");
const stepBtn = document.getElementById("stepBtn");
const speedSel = document.getElementById("speedSel");
const vecToggle = document.getElementById("vecToggle");
const scrubber = document.getElementById("scrubber");
const timeNowEl = document.getElementById("timeNow");
const timeEndEl = document.getElementById("timeEnd");
const hudMode = document.getElementById("hudMode");
const hudPackV = document.getElementById("hudPackV");
const hudDelta = document.getElementById("hudDelta");
const hudStatus = document.getElementById("hudStatus");

const nFrames = SIM.tMin.length;
const maxFrame = Math.max(0, nFrames - 1);
scrubber.max = String(maxFrame);
timeEndEl.textContent = SIM.tMin[maxFrame].toFixed(1) + " min";

function setupHiDPI() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = LOGICAL_W * dpr;
  canvas.height = LOGICAL_H * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
setupHiDPI();

let isPlaying = true;
let frameFloat = 0;
let flowPhase = 0;
let pulsePhase = 0;
let holdAtEndFrames = 0;

playBtn.addEventListener("click", () => {
  if (frameFloat >= maxFrame && !isPlaying) frameFloat = 0;
  isPlaying = !isPlaying;
  playBtn.textContent = isPlaying ? "⏸ Pause" : "▶ Play";
});

resetBtn.addEventListener("click", () => {
  frameFloat = 0;
  holdAtEndFrames = 0;
  isPlaying = true;
  playBtn.textContent = "⏸ Pause";
});

stepBtn.addEventListener("click", () => {
  isPlaying = false;
  playBtn.textContent = "▶ Play";
  frameFloat = Math.min(maxFrame, Math.floor(frameFloat) + 1);
});

scrubber.addEventListener("input", () => {
  isPlaying = false;
  playBtn.textContent = "▶ Play";
  frameFloat = parseFloat(scrubber.value);
});

function lerp(a, b, f) { return a + (b - a) * f; }

function tempToColor(tempC) {
  const span = Math.max(8, SIM.otpC - SIM.ambientC);
  const ratio = Math.max(0, Math.min(1, (tempC - SIM.ambientC) / span));
  let r, g, b;
  if (ratio < 0.5) {
    const k = ratio * 2;
    r = Math.round(lerp(16, 245, k));
    g = Math.round(lerp(185, 158, k));
    b = Math.round(lerp(129, 11, k));
  } else {
    const k = (ratio - 0.5) * 2;
    r = Math.round(lerp(245, 239, k));
    g = Math.round(lerp(158, 45, k));
    b = Math.round(lerp(11, 55, k));
  }
  return { r, g, b, ratio, css: `rgb(${r},${g},${b})` };
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function drawArrow(x1, y1, x2, y2, color, width) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 3) return;
  const angle = Math.atan2(dy, dx);
  const head = Math.min(7, len * 0.45);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(angle - 0.5), y2 - head * Math.sin(angle - 0.5));
  ctx.lineTo(x2 - head * Math.cos(angle + 0.5), y2 - head * Math.sin(angle + 0.5));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function computeLayout() {
  const bmsBox = { x: 22, y: 46, w: 148, h: LOGICAL_H - 96 };
  const modBox = { x: 204, y: 34, w: LOGICAL_W - 226, h: LOGICAL_H - 72 };
  const n = SIM.nSeries;
  const cols = SIM.twoRows ? Math.ceil(n / 2) : n;
  const padX = 24;
  const gapX = cols >= 10 ? 10 : 14;
  const cellW = Math.min(92, (modBox.w - padX * 2 - gapX * (cols - 1)) / cols);
  const totalRowW = cols * cellW + (cols - 1) * gapX;
  const startX = modBox.x + (modBox.w - totalRowW) / 2;

  const cellH = SIM.twoRows ? 112 : 138;
  const row0Y = SIM.twoRows ? (modBox.y + 42) : (modBox.y + (modBox.h - cellH) / 2);
  const row1Y = modBox.y + modBox.h - cellH - 36;

  const cells = [];
  for (let i = 0; i < n; i++) {
    let row = 0;
    let col = i;
    if (SIM.twoRows && i >= cols) {
      row = 1;
      // Serpentine U-path: bottom row runs right-to-left so B- and B+ both exit at left toward BMS
      col = (cols - 1) - (i - cols);
    }
    const x = startX + col * (cellW + gapX);
    const y = row === 0 ? row0Y : row1Y;
    cells.push({
      idx: i, row, col, x, y, w: cellW, h: cellH,
      cx: x + cellW / 2,
      cy: y + cellH / 2,
      topY: y,
      botY: y + cellH,
    });
  }
  return { bmsBox, modBox, cells };
}

const LAYOUT = computeLayout();

function buildBusbarPath() {
  const { bmsBox, cells } = LAYOUT;
  const pts = [];
  const bmsRight = bmsBox.x + bmsBox.w;
  const first = cells[0];
  const last = cells[cells.length - 1];

  // B- exit from BMS top-right to Cell 0
  pts.push({ x: bmsRight, y: first.cy });
  for (let i = 0; i < cells.length; i++) {
    pts.push({ x: cells[i].cx, y: cells[i].cy });
  }
  if (SIM.twoRows) {
    // Serpentine U-path returns directly from bottom-left cell to BMS bottom-right
    pts.push({ x: bmsRight, y: last.cy });
  } else {
    // 1-row return busbar along bottom rail back to BMS
    const railY = first.botY + 34;
    pts.push({ x: last.cx + last.w * 0.45, y: last.cy });
    pts.push({ x: last.cx + last.w * 0.45, y: railY });
    pts.push({ x: bmsRight + 16, y: railY });
    pts.push({ x: bmsRight + 16, y: bmsBox.y + bmsBox.h - 32 });
    pts.push({ x: bmsRight, y: bmsBox.y + bmsBox.h - 32 });
  }
  return pts;
}

const BUSBAR_PTS = buildBusbarPath();

function drawGrid() {
  ctx.fillStyle = "#070C18";
  ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);
  ctx.strokeStyle = "rgba(51, 65, 85, 0.22)";
  ctx.lineWidth = 1;
  for (let x = 0; x <= LOGICAL_W; x += 36) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, LOGICAL_H); ctx.stroke();
  }
  for (let y = 0; y <= LOGICAL_H; y += 36) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(LOGICAL_W, y); ctx.stroke();
  }
}

function drawBusbarsAndFlow(iPack, tripped) {
  const pts = BUSBAR_PTS;
  ctx.save();
  // Copper busbar backbone
  ctx.strokeStyle = tripped ? "#475569" : "#92400E";
  ctx.lineWidth = 8;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
  ctx.stroke();

  ctx.strokeStyle = tripped ? "#64748B" : "#D97706";
  ctx.lineWidth = 3.5;
  ctx.stroke();

  // Animated current pulses along busbar segments
  if (!tripped && Math.abs(iPack) > 0.05) {
    const isCharge = iPack < 0;
    const isSurge = iPack > SIM.maxAbsI * 0.72;
    const pulseColor = isCharge ? "#34D399" : (isSurge ? "#FBBF24" : "#38BDF8");
    const segLengths = [];
    let totalLen = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const len = Math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y);
      segLengths.push(len);
      totalLen += len;
    }

    const spacing = 42;
    const dir = isCharge ? -1 : 1;
    const offset = ((flowPhase * dir) % spacing + spacing) % spacing;

    ctx.fillStyle = pulseColor;
    ctx.shadowColor = pulseColor;
    ctx.shadowBlur = isSurge ? 12 : 7;

    for (let d = offset; d < totalLen; d += spacing) {
      let acc = 0;
      for (let s = 0; s < segLengths.length; s++) {
        if (d <= acc + segLengths[s]) {
          const frac = (d - acc) / Math.max(1, segLengths[s]);
          const px = lerp(pts[s].x, pts[s + 1].x, frac);
          const py = lerp(pts[s].y, pts[s + 1].y, frac);
          ctx.beginPath();
          ctx.arc(px, py, isSurge ? 4.4 : 3.4, 0, Math.PI * 2);
          ctx.fill();
          break;
        }
        acc += segLengths[s];
      }
    }
  }
  ctx.restore();
}

function drawBMSUnit(packV, iPack, deltaMv, tripped) {
  const { x, y, w, h } = LAYOUT.bmsBox;
  ctx.save();
  roundRect(x, y, w, h, 10);
  ctx.fillStyle = "#0F172A";
  ctx.fill();
  ctx.lineWidth = 2;
  ctx.strokeStyle = tripped ? "#EF4444" : "#3B82F6";
  ctx.stroke();

  // Header strip
  roundRect(x + 1, y + 1, w - 2, 34, 9);
  ctx.fillStyle = tripped ? "rgba(220,38,38,0.28)" : "rgba(37,99,235,0.22)";
  ctx.fill();

  ctx.fillStyle = "#F8FAFC";
  ctx.font = "700 12.5px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("IONTRACE BMS", x + w / 2, y + 22);

  // Contactor breaker graphic
  const cy = y + 76;
  const lx = x + 28;
  const rx = x + w - 28;
  ctx.fillStyle = "#94A3B8";
  ctx.font = "600 10.5px sans-serif";
  ctx.fillText("MAIN CONTACTOR", x + w / 2, cy - 20);

  ctx.strokeStyle = "#64748B";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(lx, cy); ctx.lineTo(lx + 24, cy);
  ctx.moveTo(rx - 24, cy); ctx.lineTo(rx, cy);
  ctx.stroke();

  // Switch blade (closed emerald vs. open crimson)
  ctx.strokeStyle = tripped ? "#EF4444" : "#10B981";
  ctx.lineWidth = 3.5;
  ctx.beginPath();
  ctx.moveTo(lx + 24, cy);
  if (tripped) {
    ctx.lineTo(rx - 28, cy - 17);
  } else {
    ctx.lineTo(rx - 24, cy);
  }
  ctx.stroke();

  ctx.fillStyle = tripped ? "#EF4444" : "#10B981";
  ctx.beginPath(); ctx.arc(lx + 24, cy, 4, 0, Math.PI * 2); ctx.fill();
  ctx.beginPath(); ctx.arc(rx - 24, cy, 4, 0, Math.PI * 2); ctx.fill();

  ctx.font = "700 11px sans-serif";
  ctx.fillText(tripped ? "OPEN (TRIPPED)" : "CLOSED (ACTIVE)", x + w / 2, cy + 20);

  // Live telemetry rows inside BMS box
  const statsY = y + 122;
  const rows = [
    ["PACK VOLT", packV.toFixed(1) + " V"],
    ["PACK CURR", (iPack >= 0 ? "-" : "+") + Math.abs(iPack).toFixed(1) + " A"],
    ["CELL ΔV", deltaMv.toFixed(0) + " mV"],
    ["CONFIG", SIM.nSeries + "S" + SIM.nParallel + "P"],
  ];
  rows.forEach((row, idx) => {
    const ry = statsY + idx * 38;
    if (ry + 28 < y + h - 8) {
      ctx.fillStyle = "#64748B";
      ctx.font = "600 10px sans-serif";
      ctx.fillText(row[0], x + w / 2, ry);
      ctx.fillStyle = (idx === 2 && deltaMv >= SIM.maxDeltaGate * 0.85) ? "#F87171" : "#F8FAFC";
      ctx.font = "700 14px sans-serif";
      ctx.fillText(row[1], x + w / 2, ry + 16);
    }
  });
  ctx.restore();
}

function renderFrame(ff) {
  const i0 = Math.min(maxFrame, Math.max(0, Math.floor(ff)));
  const i1 = Math.min(maxFrame, i0 + 1);
  const frac = ff - i0;

  const tMin = lerp(SIM.tMin[i0], SIM.tMin[i1], frac);
  const packV = lerp(SIM.packV[i0], SIM.packV[i1], frac);
  const iPack = lerp(SIM.iPack[i0], SIM.iPack[i1], frac);
  const deltaMv = lerp(SIM.deltaMv[i0], SIM.deltaMv[i1], frac);
  const atEnd = ff >= maxFrame - 0.01;
  const tripped = !SIM.passed && atEnd;

  // Update HUD pills
  timeNowEl.textContent = tMin.toFixed(1) + " min";
  scrubber.value = String(Math.round(ff));

  let modeTxt = "Discharge";
  hudMode.className = "pill";
  if (tripped) {
    modeTxt = "CUTOFF";
    hudMode.className = "pill trip";
  } else if (iPack < -0.1) {
    modeTxt = "Charge";
    hudMode.className = "pill ok";
  } else if (iPack > SIM.maxAbsI * 0.72) {
    modeTxt = "Hill Surge";
    hudMode.className = "pill surge";
  }
  hudMode.innerHTML = `${modeTxt}: <strong>${tripped ? "0.0" : Math.abs(iPack).toFixed(1)} A</strong>`;
  hudPackV.innerHTML = `Pack: <strong>${packV.toFixed(1)} V</strong>`;
  hudDelta.innerHTML = `ΔV: <strong>${deltaMv.toFixed(0)} mV</strong>`;
  if (tripped) {
    hudStatus.className = "pill trip";
    hudStatus.textContent = "BMS: TRIPPED";
  } else if (atEnd && SIM.passed) {
    hudStatus.className = "pill ok";
    hudStatus.textContent = "BMS: PASS";
  } else {
    hudStatus.className = "pill ok";
    hudStatus.textContent = "BMS: ACTIVE";
  }

  drawGrid();

  // Module enclosure
  const m = LAYOUT.modBox;
  ctx.save();
  roundRect(m.x, m.y, m.w, m.h, 12);
  ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
  ctx.fill();
  ctx.strokeStyle = "#263248";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.fillStyle = "#94A3B8";
  ctx.font = "600 11.5px sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(`VIRTUAL BATTERY MODULE (${SIM.nSeries}S${SIM.nParallel}P SERPENTINE STRING)`, m.x + 14, m.y + 20);
  ctx.textAlign = "right";
  ctx.fillText(`AMBIENT: ${SIM.ambientC.toFixed(0)}°C  |  OTP GATE: ${SIM.otpC.toFixed(0)}°C`, m.x + m.w - 14, m.y + 20);
  ctx.restore();

  drawBusbarsAndFlow(iPack, tripped);
  drawBMSUnit(packV, iPack, deltaMv, tripped);

  const showVectors = vecToggle.checked;
  const cells = LAYOUT.cells;

  for (let c = 0; c < cells.length; c++) {
    const box = cells[c];
    const vVal = lerp(SIM.v[i0][c], SIM.v[i1][c], frac);
    const tVal = lerp(SIM.t[i0][c], SIM.t[i1][c], frac);
    const socVal = lerp(SIM.soc[i0][c], SIM.soc[i1][c], frac);
    const qGenVal = lerp(SIM.qGen[i0][c], SIM.qGen[i1][c], frac);
    const vSagVal = lerp(SIM.vSag[i0][c], SIM.vSag[i1][c], frac);

    const isOutlier = SIM.outlierIdx !== null && c === SIM.outlierIdx;
    const isTripCell = tripped && SIM.tripCellIdx === c;
    const tCol = tempToColor(tVal);

    // Thermal halo glow on hot cells
    if (tCol.ratio > 0.35 || isTripCell) {
      ctx.save();
      const glowRadius = box.w * (isTripCell ? (0.95 + 0.15 * Math.sin(pulsePhase * 6)) : 0.78);
      const grad = ctx.createRadialGradient(box.cx, box.cy, 6, box.cx, box.cy, glowRadius);
      const alpha = isTripCell ? 0.55 : (tCol.ratio * 0.42);
      grad.addColorStop(0, `rgba(239, 68, 68, ${alpha})`);
      grad.addColorStop(1, "rgba(239, 68, 68, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(box.cx, box.cy, glowRadius, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Metallic cell terminal nub on top
    ctx.fillStyle = "#94A3B8";
    roundRect(box.cx - box.w * 0.2, box.y - 6, box.w * 0.4, 7, 2);
    ctx.fill();

    // Cell body
    ctx.save();
    roundRect(box.x, box.y, box.w, box.h, 8);
    ctx.fillStyle = "#111827";
    ctx.fill();

    // Thermal tint fill inside casing
    roundRect(box.x + 2, box.y + 2, box.w - 4, box.h - 4, 6);
    ctx.fillStyle = `rgba(${tCol.r}, ${tCol.g}, ${tCol.b}, ${0.22 + tCol.ratio * 0.42})`;
    ctx.fill();

    // Left-edge vertical SOC bar
    const socBarH = Math.max(4, (box.h - 14) * Math.max(0, Math.min(1, socVal)));
    ctx.fillStyle = "rgba(15, 23, 42, 0.75)";
    ctx.fillRect(box.x + 5, box.y + 7, 4, box.h - 14);
    ctx.fillStyle = "#38BDF8";
    ctx.fillRect(box.x + 5, box.y + box.h - 7 - socBarH, 4, socBarH);

    // Cell border
    roundRect(box.x, box.y, box.w, box.h, 8);
    if (isTripCell) {
      ctx.strokeStyle = "#FF3B3B";
      ctx.lineWidth = 3.2;
    } else if (isOutlier) {
      ctx.strokeStyle = "#F87171";
      ctx.lineWidth = 2.4;
      ctx.setLineDash([5, 3]);
    } else {
      ctx.strokeStyle = tCol.css;
      ctx.lineWidth = 1.6;
    }
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    // Cell text telemetry
    const compact = box.w < 68;
    ctx.save();
    ctx.textAlign = "center";
    ctx.fillStyle = isOutlier ? "#FCA5A5" : "#CBD5E1";
    ctx.font = compact ? "700 10px sans-serif" : "700 11px sans-serif";
    ctx.fillText(`C${String(c + 1).padStart(2, "0")}`, box.cx + 2, box.y + 20);

    ctx.fillStyle = (vVal <= SIM.uvpV + 0.05 || vVal >= SIM.ovpV - 0.03) ? "#FCA5A5" : "#FFFFFF";
    ctx.font = compact ? "700 11.5px sans-serif" : "700 13.5px sans-serif";
    ctx.fillText(vVal.toFixed(2) + "V", box.cx + 2, box.cy + 4);

    ctx.fillStyle = tVal >= SIM.otpC - 4 ? "#FCA5A5" : "#E2E8F0";
    ctx.font = compact ? "600 10px sans-serif" : "600 11.5px sans-serif";
    ctx.fillText(tVal.toFixed(1) + "°C", box.cx + 2, box.cy + 24);

    if (isOutlier) {
      ctx.fillStyle = "#EF4444";
      ctx.font = "800 8.5px sans-serif";
      ctx.fillText("OUTLIER", box.cx + 2, box.botY - 9);
    }
    ctx.restore();

    // Physics Vectors: I^2R heat-flux arrows (red, top/bottom outward) + I*R voltage sag arrow (amber)
    if (showVectors && !tripped) {
      const heatNorm = Math.min(1, qGenVal / SIM.maxQGen);
      if (heatNorm > 0.06) {
        const vecLen = 10 + heatNorm * (SIM.twoRows ? 22 : 34);
        const dirY = box.row === 0 ? -1 : 1;
        const startY = box.row === 0 ? (box.y - 7) : (box.botY + 3);
        const vecColor = isOutlier ? "#FF4D4D" : "rgba(251, 146, 60, 0.85)";
        drawArrow(box.cx, startY, box.cx, startY + dirY * vecLen, vecColor, isOutlier ? 2.8 : 1.9);
      }

      const sagNorm = Math.min(1, vSagVal / SIM.maxSagMv);
      if (sagNorm > 0.12) {
        const sagLen = 8 + sagNorm * 18;
        const sagY = box.row === 0 ? (box.botY + 3) : (box.y - 7);
        const sagDir = box.row === 0 ? 1 : -1;
        drawArrow(box.cx, sagY, box.cx, sagY + sagDir * sagLen, "#38BDF8", isOutlier ? 2.4 : 1.5);
      }
    }
  }

  // Bottom status banner inside canvas on trip or clean completion
  if (atEnd) {
    ctx.save();
    const bannerH = 30;
    const bannerY = LOGICAL_H - bannerH - 6;
    roundRect(204, bannerY, LOGICAL_W - 226, bannerH, 7);
    if (tripped) {
      ctx.fillStyle = "rgba(185, 28, 28, 0.92)";
      ctx.fill();
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "700 12.5px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`🛑 BMS CONTACTOR OPENED @ ${tMin.toFixed(1)} min — ${SIM.tripCell}: ${SIM.tripReason}`, 204 + (LOGICAL_W - 226) / 2, bannerY + 19);
    } else {
      ctx.fillStyle = "rgba(6, 95, 70, 0.90)";
      ctx.fill();
      ctx.fillStyle = "#ECFDF5";
      ctx.font = "700 12.5px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`✅ FULL STRESS PROFILE COMPLETED (${tMin.toFixed(1)} min) — ZERO BMS CUTOFFS`, 204 + (LOGICAL_W - 226) / 2, bannerY + 19);
    }
    ctx.restore();
  }
}

function tick() {
  const speed = parseFloat(speedSel.value);
  pulsePhase += 0.04;

  const curIdx = Math.min(maxFrame, Math.floor(frameFloat));
  const curI = SIM.iPack[curIdx] || 0;
  const speedScale = 0.7 + (Math.abs(curI) / SIM.maxAbsI) * 2.8;
  flowPhase += speedScale;

  if (isPlaying && maxFrame > 0) {
    if (frameFloat < maxFrame) {
      frameFloat = Math.min(maxFrame, frameFloat + speed);
    } else {
      holdAtEndFrames += 1;
      // Pause ~2.5s on the BMS trip/pass result so the viewer reads it, then loop smoothly
      if (holdAtEndFrames > 150) {
        frameFloat = 0;
        holdAtEndFrames = 0;
      }
    }
  }

  renderFrame(frameFloat);
  requestAnimationFrame(tick);
}

requestAnimationFrame(tick);
</script>
</body>
</html>"""

    return template.replace("__SIM_DATA__", payload_json), iframe_height
