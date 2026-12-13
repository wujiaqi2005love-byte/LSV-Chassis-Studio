"""ISO 2631-1:1997 frequency-weighted whole-body vibration, attitude, and impact metrics.

Implements exact continuous-time s-domain transfer functions from ISO 2631-1 Clause 6 & Annex A:
  - W_k : vertical seat/floor vibration weighting (0.5 - 80 Hz)
  - W_d : horizontal x/y vibration weighting (0.5 - 80 Hz)
  - W_e : rotational pitch/roll vibration weighting (0.5 - 80 Hz)
and provides both:
  1. Frequency-domain gain |W(f)| for exact L1 spectral PSD integration
  2. Time-domain causal digital IIR filtering (via bilinear transform to second-order sections)
     for L2 transient/random time histories, yielding a_w,RMS, 4th-power VDV, and Crest Factor.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.signal import bilinear_zpk, sosfilt, tf2zpk, zpk2sos


@dataclass
class VibrationComfortMetrics:
    rms_acc_cg_mps2: float              # Metric 1a: unweighted sprung CG vertical RMS accel [m/s^2]
    rms_acc_worst_seat_mps2: float      # Metric 1b: unweighted worst-row passenger vertical RMS accel [m/s^2]
    iso2631_wk_cg_rms_mps2: float       # Metric 2a: ISO 2631-1 W_k weighted CG RMS accel [m/s^2]
    iso2631_wk_seat_rms_mps2: float     # Metric 2b: ISO 2631-1 W_k weighted worst-seat RMS accel [m/s^2]
    iso2631_vdv_seat_mps175: float      # Metric 2c: 4th-power Vibration Dose Value at worst seat [m/s^1.75]
    crest_factor_seat: float            # Metric 2d: peak(|a_w|) / a_w,RMS [-]
    combined_comfort_index_mps2: float  # Metric 2e: multi-axis (vertical + pitch/roll W_e) total value [m/s^2]
    rms_pitch_deg: float                # Metric 3a: random-road RMS pitch angle [deg]
    rms_roll_deg: float                 # Metric 3b: random-road RMS roll angle [deg]


@dataclass
class ImpactMetrics:
    peak_body_acc_mps2: float           # Metric 11a: peak absolute vertical CG acceleration on obstacle [m/s^2]
    peak_seat_acc_mps2: float           # Metric 11b: peak absolute vertical worst-seat acceleration [m/s^2]
    obstacle_vdv_seat_mps175: float     # Metric 11c: shock VDV over discrete obstacle pass [m/s^1.75]
    max_bumpstop_penetration_mm: float  # Metric 11d: max excursion beyond clear jounce_travel [mm]
    peak_susp_force_ratio: float        # Metric 11e: max(|F_susp_dyn| + F_z0) / F_z0 shock transmission ratio [-]


def _analog_iso2631_coeffs(kind: str = "Wk") -> tuple[np.ndarray, np.ndarray]:
    """Return analog Laplace polynomial coefficients (num, den) for ISO 2631-1 W_k, W_d, or W_e."""
    w1, q1 = 2.0 * math.pi * 0.4, 1.0 / math.sqrt(2.0)
    w2, q2 = 2.0 * math.pi * 100.0, 1.0 / math.sqrt(2.0)

    # Band-limiting high-pass H_h(s) and low-pass H_l(s)
    num_h = np.array([1.0, 0.0, 0.0])
    den_h = np.array([1.0, w1 / q1, w1 ** 2])
    num_l = np.array([w2 ** 2])
    den_l = np.array([1.0, w2 / q2, w2 ** 2])

    key = kind.lower()
    if key == "wk":
        w3, w4, q4 = 2.0 * math.pi * 12.5, 2.0 * math.pi * 12.5, 0.63
        w5, q5, w6, q6 = 2.0 * math.pi * 2.37, 0.91, 2.0 * math.pi * 3.35, 0.91
        # H_t(s) = (s/w3 + 1) / ((s/w4)^2 + s/(q4*w4) + 1) = (w4^2 / w3) * (s + w3) / (s^2 + (w4/q4)*s + w4^2)
        num_t = (w4 ** 2 / w3) * np.array([1.0, w3])
        den_t = np.array([1.0, w4 / q4, w4 ** 2])
        # H_s(s) = ((s/w5)^2 + s/(q5*w5) + 1) / ((s/w6)^2 + s/(q6*w6) + 1) * (w5/w6)^2
        #        = (s^2 + (w5/q5)*s + w5^2) / (s^2 + (w6/q6)*s + w6^2)
        num_s = np.array([1.0, w5 / q5, w5 ** 2])
        den_s = np.array([1.0, w6 / q6, w6 ** 2])
    elif key == "wd":
        w3, w4, q4 = 2.0 * math.pi * 2.0, 2.0 * math.pi * 2.0, 0.63
        num_t = (w4 ** 2 / w3) * np.array([1.0, w3])
        den_t = np.array([1.0, w4 / q4, w4 ** 2])
        num_s = np.array([1.0])
        den_s = np.array([1.0])
    elif key == "we":
        w3, w4, q4 = 2.0 * math.pi * 1.0, 2.0 * math.pi * 1.0, 0.63
        num_t = (w4 ** 2 / w3) * np.array([1.0, w3])
        den_t = np.array([1.0, w4 / q4, w4 ** 2])
        num_s = np.array([1.0])
        den_s = np.array([1.0])
    else:
        raise ValueError(f"Unknown ISO 2631-1 weighting '{kind}'; expected 'Wk', 'Wd', or 'We'.")

    num = np.polymul(np.polymul(num_h, num_l), np.polymul(num_t, num_s))
    den = np.polymul(np.polymul(den_h, den_l), np.polymul(den_t, den_s))
    return num, den


def iso2631_weighting_gain(freqs_hz: np.ndarray, kind: str = "Wk") -> np.ndarray:
    """Exact magnitude |W(i*2*pi*f)| of ISO 2631-1 weighting filter at frequencies freqs_hz [Hz]."""
    f = np.asarray(freqs_hz, dtype=float)
    s = 1j * 2.0 * np.pi * f
    num, den = _analog_iso2631_coeffs(kind)
    h = np.polyval(num, s) / np.polyval(den, s)
    return np.abs(h)


def apply_iso2631_filter(signal: np.ndarray, dt: float, kind: str = "Wk") -> np.ndarray:
    """Apply causal digital ISO 2631-1 IIR filter (bilinear transform SOS) to uniformly sampled signal(t)."""
    sig = np.asarray(signal, dtype=float)
    fs = 1.0 / float(dt)
    if fs < 220.0:
        # Low-pass pole is at 100 Hz; when fs <= 220 Hz, use exact zero-phase FFT spectral weighting
        freqs = np.fft.rfftfreq(len(sig), d=dt)
        gain = iso2631_weighting_gain(freqs, kind=kind)
        spec = np.fft.rfft(sig)
        return np.fft.irfft(spec * gain, n=len(sig))

    num, den = _analog_iso2631_coeffs(kind)
    z, p, k = tf2zpk(num, den)
    zd, pd, kd = bilinear_zpk(z, p, k, fs=fs)
    sos = zpk2sos(zd, pd, kd)
    return sosfilt(sos, sig)


def compute_vdv(weighted_acc: np.ndarray, dt: float) -> float:
    """Fourth-power Vibration Dose Value VDV = (integral_0^T a_w^4(t) dt)^(1/4) [m/s^1.75]."""
    aw = np.asarray(weighted_acc, dtype=float)
    return float(np.power(np.sum(aw ** 4) * float(dt), 0.25))


def evaluate_random_road_vibration(
    t: np.ndarray,
    a_cg: np.ndarray,
    pitch_deg: np.ndarray,
    roll_deg: np.ndarray,
    pitch_acc_radps2: np.ndarray,
    roll_acc_radps2: np.ndarray,
    seat_offset_x_m: float,
    seat_offset_y_m: float,
    warmup_s: float = 1.0,
) -> VibrationComfortMetrics:
    """Compute Metrics 1, 2, and 3 (random-road component) at both CG and worst passenger seat."""
    dt = float(t[1] - t[0])
    mask = t >= warmup_s if t[-1] > warmup_s + 0.5 else np.ones_like(t, dtype=bool)

    # ISO 8855 kinematics: z_seat = z_s - x_seat * theta + y_seat * phi
    a_seat_full = a_cg - seat_offset_x_m * pitch_acc_radps2 + seat_offset_y_m * roll_acc_radps2

    aw_cg_full = apply_iso2631_filter(a_cg, dt, kind="Wk")
    aw_seat_full = apply_iso2631_filter(a_seat_full, dt, kind="Wk")
    rw_pitch = apply_iso2631_filter(pitch_acc_radps2, dt, kind="We")[mask]
    rw_roll = apply_iso2631_filter(roll_acc_radps2, dt, kind="We")[mask]

    acg = a_cg[mask]
    aseat = a_seat_full[mask]
    aw_cg = aw_cg_full[mask]
    aw_seat = aw_seat_full[mask]

    rms_cg = float(np.sqrt(np.mean(acg ** 2)))
    rms_seat = float(np.sqrt(np.mean(aseat ** 2)))
    wk_cg = float(np.sqrt(np.mean(aw_cg ** 2)))
    wk_seat = float(np.sqrt(np.mean(aw_seat ** 2)))
    vdv_seat = compute_vdv(aw_seat, dt)
    cf_seat = float(np.max(np.abs(aw_seat)) / max(wk_seat, 1e-8))

    # ISO 2631-1 Clause 8.2.2.1 rotational multiplying factors: k_pitch = 0.40 m/rad, k_roll = 0.63 m/rad
    rms_we_pitch = float(np.sqrt(np.mean(rw_pitch ** 2)))
    rms_we_roll = float(np.sqrt(np.mean(rw_roll ** 2)))
    combined = math.sqrt(wk_seat ** 2 + (0.40 * rms_we_pitch) ** 2 + (0.63 * rms_we_roll) ** 2)

    rms_p = float(np.sqrt(np.mean(pitch_deg[mask] ** 2)))
    rms_r = float(np.sqrt(np.mean(roll_deg[mask] ** 2)))
    return VibrationComfortMetrics(
        rms_acc_cg_mps2=rms_cg,
        rms_acc_worst_seat_mps2=rms_seat,
        iso2631_wk_cg_rms_mps2=wk_cg,
        iso2631_wk_seat_rms_mps2=wk_seat,
        iso2631_vdv_seat_mps175=vdv_seat,
        crest_factor_seat=cf_seat,
        combined_comfort_index_mps2=combined,
        rms_pitch_deg=rms_p,
        rms_roll_deg=rms_r,
    )


def evaluate_obstacle_impact(
    t: np.ndarray,
    a_cg: np.ndarray,
    pitch_acc_radps2: np.ndarray,
    roll_acc_radps2: np.ndarray,
    jounces_4corner: np.ndarray,         # shape (N_t, 4) [m]
    f_susp_dyn_4corner: np.ndarray,      # shape (N_t, 4) [N]
    fz_static_4corner: np.ndarray,       # shape (4,) [N]
    jounce_limits_4corner: np.ndarray,   # shape (4,) [m]
    seat_offset_x_m: float,
    seat_offset_y_m: float,
) -> ImpactMetrics:
    """Compute Metric 11 (discrete obstacle impact resistance & bump-stop severity)."""
    dt = float(t[1] - t[0])
    a_seat = a_cg - seat_offset_x_m * pitch_acc_radps2 + seat_offset_y_m * roll_acc_radps2
    aw_seat = apply_iso2631_filter(a_seat, dt, kind="Wk")

    pen = np.maximum(0.0, jounces_4corner - jounce_limits_4corner[None, :])
    max_pen_mm = 1000.0 * float(np.max(pen))

    f_ratio = (np.abs(f_susp_dyn_4corner) + fz_static_4corner[None, :]) / np.maximum(fz_static_4corner[None, :], 1.0)
    return ImpactMetrics(
        peak_body_acc_mps2=float(np.max(np.abs(a_cg))),
        peak_seat_acc_mps2=float(np.max(np.abs(a_seat))),
        obstacle_vdv_seat_mps175=compute_vdv(aw_seat, dt),
        max_bumpstop_penetration_mm=max_pen_mm,
        peak_susp_force_ratio=float(np.max(f_ratio)),
    )
