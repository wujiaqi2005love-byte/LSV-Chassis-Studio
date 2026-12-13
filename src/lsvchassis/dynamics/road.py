"""Road roughness (ISO 8608) and discrete LSV obstacle profiles.

Provides spatial z(s) and temporal z(t), dz/dt(t) evaluation, two-track correlated
profiles for roll excitation, and short-wavelength tire-contact enveloping.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

# ISO 8608:2016 geometric mean G_d(n_0) [m^3] at reference spatial frequency n_0 = 0.1 cycles/m
ISO_8608_GD_N0 = {
    "A": 16e-6,
    "B": 64e-6,
    "C": 256e-6,
    "D": 1024e-6,
    "E": 4096e-6,
    "F": 16384e-6,
    "G": 65536e-6,
    "H": 262144e-6,
}


@dataclass
class RoadProfile:
    """Tabulated 1D or 2-track spatial road profile z_L(s), z_R(s) with smooth cubic/linear lookup."""

    name: str
    s: np.ndarray              # longitudinal coordinate [m], uniform spacing
    z_left: np.ndarray         # left track elevation [m]
    z_right: np.ndarray        # right track elevation [m]

    @property
    def ds(self) -> float:
        return float(self.s[1] - self.s[0])

    def eval_spatial(self, s_query: float | np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (z_L, z_R, dz_L/ds, dz_R/ds) at spatial coordinate(s) s_query [m]."""
        sq = np.asarray(s_query, dtype=float)
        sq_clamped = np.clip(sq, self.s[0], self.s[-1])
        zl = np.interp(sq_clamped, self.s, self.z_left)
        zr = np.interp(sq_clamped, self.s, self.z_right)
        dzl_ds = np.gradient(self.z_left, self.ds)
        dzr_ds = np.gradient(self.z_right, self.ds)
        sl = np.interp(sq_clamped, self.s, dzl_ds)
        sr = np.interp(sq_clamped, self.s, dzr_ds)
        in_range = (sq >= self.s[0]) & (sq <= self.s[-1])
        return zl, zr, np.where(in_range, sl, 0.0), np.where(in_range, sr, 0.0)

    def eval_temporal(
        self,
        t: float | np.ndarray,
        speed_mps: float,
        x_offset: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate (z_L, z_R, dz_L/dt, dz_R/dt) for an axle at longitudinal offset x_offset [m].

        Front axle uses x_offset = 0, rear axle uses x_offset = -wheelbase (delayed by L/V).
        """
        s_query = np.asarray(t, dtype=float) * float(speed_mps) + float(x_offset)
        zl, zr, sl, sr = self.eval_spatial(s_query)
        return zl, zr, sl * speed_mps, sr * speed_mps

    def enveloped(self, contact_length: float) -> "RoadProfile":
        """Tandem-cam / moving-average effective contact filter for short-wavelength obstacles."""
        if contact_length <= 1.5 * self.ds:
            return self
        win = max(3, int(round(contact_length / self.ds)))
        if win % 2 == 0:
            win += 1
        kernel = np.hanning(win)
        kernel /= kernel.sum()
        zl = np.convolve(self.z_left, kernel, mode="same")
        zr = np.convolve(self.z_right, kernel, mode="same")
        return RoadProfile(name=f"{self.name}_env", s=self.s.copy(), z_left=zl, z_right=zr)


def iso8608_psd_spatial(n: np.ndarray, road_class: str = "C", waviness: float = 2.0) -> np.ndarray:
    """ISO 8608 one-sided spatial displacement PSD G_d(n) [m^3], n in cycles/m."""
    gd0 = ISO_8608_GD_N0[road_class.upper()]
    n0 = 0.1
    return gd0 * np.power(np.maximum(n, 1e-6) / n0, -waviness)


def iso8608_psd_temporal(f_hz: np.ndarray, speed_mps: float, road_class: str = "C", waviness: float = 2.0) -> np.ndarray:
    """Temporal road displacement PSD G_z(f) [m^2/Hz] at constant vehicle speed V [m/s].

    Conservation of variance: G_z(f) df = G_d(n) dn with f = V * n  =>  G_z(f) = G_d(f / V) / V.
    For waviness = 2: G_z(f) = G_d(n_0) * n_0^2 * V / f^2, so road velocity PSD (2*pi*f)^2 G_z(f) is white!
    """
    n = np.asarray(f_hz, dtype=float) / max(float(speed_mps), 1e-3)
    return iso8608_psd_spatial(n, road_class=road_class, waviness=waviness) / max(float(speed_mps), 1e-3)


def generate_iso8608_profile(
    length_m: float = 200.0,
    ds: float = 0.01,
    road_class: str = "C",
    track_width: float = 1.2,
    n_min: float = 0.011,
    n_max: float = 2.83,
    n_harmonics: int = 400,
    seed: int = 42,
    two_track_decorrelation: bool = True,
) -> RoadProfile:
    """Synthesize a zero-mean ISO 8608 spatial profile via harmonic superposition.

    Left-right spatial coherence follows an isotropic exponential decay model
    gamma(n) = exp(-rho * pi * n * T) with rho = 0.8 (Bogsjo 2008 / Cebon).
    """
    rng = np.random.default_rng(seed)
    s = np.arange(-10.0, length_m + ds, ds)  # negative lead-in so rear axle starts cleanly at t=0
    n_grid = np.geomspace(n_min, n_max, n_harmonics)
    dn = np.empty_like(n_grid)
    dn[1:-1] = 0.5 * (n_grid[2:] - n_grid[:-2])
    dn[0] = n_grid[1] - n_grid[0]
    dn[-1] = n_grid[-1] - n_grid[-2]

    gd = iso8608_psd_spatial(n_grid, road_class=road_class)
    amps = np.sqrt(2.0 * gd * dn)
    phi1 = rng.uniform(0.0, 2.0 * np.pi, size=n_harmonics)
    phi2 = rng.uniform(0.0, 2.0 * np.pi, size=n_harmonics)

    # Vectorized cosine sum
    arg = 2.0 * np.pi * np.outer(s, n_grid)
    z_left = np.cos(arg + phi1) @ amps

    if two_track_decorrelation:
        coh = np.exp(-0.8 * np.pi * n_grid * track_width)
        z_indep = np.cos(arg + phi2) @ amps
        z_right = np.cos(arg + phi1) @ (coh * amps) + np.cos(arg + phi2) @ (np.sqrt(np.maximum(0.0, 1.0 - coh ** 2)) * amps)
        _ = z_indep
    else:
        z_right = z_left.copy()

    # Smooth ramp-in over s in [-5, 2] m so initial conditions at t=0 are near equilibrium
    window = np.clip((s - 0.5) / 2.0, 0.0, 1.0)
    window = window * window * (3.0 - 2.0 * window)
    return RoadProfile(
        name=f"ISO8608_{road_class}",
        s=s,
        z_left=z_left * window,
        z_right=z_right * window,
    )


def generate_speed_hump_profile(
    height_m: float = 0.06,
    width_m: float = 0.50,
    s_start: float = 2.0,
    total_length_m: float = 25.0,
    ds: float = 0.005,
    asymmetric_one_side: bool = False,
) -> RoadProfile:
    """Smooth C^1 raised cosine-bell speed hump z(s) = 0.5 * H * (1 - cos(2*pi*(s - s0)/W))."""
    s = np.arange(-5.0, total_length_m + ds, ds)
    u = (s - s_start) / width_m
    mask = (u >= 0.0) & (u <= 1.0)
    z = np.where(mask, 0.5 * height_m * (1.0 - np.cos(2.0 * np.pi * np.clip(u, 0.0, 1.0))), 0.0)
    zr = np.zeros_like(z) if asymmetric_one_side else z.copy()
    tag = "asym_hump" if asymmetric_one_side else "speed_hump"
    return RoadProfile(name=tag, s=s, z_left=z, z_right=zr)


def generate_kerb_step_profile(
    step_height_m: float = 0.05,
    ramp_length_m: float = 0.08,
    s_start: float = 2.0,
    plateau_length_m: float = 6.0,
    total_length_m: float = 20.0,
    ds: float = 0.005,
) -> RoadProfile:
    """Smooth C^1 kerb climb followed by kerb drop."""
    s = np.arange(-5.0, total_length_m + ds, ds)

    def _smooth_step(x: np.ndarray) -> np.ndarray:
        u = np.clip(x, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    up = _smooth_step((s - s_start) / ramp_length_m)
    down = _smooth_step((s - (s_start + plateau_length_m)) / ramp_length_m)
    z = step_height_m * (up - down)
    return RoadProfile(name="kerb_step", s=s, z_left=z, z_right=z.copy())


def generate_sand_ripples_profile(
    amplitude_m: float = 0.035,
    wavelength_m: float = 1.2,
    s_start: float = 2.0,
    total_length_m: float = 40.0,
    ds: float = 0.01,
    phase_offset_right_rad: float = 0.6,
) -> RoadProfile:
    """Periodic washboard / sand-ripple excitation with optional left-right phase shift."""
    s = np.arange(-5.0, total_length_m + ds, ds)
    env = np.clip((s - s_start) / 2.0, 0.0, 1.0)
    env = env * env * (3.0 - 2.0 * env)
    zl = env * amplitude_m * np.sin(2.0 * np.pi * np.maximum(0.0, s - s_start) / wavelength_m)
    zr = env * amplitude_m * np.sin(2.0 * np.pi * np.maximum(0.0, s - s_start) / wavelength_m + phase_offset_right_rad)
    return RoadProfile(name="sand_ripples", s=s, z_left=zl, z_right=zr)
