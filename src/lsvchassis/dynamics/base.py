"""Core abstractions and solver interfaces for the unified vehicle dynamics framework.

Coordinate system: ISO 8855 right-handed vehicle frame
  +x : forward
  +y : left
  +z : upward
  +phi   (roll)  : rotation about +x (positive raises left side +y, lowers right side -y)
  +theta (pitch) : rotation about +y (positive lowers front +x, raises rear -x; nose-down)
  +psi   (yaw)   : rotation about +z (positive turns toward left +y)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from lsvchassis.data.provenance import Provenance

GRAVITY = 9.80665  # standard gravity [m/s^2]
CORNERS = ("FL", "FR", "RL", "RR")


@dataclass
class SimulationResult:
    """Standardized output container produced by every time- or frequency-domain solver."""

    model_name: str
    provenance: Provenance
    t: np.ndarray                                  # time [s] or frequency [Hz]
    states: np.ndarray                             # shape (N_t, N_state)
    state_names: Tuple[str, ...]
    outputs: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get(self, name: str) -> np.ndarray:
        if name in self.outputs:
            return self.outputs[name]
        if name in self.state_names:
            idx = self.state_names.index(name)
            return self.states[:, idx]
        raise KeyError(f"Signal '{name}' not found in outputs or state_names.")


def rk4_integrate(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t_eval: np.ndarray,
    x0: np.ndarray,
) -> np.ndarray:
    """Fixed-step classic 4th-order Runge-Kutta integrator for deterministic fast runs."""
    n = len(t_eval)
    xs = np.empty((n, len(x0)), dtype=float)
    xs[0] = x0
    x = x0.astype(float, copy=True)
    for k in range(n - 1):
        t = float(t_eval[k])
        dt = float(t_eval[k + 1] - t)
        k1 = rhs(t, x)
        k2 = rhs(t + 0.5 * dt, x + 0.5 * dt * k1)
        k3 = rhs(t + 0.5 * dt, x + 0.5 * dt * k2)
        k4 = rhs(t + dt, x + dt * k3)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xs[k + 1] = x
    return xs


class DynamicsModel(ABC):
    """Abstract base class for all time-domain vehicle dynamics sub-models."""

    model_name: str = "DynamicsModel"
    provenance: Provenance = Provenance.SIM_L2

    @property
    @abstractmethod
    def state_names(self) -> Tuple[str, ...]:
        """Ordered tuple of state variable identifiers."""

    @property
    def n_states(self) -> int:
        return len(self.state_names)

    @abstractmethod
    def rhs(self, t: float, x: np.ndarray) -> np.ndarray:
        """Time derivative dx/dt at time t and state x."""

    def compute_outputs(self, t: np.ndarray, states: np.ndarray) -> Dict[str, np.ndarray]:
        """Post-process state trajectory into engineering signals (accelerations, forces, slips)."""
        return {}

    def simulate(
        self,
        t_span: Tuple[float, float],
        x0: Optional[np.ndarray] = None,
        dt: float = 0.002,
        method: str = "RK45",
        rtol: float = 1e-6,
        atol: float = 1e-8,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SimulationResult:
        """Integrate the ODE system and compute derived engineering outputs.

        Parameters
        ----------
        t_span : (t0, tf) in seconds
        x0 : initial state vector; defaults to zeros
        dt : output sampling step [s] (also step size when method == 'RK4_FIXED')
        method : 'RK4_FIXED' or any scipy.integrate.solve_ivp method ('RK45', 'DOP853', 'Radau', 'BDF')
        """
        if x0 is None:
            x0_arr = np.zeros(self.n_states, dtype=float)
        else:
            x0_arr = np.asarray(x0, dtype=float)
            if x0_arr.shape != (self.n_states,):
                raise ValueError(f"Expected x0 shape {(self.n_states,)}, got {x0_arr.shape}")

        t0, tf = float(t_span[0]), float(t_span[1])
        n_steps = int(round((tf - t0) / dt)) + 1
        t_eval = np.linspace(t0, tf, n_steps)

        if method.upper() == "RK4_FIXED":
            states = rk4_integrate(self.rhs, t_eval, x0_arr)
            solver_info = {"method": "RK4_FIXED", "nfev": 4 * (n_steps - 1), "success": True}
        else:
            sol = solve_ivp(
                self.rhs,
                (t0, tf),
                x0_arr,
                method=method,
                t_eval=t_eval,
                rtol=rtol,
                atol=atol,
                max_step=max(dt * 2.5, 0.01),
            )
            if not sol.success:
                raise RuntimeError(f"{self.model_name} integration failed: {sol.message}")
            states = sol.y.T
            solver_info = {"method": method, "nfev": int(sol.nfev), "success": bool(sol.success)}

        outputs = self.compute_outputs(t_eval, states)
        meta = dict(metadata or {})
        meta.update(solver_info)
        return SimulationResult(
            model_name=self.model_name,
            provenance=self.provenance,
            t=t_eval,
            states=states,
            state_names=self.state_names,
            outputs=outputs,
            metadata=meta,
        )
