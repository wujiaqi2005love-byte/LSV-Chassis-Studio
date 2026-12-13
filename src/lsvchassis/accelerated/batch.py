"""Batch the three fixed Phase 5 scenarios. CUDA via NVRTC or same-source C++ validation."""
import ctypes
from functools import lru_cache
import math
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from lsvchassis.dynamics.full_vehicle_l2 import FullVehicle14DOFL2
from lsvchassis.dynamics.terramechanics import bekker_modulus_pa
from lsvchassis.data.provenance import Provenance
from lsvchassis.metrics import ChassisPerformanceEvaluator

SOURCE = Path(__file__).with_name("solver.cu")


def axle(a,t,soil):
    s,d = a.spring,a.damper
    mr = max(.15,a.effective_mr)
    nominal = max(100.,t.nominal_load)
    ca = t.cornering_stiffness_norm*nominal*1.15/math.sin(2*math.atan(1/1.8))
    return [a.motion_ratio,a.mr_progressive,math.cos(math.radians(a.damper_angle_deg)),
            s.k_linear,s.k_progressive,s.k_helper,s.helper_gap,s.jounce_travel*mr,s.rebound_travel*mr,
            s.bump_stop_k,s.bump_stop_exp,s.leaf_friction_force,max(s.friction_vel_scale,1e-5),
            max(d.smooth_transition,1e-5),d.c_comp_ls,d.v_knee_comp,d.hs_ratio_comp,
            d.c_reb_ls,d.v_knee_reb,d.hs_ratio_reb,t.k_vertical,t.c_vertical,t.unloaded_radius,
            t.rolling_resistance_c0,nominal,t.mu_peak,t.load_sensitivity,ca,t.long_stiffness_norm,
            t.mf_C_long,t.mf_E_long,t.mf_C_lat,t.mf_E_lat,t.width,
            t.inflation_pressure_bar*1e5+t.carcass_ground_pressure_kpa*1e3,bekker_modulus_pa(t.width,soil)]


def pack(m, turn):
    c = m.cfg
    s = c.soil
    front,rear = c.front_suspension,c.rear_suspension
    roll = m.h_roll_arm if turn else 0.
    values = [*m.B_susp.flat,*m.b_arb_f,*m.b_arb_r,front.anti_roll_bar_k,rear.anti_roll_bar_k,
              m.m_s,m.I_yy,m.I_xx+m.m_s*roll**2,m.m_uf_c,m.m_uf_c,m.m_ur_c,m.m_ur_c,
              *m.fz_static_corners,*axle(front,c.front_tire,s),*axle(rear,c.rear_tire,s),
              float(s.is_deformable),s.n,s.cohesion_kpa*1e3,math.tan(math.radians(s.friction_angle_deg)),
              max(s.shear_deformation_m,1e-4),math.tan(math.radians(45+.5*s.friction_angle_deg))**2]
    if turn:
        rf = (m.m_s*m.b/m.L*m.h_rc_f+2*m.m_uf_c*m.r_unloaded[0])/m.T_f
        rr = (m.m_s*m.a/m.L*m.h_rc_r+2*m.m_ur_c*m.r_unloaded[2])/m.T_r
        values.extend([*m.corner_xy.flat,*m.iw_vec,rf,rr,m.m_tot,m.I_zz,m.h_pitch_arm,roll,
                       c.drive_bias_front,m.controls.speed_kp,m.controls.target_speed_mps])
    else:
        values.extend([0.]*21)
    if len(values)!=154:
        raise ValueError(len(values))
    return values


@lru_cache(None)
def kernel(backend):
    if backend=="cuda":
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount()<1:
            raise RuntimeError("No CUDA device")
        return cp.RawKernel(SOURCE.read_text(),"solve",options=("--std=c++17","--fmad=false"))
    if backend!="cpp":
        raise ValueError(backend)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/"solver.so"
        subprocess.run(["c++","-x","c++","-O3","-std=c++17","-ffp-contract=off",
                        "-shared","-fPIC",str(SOURCE),"-o",str(path)],check=True)
        fn = ctypes.CDLL(str(path)).solve
        fn.argtypes = [np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")]*5+[ctypes.c_int]*3
        fn.restype = None
        return fn


def simulate(requests,backend):
    model,end,dt,_ = requests[0]
    turn = isinstance(model,FullVehicle14DOFL2)
    t = np.linspace(0.,end,round(end/dt)+1)
    half = np.empty(len(t)*2-1)
    half[::2],half[1::2] = t,t[:-1]+np.diff(t)*.5
    count = len(requests)
    params = np.empty((count,154))
    initial = np.zeros((count,24))
    inputs = np.zeros((len(half),count,8))
    for i,(m,stop,step,x0) in enumerate(requests):
        if (stop,step,type(m))!=(end,dt,type(model)):
            raise ValueError("Incompatible simulation grids")
        params[i] = pack(m,turn)
        if turn:
            initial[i] = x0
            if not i:
                angles = np.array([m.controls.steer_rad_fn(time) for time in half])
            mask = abs(angles)>=1e-8
            cot = 1./np.tan(angles[mask])
            for j,sign in enumerate((-1,1)):
                delta = np.zeros_like(angles)
                delta[mask] = np.arctan2(1.,cot+sign*.375*m.T_f/max(m.L,.5))
                delta[angles<=-1e-8] -= np.pi
                inputs[:,i,2*j] = np.cos(delta)
                inputs[:,i,2*j+1] = np.sin(delta)
        else:
            inputs[:,i,:4],inputs[:,i,4:] = m._eval_4corner_road(half)
    args = (params,initial,inputs,t)
    shape = (len(t),15,count)
    fn = kernel(backend)
    if backend=="cuda":
        import cupy as cp
        out = cp.zeros(shape,dtype=cp.float64)
        arrays = tuple(cp.asarray(a) for a in args)
        fn(((count+31)//32,),(32,),(*arrays,out,np.int32(len(t)),np.int32(count),np.int32(turn)))
        result = out.get()
    else:
        result = np.zeros(shape)
        fn(*args,result,len(t),count,int(turn))
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite RK4 trajectory")
    for i,(m,*_) in enumerate(requests):
        if turn:
            states = None
            outputs = dict(yaw_rate_degps=np.degrees(result[:,0,i]),roll_deg=np.degrees(result[:,1,i]),
                           abs_LTR=result[:,2,i])
        else:
            states = np.ascontiguousarray(result[:,:14,i])
            outputs = m.compute_outputs(t,states)
        yield SimpleNamespace(t=t, states=states, outputs=outputs)


def reference_turn(job):
    # Rebuild the local steering callback in the worker, without pickling it.
    from lsvchassis.dynamics.full_vehicle_l2 import DriverControls
    cfg,lf,speed,angle,end,dt = job
    def steer(t):
        u = max(0.,min(1.,(t-.4)/.35))
        return angle*(u*u*(3.-2.*u))
    ctrl = DriverControls(steer_rad_fn=steer,target_speed_mps=speed)
    model = FullVehicle14DOFL2(cfg,load_fraction=lf,controls=ctrl)
    result = model.simulate((0.,end),x0=model.initial_state(speed),dt=dt,method="RK4_FIXED")
    return SimpleNamespace(t=result.t,outputs={k:result.outputs[k] for k in
                           ("yaw_rate_degps","roll_deg","abs_LTR")})


def evaluate_batch(configs,seed=42,backend="cuda",pool=None):
    """One platform per batch, all load fractions and three scenarios per design."""
    if not configs or len({c.platform_id for c in configs})!=1:
        raise ValueError("Pass a nonempty single-platform batch")
    ev = ChassisPerformanceEvaluator.for_config(configs[0])
    loads = ev.profile.load_fractions
    stages = [ev.l2_stages(c,lf,seed) for c in configs for lf in loads]
    requests = [next(g) for g in stages]
    done = []
    for step in range(3):
        following = []
        if step==2 and configs[0].platform_id=="sightseeing":
            # Small FP differences grow in this turn. Preserve original reference semantics.
            jobs = [(m.cfg,m.load_fraction,m.controls.target_speed_mps,
                     math.radians(ev.profile.jturn_steer_deg),end,dt) for m,end,dt,_ in requests]
            results = (pool.map if pool else map)(reference_turn,jobs)
        else:
            results = simulate(requests,backend)
        for g,result in zip(stages,results,strict=True):
            try:
                following.append(g.send(result))
            except StopIteration as final:
                done.append(final.value)
        requests = following
    if len(done)!=len(stages):
        raise RuntimeError("Unexpected L2 stage count")
    return [ev._aggregate_report(c,"L2",Provenance.SIM_L2,dict(zip(loads,done[i*len(loads):(i+1)*len(loads)])))
            for i,c in enumerate(configs)]
