"""Small DeepONet-style feasibility check on one fixed obstacle and load."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from phase5_data import CFG, ROOT, OUT, sample
from lsvchassis.doe.design import perturb_config
from lsvchassis.dynamics import VehicleConfig, FullVehicle7DOFVertical
from lsvchassis.dynamics.road import generate_speed_hump_profile
from lsvchassis.metrics import SCENARIO_PROFILES


def trace(u):
    cfg = perturb_config(VehicleConfig.from_yaml(ROOT/"configs/platforms/golf_cart.yaml"), u)
    profile = SCENARIO_PROFILES["golf_cart"]
    v = profile.obstacle_speed_mps
    road = generate_speed_hump_profile(height_m=profile.obstacle_height_m,width_m=profile.obstacle_width_m,
        s_start=1.5,total_length_m=max(16.,1.5+cfg.wheelbase+3.2*v),asymmetric_one_side=profile.obstacle_asymmetric)
    car = FullVehicle7DOFVertical(cfg,load_fraction=.5,nonlinear=True,road=road,speed_mps=v,use_enveloping=True)
    res = car.simulate((0.,min(5.5,(1.5+cfg.wheelbase+2.4*v)/max(v,.5))),dt=.002,method="RK4_FIXED")
    return res.t, res.outputs["a_s"]


def main():
    n = 20
    points = np.vstack([sample(n,CFG["pilot"]["seeds"][0]),sample(12,CFG["test_seed"])])
    with ProcessPoolExecutor(2) as pool:
        curves = list(pool.map(trace,points))
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(51)
    t = curves[0][0]
    y = np.stack([r[1] for r in curves])
    center = y[:n].mean(0)
    scale = (y[:n]-center).std()
    x = torch.Tensor(points*2-1)
    time = torch.Tensor(t[:,None]*np.arange(1,25)*2*np.pi)
    basis = torch.cat([time.sin(),time.cos(),torch.Tensor(t[:,None])],dim=1)
    branch = nn.Sequential(nn.Linear(12,48), nn.Tanh(), nn.Linear(48,24))
    trunk = nn.Sequential(nn.Linear(49,64), nn.Tanh(), nn.Linear(64,24))
    opt = torch.optim.Adam([*branch.parameters(),*trunk.parameters()],lr=.005)
    target = torch.Tensor((y[:n]-center)/scale)
    for _ in range(450):
        loss = ((branch(x[:n])@trunk(basis).T-target)**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (branch(x[n:])@trunk(basis).T).numpy()*scale+center
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/"operator.npz",inputs=points,time=t,truth=y,prediction=pred,provenance="SIM-L2")
    scores = dict(provenance="SIM-L2",platform="golf_cart",load=.5,train=n,test=len(pred),torch=torch.__version__,
                  mean_trace_rmse=float(np.sqrt(np.mean((y[n:]-center)**2))),
                  operator_rmse=float(np.sqrt(np.mean((y[n:]-pred)**2))))
    (OUT/"operator.json").write_text(json.dumps(scores,indent=2))
    print(scores)


if __name__=="__main__":
    main()
