"""Mixed spring/damper grid and continuous geometry. All objectives minimized."""
import numpy as np
from scipy.spatial.distance import cdist
from ..metrics.pareto import non_dominated_sort, crowding_distance, is_pareto_efficient

def repair(x, levels):
    if levels < 2:
        raise ValueError("Need at least two catalogue levels")
    z = np.clip(np.asarray(x, float), 0, 1)
    z[..., :4] = np.rint(z[..., :4]*(levels-1))/(levels-1)
    return z

def violation(y):
    return np.maximum(y[:,6:]-1e-9,0).sum(1)

def front(y):
    ok = np.flatnonzero(violation(y)==0)
    return ok[is_pareto_efficient(y[ok,:6])]

def ranking(y):
    groups, ranks = non_dominated_sort(
        y[:,:6], np.where(violation(y)>0, violation(y)+1e-8,0))
    distance = np.zeros(len(y))
    for g in groups:
        distance[g] = crowding_distance(y[g,:6])
    return np.lexsort((-distance,ranks))

def breed(x,y,n,rng,levels,relax=False):
    rank = ranking(y)
    parents = x[rank[rng.integers(len(x),size=(2,n,2)).min(2)]]
    a,b = parents
    alpha = rng.uniform(-.2,1.2,a.shape)
    child = a + alpha*(b-a)
    child += (rng.random(a.shape)<.15)*rng.normal(0,.13,a.shape)
    if not relax:
        child[:,:4] = np.where(rng.random((n,4))<.5,a[:,:4],b[:,:4])
        child[:,:4] += (rng.random((n,4))<.25)*rng.choice([-1,1],(n,4))/(levels-1)
    # Force one continuous mutation, avoiding exact duplicates after grid repair.
    j = rng.integers(4,12,n)
    child[np.arange(n),j] = rng.uniform(size=n)
    return repair(child,levels)

def engineering(base, profile, levels):
    m = base.with_load_fraction(.5)
    freq = np.mean(profile.constraints.ride_freq_band_hz)
    x = np.array([.3,.3,.3,.3,.15,.12,.5,.4,.416667,.416667,.5,.6])
    for i,(axle,arm) in enumerate([(base.front_suspension,m['b']),(base.rear_suspension,m['a'])]):
        corner = m['m_sprung']*arm/(2*base.wheelbase)
        omega = 2*np.pi*freq*(1+.08*i)
        k = corner*omega**2/axle.effective_mr**2
        c = 2*.32*corner*omega/axle.effective_mr**2
        x[i] = (k/axle.spring.k_linear-.7)/.95
        x[i+2] = (2*c/(axle.damper.c_comp_ls+axle.damper.c_reb_ls)-.6)/1.3
    need = 2*base.with_load_fraction(1)['h_cg']*profile.constraints.min_ssf_laden
    x[6] = (max(1.,1.05*need/min(base.track_front,base.track_rear))-.95)/.2
    variants = np.tile(x,(3,1))
    variants[1,6:8] = [.8,.8]
    variants[2,[0,1,6,7,10]] = [.5,.5,.95,.95,.9]
    return repair(variants,levels)

def acquire(x,observed,y,mean,std,n,rng,gate=True):
    """Greedy MC constrained hypervolume gain on a common box, pending means as fantasies."""
    d = cdist(x,observed).min(1)
    inside = d <= np.quantile(d,.85) if gate else np.ones(len(x),bool)
    if inside.sum()<n:
        inside[:] = True
    lo = y[:,:6].min(0)
    span = np.maximum(np.ptp(y[:,:6],axis=0),1e-6)
    probes = lo + (rng.random((512,6))*1.6-.3)*span
    def covers(f):
        return (f[:,None,:6]<=probes).all(2)
    free = ~covers(y[front(y)]).any(0)
    samples = mean + rng.normal(size=(12,*mean.shape))*std
    valid = (samples[:,:,6:]<=1e-9).all(2)
    hits = np.mean([covers(s)&ok[:,None] for s,ok in zip(samples,valid)],axis=0)
    picked = []
    for _ in range(n):
        score = hits[:,free].sum(1)
        if score[inside].max()==0:
            score = -np.mean([violation(s) for s in samples],0)+1e-6*d
        j = int(np.argmax(np.where(inside,score,-np.inf)))
        picked.append(j)
        inside[j] = False
        if violation(mean[[j]])[0]==0:
            free &= ~covers(mean[[j]])[0]
    return np.array(picked)
