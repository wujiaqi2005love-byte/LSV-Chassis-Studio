"""Small-budget comparison methods. Each proposal is checked against the same L2."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.spatial.distance import cdist
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from lsvchassis.optim.search import repair,breed,ranking,front,violation
from lsvchassis.metrics.pareto import non_dominated_sort, constraint_dominates

METHODS=('RefDir','MOPSO','CMA','ParEGO','SQP')

def reference_select(y,n):
    """NSGA-III style least-occupied niches, range normalization."""
    z=y[:,:6]-y[:,:6].min(0)
    z/=np.maximum(z.max(0),1e-10)
    directions=np.array([a+b for i,a in enumerate(np.eye(6)) for b in np.eye(6)[i:]])
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    dist=np.maximum(0,(z*z).sum(1)[:,None]-(z@directions.T)**2)
    niche=dist.argmin(1)
    chosen=[]
    for group in non_dominated_sort(y[:,:6],np.where(violation(y)>0,violation(y)+1e-8,0))[0]:
        if len(chosen)+len(group)<=n:
            chosen.extend(group)
            continue
        counts=np.bincount(niche[chosen],minlength=len(directions))
        left=list(group)
        while len(chosen)<n:
            j=min(left,key=lambda i:(counts[niche[i]],dist[i,niche[i]]))
            chosen.append(j)
            counts[niche[j]]+=1
            left.remove(j)
        break
    return np.array(chosen)

def scalar(y,w,lo,scale):
    f=(y[:,:6]-lo)/scale*w
    return f.max(1)+.05*f.sum(1)+50*violation(y)

class CMA:
    """Positive-weight rank-one and rank-mu CMA with cumulative step adaptation."""
    def __init__(self,center,b):
        d=len(center)
        self.m=center.copy()
        self.C=np.eye(d)
        self.ps=np.zeros(d)
        self.pc=np.zeros(d)
        self.s=.19
        self.t=0
        w=np.log((b+1)/2)-np.log(np.arange(1,b//2+1))
        self.w=w/w.sum()
        mu=1/(self.w@self.w)
        self.mu=mu
        self.cc=(4+mu/d)/(d+4+2*mu/d)
        self.cs=(mu+2)/(d+mu+5)
        self.c1=2/((d+1.3)**2+mu)
        self.cm=min(1-self.c1,2*(mu-2+1/mu)/((d+2)**2+mu))
        self.chi=d**.5*(1-1/(4*d)+1/(21*d*d))
        self.damp=1+2*max(0,((mu-1)/(d+1))**.5-1)+self.cs
    def ask(self,rng,b):
        return rng.multivariate_normal(self.m,self.s**2*self.C,size=b)
    def tell(self,x,order):
        self.t+=1
        steps=(x[order[:len(self.w)]]-self.m)/self.s
        delta=self.w@steps
        self.m+=self.s*delta
        v,Q=np.linalg.eigh(self.C)
        white=Q@((Q.T@delta)/np.sqrt(np.maximum(v,1e-14)))
        cs,cc=self.cs,self.cc
        self.ps=(1-cs)*self.ps+np.sqrt(cs*(2-cs)*self.mu)*white
        norm=np.linalg.norm(self.ps)
        h=norm/np.sqrt(1-(1-cs)**(2*self.t)) < (1.4+2/(len(x[0])+1))*self.chi
        self.pc=(1-cc)*self.pc+h*np.sqrt(cc*(2-cc)*self.mu)*delta
        self.C=(1-self.c1-self.cm+self.c1*(1-int(h))*cc*(2-cc))*self.C+(
            self.c1*np.outer(self.pc,self.pc)+self.cm*(steps.T*self.w)@steps)
        self.s*=np.exp(cs/self.damp*(norm/self.chi-1))

def propose(name,x,y,b,k,rng,state):
    if name=='RefDir':
        ids=reference_select(y,state['n'])
        return breed(x[ids],y[ids],b,rng,k)
    if name=='MOPSO':
        if 'best' not in state:
            state.update(best=x[:b].copy(),value=y[:b].copy(),velocity=np.zeros((b,12)))
            pos=state['best']
        else:
            pos=x[-b:]
            for j,(v,old) in enumerate(zip(y[-b:],state['value'])):
                if constraint_dominates(v[:6],violation(v[None])[0],old[:6],violation(old[None])[0]):
                    state['best'][j]=pos[j]
                    state['value'][j]=v
        ids=front(y)
        leaders=x[rng.choice(ids if len(ids) else ranking(y)[:b],b)]
        vel=.55*state['velocity']+1.45*rng.random(pos.shape)*(state['best']-pos)+1.45*rng.random(pos.shape)*(leaders-pos)
        state['velocity']=np.clip(vel,-.3,.3)
        return repair(pos+state['velocity']+rng.normal(0,.015,pos.shape),k)
    lo=y[:,:6].min(0)
    scale=np.maximum(np.ptp(y[:,:6],axis=0),1e-7)
    if name=='CMA':
        if 'cma' not in state:
            state['cma']=CMA(x[ranking(y)[0]],b)
            state['weights']=rng.dirichlet(np.ones(6))
        else:
            values=scalar(y[-b:],state['weights'],lo,scale)
            state['cma'].tell(x[-b:],np.lexsort((values,violation(y[-b:]))))
        return repair(state['cma'].ask(rng,b),k)
    candidates=repair(rng.random((256,12)),k)
    chosen=[]
    for _ in range(b):
        values=scalar(y,rng.dirichlet(np.ones(6)),lo,scale)
        gp=GaussianProcessRegressor(kernel=Matern(length_scale=1.,nu=2.5),optimizer=None,
                                    normalize_y=True,alpha=1e-5).fit(x,values)
        mean,sd=gp.predict(candidates,return_std=True)
        diff=values.min()-mean
        z=diff/np.maximum(sd,1e-10)
        ei=diff*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
        pos=int(np.argmax(ei))
        if name=='SQP':
            result=minimize(lambda u:float(gp.predict(u[None])[0]),candidates[pos],bounds=[(0,1)]*12,
                            method='SLSQP',options={'maxiter':16})
            u=repair(result.x,k) if result.success else candidates[pos]
            if cdist(u[None],np.vstack([x,*chosen])).min()<1e-8: u=candidates[pos]
        else:
            u=candidates[pos]
        chosen.append(u)
        candidates=np.delete(candidates,pos,axis=0)
    return np.array(chosen)
