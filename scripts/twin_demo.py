"""Synthetic roundtrip fixture. Never reads customer uploads."""
import csv
from app.twin import *
from app.inverse import ROOT
from lsvchassis.dynamics.road import generate_iso8608_profile
TRUTH=[1.12,.9,1.09,.88,1.07,.94]

def generate():
    folder=ROOT/'twin/example'
    base,_,v=build(folder)
    car=scaled(base,TRUTH)
    p=SCENARIO_PROFILES[v['platform']]
    rng=np.random.default_rng(618)
    for name,header in [('runs',INDEX),('telemetry',HEADER)]:
        (ROOT/'twin/blank'/(name+'.csv')).write_text(','.join(header)+'\n')
    with (folder/'runs.csv').open('w',newline='') as f,(folder/'telemetry.csv').open('w',newline='') as g:
        index,data=csv.writer(f),csv.writer(g)
        index.writerow(INDEX)
        data.writerow(HEADER)
        for i,(speed,load) in enumerate([(16,0),(19.2,.5),(21,1),(18,.25),(19.2,1)]):
            name='DEMO'+str(i+1)
            split='fit' if i<3 else 'test'
            index.writerow([name,split,speed,load])
            t=np.arange(1201)/200
            s=t*speed/3.6
            road=generate_iso8608_profile(s[-1]+.1,ds=.02,seed=617+i)
            z=np.column_stack([np.interp(s,road.s,x) for x in [road.z_left,road.z_right]])*1000
            r=Run(name,split,speed,load,t,z,None)
            y=predict(car,r,p)
            y[:,0]*=1.025
            y+=rng.normal(size=y.shape)*[.018,*[.09]*4,*[4]*4]
            for row in np.column_stack([t,z,y]).round(7):data.writerow([name,*row])
if __name__=='__main__':generate()
