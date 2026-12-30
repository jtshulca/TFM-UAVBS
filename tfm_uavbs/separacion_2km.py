import os
import sys,json,time,csv
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.optimize import differential_evolution
ROOT=Path(__file__).resolve().parents[1]
REF=Path(os.environ["TFM_SPATIAL_OUT"])
DEST=Path(os.environ.get("TFM_EXP_OUT",ROOT/"salidas/experimento")).resolve()
DEST.mkdir(parents=True,exist_ok=True)
from tfm_uavbs import escenario_espacial as m
from tfm_uavbs.optimizer import evaluate
from tfm_uavbs.core import links
from tfm_uavbs.verification import sinr_fixed
out=DEST
sc,_=m.scenario(2000); new=replace(sc,terrain=replace(sc.terrain,ue_height_m=1.5))
rows=[]
for seed in [2,7,19]:
 for k in [1,2]:
  prev=json.loads((REF/f'sep2000_K{k}_semilla{seed}.json').read_text());q=np.asarray(prev['positions_local'])
  for name,s in [('ue0',sc),('ue1p5',new)]:
   _,ld,al=evaluate(s,q,{'mip_rel_gap':1e-9}); si=sinr_fixed(s,q,al.z)
   row={'test':'fixed','ue_height':name,'seed':seed,'K':k,'served':al.m,'covered':int(np.sum(ld.covered.any(axis=1))),'load':float(al.t),'sinr_pass':bool(si.passed),'positions':q.tolist()};rows.append(row)
 print('FIXED',seed,[{k:v for k,v in x.items() if k not in ['positions']} for x in rows[-4:]],flush=True)
# centroid K2 1m height sweep
c1=new.ue_xy_m[:17].mean(axis=0);c2=new.ue_xy_m[17:].mean(axis=0)
for name,s in [('ue0',sc),('ue1p5',new)]:
 best=None
 for h in range(40,121):
  q=np.array([[*c1,h],[*c2,h]])
  score,ld,al=evaluate(s,q,{'mip_rel_gap':1e-9})
  row={'test':'centroid2','ue_height':name,'K':2,'h':h,'served':al.m,'covered':int(np.sum(ld.covered.any(axis=1))),'load':float(al.t),'score':score,'positions':q.tolist()}
  if best is None or row['score']<best['score']:best=row
 rows.append(best)
 print('BEST CENTROIDS',name,{k:v for k,v in best.items() if k!='positions'},flush=True)
# Coarse grid for K=1, height=0 and 1.5: static grid 200m, all altitudes {40,60,80,100,120}
for name,s in [('ue0',sc),('ue1p5',new)]:
 bestfull=None; bestcount=(-1,None); countfull=0; positions=0; maxcov=0
 start=time.monotonic()
 for x in np.arange(100,2990,200):
  for y in np.arange(100,2990,200):
   for h in [40,60,80,100,120]:
    q=np.array([[x,y,h]])
    ld=links(s,q)
    covered=np.asarray(ld.covered[:,0])
    covnum=int(covered.sum()); maxcov=max(covnum,maxcov)
    if covnum>bestcount[0]:bestcount=(covnum,(float(x),float(y),float(h)))
    # full service with K=1 iff all 34 links covered and sum of resource fractions <=1
    if covered.all() and float(np.sum(ld.alpha[:,0]))<=1+1e-9:
     countfull+=1
     if bestfull is None or float(np.sum(ld.alpha[:,0]))<bestfull['load']:
      bestfull={'position':q.tolist(),'load':float(np.sum(ld.alpha[:,0]))}
    positions+=1
  print('GRID',name,'x',x,'points',positions,'max cov',maxcov,flush=True)
 row={'test':'coarse_grid_K1','ue_height':name,'separation':2000,'evaluated':positions,'grid_xy_m':200,'grid_heights_m':[40,60,80,100,120],'full_service_positions':countfull,'best_full':bestfull,'max_coverage':maxcov,'best_coverage_position':bestcount[1], 'elapsed_sec':time.monotonic()-start}
 rows.append(row)
 print('GRID RESULT',row,flush=True)
 out.joinpath('2km_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
# Repeat DE for K1 with UE height 1.5
for seed in [2,7,19]:
 t0=time.monotonic();log=[]
 def objective(x):return evaluate(new,np.asarray(x).reshape(1,3))[0]
 def callback(x,convergence):
  val,ld,al=evaluate(new,np.asarray(x).reshape(1,3));log.append((len(log)+1,al.m,al.t));return False
 res=differential_evolution(objective,[(0,new.lx_m),(0,new.ly_m),(new.hmin_m,new.hmax_m)],seed=seed,maxiter=80,popsize=10,polish=False,tol=0.,atol=0.,updating='immediate',callback=callback)
 q=np.asarray(res.x).reshape(1,3);score,ld,al=evaluate(new,q,{'mip_rel_gap':1e-9});si=sinr_fixed(new,q,al.z)
 row={'test':'new_DE','ue_height':'ue1p5','seed':seed,'K':1,'served':int(al.m),'covered':int(np.sum(ld.covered.any(axis=1))),'load':float(al.t),'score':float(score),'positions':q.tolist(),'milp_status':int(al.status),'milp_gap':float(al.gap) if al.gap is not None else None,'sinr_pass':bool(si.passed),'nit':int(res.nit),'nfev':int(res.nfev),'de_success':bool(res.success),'elapsed_sec':time.monotonic()-t0,'history':log}
 rows.append(row)
 print('NEW DE',seed,{k:v for k,v in row.items() if k!='history'},flush=True)
 out.joinpath('2km_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
out.joinpath('2km_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
