import os
import sys, json, time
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
from tfm_uavbs.verification import sinr_fixed
from tfm_uavbs.core import ETA_MAX
out=DEST
sc,_=m.scenario(1000)
new_sc=replace(sc,terrain=replace(sc.terrain,ue_height_m=1.5))
rows=[]
for seed in [2,7,19]:
 rec=json.loads((REF/f'sep1000_K1_semilla{seed}.json').read_text())
 q=np.array(rec['positions_local'])
 for name,s in [('original',sc),('ue_1p5',new_sc)]:
  val,ld,al=evaluate(s,q,{'mip_rel_gap':1e-9}); si=sinr_fixed(s,q,al.z)
  rows.append({'test':'fixed_DE','seed':seed,'case':name,'served':al.m,'covered':int(np.sum(ld.covered.any(axis=1))),'load':al.t,'sinr_pass':bool(si.passed),'position':q.tolist()})
 print('FIXED',seed,rows[-2:],flush=True)
# baseline height 40..120 step 1m original and new, horizontal center average
pos=new_sc.ue_xy_m.mean(axis=0)
for name,s in [('original',sc),('ue_1p5',new_sc)]:
 best=None
 for h in range(40,121):
  q=np.array([[pos[0],pos[1],h]])
  score,ld,al=evaluate(s,q,{'mip_rel_gap':1e-9});item={'test':'centroid','case':name,'h':h,'served':al.m,'covered':int(np.sum(ld.covered.any(axis=1))),'load':float(al.t),'score':score,'position':q.tolist()}
  if best is None or item['score']<best['score']:best=item
 rows.append(best)
 print('BEST CENTROID',name,best,flush=True)
# Repeat DE, same optimizer settings as source, fresh seeds
for seed in [2,7,19]:
 t0=time.monotonic();log=[]
 def objective(x):
  return evaluate(new_sc,np.asarray(x).reshape(1,3))[0]
 def callback(x,convergence):
  val,ld,al=evaluate(new_sc,np.asarray(x).reshape(1,3));log.append((len(log)+1,al.m,al.t));return False
 res=differential_evolution(objective,[(0,new_sc.lx_m),(0,new_sc.ly_m),(new_sc.hmin_m,new_sc.hmax_m)],seed=seed,maxiter=80,popsize=10,polish=False,tol=0.,atol=0.,updating='immediate',callback=callback)
 q=np.asarray(res.x).reshape(1,3)
 score,ld,al=evaluate(new_sc,q,{'mip_rel_gap':1e-9});si=sinr_fixed(new_sc,q,al.z)
 row={'test':'new_DE','case':'ue_1p5','seed':seed,'served':int(al.m),'covered':int(np.sum(ld.covered.any(axis=1))),'load':float(al.t),'score':float(score),'position':q.tolist(),'snr_min_assoc':float(ld.snr_db[al.z.astype(bool)].min()),'sinr_pass':bool(si.passed),'de_success':bool(res.success),'de_message':res.message,'nit':int(res.nit),'nfev':int(res.nfev),'duration_s':time.monotonic()-t0,'milp_status':int(al.status),'milp_gap':float(al.gap) if al.gap is not None else None,'history':log}
 rows.append(row)
 print('NEW DE',seed, {k:v for k,v in row.items() if k!='history'},flush=True)
 out.joinpath('hUE_resultados.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
out.joinpath('hUE_resultados.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
