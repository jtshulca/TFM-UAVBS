import os
import json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REF=Path(os.environ["TFM_SPATIAL_OUT"])
DEST=Path(os.environ.get("TFM_EXP_OUT",ROOT/"salidas/experimento")).resolve()
DEST.mkdir(parents=True,exist_ok=True)
from tfm_uavbs import escenario_espacial as m
from tfm_uavbs.core import links
from tfm_uavbs.optimizer import evaluate
out=DEST
res=[]
for sep in [1000,2000]:
 sc,_=m.scenario(sep)
 for hUE in [0,1.5]:
  base=replace(sc,terrain=replace(sc.terrain,ue_height_m=hUE))
  alt=replace(base,terrain=replace(base.terrain,origin_e=base.terrain.origin_e+0.5,origin_n=base.terrain.origin_n-2.5))
  for tag,s in [('original',base),('registro_alt',alt)]:
   # position obtained in the current run (one BS for sep1000, two for sep2000)
   k=1 if sep==1000 else 2
   for seed in [2,7,19]:
    p=json.loads((REF/f'sep{sep}_K{k}_semilla{seed}.json').read_text());q=np.asarray(p['positions_local']);score,ld,al=evaluate(s,q,{'mip_rel_gap':1e-9})
    res.append({'kind':'old_q','sep':sep,'hUE':hUE,'registration':tag,'seed':seed,'K':k,'served':al.m,'coverage':int(ld.covered.any(axis=1).sum()),'load':float(al.t)})
  # no grid for orig h 0 as done, mainly for UE 1.5
  if sep==2000 and hUE==1.5:
   for tag,s in [('original',base),('registro_alt',alt)]:
    covered34=0;feasible34=0;min_required_bw=np.inf; best_q=None
    for x in np.arange(100,2990,200):
     for y in np.arange(100,2990,200):
      for h in [40,60,80,100,120]:
       q=np.array([[x,y,h]])
       dat=links(s,q)
       if bool(dat.covered[:,0].all()):
        covered34+=1
        needed=float(dat.alpha[:,0].sum())
        if needed<min_required_bw: min_required_bw=needed; best_q=q.tolist()
        if needed<=1: feasible34+=1
    res.append({'kind':'grid_full_cov','sep':sep,'hUE':hUE,'registration':tag,'cov34_cases':covered34,'serv34_cases':feasible34,'lowest_total_resource_if_cov34':float(min_required_bw) if np.isfinite(min_required_bw) else None,'best_q':best_q})
  if sep==1000:
   for tag,s in [('original',base),('registro_alt',alt)]:
    center=s.ue_xy_m.mean(axis=0)
    best=None
    for h in range(40,121):
     q=np.array([[center[0],center[1],h]]);score,ld,al=evaluate(s,q,{'mip_rel_gap':1e-9});row={'kind':'centroid','sep':sep,'hUE':hUE,'registration':tag,'h':h,'served':al.m,'coverage':int(ld.covered.any(axis=1).sum()),'load':float(al.t),'score':score}
     if best is None or row['score']<best['score']: best=row
    res.append(best)
print(json.dumps(res,indent=2,ensure_ascii=False))
out.joinpath('registro_y_malla.json').write_text(json.dumps(res,indent=2,ensure_ascii=False))
