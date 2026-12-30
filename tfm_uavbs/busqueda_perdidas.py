"""Sensibilidad a pérdidas adicionales uniformes mediante DE."""
import sys,json,time,argparse,os
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.optimize import differential_evolution
ROOT=Path(__file__).resolve().parents[1]
REF=Path(os.environ["TFM_SPATIAL_OUT"])
DEST=Path(os.environ.get("TFM_EXP_OUT",ROOT/"salidas/experimento")).resolve()
DEST.mkdir(parents=True,exist_ok=True)

from tfm_uavbs.campana import setup
from tfm_uavbs.optimizer import evaluate
from tfm_uavbs.verification import sinr_fixed
p=argparse.ArgumentParser();p.add_argument('--loss',type=float,default=23);p.add_argument('--seed',type=int,default=2);p.add_argument('--maxiter',type=int,default=80);p.add_argument('--popsize',type=int,default=10);p.add_argument('--k',type=int,default=1);a=p.parse_args()
s,_=setup(str(ROOT/'datos/mdt05_sector.tif'),'definitivo')
s=replace(s,radio=replace(s.radio,loss_misc_db=a.loss))
base=DEST
base.mkdir(parents=True,exist_ok=True)
tgt=base/f'de_L{a.loss:g}_K{a.k}_seed{a.seed}.json'
if tgt.exists():
 print('EXISTE',tgt,'NO SE SOBREESCRIBE');sys.exit(0)
k=a.k; bounds=[(0,s.lx_m),(0,s.ly_m),(s.hmin_m,s.hmax_m)]*k
best={'score':float('inf'),'positions':None,'evaluations':0,'time':None}; history=[]
start=time.monotonic()
def target(x):
  score,_,alloc=evaluate(s,np.asarray(x).reshape(k,3))
  best['evaluations']+=1
  if score<best['score']:
      best['score']=float(score);best['positions']=np.asarray(x).reshape(k,3).tolist();best['time']=time.monotonic()-start
  return score

def callback(xk,convergence):
  score,_,alloc=evaluate(s,np.asarray(xk).reshape(k,3))
  history.append({'iter':len(history)+1,'score':float(score),'served':int(alloc.m),'load_max':float(alloc.t),'convergence_metric':float(convergence)})
  if len(history)%10==0:
    print(f"L{a.loss} K{k} S{a.seed} gen {len(history):3d} score {score:.6f} m={alloc.m} load={alloc.t:.4f} wall {time.monotonic()-start:.1f}s",flush=True)
  return False
res=differential_evolution(target,bounds,seed=a.seed,maxiter=a.maxiter,popsize=a.popsize,polish=False,tol=0.,atol=0.,updating='immediate',callback=callback)
final_score,data,al=evaluate(s,np.asarray(res.x).reshape(k,3))
idx,jdx=np.where(al.z==1)
rec={'experiment':'Uniform additional link-budget loss sensitivity. NOT vegetation prediction','loss_extra_db':a.loss,'seed':a.seed,'k':k,'k_lb':s.k_lb,'maxiter':a.maxiter,'popsize':a.popsize,'tol':0.0,'atol':0.0,'iterations':int(res.nit),'evaluations':int(res.nfev),'de_success':bool(res.success),'de_message':str(res.message),'score':float(final_score),'served':int(al.m),'load_max':float(al.t),'loads':al.load.tolist(),'positions':np.asarray(res.x).reshape(k,3).tolist(),'snr_min_associated_db':float(data.snr_db[idx,jdx].min()) if idx.size else None,'covered':int(np.sum(data.covered.any(axis=1))),'milp_status':int(al.status),'milp_gap':float(al.gap),'certified_minimum_k':bool(k==s.k_lb and al.m==s.n),'duration_s':time.monotonic()-start,'history':history}
si=sinr_fixed(s,np.asarray(res.x).reshape(k,3),al.z)
rec['sinr_check']={'passed':bool(si.passed),'loads':si.loads.tolist(),'min_sinr_assigned_db':float(np.min(si.sinr_db[idx,jdx])) if idx.size else None,'max_sinr_load_pct':float(100*np.max(si.loads)),'served_snr':int(al.m),'note':'SINR pos/asociación fijas; no reoptimización'}
tgt.write_text(json.dumps(rec,indent=2,ensure_ascii=False))
print('FIN',tgt,'k',k,'served',al.m,'load',al.t,'score',final_score,'elapsed',rec['duration_s'],'DE',res.success,flush=True)
