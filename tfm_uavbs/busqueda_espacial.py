"""DE 3 semillas K=1 y K=2 sobre un sector interior 2.99x2.99km a 2km entre brigadas.
Reutiliza el código original sin modificar y registra las conclusiones de MILP/SINR.
"""
import argparse,sys,json,time,os
from pathlib import Path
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

p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--k',type=int,required=True);p.add_argument('--separation',type=float,default=2000);p.add_argument('--maxiter',type=int,default=80);p.add_argument('--popsize',type=int,default=10);p.add_argument('--stop-ideal',action='store_true');p.add_argument('--registration-variant',action='store_true');a=p.parse_args()
sc,meta=m.scenario(a.separation)
if a.registration_variant:
 from dataclasses import replace
 sc=replace(sc,terrain=replace(sc.terrain,origin_e=sc.terrain.origin_e+0.5,origin_n=sc.terrain.origin_n-2.5))
 meta['registration_variant']=dict(delta_origin_e_m=0.5,delta_origin_n_m=-2.5,note='Prueba de sensibilidad alineando centros de celda con el antiguo MDT05; no sustituye el GeoTIFF aportado')
dest=DEST/f'sep{int(a.separation)}_K{a.k}_semilla{a.seed}{"_variante_registro" if a.registration_variant else ""}.json';dest.parent.mkdir(exist_ok=True)
if dest.exists():print('EXISTE',dest,flush=True);sys.exit(0)
k=a.k;bound=[(0,sc.lx_m),(0,sc.ly_m),(sc.hmin_m,sc.hmax_m)]*k
log=[];begin=time.monotonic();counter=0

def target(x):
 global counter
 counter+=1
 return evaluate(sc,np.asarray(x).reshape(k,3))[0]

def callback(xk,convergence):
 score,link,alloc=evaluate(sc,np.asarray(xk).reshape(k,3))
 d={'generation':len(log)+1,'score':float(score),'served':int(alloc.m),'load_max':float(alloc.t)}
 log.append(d)
 if a.stop_ideal and alloc.m==sc.n and alloc.t <= (sc.rates_bps.sum()/(k*sc.radio.b_ul_eq_hz*7.4063))+1e-7:
  print('PARADA ANALITICA carga alcanza cota inferior',round(alloc.t,8),'K',k,'seed',a.seed,'gen',len(log),flush=True)
  return True
 if len(log)%10==0:
  print('K',k,'seed',a.seed,'gen',len(log),'served',alloc.m,'load',round(alloc.t,5),'elapsed',round(time.monotonic()-begin,1),flush=True)
 return False
res=differential_evolution(target,bound,seed=a.seed,maxiter=a.maxiter,popsize=a.popsize,polish=False,tol=0.,atol=0.,updating='immediate',callback=callback)
positions=np.asarray(res.x).reshape(k,3); score,ld,al=evaluate(sc,positions,{'mip_rel_gap':1e-9}); si=sinr_fixed(sc,positions,al.z)
idx,jdx=np.where(al.z==1)
rec={'input_meta':meta,'separation':a.separation,'seed':a.seed,'K':k,'K_LB':sc.k_lb,'served':int(al.m),'covered':int(np.sum(ld.covered.any(axis=1))),'load_max':float(al.t),'loads':al.load.tolist(),'score':float(score),'positions_local':positions.tolist(),'positions_utm':(positions[:,:2]+np.array([sc.terrain.sector_e,sc.terrain.sector_n])).tolist(),'positions_agl':positions[:,2].tolist(),'snr_min_associated_db':float(ld.snr_db[idx,jdx].min()) if len(idx) else None,'milp_status':int(al.status),'milp_gap':float(al.gap) if al.gap is not None else None,'milp_t_slack':float(al.t_solver_slack),'associations':al.z.tolist(),'de_success':bool(res.success),'analytic_stop_enabled':bool(a.stop_ideal),'analytic_lower_bound_load':float(sc.rates_bps.sum()/(k*sc.radio.b_ul_eq_hz*7.4063)),'de_message':str(res.message),'maxiter':a.maxiter,'popsize':a.popsize,'iterations':int(res.nit),'evaluations':int(res.nfev),'extra_evaluations':counter,'duration_s':time.monotonic()-begin,'convergence_history':log,'certified_min_k':bool(al.m==sc.n and k==sc.k_lb),'sinr_fixed':{'passed':bool(si.passed),'loads':si.loads.tolist(),'max_load':float(max(si.loads)), 'min_associated_sinr_db':float(si.sinr_db[idx,jdx].min()) if len(idx) else None},'interpretation':'Escenario geográfico 2.99km interior del MDT 3km, dos grupos a 2km, 34 UE sintéticos, sin modelar vegetación; solución DE no demuestra optimalidad continua'}
dest.write_text(json.dumps(rec,ensure_ascii=False,indent=2,allow_nan=False))
print('FINAL',dest.name,'K',k,'served',al.m,'cov',rec['covered'],'load',rec['load_max'],'sinr_pass',si.passed,'SINRload',rec['sinr_fixed']['max_load'],'DE',rec['de_success'],'elapsed',round(rec['duration_s'],1),flush=True)
