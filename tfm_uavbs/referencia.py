"""Dimensionamiento de referencia con criterio exclusivo de cobertura."""
import json,sys,csv
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
from tfm_uavbs.campana import setup,vary,SEEDS,DE,OUT
from tfm_uavbs.core import links

def only_coverage(s,seed):
  history=[]
  for k in range(1,DE['max_k']+1):
    bounds=[(0,s.lx_m),(0,s.ly_m),(s.hmin_m,s.hmax_m)]*k
    def f(x):
      p=np.asarray(x).reshape(k,3)
      return int((~links(s,p).covered.any(axis=1)).sum())
    res=differential_evolution(f,bounds,seed=seed,maxiter=DE['maxiter'],popsize=DE['popsize'],polish=False,updating='immediate',tol=0,atol=0)
    p=res.x.reshape(k,3);covered=links(s,p).covered
    served=int(covered.any(axis=1).sum())
    history.append({'k':k,'covered':served,'positions':p.tolist(),'de_success':bool(res.success),'iterations':int(res.nit),'evals':int(res.nfev)})
    if served==s.n:break
  return {'k_coverage_found':k if served==s.n else None,'covered':served,'history':history}

def main(raster):
  if not (OUT/'resultados.json').exists():raise FileNotFoundError('Ejecutar primero la campaña')
  run=json.load(open(OUT/'resultados.json'))
  if run['status']!='COMPLETE':raise ValueError('Campaña incompleta')
  s,_=setup(raster,run['sector'])
  rows=[]
  for tag in run['scenarios']:
    for seed in SEEDS:
      result=only_coverage(vary(s,tag),seed)
      rows.append({'case':tag,'seed':seed,**result})
      print(tag,seed,'Kcov',result['k_coverage_found'],flush=True)
  (OUT/'referencia_solo_cobertura.json').write_text(json.dumps({'method':'DE para K incremental, cobertura pura, sin MILP/capacidad','results':rows,'n':len(rows)},indent=2,allow_nan=False))
  with (OUT/'comparacion_capacidad_cobertura.csv').open('w',newline='') as f:
    fields=['case','seed','k_cobertura','k_cobertura_y_capacidad','servidos'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
    for b in rows:
      a=next(x for x in run['results'] if x['case']==b['case'] and x['seed']==b['seed'])
      w.writerow({'case':b['case'],'seed':b['seed'],'k_cobertura':b['k_coverage_found'],'k_cobertura_y_capacidad':a['k'],'servidos':a['served']})
  print('COBERTURA CAMPAÑA COMPLETA',len(rows))
if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('python referencia_cobertura_campana_resultados.py <ruta_MDT05>')
 main(sys.argv[1])
