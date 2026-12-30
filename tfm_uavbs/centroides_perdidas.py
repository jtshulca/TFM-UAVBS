import os
"""Referencia de dos estaciones: centroides horizontales de cada brigada y H común optimizada en malla 5 m.
No calcula óptimo horizontal ni copia posiciones de DE. Compara bajo idéntico core/MILP.
"""
import sys,csv,json
from pathlib import Path
from dataclasses import replace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REF=Path(os.environ["TFM_SPATIAL_OUT"])
DEST=Path(os.environ.get("TFM_EXP_OUT",ROOT/"salidas/experimento")).resolve()
DEST.mkdir(parents=True,exist_ok=True)
from tfm_uavbs.campana import setup
from tfm_uavbs.core import links
from tfm_uavbs.allocation import solve
from tfm_uavbs.verification import sinr_fixed
s,_=setup(str(ROOT/'datos/mdt05_sector.tif'),'definitivo');c1=s.ue_xy_m[:17].mean(axis=0);c2=s.ue_xy_m[17:].mean(axis=0)
rows=[]
for loss in (0,15,18,20,21,22,23,24,25,27,30):
 ss=replace(s,radio=replace(s.radio,loss_misc_db=float(loss)))
 for h in np.arange(40,121,5):
  q=np.array([[*c1,float(h)],[*c2,float(h)]])
  ln=links(ss,q);al=solve(ln.covered,ln.alpha);si=sinr_fixed(ss,q,al.z)
  rows.append({'perdida_db':float(loss),'altura_AGL_m':float(h),'k':2,'UE_servidos':int(al.m),'UE_cubiertos':int(ln.covered.any(axis=1).sum()),'carga_max_pct':float(100*al.t),'score':float(ss.n-al.m+al.t/(ss.n+1)),'sinr_superada':bool(si.passed),'sinr_carga_pct':float(100*max(si.loads)),'posiciones':json.dumps(q.tolist())})
out=DEST/'baseline_dos_grupos.csv'
with out.open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print('Centroides',c1,c2)
for loss in (0,15,18,20,21,22,23,24,25,27,30):
 z=min((r for r in rows if r['perdida_db']==loss),key=lambda r:r['score'])
 print('L',loss,'best',z['UE_servidos'],'H',z['altura_AGL_m'],'load',round(z['carga_max_pct'],3),'score',round(z['score'],5))
