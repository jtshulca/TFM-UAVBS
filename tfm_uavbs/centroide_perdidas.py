import os
"""Referencia de centroide con barrido de altura y pérdidas."""
from pathlib import Path
from dataclasses import replace
import sys,json,csv,numpy as np
ROOT=Path(__file__).resolve().parents[1]
REF=Path(os.environ["TFM_SPATIAL_OUT"])
DEST=Path(os.environ.get("TFM_EXP_OUT",ROOT/"salidas/experimento")).resolve()
DEST.mkdir(parents=True,exist_ok=True)
from tfm_uavbs.campana import setup
from tfm_uavbs.core import links,ETA_MAX
from tfm_uavbs.allocation import solve
s,_=setup(str(ROOT/'datos/mdt05_sector.tif'),'definitivo')
xy=s.ue_xy_m.mean(axis=0)
rows=[]
for loss in (0,5,10,15,18,20,21,22,23,24,25):
  ss=replace(s,radio=replace(s.radio,loss_misc_db=float(loss)))
  for h in np.arange(40,120.01,5):
    q=np.array([[*xy,float(h)]])
    ln=links(ss,q); al=solve(ln.covered,ln.alpha)
    ii,jj=np.where(al.z==1)
    rows.append({'perdida_db':float(loss),'altura_AGL_m':float(h),'UE_servidos':int(al.m),'UE_cubiertos':int(ln.covered.any(axis=1).sum()),'carga_max_pct':100*float(al.t),'saturados':int(np.count_nonzero(np.isclose(ln.spectral_eff[ii,jj],ETA_MAX,atol=1e-9,rtol=0))),'score':ss.n-al.m+al.t/(ss.n+1)})
path=DEST/'centroide_altura.csv'
with path.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for loss in (0,5,10,15,18,20,21,22,23,24,25):
 group=[r for r in rows if r['perdida_db']==loss]
 best=min(group,key=lambda r:r['score'])
 print(f"L={loss:2d} dB baseline CENTROIDE optimizando H: {best['UE_servidos']:2d}/34, H={best['altura_AGL_m']:5.1f}, carga {best['carga_max_pct']:7.2f}%, score {best['score']:.5f}")
