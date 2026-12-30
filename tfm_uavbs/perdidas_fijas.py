import os
"""Sensibilidad a pérdidas uniformes sobre geometrías fijas."""
from pathlib import Path
from dataclasses import replace
import csv,sys,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REF=Path(os.environ["TFM_SPATIAL_OUT"])
DEST=Path(os.environ.get("TFM_EXP_OUT",ROOT/"salidas/experimento")).resolve()
DEST.mkdir(parents=True,exist_ok=True)

from tfm_uavbs.campana import setup
from tfm_uavbs.core import links, ETA_MAX, GAMMA_MIN_DB
from tfm_uavbs.allocation import solve
s,meta=setup(str(ROOT/'datos/mdt05_sector.tif'),'definitivo')
campana_resultados=json.loads((Path(os.environ['TFM_CAMPAIGN_OUT'])/'resultados.json').read_text())
rec={r['seed']:r for r in campana_resultados['results'] if r['case']=='nominal'}
seeds=(2,7,19)
losses=np.array([0,1,1.5,2,3,4,5,6,8,10,12,15,18,20,22,25,27,30,32,35],dtype=float)
centroid=s.ue_xy_m.mean(axis=0)
# baseline prefijado por la geometría y altura AGL media del intervalo, sin optimización
base_q=np.array([[float(centroid[0]),float(centroid[1]),float((s.hmin_m+s.hmax_m)/2)]])
rows=[]
for label in ['nominal_semilla2','nominal_semilla7','nominal_semilla19','centroide_H80']:
    seed=int(label.split('semilla')[1]) if label.startswith('nominal_') else None
    q=np.array(rec[seed]['positions']) if seed is not None else base_q
    for loss in losses:
        ss=replace(s,radio=replace(s.radio,loss_misc_db=float(loss)))
        ln=links(ss,q)
        al=solve(ln.covered,ln.alpha,{'mip_rel_gap':1e-9})
        ix,jx=np.where(al.z==1)
        rows.append({'posicion':label,'semilla':seed if seed is not None else '',
            'perdida_db':float(loss),'K':int(len(q)),'UE_servidos':int(al.m),
            'UE_con_cobertura':int(ln.covered.any(axis=1).sum()),
            'carga_max_pct':float(100*al.t),
            'enlaces_asociados_saturados':int(np.count_nonzero(np.isclose(ln.spectral_eff[ix,jx],ETA_MAX,rtol=0,atol=1e-8))),
            'snr_min_asociados_db':float(ln.snr_db[ix,jx].min()) if ix.size else None,
            'snr_min_34_db':float(ln.snr_db[np.arange(ss.n),np.argmax(al.z,axis=1)].min()) if al.m==ss.n else None,
            'milp_status':int(al.status), 'milp_gap':float(al.gap),
            'puntos_xyz':json.dumps(q.tolist())})
p=DEST/'diagnostico_perdidas_fijas.csv'
with p.open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
print('BASELINE_CENTROIDE',base_q.tolist())
print('POSICIONES ')
for seed in seeds: print(seed,rec[seed]['positions'])
print('\nDIAGNOSTICO (carga, cobertura/servido, enlaces asociados saturados):')
for label in ('nominal_semilla2','nominal_semilla7','nominal_semilla19','centroide_H80'):
    print(label)
    for row in rows:
      if row['posicion']==label and row['perdida_db'] in [0,3,5,8,10,12,15,18,20,22,25,30,35]:
       print(f"  L={row['perdida_db']:4.1f}: {row['UE_servidos']:2d}/{row['UE_con_cobertura']:2d}  {row['carga_max_pct']:6.2f}% sat {row['enlaces_asociados_saturados']:2d}")
print('SAVED',p)
