"""Escenario ampliado de 2990 m sobre MDT05 de 3 km."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import rasterio
ROOT=Path(__file__).resolve().parents[1]

from tfm_uavbs.core import Scenario,Radio,SUBURBAN,links
from tfm_uavbs.terrain import GeoTerrain
from tfm_uavbs.optimizer import evaluate
from tfm_uavbs.verification import sinr_fixed
DEMF=ROOT/'datos/MDT05_Tres_Cantos_3x3km.tif'
SECTOR_E=442432.0; SECTOR_N=4497460.0; L=2990.0

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def scenario(separation=2000):
 with rasterio.open(DEMF) as d:
  assert str(d.crs)=='EPSG:25830' and d.res==(5.0,5.0) and d.bounds.left<=SECTOR_E-2.5 and d.bounds.right>=SECTOR_E+L+2.5 and d.bounds.bottom<=SECTOR_N-2.5 and d.bounds.top>=SECTOR_N+L+2.5, (d.crs,d.bounds)
  raw=d.read(1)
  assert d.nodata is None or not np.any(raw==d.nodata)
  assert raw.shape==(600,600) and np.isfinite(raw).all()
  c_e=d.transform.c+2.5;c_n=d.transform.f-2.5
 terr=GeoTerrain(raw.astype(float),c_e,c_n,5.,SECTOR_E,SECTOR_N)
 j=json.loads((ROOT/'datos/escenario_34ue.json').read_text());rr=j['radio_candidato']
 radio=Radio(rr['fc_hz'],rr['b_ch_hz'],rr['b_ul_eq_hz'],rr['p_ue_dbm'],rr['g_ue_dbi'],rr['g_uav_dbi'],rr['noise_figure_db'],rr['loss_misc_db'],rr['margin_cov_db'],SUBURBAN)
 original_xy=np.array([[u['x_m'],u['y_m']] for u in j['usuarios']],float)
 rates=np.array([u['r_ul_bps'] for u in j['usuarios']],float)
 xy=original_xy.copy()
 for a,b,center in [(0,17,((L-separation)/2,L/2)),(17,34,((L+separation)/2,L/2))]:
  xy[a:b,:] = original_xy[a:b,:]-original_xy[a:b,:].mean(axis=0)+center
 sc=Scenario(L,L,40,120,xy,rates,radio,terr)
 return sc,{'source_3km_sha256':sha(DEMF),'source_nominal_sha256':sha(ROOT/'datos/mdt05_sector.tif'),'source_bounds_utm':[442427,4497455,445427,4500455], 'modeled_bounds_utm':[SECTOR_E,SECTOR_N,SECTOR_E+L,SECTOR_N+L],'coordinate_system':'EPSG:25830','actual_modeled_side_m':L,'safety_buffer_m':5,'nominal_separation_m':separation,'group_means_m':[xy[:17].mean(axis=0).tolist(),xy[17:].mean(axis=0).tolist()],'users':34,'reference_rates_mbps':float(rates.sum()/1e6),'radio':rr}

if __name__=='__main__':
 sc,meta=scenario(2000);print(json.dumps(meta,indent=2,ensure_ascii=False));
 print('height bounds',sc.terrain.heights(sc.ue_xy_m).min(),sc.terrain.heights(sc.ue_xy_m).max());
 for x in [L/2, L/2-100,L/2+100]:
  for y in [L/2]:
   for h in [40,80,120]:
    score,ld,al=evaluate(sc,np.array([[x,y,h]]))
    print('K1',x,y,h,'served',al.m,'cov',ld.covered.any(axis=1).sum(),'rho',round(al.t,4),'snr_associated',np.nanmin(ld.snr_db[al.z.astype(bool)]) if al.m else 'na','score',round(score,6))
 for h in [40,80,120]:
  q=np.array([[sc.ue_xy_m[:17].mean(axis=0)[0],sc.ue_xy_m[:17].mean(axis=0)[1],h],[sc.ue_xy_m[17:].mean(axis=0)[0],sc.ue_xy_m[17:].mean(axis=0)[1],h]])
  score,ld,al=evaluate(sc,q);sinr=sinr_fixed(sc,q,al.z)
  print('K2 centroid',h,'served',al.m,'load',round(al.t,4),'SINR',sinr.passed,'sinrload',round(max(sinr.loads),4))
