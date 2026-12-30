"""Comprobación de geometría y perfiles sobre el MDT05."""
from pathlib import Path
import os
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tfm_uavbs.campana import setup,vary,OUT
from tfm_uavbs.core import links,geometry
from dataclasses import replace

def ejecutar():
    path=OUT/'resultados.json'
    data=json.loads(path.read_text(encoding='utf-8'))
    if data['status']!='COMPLETE': raise ValueError('Campaña incompleta')
    sc,_=setup(Path(__file__).resolve().parents[1]/'datos'/'mdt05_sector.tif','definitivo')
    resumen=[]
    for r in data['results']:
        s=vary(sc,r['case'])
        pos=np.asarray(r['positions']); z=np.asarray(r['associations']); ii,jj=np.where(z==1)
        # geometría independiente para cada configuración
        terrain=links(s,pos).snr_db
        flat=links(replace(s,terrain=None),pos).snr_db
        dsnr=(terrain-flat)[ii,jj]
        blocks=0;fresnel_intrusions=0;min_clearance=float('inf')
        for i,j in zip(ii,jj):
            xy=s.ue_xy_m[i];q=pos[j]
            tau=np.linspace(.02,.98,97)
            points=xy[None,:]*(1-tau[:,None])+q[None,:2]*tau[:,None]
            floor=s.terrain.heights(points)
            zu=float(s.terrain.heights([xy])[0]);zv=float(s.terrain.heights([q[:2]])[0])+q[2]
            ray=zu+(zv-zu)*tau
            clear=ray-floor
            length=np.hypot(np.linalg.norm(q[:2]-xy),zv-zu)
            radius=np.sqrt(299792458/3.5e9*length*tau*(1-tau))
            blocks+=bool(np.any(clear<0))
            fresnel_intrusions+=bool(np.any(clear<.6*radius))
            min_clearance=min(min_clearance,float(clear.min()))
        resumen.append({'case':r['case'],'seed':r['seed'],'links':len(ii),'blocked_dtm':blocks,'fresnel_60_intrusions':fresnel_intrusions,'min_clearance_m':min_clearance,'max_abs_snr_different_db':float(np.max(np.abs(dsnr)))})
    with (OUT/'perfiles_y_efecto_relieve.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(resumen[0]));w.writeheader();w.writerows(resumen)
    t=sc.terrain
    fig,ax=plt.subplots(figsize=(9,4.6))
    for a,b,name in [((0,500),(1000,500),'Oeste-Este'),((500,0),(500,1000),'Sur-Norte'),((0,0),(1000,1000),'Diagonal SO-NE')]:
        tau=np.linspace(0,1,300)
        xy=np.asarray(a)[None,:]*(1-tau[:,None])+np.asarray(b)[None,:]*tau[:,None]
        ax.plot(tau*np.linalg.norm(np.asarray(b)-a),t.heights(xy),label=name)
    ax.set(xlabel='Distancia horizontal (m)',ylabel='Altitud ortométrica MDT05 (m)',title='Perfiles del terreno en el sector georreferenciado')
    ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(OUT/'perfiles_terreno.png',dpi=170);fig.savefig(OUT/'perfiles_terreno.pdf');plt.close(fig)
    return resumen
if __name__=='__main__':
    a=ejecutar();print('Perfiles verificados:',len(a),'enlaces bloqueados:',sum(x['blocked_dtm'] for x in a))
