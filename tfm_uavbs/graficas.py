"""Gráficas de la campaña principal."""
import json
from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tfm_uavbs.campana import OUT,setup,vary
from tfm_uavbs.figuras import map_association
ROOT=Path(__file__).resolve().parents[1]

def guardar(fig,nombre):
    fig.tight_layout()
    fig.savefig(OUT/(nombre+'.png'),dpi=180)
    fig.savefig(OUT/(nombre+'.pdf'))
    plt.close(fig)

def generar():
    data=json.loads((OUT/'resultados.json').read_text(encoding='utf-8'))
    assert data['status']=='COMPLETE'
    rr=data['results']
    factors=[.5,1.,2.,3.,4.]; names=['demanda_x0.5','nominal','demanda_x2','demanda_x3','demanda_x4']
    k=[np.mean([r['k'] for r in rr if r['case']==tag]) for tag in names]
    loads=[np.mean([r['load_max'] for r in rr if r['case']==tag])*100 for tag in names]
    fig,ax=plt.subplots(figsize=(7,4.4));ax.plot(factors,k,'o-');ax.set(xticks=factors,xlabel='Factor de demanda',ylabel='Número medio de UAV-BS',title='Dimensionamiento según demanda');ax.grid(alpha=.25);guardar(fig,'demanda_k')
    fig,ax=plt.subplots(figsize=(7,4.4));ax.plot(factors,loads,'o-');ax.set(xticks=factors,xlabel='Factor de demanda',ylabel='Carga máxima media (%)',title='Ocupación según demanda');ax.grid(alpha=.25);guardar(fig,'demanda_ocupacion')
    tags=['nominal','A2G_urbano','altura_70','altura_90','separacion_280','separacion_650','separacion_800'];labels=['Suburbano','Urbano','Hmax 70 m','Hmax 90 m','Sep. 280 m','Sep. 650 m','Sep. 800 m']
    vals=[np.mean([r['load_max'] for r in rr if r['case']==t])*100 for t in tags]
    fig,ax=plt.subplots(figsize=(9,4.6));ax.bar(range(len(tags)),vals);ax.set(xticks=range(len(tags)),xticklabels=labels,ylabel='Carga máxima media (%)',title='Sensibilidad sobre el terreno real');ax.tick_params(axis='x',labelrotation=23);ax.grid(axis='y',alpha=.2);guardar(fig,'sensibilidad_ocupacion')
    s,_=setup(ROOT/'datos/mdt05_sector.tif','definitivo')
    r=next(x for x in rr if x['case']=='separacion_800' and x['seed']==2)
    map_association(vary(s,'separacion_800'),r,'separacion_800')
    print('Gráficas complementarias creadas')
if __name__=='__main__':generar()
