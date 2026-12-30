"""Exploración discreta de 1764 posiciones: malla de 50 m y alturas AGL de 40 a 70 m."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

from tfm_uavbs.campana import setup,vary
from tfm_uavbs.core import links

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    s,_=setup(ROOT/'datos/mdt05_sector.tif','definitivo')
    s=vary(s,'altura_70')
    rows=[]
    for x in np.linspace(0,1000,21):
        for y in np.linspace(0,1000,21):
            for h in (40,50,60,70):
                l=links(s,[[x,y,h]])
                cov=int(l.covered[:,0].sum());load=float(l.alpha[:,0].sum()) if cov==s.n else None
                rows.append(dict(x_m=float(x),y_m=float(y),H_agl_m=h,cobertura=cov,recurso_requerido_si_cobertura_completa=load,servicio_completo=bool(load is not None and load<=1+1e-9)))
    summary=dict(malla_xy_m=list(np.linspace(0,1000,21)),alturas_agl_m=[40,50,60,70],candidatos=len(rows),max_cobertura=max(r['cobertura'] for r in rows),cobertura_completa=sum(r['cobertura']==s.n for r in rows),servicio_completo=sum(r['servicio_completo'] for r in rows))
    with (out/'malla_altura_70.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'malla_altura_70.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    assert summary['candidatos']==1764 and summary['max_cobertura']==33 and summary['servicio_completo']==0,summary
    print('Malla Hmax=70: 1764 candidatos, máximo 33 UE con cobertura, sin servicio completo.')
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else ROOT/'salidas/malla_altura_70')
