"""Configuración y dimensionamiento de un escenario de usuario."""
from pathlib import Path
from dataclasses import asdict
import csv, hashlib, json, math, sys, os
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds
ROOT = Path(__file__).resolve().parents[1]

from tfm_uavbs.core import Scenario, Radio, SUBURBAN, URBAN, ETA_MAX
from tfm_uavbs.terrain import GeoTerrain
from tfm_uavbs.optimizer import dimension
from tfm_uavbs.verification import sinr_fixed

def write_json(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def load_config(path):
    path = Path(path).resolve()
    cfg=json.loads(path.read_text(encoding='utf-8'))
    area=cfg['area']; e,n=map(float,cfg['origen_utm_m'])
    lx,ly,hmin,hmax=[float(area[k]) for k in ('lx_m','ly_m','hmin_m','hmax_m')]
    h_ue=float(cfg['altura_ue_m'])
    if not all(map(math.isfinite,[e,n,lx,ly,hmin,hmax,h_ue])) or min(lx,ly,hmin)<=0 or hmax<hmin or h_ue<0:
        raise ValueError('Dominio o alturas no válidos')
    raster=(path.parent/cfg['mdt']).resolve()
    with rasterio.open(raster) as ds:
        tr=ds.transform
        if ds.crs is None or ds.crs.to_epsg()!=25830 or ds.count!=1 or tr.b!=0 or tr.d!=0 or tr.a!=5 or tr.e!=-5:
            raise ValueError('Se requiere MDT de banda única, EPSG:25830, norte arriba, resolución 5 m')
        # Extent incl. one surrounding pixel where available; interpolation requires domain corners within pixel centers.
        w=from_bounds(e,n,e+lx,n+ly,tr)
        c0=max(0,math.floor(w.col_off)-1); r0=max(0,math.floor(w.row_off)-1)
        c1=min(ds.width,math.ceil(w.col_off+w.width)+1);r1=min(ds.height,math.ceil(w.row_off+w.height)+1)
        if c0>=c1 or r0>=r1:raise ValueError('Dominio fuera del MDT')
        win=Window(c0,r0,c1-c0,r1-r0)
        data=ds.read(1,window=win,masked=True)
        if np.any(np.ma.getmaskarray(data)) or not np.isfinite(data.data).all():
            raise ValueError('MDT contiene nodata o cotas no finitas en el dominio')
        x0,y0=ds.window_transform(win) * (0.5,0.5)
        terrain=GeoTerrain(data.data.astype(float),x0,y0,5.,e,n,h_ue)
        terrain.heights([[0,0],[lx,ly],[0,ly],[lx,0]])
    radio_cfg=dict(cfg['radio'])
    env=radio_cfg.pop('environment','suburbano')
    if env not in ('suburbano','urbano'):raise ValueError('environment: suburbano o urbano')
    radio=Radio(**radio_cfg,environment=SUBURBAN if env=='suburbano' else URBAN)
    if 'usuarios' not in cfg:
        cfg['usuarios']=json.loads((path.parent/cfg['usuarios_archivo']).read_text(encoding='utf-8'))['usuarios']
    cfg.pop('usuarios_archivo',None)
    u=cfg['usuarios']; ids=[str(x['id']) for x in u]
    if not ids or len(ids)!=len(set(ids)):raise ValueError('Identificadores UE vacíos o duplicados')
    sc=Scenario(lx,ly,hmin,hmax,np.array([[x['x_m'],x['y_m']] for x in u]),np.array([x['r_ul_bps'] for x in u]),radio,terrain)
    terrain.heights(sc.ue_xy_m)
    b=cfg['busqueda']
    for k in ('semilla','maxiter','popsize'):
        if type(b[k]) is not int or b[k]<(0 if k=='semilla' else 1):raise ValueError(f'{k} debe ser entero válido')
    if b['max_k'] is not None and (type(b['max_k']) is not int or b['max_k']<1):raise ValueError('max_k debe ser entero positivo o null')
    # Preserve the input parameters and exact MDT digest for traceability.
    return sc,cfg,ids,raster

def run(path,out):
    sc,cfg,ids,raster=load_config(path)
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    b=cfg['busqueda']; cap=min(sc.n,b['max_k']) if b['max_k'] is not None else sc.n
    result=dict(usuarios=sc.n,demanda_total_bps=float(sc.rates_bps.sum()),K_LB=sc.k_lb,K_max_efectivo=cap,
                maximo_teorico_celda_bps=sc.radio.b_ul_eq_hz*ETA_MAX,
                semilla=b['semilla'],maxiter=b['maxiter'],popsize=b['popsize'],
                mdt_sha256=hashlib.sha256(raster.read_bytes()).hexdigest(),
                mdt_nombre=raster.name,radio=asdict(sc.radio),origen_utm_m=cfg['origen_utm_m'])
    snapshot=dict(cfg)
    try: snapshot['mdt']=os.path.relpath(raster,out)
    except ValueError: snapshot['mdt']=str(raster)
    write_json(out/'configuracion_utilizada.json',snapshot)
    if np.any(sc.rates_bps>sc.radio.b_ul_eq_hz*ETA_MAX*(1+1e-12)):
        result.update(estado='demanda_individual_supera_capacidad_teorica',K_encontrado=None)
    elif sc.k_lb>cap:
        result.update(estado='cota_inferior_supera_limite_de_busqueda',K_encontrado=None)
    else:
        runs=dimension(sc,seed=b['semilla'],maxiter=b['maxiter'],popsize=b['popsize'],max_k=cap,milp_options={'mip_rel_gap':1e-9})
        d=runs[-1]; full=d.allocation.m==sc.n
        # A partial result is not a dimensioning solution. Report the final attempted configuration explicitly.
        result.update(estado=('minimo_certificado_SNR' if d.certified_minimum_k else 'menor_K_encontrado_SNR') if full else 'sin_servicio_completo_en_busqueda',
                      K_encontrado=d.k if full else None,K_ultima_configuracion=d.k,
                      minimo_certificado_SNR=d.certified_minimum_k,usuarios_atendidos=d.allocation.m,
                      carga_maxima_pct=100*d.allocation.t,usuarios_con_cobertura=int(d.link_data.covered.any(axis=1).sum()),
                      historial_K=[dict(K=a.k,atendidos=a.allocation.m,carga_maxima_pct=100*a.allocation.t,
                                         evaluaciones=a.evaluations,generaciones=a.iterations,DE_convergencia=a.de_success,MILP_gap=a.allocation.gap) for a in runs])
        z=d.allocation.z; si=sinr_fixed(sc,d.positions,z)
        ter=sc.terrain
        result.update(SINR_servicio_completo=bool(si.passed),cargas_SINR_pct=(100*si.loads).tolist(),
                      estaciones=[dict(id=j+1,x_m=float(q[0]),y_m=float(q[1]),altura_AGL_m=float(q[2]),
                                      este_utm_m=float(ter.sector_e+q[0]),norte_utm_m=float(ter.sector_n+q[1]),
                                      cota_ortometrica_m=float(ter.heights([q[:2]])[0]+q[2]),carga_pct=float(100*d.allocation.load[j])) for j,q in enumerate(d.positions)])
        with (out/'asociaciones.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['id_ue','x_m','y_m','r_ul_bps','id_uav_bs','SNR_dB','SINR_dB','recurso_pct'])
            for i,uid in enumerate(ids):
                assigned=np.flatnonzero(z[i]); common=[uid,*sc.ue_xy_m[i],sc.rates_bps[i]]
                if len(assigned):
                    j=assigned[0];w.writerow([*common,j+1,d.link_data.snr_db[i,j],si.sinr_db[i,j],100*d.link_data.alpha[i,j]])
                else:w.writerow([*common,'','','',''])
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
        t=ter; h=t.height; extent=[t.origin_e-2.5-t.sector_e,t.origin_e+5*(h.shape[1]-.5)-t.sector_e,t.origin_n-5*(h.shape[0]-.5)-t.sector_n,t.origin_n+2.5-t.sector_n]
        im=ax.imshow(h,extent=extent,cmap='terrain',origin='upper');fig.colorbar(im,ax=ax,label='Cota MDT (m)')
        ax.scatter(*sc.ue_xy_m.T,s=20,color='black',label='UE')
        for j,q in enumerate(d.positions):
            color=plt.get_cmap('tab10')(j%10)
            ax.scatter(*q[:2],marker='^',s=90,color=color,edgecolor='black',zorder=4,label=f'UAV-BS {j+1}: {q[2]:.1f} m AGL')
            for i in np.flatnonzero(z[:,j]):ax.plot([q[0],sc.ue_xy_m[i,0]],[q[1],sc.ue_xy_m[i,1]],color=color,alpha=.55,lw=.8)
        ax.set(xlim=(0,sc.lx_m),ylim=(0,sc.ly_m),xlabel='Este local (m)',ylabel='Norte local (m)',title=f'{d.allocation.m}/{sc.n} UE atendidos bajo SNR · K evaluado = {d.k}')
        ax.set_aspect('equal');ax.legend(fontsize=8);fig.savefig(out/'despliegue.png',dpi=180);plt.close(fig)
    write_json(out/'resultado.json',result)
    print(f"{result['estado']} | K_LB={sc.k_lb} | K encontrado={result['K_encontrado']} | {out}")
    return result
