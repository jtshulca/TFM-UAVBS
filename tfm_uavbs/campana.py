"""Campaña principal georreferenciada del caso de estudio."""
import argparse,csv,hashlib,json,platform,sys,time,os
from pathlib import Path
from dataclasses import asdict,replace
import numpy as np,scipy,rasterio
from rasterio.windows import from_bounds
from rasterio.transform import xy
ROOT=Path(__file__).resolve().parents[1]

from tfm_uavbs.core import Radio,Scenario,SUBURBAN,URBAN,links,geometry,GAMMA_MIN_DB
from tfm_uavbs.terrain import GeoTerrain
from tfm_uavbs.optimizer import dimension
from tfm_uavbs.verification import sinr_fixed

DE={'maxiter':30,'popsize':7,'polish':False,'tol':0.,'atol':0.,'max_k':3}
MILP={'mip_rel_gap':1e-9};SEEDS=(2,7,19)
# Sector seleccionado en el entorno de Tres Cantos; incendio y posiciones UE hipotéticos.
# No se afirma que pertenezca al perímetro histórico quemado sin evidencia cartográfica específica.
SECTORS={'definitivo':(443427.,4498455.)}
OUT=Path(os.environ.get('TFM_CAMPAIGN_OUT',str(ROOT/'salidas/campana')))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare_terrain(raster,sector):
    with rasterio.open(raster) as ds:
        if str(ds.crs)!='EPSG:25830' or ds.count!=1 or ds.res!=(5.0,5.0):raise ValueError('MDT05 incompatible')
        E,N=sector
        # 20m de margen para interpolar hasta los bordes del dominio [0,1000]^2
        win=from_bounds(E-20,N-20,E+1020,N+1020,ds.transform).round_offsets().round_lengths()
        raw=ds.read(1,window=win,boundless=True,fill_value=ds.nodata).astype(float)
        if np.any(raw==ds.nodata) or not np.all(np.isfinite(raw)): raise ValueError('Hay nodata en el sector')
        wtransform=ds.window_transform(win)
        xx,yy=xy(wtransform,0,0,offset='center')
        return GeoTerrain(raw,float(xx),float(yy),5.,E,N),{'epsg':25830,'resolution_m':5.,'sector_origin_utm':[E,N],'min_m':float(raw.min()),'max_m':float(raw.max()),'range_m':float(np.ptp(raw)),'shape':list(raw.shape),'source_sha256':sha(raster)}

def setup(raster,sector_name):
    j=json.loads((ROOT/'datos'/'escenario_34ue.json').read_text()); r=j['radio_candidato']; ar=j['area']
    radio=Radio(r['fc_hz'],r['b_ch_hz'],r['b_ul_eq_hz'],r['p_ue_dbm'],r['g_ue_dbi'],r['g_uav_dbi'],r['noise_figure_db'],r['loss_misc_db'],r['margin_cov_db'],SUBURBAN)
    ter,meta=prepare_terrain(raster,SECTORS[sector_name]); uu=j['usuarios']; xy=np.array([[u['x_m'],u['y_m']] for u in uu]);rates=np.array([u['r_ul_bps'] for u in uu]); s=Scenario(ar['lx_m'],ar['ly_m'],ar['hmin_m'],ar['hmax_m'],xy,rates,radio,ter)
    return s,meta

def vary(s,tag):
    if tag=='nominal':return s
    if tag=='demanda_x2':return replace(s,rates_bps=s.rates_bps*2)
    if tag=='demanda_x3':return replace(s,rates_bps=s.rates_bps*3)
    if tag=='demanda_x4':return replace(s,rates_bps=s.rates_bps*4)
    if tag=='demanda_x0.5':return replace(s,rates_bps=s.rates_bps*.5)
    if tag=='A2G_urbano':return replace(s,radio=replace(s.radio,environment=URBAN))
    if tag=='altura_70':return replace(s,hmax_m=70.)
    if tag=='altura_90':return replace(s,hmax_m=90.)
    if tag in ('separacion_280','separacion_650','separacion_800'):
        delta=(int(tag.split('_')[1])-480)/2;v=s.ue_xy_m.copy();v[:17,0]-=delta;v[17:,0]+=delta
        return replace(s,ue_xy_m=v)
    raise ValueError(tag)

def record(sc,case,seed):
    tick=time.perf_counter()
    hist=dimension(sc,seed=seed,maxiter=DE['maxiter'],popsize=DE['popsize'],max_k=DE['max_k'],milp_options=MILP)
    last=hist[-1]; pos=last.positions; z=last.allocation.z
    if last.allocation.m!=sc.n or last.allocation.status!=0 or np.any(last.allocation.load>1+1e-8):raise AssertionError('Sin solución completa')
    data=links(sc,pos); si=sinr_fixed(sc,pos,z); it,jt=np.where(z==1)
    ground_u=sc.terrain.heights(sc.ue_xy_m);ground_b=sc.terrain.heights(pos[:,:2]);
    out={'case':case,'seed':seed,'k_lb':sc.k_lb,'k':last.k,'certified_k':bool(last.certified_minimum_k),'served':last.allocation.m,'load_max':float(last.allocation.t),'t_solver_slack':float(last.allocation.t_solver_slack),'loads':last.allocation.load.tolist(),'positions':pos.tolist(),'positions_utm_orthometric':[[float(sc.terrain.sector_e+p[0]),float(sc.terrain.sector_n+p[1]),float(ground_b[h]+p[2])] for h,p in enumerate(pos)],'ue_utm_ground':[[float(sc.terrain.sector_e+p[0]),float(sc.terrain.sector_n+p[1]),float(ground_u[h])] for h,p in enumerate(sc.ue_xy_m)],'associations':z.tolist(),'snr_assigned_min_db':float(data.snr_db[it,jt].min()),'sinr_passed':bool(si.passed),'sinr_loads':si.loads.tolist(),'sinr_assigned_min_db':float(si.sinr_db[it,jt].min()),'de_success':bool(last.de_success),'de_iterations':int(last.iterations),'de_evaluations':int(sum(d.evaluations for d in hist)),'milp_status':int(last.allocation.status),'milp_gap':last.allocation.gap,'elapsed_s':round(time.perf_counter()-tick,3),'k_history':[{'k':d.k,'served':int(d.allocation.m),'load_max':float(d.allocation.t),'de_success':bool(d.de_success),'milp_status':int(d.allocation.status),'gap':d.allocation.gap} for d in hist]}
    return out

def draw(s,records,metadata):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    terr=s.terrain; h=terr.height
    fig,ax=plt.subplots(figsize=(9,7))
    img=ax.imshow(h,origin='upper',extent=(terr.origin_e-2.5,terr.origin_e+5*(h.shape[1]-.5),terr.origin_n-5*(h.shape[0]-.5),terr.origin_n+2.5),cmap='gist_earth',alpha=.95)
    cb=fig.colorbar(img,ax=ax,fraction=.045,pad=.03);cb.set_label('Cota MDT05 ortométrica (m)')
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((terr.sector_e,terr.sector_n),1000,1000,fill=False,color='black',lw=2))
    x=s.ue_xy_m[:,0]+terr.sector_e;y=s.ue_xy_m[:,1]+terr.sector_n
    ax.scatter(x,y,marker='.',s=55,c='navy',label='34 UE sintéticos georreferenciados')
    for r in records:
        if r['case']!='nominal' or r['seed']!=2:continue
        q=np.array(r['positions']);bx=q[:,0]+terr.sector_e;by=q[:,1]+terr.sector_n
        ax.scatter(bx,by,marker='^',c='crimson',s=150,label='UAV-BS (SNR)')
        for k,(bx0,by0) in enumerate(zip(bx,by)):ax.annotate(f'BS{k+1}, H_AGL={q[k,2]:.1f} m',(bx0,by0),xytext=(8,8),textcoords='offset points')
    ax.set(xlabel='Easting ETRS89 / UTM 30N (m)',ylabel='Northing ETRS89 / UTM 30N (m)',title='Sector real MDT05 y escenarios sintéticos de intervención')
    ax.ticklabel_format(style='plain',useOffset=False,axis='both');ax.legend(loc='upper right',fontsize=8);fig.tight_layout();fig.savefig(OUT/'mapa_geografico.png',dpi=175);fig.savefig(OUT/'mapa_geografico.pdf');plt.close(fig)

def main():
    a=argparse.ArgumentParser();a.add_argument('--raster',default=str(ROOT/'datos'/'mdt05_sector.tif'));a.add_argument('--sector',default='definitivo',choices=SECTORS);a.add_argument('--modo',choices=['rapido','completo'],default='completo');args=a.parse_args()
    s,meta=setup(args.raster,args.sector);OUT.mkdir(exist_ok=True)
    scenarios=['nominal','demanda_x4'] if args.modo=='rapido' else ['demanda_x0.5','nominal','demanda_x2','demanda_x3','demanda_x4','A2G_urbano','altura_70','altura_90','separacion_280','separacion_650','separacion_800']
    seeds=SEEDS
    run={'status':'RUNNING','source':'MDT05 IGN/CNIG','sector':args.sector,'raster_metadata':meta,'de_config':DE,'milp_config':MILP,'seeds':seeds,'scenarios':scenarios,'versions':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'rasterio':rasterio.__version__},'results':[]}
    path=OUT/'resultados.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf-8'))
        if old.get('status')=='COMPLETE': raise FileExistsError('La campaña completa ya existe; no se sobreescribe')
        if old['sector']!=args.sector or old['scenarios']!=scenarios or old['raster_metadata']['source_sha256']!=meta['source_sha256']:
            raise ValueError('No se puede reanudar: ha cambiado el escenario, MDT o campaña')
        run=old
        print('REANUDANDO desde',len(run['results']),'registros verificados de entrada',flush=True)
    done={(v['case'],v['seed']) for v in run['results']}
    for name in scenarios:
        for seed in seeds:
            if (name,seed) in done: continue
            rec=record(vary(s,name),name,seed)
            run['results'].append(rec)
            # archivo temporal+replace atómico contra interrupciones
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(run,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
            tmp.replace(path)
            print(name,seed,'K',rec['k'],'SINR',rec['sinr_passed'],'t',rec['elapsed_s'],flush=True)
    run['status']='COMPLETE';path.write_text(json.dumps(run,indent=2,ensure_ascii=False,allow_nan=False))
    draw(s,run['results'],meta)
    with (OUT/'resumen.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['case','seed','k_lb','k','served','load_max','snr_assigned_min_db','sinr_passed','de_success','milp_gap','elapsed_s']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in run['results'])
    with (OUT/'usuarios_georreferenciados.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['id','e_utm30','n_utm30','z_ortometrica_m','r_ul_bps','origen']);
        for i,(p,rate) in enumerate(zip(s.ue_xy_m,s.rates_bps)):
            w.writerow([f'UE{i+1:02d}',s.terrain.sector_e+p[0],s.terrain.sector_n+p[1],float(s.terrain.heights([p])[0]),rate,'posicion sintetica'])
    print('CAMPAÑA COMPLETA:',len(run['results']))
if __name__=='__main__':main()
