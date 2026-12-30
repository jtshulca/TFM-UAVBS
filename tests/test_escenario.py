import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tfm_uavbs.escenario import load_config,run
from tfm_uavbs.campana import setup
from tfm_uavbs.core import links

def config(tmp_path):
    j=json.loads((ROOT/'datos/escenario_34ue.json').read_text())
    r=dict(j['radio_candidato'])
    r['environment']='suburbano'
    c=dict(mdt=str(ROOT/'datos/mdt05_sector.tif'),origen_utm_m=[443427,4498455],
           area={k:j['area'][k] for k in ('lx_m','ly_m','hmin_m','hmax_m')},
           altura_ue_m=0.0,radio={k:r[k] for k in ('fc_hz','b_ch_hz','b_ul_eq_hz','p_ue_dbm','g_ue_dbi','g_uav_dbi','noise_figure_db','loss_misc_db','margin_cov_db','environment')},
           busqueda=dict(max_k=3,semilla=2,maxiter=30,popsize=7),
           usuarios=j['usuarios'])
    return c

def put(tmp,c):
    p=tmp/'caso.json';p.write_text(json.dumps(c),encoding='utf-8');return p

def test_nominal_configurable_equivale_al_original(tmp_path):
    s,c,ids,r=load_config(put(tmp_path,config(tmp_path)))
    ref,_=setup(r,'definitivo')
    assert s.n==34 and s.k_lb==ref.k_lb==1
    np.testing.assert_allclose(s.ue_xy_m,ref.ue_xy_m)
    np.testing.assert_allclose(s.rates_bps,ref.rates_bps)
    q=np.array([[500.,500.,80.]])
    a,b=links(s,q),links(ref,q)
    np.testing.assert_array_equal(a.covered,b.covered)
    np.testing.assert_allclose(a.snr_db,b.snr_db,rtol=0,atol=1e-8)
    np.testing.assert_allclose(a.alpha,b.alpha,rtol=0,atol=1e-8)

def test_mdt_ampliado_y_altura(tmp_path):
    from tfm_uavbs.escenario_espacial import scenario
    ref,_=scenario(1000)
    c=config(tmp_path)
    c['mdt']=str(ROOT/'datos/MDT05_Tres_Cantos_3x3km.tif')
    c['origen_utm_m']=[ref.terrain.sector_e,ref.terrain.sector_n]
    c['area'].update(lx_m=2990,ly_m=2990)
    c['altura_ue_m']=1.5
    for u,xy in zip(c['usuarios'],ref.ue_xy_m):u.update(x_m=float(xy[0]),y_m=float(xy[1]))
    s,c,ids,r=load_config(put(tmp_path,c))
    assert (s.lx_m,s.ly_m,s.terrain.ue_height_m)==(2990,2990,1.5)
    np.testing.assert_allclose(s.ue_xy_m[17:].mean(0)-s.ue_xy_m[:17].mean(0),[1000,0],atol=1e-8)

def test_cota_supera_limite(tmp_path):
    c=config(tmp_path)
    for u in c['usuarios']:u['r_ul_bps']*=4
    c['busqueda']['max_k']=1
    r=run(put(tmp_path,c),tmp_path/'out')
    assert r['estado']=='cota_inferior_supera_limite_de_busqueda' and r['K_LB']==2 and r['K_encontrado'] is None

def test_mas_de_tres_uav(tmp_path):
    # Synthetic case, separate from the thesis: demands force four cells; compact domain keeps link quality high.
    c=config(tmp_path)
    c['origen_utm_m']=[443877,4498905]
    c['area'].update(lx_m=100,ly_m=100,hmin_m=80,hmax_m=120)
    c['altura_ue_m']=1.5
    c['usuarios']=[dict(id=f'U{i}',x_m=45+i*3,y_m=50,r_ul_bps=60_000_000) for i in range(4)]
    c['busqueda'].update(max_k=4,maxiter=1,popsize=5)
    r=run(put(tmp_path,c),tmp_path/'out')
    assert r['estado']=='minimo_certificado_SNR' and r['K_LB']==r['K_encontrado']==4
    assert len(r['estaciones'])==4 and r['usuarios_atendidos']==4
