from pathlib import Path
import sys, json, csv, subprocess, os
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import scipy, rasterio
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent
SALIDA=Path(os.environ.get('TFM_REPRO_OUT',REPO/'salidas/verificacion')).resolve()
FIG=SALIDA/'Figuras'; DATA=SALIDA/'datos_derivados'
FIG.mkdir(parents=True,exist_ok=True); DATA.mkdir(parents=True,exist_ok=True)
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvout(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def close(a,b): np.testing.assert_allclose(a,b,rtol=0,atol=1e-8)
def verificar():
    hashes=load(REPO/'procedencia.json')['datos']
    v=Path(os.environ['TFM_CAMPAIGN_OUT'])
    s=c=sh=Path(os.environ['TFM_SPATIAL_OUT'])
    loss=Path(os.environ['TFM_LOSS_OUT'])
    logs=[]
    for mode in ['verificar']:
        p=subprocess.run([sys.executable,'-m','tfm_uavbs.ejecutar_campana','--modo',mode],cwd=REPO,check=True,capture_output=True,text=True); logs.append(p.stdout+p.stderr)
    from tfm_uavbs.campana import setup,vary
    from tfm_uavbs.core import links,ETA_MAX,ETA_MIN
    from tfm_uavbs.optimizer import evaluate
    from tfm_uavbs.allocation import solve
    from tfm_uavbs.verification import sinr_fixed
    from tfm_uavbs import escenario_espacial as m
    campana_resultados=load(v/'resultados.json')['results']; refs=load(v/'referencia_solo_cobertura.json')['results']
    sc0,_=setup(REPO/'datos/mdt05_sector.tif','definitivo')
    nblocked=0; pairs=0; linked=0; refok=0
    for r in campana_resultados:
        sc=vary(sc0,r['case']); q=np.asarray(r['positions']); z=np.asarray(r['associations'],bool); g=sc.terrain.paths_clear(sc.ue_xy_m,q,sc.radio.fc_hz)
        nblocked+=int((~g).sum()); pairs+=g.size; linked+=int(z.sum()); assert g[z].all()
    for r in refs:
        sc=vary(sc0,r['case']); q=np.asarray(r['history'][-1]['positions']); assert links(sc,q).covered.any(axis=1).all(); refok+=1
    assert (pairs,nblocked,linked)==(1326,115,1122)
    assert len(campana_resultados)==33 and sum(r['sinr_passed'] for r in campana_resultados)==31 and sum(not r['de_success'] for r in campana_resultados)==12
    h=load(c/'hUE_resultados.json'); p=load(c/'2km_results.json')
    new1=[r for r in h if r['test']=='new_DE']; new2=[r for r in p if r['test']=='new_DE']
    assert [r['seed'] for r in new1]==[2,7,19] and [r['seed'] for r in new2]==[2,7,19]
    maps=[]; spatial=[]; coords=[]; history=[]; checks=[]
    def scenario(sep,height,alt=False):
        sc,meta=m.scenario(sep); ter=replace(sc.terrain,ue_height_m=height)
        if alt: ter=replace(ter,origin_e=ter.origin_e+.5,origin_n=ter.origin_n-2.5)
        return replace(sc,terrain=ter)
    # Comprobar también las nueve búsquedas originales con hUE=0 y las
    # tres variantes de registro, sin incorporar sus figuras preliminares.
    prev=[]
    for f in sorted(s.glob('sep*_semilla*.json')):
        r=load(f)
        sc=scenario(r['separation'],0,'variante_registro' in f.name)
        q=np.asarray(r['positions_local'])
        score,ld,al=evaluate(sc,q,{'mip_rel_gap':1e-9})
        si=sinr_fixed(sc,q,al.z)
        assert al.status==0 and al.gap is not None and al.gap<1e-7
        assert al.m==r['served'] and int(ld.covered.any(axis=1).sum())==r['covered']
        close(al.t,r['load_max']);close(score,r['score'])
        assert bool(si.passed)==r['sinr_fixed']['passed']
        close(max(si.loads),r['sinr_fixed']['max_load'])
        assert r['input_meta']['source_3km_sha256']==m.sha(m.DEMF)
        prev.append(dict(archivo=f.name,served=al.m,covered=r['covered'],load_pct=100*al.t,sinr_pass=bool(si.passed)))
    assert len(prev)==12
    csvout(DATA/'sonda_h0_verificada.csv',prev)
    def verify(sc,q,expected,tag,seed,alt=False):
        q=np.asarray(q); score,ld,al=evaluate(sc,q,{'mip_rel_gap':1e-9}); si=sinr_fixed(sc,q,al.z)
        assert al.status==0; assert al.m==expected['served']; assert int(ld.covered.any(axis=1).sum())==expected['covered']; close(al.t,expected['load']); assert bool(si.passed)==expected.get('sinr_pass',bool(si.passed))
        row=dict(test=tag,seed=seed,K=len(q),covered=int(ld.covered.any(axis=1).sum()),served=int(al.m),load_pct=100*float(al.t),sinr_pass=bool(si.passed),snr_min=float(ld.snr_db[al.z.astype(bool)].min()),saturated=int((ld.spectral_eff[al.z.astype(bool)]>=ETA_MAX-1e-9).sum()))
        spatial.append(row); return ld,al,row
    for sep,recs in [(1000,new1),(2000,new2)]:
        sc=scenario(sep,1.5)
        for r in recs:
            q=r.get('position',r.get('positions')); ld,al,row=verify(sc,q,r,f'sep{sep}_DE_h1p5_K1',r['seed'])
            for gen,served,loadmax in r['history']: history.append(dict(separation_m=sep,seed=r['seed'],generation=gen,served=served,load_max=loadmax,objective=34-served+loadmax/35))
            if sep==1000 and r['seed']==2: maps.append((sep,sc,np.asarray(q),al.z.copy(),row))
            if sep==1000:
                sca=scenario(sep,1.5,True); _,lda,ala=evaluate(sca,np.asarray(q),{'mip_rel_gap':1e-9}); assert ala.m==34; checks.append(dict(test='registro_alt_1km',seed=r['seed'],served=int(ala.m),load_pct=100*float(ala.t)))
    for r in p:
        if r['test']=='fixed' and r['ue_height']=='ue1p5' and r['K']==2:
            sc=scenario(2000,1.5); q=np.asarray(r['positions']); ld,al,row=verify(sc,q,r,'sep2000_K2_reevaluado_h1p5',r['seed'])
            if r['seed']==2: maps.append((2000,sc,q,al.z.copy(),row))
    # Cálculo de referencia de centroides, con alturas comunes de 40 a 120 m.
    for sep,K in [(1000,1),(2000,2)]:
        for height in [0,1.5]:
            sc=scenario(sep,height); centers=[sc.ue_xy_m.mean(axis=0)] if K==1 else [sc.ue_xy_m[:17].mean(axis=0),sc.ue_xy_m[17:].mean(axis=0)]
            best=None
            for agl in range(40,121):
                q=np.array([[*xy,agl] for xy in centers]); score,ld,al=evaluate(sc,q,{'mip_rel_gap':1e-9}); row=dict(test=f'centroides_sep{sep}_h{height}',seed='-',K=K,covered=int(ld.covered.any(axis=1).sum()),served=int(al.m),load_pct=100*float(al.t),sinr_pass=bool(sinr_fixed(sc,q,al.z).passed),snr_min=float(ld.snr_db[al.z.astype(bool)].min()),saturated=int((ld.spectral_eff[al.z.astype(bool)]>=ETA_MAX-1e-9).sum()))
                if best is None or score<best[0]: best=(score,row,agl)
            spatial.append(best[1]); checks.append(dict(test=best[1]['test'],height_agl=best[2],served=best[1]['served'],load_pct=best[1]['load_pct']))
    # Prueba determinista de altura de antena en el nominal, con las posiciones  fijas.
    for r in campana_resultados:
        if r['case']=='nominal':
            q=np.asarray(r['positions']); sc=replace(sc0,terrain=replace(sc0.terrain,ue_height_m=1.5)); _,ld,al=evaluate(sc,q,{'mip_rel_gap':1e-9}); assert al.m==34; close(al.t,r['load_max']); checks.append(dict(test='nominal_h1p5_fijo',seed=r['seed'],served=int(al.m),load_pct=100*float(al.t)))
    # Exploración discreta: para K=1 no es necesario resolver MILP para decidir servicio completo.
    grids=[]; full_details=[]
    for height,alt in [(0,False),(1.5,False),(1.5,True)]:
        sc=scenario(2000,height,alt); count=0; feasible=0; req=[]
        for x in range(100,2990,200):
            for y in range(100,2990,200):
                for agl in [40,60,80,100,120]:
                    q=np.array([[x,y,agl]]); ld=links(sc,q); cov=int(ld.covered[:,0].sum()); total=float(ld.alpha[:,0].sum()) if cov==34 else None; count+=1
                    if total is not None:
                        req.append(total); feasible+=int(total<=1+1e-9)
                        _, _, al=evaluate(sc,q,{'mip_rel_gap':1e-9})
                        full_details.append(dict(ue_height_m=height,alternate_registration=alt,x_m=x,y_m=y,H_agl_m=agl,served=int(al.m),required_fraction=total,west_required_hz=float(ld.alpha[:17,0].sum()*sc.radio.b_ul_eq_hz),east_required_hz=float(ld.alpha[17:,0].sum()*sc.radio.b_ul_eq_hz),west_min_snr_db=float(ld.snr_db[:17,0].min()),east_min_snr_db=float(ld.snr_db[17:,0].min())))
                    grids.append(dict(ue_height_m=height,alternate_registration=alt,x_m=x,y_m=y,H_agl_m=agl,covered=cov,required_fraction_if_full=total))
        assert count==1125 and feasible==0; assert len(req)==(0 if height==0 else 1); checks.append(dict(test='malla_2km',height=height,alternate=alt,positions=count,full_coverage=len(req),full_service=feasible,min_required_pct=100*min(req) if req else None))
    csvout(DATA/'malla_2km.csv',grids)
    if full_details: csvout(DATA/'malla_2km_cobertura_completa.csv',full_details)
    # Shannon: mismo código matemático que el diagnóstico original; recálculo sobre las posiciones obtenidas.
    shrows=[]
    vals=[('nominal_seed2',sc0,np.asarray(next(r for r in campana_resultados if r['case']=='nominal' and r['seed']==2)['positions'])),('sep1000_K1_seed2',scenario(1000,0),np.asarray(load(s/'sep1000_K1_semilla2.json')['positions_local'])),('sep2000_K2_seed2',scenario(2000,0),np.asarray(load(s/'sep2000_K2_semilla2.json')['positions_local']))]
    for tag,sc,q in vals:
        ld=links(sc,q); geo=sc.terrain.paths_clear(sc.ue_xy_m,q,sc.radio.fc_hz)
        for beta in [1,.9,.75,.6]:
            gmin=10*np.log10(np.expm1(ETA_MIN/beta*np.log(2))); cov=geo & (ld.snr_db>=gmin+sc.radio.margin_cov_db); eta=np.minimum(ETA_MAX,beta*np.log2(1+10**(ld.snr_db/10))); coef=np.zeros_like(eta);np.divide(sc.rates_bps[:,None],eta*sc.radio.b_ul_eq_hz,out=coef,where=cov & (eta>0)); al=solve(cov,coef,{'mip_rel_gap':1e-9}); assert al.m==34; shrows.append(dict(geometry=tag,beta=beta,K=len(q),served=int(al.m),load_max_pct=100*float(al.t),threshold_snr_db=float(gmin)))
    csvout(DATA/'shannon_verificado.csv',shrows)
    lossrows=[]
    for f in sorted(loss.glob('de_L23_K*json')):
        r=load(f); sc=replace(sc0,radio=replace(sc0.radio,loss_misc_db=23)); q=np.asarray(r['positions']); _,ld,al=evaluate(sc,q,{'mip_rel_gap':1e-9});si=sinr_fixed(sc,q,al.z);close(al.t,r['load_max']);assert al.m==r['served'] and int(ld.covered.any(axis=1).sum())==r['covered']==34 and bool(si.passed)==r['sinr_check']['passed']; lossrows.append(dict(seed=r['seed'],K=r['k'],covered=r['covered'],served=r['served'],load_pct=100*float(al.t),sinr_pass=bool(si.passed)))
    csvout(DATA/'perdida_23dB_verificada.csv',lossrows)
    csvout(DATA/'resultados_espaciales.csv',spatial); csvout(DATA/'historial_DE.csv',history)
    # Coordenadas de las geometrías verificadas para las figuras definitivas.
    for sep,sc,q,z,row in maps:
        for j,station in enumerate(q):
            for i in np.flatnonzero(z[:,j]):
                coords.append(dict(separation_m=sep,seed=2,ue_id=i+1,x_m=float(sc.ue_xy_m[i,0]),y_m=float(sc.ue_xy_m[i,1]),station=j+1,station_x_m=float(station[0]),station_y_m=float(station[1]),station_H_agl_m=float(station[2])))
    csvout(DATA/'coordenadas_figura_espacial.csv',coords)
    # Datos resumidos  para reproducir tablas y verificar equivalencia de demandas.
    rows=[]
    for case in dict.fromkeys(r['case'] for r in campana_resultados):
        rr=[r for r in campana_resultados if r['case']==case]; ref=[r for r in refs if r['case']==case];rows.append(dict(case=case,K_found=rr[0]['k'],K_LB=rr[0]['k_lb'],K_coverage=ref[0]['k_coverage_found'],load_mean_pct=100*float(np.mean([r['load_max'] for r in rr])),sinr_pass=sum(r['sinr_passed'] for r in rr),de_success=sum(r['de_success'] for r in rr)))
    csvout(DATA/'resumen_verificado.csv',rows)
    dump(DATA/'verificacion.json',dict(versions=dict(numpy=np.__version__,scipy=scipy.__version__,rasterio=rasterio.__version__,matplotlib=matplotlib.__version__),input_data_sha256=hashes,sonda_h0_recalculated=len(prev),campana_principal=33,referencias_cobertura=refok,pairs=pairs,blocked=nblocked,associated=linked,shannon_recalculated=len(shrows),loss_fixed_recalculated=len(lossrows),checks=checks))
    (DATA/'regresion.txt').write_text(''.join(logs),encoding='utf-8')
    print('Verificación terminada:',FIG)

if __name__=='__main__':
    verificar()

# Generar las figuras a partir de los CSV calculados.
    subprocess.run([sys.executable, "-m", "tfm_uavbs.figuras_espaciales", str(SALIDA)], check=True,cwd=REPO)
