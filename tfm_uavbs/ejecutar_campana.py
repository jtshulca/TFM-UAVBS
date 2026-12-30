"""Punto de entrada único. python main.py --modo completo|verificar|pruebas|figuras"""
import argparse,subprocess,sys,json,csv,hashlib,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RASTER=ROOT/'datos/mdt05_sector.tif'
OUT=Path(os.environ.get('TFM_CAMPAIGN_OUT',ROOT/'salidas/campana'))

def call(*args):
    print('>',sys.executable,*args,flush=True)
    subprocess.run([sys.executable,*map(str,args)],cwd=ROOT,check=True)

def comprobar():
    from tfm_uavbs.campana import setup,vary
    from tfm_uavbs.core import links
    from tfm_uavbs.verification import sinr_fixed
    import numpy as np
    data=json.loads((OUT/'resultados.json').read_text(encoding='utf-8'))
    assert data['status']=='COMPLETE' and len(data['results'])==33
    assert len({(r['case'],r['seed']) for r in data['results']})==33
    sc,metadata=setup(RASTER,'definitivo')
    from rasterio import open as raster_open
    ortho=ROOT/'datos/pnoa_sector.tif'
    with raster_open(ortho) as ds:
        assert str(ds.crs)=='EPSG:25830' and ds.count==3
        b=ds.bounds
        assert np.allclose([b.left,b.bottom,b.right,b.top],[sc.terrain.sector_e,sc.terrain.sector_n,sc.terrain.sector_e+1000,sc.terrain.sector_n+1000],atol=1e-8,rtol=0)
        u=sc.ue_xy_m+np.array([sc.terrain.sector_e,sc.terrain.sector_n])
        assert np.all((u[:,0]>b.left)&(u[:,0]<b.right)&(u[:,1]>b.bottom)&(u[:,1]<b.top))
    orig=json.loads((ROOT/'datos/origen_ortofoto.json').read_text())
    assert orig['incluido_sha256']==hashlib.sha256(ortho.read_bytes()).hexdigest()

    assert data['raster_metadata']['source_sha256']==hashlib.sha256(RASTER.read_bytes()).hexdigest()
    for r in data['results']:
        s=vary(sc,r['case']);p=np.asarray(r['positions']);z=np.asarray(r['associations'])
        l=links(s,p);idx,jdx=np.where(z==1)
        assert len(idx)==34 and np.all(z.sum(axis=1)==1) and np.all(l.covered[idx,jdx])
        rho=(l.alpha*z).sum(axis=0)
        np.testing.assert_allclose(rho,r['loads'],atol=1e-8,rtol=0)
        si=sinr_fixed(s,p,z)
        np.testing.assert_allclose(si.loads,r['sinr_loads'],atol=1e-8,rtol=0)
        assert bool(si.passed)==r['sinr_passed']
        assert r['milp_status']==0 and r['milp_gap']==0
    base=json.loads((OUT/'referencia_solo_cobertura.json').read_text())
    assert len(base['results'])==33 and all(r['covered']==34 for r in base['results'])
    profile=list(csv.DictReader((OUT/'perfiles_y_efecto_relieve.csv').open()))
    assert len(profile)==33
    print('VERIFICACIÓN CORRECTA: 33/33 casos, 33/33 referencias, asociaciones, cargas, SINR y perfiles')

def registrar_figuras():
    archivos=sorted([*OUT.glob('*.png'),*OUT.glob('*.pdf')])
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in archivos}
    (OUT/'manifest_figuras.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description='Evaluación geográfica')
    p.add_argument('--modo',choices=['completo','verificar','pruebas','figuras'],default='completo')
    p.add_argument('--salida',help='Carpeta de resultados')
    a=p.parse_args()
    global OUT
    if a.salida:
        OUT=(ROOT/a.salida).resolve()
    elif a.modo=='completo' and (OUT/'resultados.json').exists():
        OUT=ROOT/'salidas/campana_recalculada'
    os.environ['TFM_CAMPAIGN_OUT']=str(OUT)
    if a.modo=='pruebas':
        call('-m','pytest','-q','tests')
        return
    if a.modo=='completo':
        if (OUT/'resultados.json').exists() and json.loads((OUT/'resultados.json').read_text()).get('status')=='COMPLETE':
            raise SystemExit('Resultados completos existentes: utiliza --modo verificar; no se sobreescriben')
        call('-m','tfm_uavbs.campana','--raster',RASTER,'--sector','definitivo','--modo','completo')
        call('-m','tfm_uavbs.referencia',RASTER)
        call('-m','tfm_uavbs.auditoria')
        call('-m','tfm_uavbs.figuras',RASTER)
        call('-m','tfm_uavbs.graficas')
        comprobar()
        registrar_figuras()
    elif a.modo=='figuras':
        call('-m','tfm_uavbs.figuras',RASTER);call('-m','tfm_uavbs.graficas');call('-m','tfm_uavbs.auditoria');registrar_figuras()
    elif a.modo=='verificar': comprobar()
if __name__=='__main__':main()
