"""Regresiones integradas sobre resultados finales y submalla real incluida."""
import json,hashlib,csv
from pathlib import Path
import numpy as np
import pytest
from tfm_uavbs.campana import ROOT,setup,vary,OUT,SEEDS,DE
from tfm_uavbs.core import links,GAMMA_MIN_DB
from tfm_uavbs.verification import sinr_fixed
from pyproj import Transformer

CLIP=ROOT/'datos/mdt05_sector.tif'

@pytest.fixture(scope='module')
def evidence():
    if not (OUT/"resultados.json").is_file():
        pytest.skip("Requiere ejecutar la campaña completa")
    d=json.loads((OUT/'resultados.json').read_text())
    s,meta=setup(CLIP,'definitivo')
    return d,s

def test_33_full_evidence(evidence):
    d,s=evidence
    assert d['status']=='COMPLETE' and len(d['results'])==33
    assert len({(r['case'],r['seed']) for r in d['results']})==33
    assert set(r['seed'] for r in d['results'])==set(SEEDS)
    assert all(r['served']==34 and r['milp_status']==0 and r['milp_gap']==0 for r in d['results'])
    assert all(r['certified_k']==(r['k']==r['k_lb']) for r in d['results'])
    assert all(r['k']>=r['k_lb'] for r in d['results'])

def test_bilinar_vs_raster_cell_centres(evidence):
    _,s=evidence
    from rasterio import open as ropen
    t=s.terrain
    with ropen(CLIP) as ds:
        assert str(ds.crs)=='EPSG:25830' and ds.res==(5,5) and ds.nodata is not None
    for r,c in [(0,0),(5,5),(100,140),(t.height.shape[0]-1,t.height.shape[1]-1)]:
        ee=t.origin_e+5*c; nn=t.origin_n-5*r
        xy=np.array([[ee-t.sector_e,nn-t.sector_n]])
        val=float(t.heights(xy)[0]);assert abs(val-t.height[r,c])<1e-5

def test_reverse_local_utm_transform(evidence):
    _,s=evidence
    e,n=s.terrain.sector_e,s.terrain.sector_n
    wgs=Transformer.from_crs(25830,4326,always_xy=True)
    utm=Transformer.from_crs(4326,25830,always_xy=True)
    lon,lat=wgs.transform(e+500,n+500)
    ee,nn=utm.transform(lon,lat)
    assert abs(ee-(e+500))<1e-5 and abs(nn-(n+500))<1e-5

def test_recalculo_enlaces_sinre_33(evidence):
    d,s=evidence
    for r in d['results']:
        case=vary(s,r['case']);p=np.array(r['positions']);z=np.array(r['associations'])
        l=links(case,p);ii,jj=np.where(z==1)
        assert len(ii)==34 and np.all(z.sum(axis=1)==1)
        assert np.all(l.covered[ii,jj])
        rho=np.sum(l.alpha*z,axis=0)
        np.testing.assert_allclose(rho,r['loads'],rtol=0,atol=1e-9)
        assert abs(rho.max()-r['load_max'])<1e-8
        sn=sinr_fixed(case,p,z)
        assert bool(sn.passed)==r['sinr_passed']
        np.testing.assert_allclose(sn.loads,r['sinr_loads'],atol=1e-9)

def test_referencia_de_cobertura(evidence):
    d,_=evidence
    base=json.loads((OUT/'referencia_solo_cobertura.json').read_text())
    assert len(base['results'])==33
    for x in base['results']:
        r=next(y for y in d['results'] if y['case']==x['case'] and y['seed']==x['seed'])
        assert x['covered']==34 and x['k_coverage_found']<=r['k']

def test_geoprofiles_no_obstruction_on_sample(evidence):
    import csv
    x=list(csv.DictReader((OUT/'perfiles_y_efecto_relieve.csv').open()))
    assert len(x)==33
    assert all(int(y['blocked_dtm'])==0 and int(y['fresnel_60_intrusions'])==0 for y in x)
