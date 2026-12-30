"""Pruebas de coherencia geográfica e integridad de la ortofotografía PNOA."""
from pathlib import Path
import json,hashlib
import numpy as np,rasterio
from tfm_uavbs.campana import ROOT,setup

def test_crs_bounds_y_puntos_usuarios():
    s,_=setup(ROOT/'datos/mdt05_sector.tif','definitivo')
    with rasterio.open(ROOT/'datos/pnoa_sector.tif') as d:
        assert str(d.crs)=='EPSG:25830'
        assert d.count==3
        assert tuple(d.bounds)==(443427.,4498455.,444427.,4499455.)
        assert d.res==(0.5,0.5)
        xy=s.ue_xy_m+np.array([s.terrain.sector_e,s.terrain.sector_n])
        assert len(xy)==34
        assert np.all((xy[:,0]>d.bounds.left)&(xy[:,0]<d.bounds.right))
        assert np.all((xy[:,1]>d.bounds.bottom)&(xy[:,1]<d.bounds.top))
        assert d.read_masks(1).min()>0

def test_manifest_sha256_y_uso_no_radio():
    m=json.loads((ROOT/'datos/origen_ortofoto.json').read_text())
    f=ROOT/m['incluido_archivo']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==m['incluido_sha256']
    assert m['uso'].startswith('inspeccion visual')
