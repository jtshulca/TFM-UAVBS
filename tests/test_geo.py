import unittest,numpy as np,sys
from pathlib import Path

from tfm_uavbs.core import Scenario,Radio,links,geometry
from tfm_uavbs.terrain import GeoTerrain
class GeoTests(unittest.TestCase):
 def setUp(self):
  self.radio=Radio(3.5e9,20e6,10e6,23,0,0,5,0,3)
  self.base=lambda tr:Scenario(100,100,40,120,np.array([[25,25],[75,75]]),np.array([384000.,384000.]),self.radio,tr)
  self.flat=GeoTerrain(np.full((45,45),650.),-5.,105.,5.,0.,0.)
 def test_parity_flat(self):
  a=self.base(None);b=self.base(self.flat);q=np.array([[30,40,70.]])
  for v,w in zip(geometry(a,q),geometry(b,q)):np.testing.assert_allclose(v,w,rtol=0,atol=1e-12)
  np.testing.assert_allclose(links(a,q).snr_db,links(b,q).snr_db,atol=1e-12)
 def test_dz(self):
  h=np.tile(np.arange(45.)*2.,(45,1));terrain=GeoTerrain(h,-5,105,5,0,0)
  a=self.base(terrain);q=np.array([[50.,50.,70.]])
  _,d,t=geometry(a,q);assert d.shape==(2,1);assert np.all(np.isfinite(t))
 def test_invalid(self):
  with self.assertRaises(ValueError):self.flat.heights(np.array([[-30,20]]))
  with self.assertRaises(ValueError):GeoTerrain(np.ones((2,2))*-32767,0,0,5,0,0)
if __name__=='__main__':unittest.main()

def test_rechazo_enlace_por_cumbre_intermedia():
    # La UAV-BS y el UE se ubican en cotas 0 y una loma de 100 m
    # corta el enlace aunque la UAV tenga altura AGL positiva.
    xx=np.arange(45.)*5-5
    z=np.where(np.abs(xx-50)<=5,100.,0.)
    h=np.tile(z,(45,1))
    t=GeoTerrain(h,-5,105,5,0,0)
    s=Scenario(100,100,40,120,np.array([[10.,50.]]),np.array([384000.]),Radio(3.5e9,20e6,10e6,23,0,0,5,0,3),t)
    q=np.array([[90.,50.,40.]])
    assert not t.paths_clear(s.ue_xy_m,q,3.5e9)[0,0]
    assert not links(s,q).covered[0,0]
