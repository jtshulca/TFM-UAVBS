import numpy as np
import pytest
from tfm_uavbs import *
from tfm_uavbs.core import ETA_MAX


def sample(rates=(1e6,1e6),b_ul=10e6):
    return Scenario(800,800,40,120,np.array([[100,100],[250,250]])[:len(rates)],np.array(rates),
                    Radio(3.5e9,20e6,b_ul,23,0,0,5,0,3))

def test_reference_noise_threshold_and_fspl():
    s=sample(); v=links(s,[[100,100,100]])
    assert abs(GAMMA_MIN_DB-(-7.5346))<0.002
    assert abs(v.noise_dbm-(-95.9897))<.002
    assert 65 < v.loss_db[0,0] < 100

def test_geometry_vertical_and_bounds():
    s=sample(); r,d,theta=geometry(s,[[100,100,100]])
    assert r[0,0]==0 and d[0,0]==100 and theta[0,0]==90
    with pytest.raises(ValueError): geometry(s,[[100,100,130]])

def test_bandwidth_separation():
    s1=sample(b_ul=10e6);s2=sample(b_ul=5e6)
    p1=links(s1,[[100,100,100]]);p2=links(s2,[[100,100,100]])
    assert p1.noise_dbm==p2.noise_dbm
    np.testing.assert_allclose(p1.snr_db,p2.snr_db)
    np.testing.assert_allclose(p2.alpha,2*p1.alpha)

def test_inputs():
    with pytest.raises(ValueError):sample(b_ul=21e6)
    with pytest.raises(ValueError):sample(rates=(-1,1))
    with pytest.raises(ValueError):capacity_precheck(sample(rates=(1e9,1e9)))

def test_milp_enforces_invalid_and_zero_demand_coverage():
    z=solve(np.array([[True,False],[False,False]]),np.zeros((2,2)))
    assert z.m==1 and z.z[0,0]==1 and z.z[1].sum()==0

def test_milp_lexicographic_and_load():
    a=np.array([[.8,.8],[.8,.8],[.2,.2]])
    z=solve(np.ones((3,2),bool),a)
    assert z.m==3 and max(z.load)<=1+1e-8 and abs(z.t-max(z.load))<1e-7
    assert z.gap is not None

def test_milp_infeasible_arc_coeff_finite():
    s=sample(); data=links(s,[[700,700,120]])
    assert np.all(np.isfinite(data.alpha))
    result=solve(data.covered,data.alpha)
    assert result.m<=s.n

def test_sinr_single_cell_equals_snr():
    s=sample();p=[[120,120,80]];d=links(s,p)
    a=solve(d.covered,d.alpha)
    out=sinr_fixed(s,p,a.z)
    np.testing.assert_allclose(out.sinr_db[a.z==1],d.snr_db[a.z==1],atol=1e-10)
    assert np.all(out.interference_mw==0)

def test_sinr_two_cells_interference_positive():
    s=sample();pos=[[100,100,80],[250,250,80]]
    z=np.eye(2,dtype=int)
    out=sinr_fixed(s,pos,z)
    assert out.interference_mw[0,0]>0 and out.interference_mw[1,1]>0
    d=links(s,pos)
    assert out.sinr_db[0,0]<d.snr_db[0,0]

def test_k_bound_achieved_is_certified():
    s=sample(rates=(1e5,1e5))
    runs=dimension(s,seed=3,maxiter=4,popsize=3,max_k=1)
    assert runs[-1].allocation.m==s.n
    assert runs[-1].certified_minimum_k
