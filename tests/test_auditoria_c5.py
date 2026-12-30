"""Pruebas complementarias independientes según línea base C5 v2.0.
No reutilizan solve() para calcular la solución esperada del benchmark MILP.
"""
import itertools
import math
import numpy as np
import pytest
from tfm_uavbs import Scenario, Radio, geometry, links, solve, sinr_fixed
from tfm_uavbs.core import C, ETA_MAX, GAMMA_MIN_DB, SUBURBAN, URBAN


def scenario(positions=None, demands=None, b_ul=10e6):
    positions = [[100,100],[300,300]] if positions is None else positions
    demands = [1e6]*len(positions) if demands is None else demands
    return Scenario(500,500,40,120,np.array(positions),np.array(demands),
                    Radio(3.5e9,20e6,b_ul,23,0,0,5,0,3))


def brute_milp(covered, alpha):
    n,k=covered.shape
    candidates=[]
    for row in range(n):
        candidates.append([-1]+[j for j in range(k) if covered[row,j]])
    best=(-1, float('-inf'))
    for choices in itertools.product(*candidates):
        load=np.zeros(k)
        for i,j in enumerate(choices):
            if j>=0:load[j]+=alpha[i,j]
        if np.any(load>1+1e-12):continue
        served=sum(j>=0 for j in choices)
        t=max(load)
        val=(n+1)*served-t
        if val>best[1]+1e-12:best=(choices,val)
    return best[1]


def test_geometry_triangle_and_vertical():
    s=scenario([[0,0]])
    r,d,theta=geometry(s,[[3,4,40],[0,0,100]])
    assert r[0,0]==pytest.approx(5)
    assert d[0,0]==pytest.approx(math.sqrt(1625))
    assert theta[0,0]==pytest.approx(math.degrees(math.atan2(40,5)))
    assert (r[0,1],d[0,1],theta[0,1])==pytest.approx((0,100,90))


def test_propagation_independent_equation():
    s=scenario([[50,50]])
    q=[[80,50,100]]
    dat=links(s,q)
    d=math.hypot(30,100)
    angle=math.degrees(math.atan2(100,30))
    env=SUBURBAN
    p=1/(1+env.a*math.exp(-env.b*(angle-env.a)))
    expected=20*math.log10(4*math.pi*3.5e9*d/C)+p*.1+(1-p)*21
    noise=-174+10*math.log10(20e6)+5
    assert dat.loss_db[0,0]==pytest.approx(expected,abs=1e-10)
    assert dat.noise_dbm==pytest.approx(noise,abs=1e-10)
    assert dat.snr_db[0,0]==pytest.approx(23-expected-noise,abs=1e-10)


def test_two_environments_not_assumed_ordered():
    base=scenario([[100,100]])
    r=base.radio
    from tfm_uavbs import Radio
    sr=Scenario(500,500,40,120,base.ue_xy_m,base.rates_bps,Radio(r.fc_hz,r.b_ch_hz,r.b_ul_eq_hz,r.p_ue_dbm,r.g_ue_dbi,r.g_uav_dbi,r.noise_figure_db,r.loss_misc_db,r.margin_cov_db,URBAN))
    x=links(base,[[100,100,40],[490,490,120]])
    y=links(sr,[[100,100,40],[490,490,120]])
    assert not np.allclose(x.loss_db,y.loss_db)
    assert np.isfinite(y.loss_db).all()


def test_threshold_efficiency_and_monotonicity():
    assert 10**(GAMMA_MIN_DB/10)==pytest.approx(2**.2344-1,rel=1e-12)
    s1=scenario([[100,100]],[0.5e6]);s2=scenario([[100,100]],[1e6])
    p1=links(s1,[[100,100,80]]);p2=links(s2,[[100,100,80]])
    assert p1.spectral_eff[0,0]<=ETA_MAX
    assert p2.resource_hz[0,0]==pytest.approx(2*p1.resource_hz[0,0])


def test_milp_vs_enumeration_multiple_small_cases():
    rng=np.random.default_rng(902)
    for n,k in [(2,2),(3,2),(4,2),(3,3)]:
        for _ in range(10):
            covered=rng.random((n,k))>.25
            alpha=rng.choice([0,.1,.25,.5,.7,1,1.2],size=(n,k))
            answer=solve(covered,alpha)
            expected=brute_milp(covered,alpha)
            assert answer.objective==pytest.approx(expected,abs=1e-7)
            assert np.all(answer.z<=covered)
            assert np.all(answer.load<=1+1e-8)


def test_lexicographic_priority_over_better_load():
    # Dejar UE fuera tiene t=0, pero atenderlo con t=1 domina lexicográficamente.
    out=solve(np.array([[True]]),np.array([[1.0]]))
    assert out.m==1 and out.t==pytest.approx(1)


def test_invalid_links_are_finite_and_unassigned():
    s=scenario([[0,0],[500,500]],demands=[1e6,0])
    data=links(s,[[0,0,40]])
    assert np.isfinite(data.alpha).all()
    a=solve(data.covered,data.alpha)
    assert np.all(a.z<=data.covered)
    assert np.all(data.resource_hz[~data.covered]==0)


def test_sinr_two_cells_manual_interference():
    s=scenario([[100,100],[300,300]])
    q=[[100,100,80],[300,300,80]]
    z=np.eye(2,dtype=int)
    dat=links(s,q)
    out=sinr_fixed(s,q,z)
    p=10**(dat.received_dbm/10)
    noise=10**(dat.noise_dbm/10)
    assert out.interference_mw[0,0]==pytest.approx(p[1,0])
    assert out.interference_mw[1,1]==pytest.approx(p[0,1])
    g=p[0,0]/(noise+p[1,0])
    assert out.sinr_db[0,0]==pytest.approx(10*math.log10(g))
    assert out.resource_hz[0,0]==pytest.approx(1e6/min(ETA_MAX,math.log2(1+g)))


def test_sinr_empty_or_partial_assignment_not_passed():
    s=scenario()
    q=[[100,100,80],[300,300,80]]
    for z in (np.zeros((2,2),dtype=int),np.array([[1,0],[0,0]])):
        out=sinr_fixed(s,q,z)
        assert not out.passed


def test_zero_rate_still_requires_radio_coverage():
    s=scenario([[0,0]],demands=[0])
    data=links(s,[[500,500,120]])
    a=solve(data.covered,data.alpha)
    assert np.all(a.z<=data.covered)
