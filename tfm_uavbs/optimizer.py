"""DE en 3K y búsqueda incremental; NO garantiza mínimo K salvo K=K_LB."""
from dataclasses import dataclass
from time import perf_counter
from scipy.optimize import differential_evolution
from .core import capacity_precheck,links
from .allocation import solve
import numpy as np

@dataclass
class Deployment:
    k: int
    positions: np.ndarray
    link_data: object
    allocation: object
    score: float
    evaluations: int
    iterations: int
    de_success: bool
    de_message: str
    seconds: float
    certified_minimum_k: bool


def evaluate(scenario,positions,milp_options=None):
    data=links(scenario,positions)
    alloc=solve(data.covered,data.alpha,milp_options)
    return (scenario.n-alloc.m)+alloc.t/(scenario.n+1),data,alloc


def optimize_k(scenario,k,seed=1,maxiter=35,popsize=7,milp_options=None,polish=False):
    if not 1<=k<=scenario.n: raise ValueError('K fuera de rango')
    bounds=[(0,scenario.lx_m),(0,scenario.ly_m),(scenario.hmin_m,scenario.hmax_m)]*k
    start=perf_counter()
    def target(x): return evaluate(scenario,np.asarray(x).reshape(k,3),milp_options)[0]
    res=differential_evolution(target,bounds,seed=seed,maxiter=maxiter,popsize=popsize,
                               polish=polish,updating='immediate',tol=0,atol=0)
    score,data,alloc=evaluate(scenario,res.x.reshape(k,3),milp_options)
    return Deployment(k,res.x.reshape(k,3),data,alloc,score,int(res.nfev),int(res.nit),
                      bool(res.success),str(res.message),perf_counter()-start,False)


def dimension(scenario,seed=1,maxiter=35,popsize=7,max_k=None,milp_options=None):
    klb=capacity_precheck(scenario)
    cap=scenario.n if max_k is None else min(max_k,scenario.n)
    if cap<klb: raise ValueError('max_k inferior a K_LB')
    runs=[]
    for k in range(klb,cap+1):
        d=optimize_k(scenario,k,seed=seed,maxiter=maxiter,popsize=popsize,milp_options=milp_options)
        d.certified_minimum_k=(d.allocation.m==scenario.n and k==klb)
        runs.append(d)
        if d.allocation.m==scenario.n: break
    return runs
