"""MILP lexicográfico de una resolución, con validación posterior independiente."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

@dataclass
class Allocation:
    z: np.ndarray
    served: np.ndarray
    load: np.ndarray
    t: float
    m: int
    objective: float
    status: int
    message: str
    gap: float | None
    dual_bound: float | None
    nodes: int | None
    seconds: float
    t_solver_slack: float


def solve(covered,alpha,options=None):
    cv=np.asarray(covered,dtype=bool)
    a=np.asarray(alpha,dtype=float)
    if cv.ndim!=2 or a.shape!=cv.shape or not np.all(np.isfinite(a)) or np.any(a<0):
        raise ValueError('Matrices de cobertura y recurso inválidas')
    n,k=cv.shape
    if not n or not k: raise ValueError('N,K deben ser positivos')
    # x = [z_(i,j) (N*K), u_i (N), t (1)]
    zsize=n*k; size=zsize+n+1
    # Resolución lexicográfica en dos fases para evitar errores de escala
    # de la función ponderada (N+1) * usuarios - t en MILP de HiGHS.
    obj=np.zeros(size); obj[zsize:zsize+n]=-1
    lb=np.zeros(size); ub=np.ones(size)
    ub[:zsize]=cv.ravel().astype(float)
    mat=lil_matrix((n+2*k,size),dtype=float)
    lo=np.full(n+2*k,-np.inf); hi=np.zeros(n+2*k)
    for i in range(n):
        mat[i,i*k:(i+1)*k]=1; mat[i,zsize+i]=-1
        lo[i]=hi[i]=0
    for j in range(k):
        for i in range(n):
            mat[n+j,i*k+j]=a[i,j]
            mat[n+k+j,i*k+j]=a[i,j]
        hi[n+j]=1; mat[n+k+j,-1]=-1; hi[n+k+j]=0
    integ=np.zeros(size,dtype=int); integ[:zsize+n]=1
    start=perf_counter()
    params=options or {'mip_rel_gap':1e-9}
    base=LinearConstraint(mat.tocsr(),lo,hi)
    res_coverage=milp(obj,integrality=integ,bounds=Bounds(lb,ub),constraints=base,options=params)
    if res_coverage.x is None or res_coverage.status!=0:
        raise RuntimeError(f'MILP F1 no certificado: {res_coverage.status}: {res_coverage.message}')
    m_opt=int(round(float(np.sum(res_coverage.x[zsize:zsize+n]))))
    # F2: usuarios atendidos EXACTAMENTE = m_opt, minimizar t.
    from scipy.sparse import vstack,csr_matrix
    extra=np.zeros((1,size));extra[0,zsize:zsize+n]=1
    mat2=vstack([mat.tocsr(),csr_matrix(extra)]).tocsr()
    lo2=np.concatenate([lo,[float(m_opt)]])
    hi2=np.concatenate([hi,[float(m_opt)]])
    obj2=np.zeros(size);obj2[-1]=1
    res=milp(obj2,integrality=integ,bounds=Bounds(lb,ub),constraints=LinearConstraint(mat2,lo2,hi2),options=params)
    secs=perf_counter()-start
    if res.x is None or res.status!=0:
        raise RuntimeError(f'MILP F2 no certificado: {res.status}: {res.message}')
    raw=np.asarray(res.x)
    zz=raw[:zsize].reshape(n,k)
    u=raw[zsize:zsize+n]
    if np.max(np.abs(zz-np.round(zz)))>1e-6 or np.max(np.abs(u-np.round(u)))>1e-6:
        raise RuntimeError('MILP: integralidad incumplida')
    z=np.rint(zz).astype(int); served=z.sum(axis=1)
    load=(z*a).sum(axis=0); t_solver=float(raw[-1]); t=float(np.max(load)); m=int(served.sum())
    # t mayor que max(load) es factible pero registra holgura numérica;
    # no inventar una certificación de minimización exacta de ocupación.
    if (np.any(z>cv) or np.any(served>1) or np.max(np.abs(u-served))>1e-6 or
        np.any(load>1+1e-7) or (t_solver<t-2e-6)):
        raise RuntimeError(f'MILP: restricciones o t no válidos; covered={np.any(z>cv)} servedmax={served.max()} uerr={np.max(np.abs(u-served))} loadmax={load.max()} t_solver={t_solver} t={t} diff={t_solver-t} status={res.status}')
    return Allocation(z,served,load,t,m,(n+1)*m-t,int(res.status),str(res.message),
                      getattr(res,'mip_gap',None),getattr(res,'mip_dual_bound',None),
                      getattr(res,'mip_node_count',None),secs,max(0.,t_solver-t))
