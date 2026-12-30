"""SINR conservadora POSTERIOR, sin reasociar ni reposicionar."""
from dataclasses import dataclass
import numpy as np
from .core import GAMMA_MIN_DB,ETA_MAX,links

@dataclass
class SINRResult:
    sinr_db: np.ndarray
    interference_mw: np.ndarray
    resource_hz: np.ndarray
    loads: np.ndarray
    radio_ok: bool
    capacity_ok: bool
    passed: bool


def sinr_fixed(scenario,positions,z):
    data=links(scenario,positions)
    z=np.asarray(z)
    if z.shape!=data.covered.shape or np.any((z!=0)&(z!=1)) or np.any(z.sum(axis=1)>1):
        raise ValueError('Asignación nominal inválida')
    power=10**(data.received_dbm/10)  # dBm a mW
    noise=10**(data.noise_dbm/10)
    n,k=z.shape
    active=z.sum(axis=0)>0
    sinr_db=np.full((n,k),np.nan)
    interference=np.zeros((n,k))
    resource=np.zeros((n,k))
    for i,j in zip(*np.where(z==1)):
        # Interferencia de cada celda distinta: peor UE asociado a esa celda, recibido en j.
        interf=0.0
        for cell in range(k):
            if cell==j or not active[cell]: continue
            members=np.flatnonzero(z[:,cell])
            interf+=float(np.max(power[members,j]))
        interference[i,j]=interf
        gamma=power[i,j]/(noise+interf)
        sinr_db[i,j]=10*np.log10(gamma)
        eta=min(ETA_MAX,np.log1p(gamma)/np.log(2))
        resource[i,j]=scenario.rates_bps[i]/eta
    loads=(resource*z).sum(axis=0)/scenario.radio.b_ul_eq_hz
    assigned=z.astype(bool)
    # La robustez de una solución nominal exige atender a todos los UE.
    # El caso vacío no puede superar la comprobación por verdad vacía de np.all.
    all_served=bool(np.all(z.sum(axis=1)==1))
    radio_ok=bool(np.all(sinr_db[assigned]>=GAMMA_MIN_DB+scenario.radio.margin_cov_db))
    cap_ok=bool(np.all(loads<=1+1e-9))
    return SINRResult(sinr_db,interference,resource,loads,radio_ok,cap_ok,all_served and radio_ok and cap_ok)
