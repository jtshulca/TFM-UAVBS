"""Modelo A2G y servicio UL conforme a Línea base de implementación C5 v2.0."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit

ETA_MIN = 0.2344
ETA_MAX = 7.4063
GAMMA_MIN_DB = float(10*np.log10(np.expm1(ETA_MIN*np.log(2))))
C = 299792458.0

@dataclass(frozen=True)
class Environment:
    a: float = 4.88
    b: float = 0.43
    eta_los_db: float = 0.1
    eta_nlos_db: float = 21.0

SUBURBAN = Environment()
URBAN = Environment(9.61, 0.16, 1.0, 20.0)

@dataclass(frozen=True)
class Radio:
    fc_hz: float
    b_ch_hz: float
    b_ul_eq_hz: float
    p_ue_dbm: float
    g_ue_dbi: float
    g_uav_dbi: float
    noise_figure_db: float
    loss_misc_db: float
    margin_cov_db: float
    environment: Environment = SUBURBAN

@dataclass(frozen=True)
class Scenario:
    lx_m: float
    ly_m: float
    hmin_m: float
    hmax_m: float
    ue_xy_m: np.ndarray
    rates_bps: np.ndarray
    radio: Radio
    terrain: object = None  # GeoTerrain opcional: extensión específica V4; None = V3 exacta

    def __post_init__(self):
        xy = np.array(self.ue_xy_m, dtype=float, copy=True)
        rates = np.array(self.rates_bps, dtype=float, copy=True)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or rates.shape != (len(xy),):
            raise ValueError('UE: dimensiones inconsistentes (N,2), (N,) o N=0')
        nums = [self.lx_m,self.ly_m,self.hmin_m,self.hmax_m,self.radio.fc_hz,
                self.radio.b_ch_hz,self.radio.b_ul_eq_hz,self.radio.p_ue_dbm,
                self.radio.g_ue_dbi,self.radio.g_uav_dbi,self.radio.noise_figure_db,
                self.radio.loss_misc_db,self.radio.margin_cov_db,
                *vars(self.radio.environment).values()]
        if not np.all(np.isfinite(nums)) or not np.all(np.isfinite(xy)) or not np.all(np.isfinite(rates)):
            raise ValueError('Las entradas deben ser finitas')
        if min(self.lx_m,self.ly_m,self.hmin_m,self.radio.fc_hz,self.radio.b_ch_hz,self.radio.b_ul_eq_hz) <= 0:
            raise ValueError('Las dimensiones y anchos de banda deben ser positivos')
        if self.hmax_m < self.hmin_m or self.radio.b_ul_eq_hz > self.radio.b_ch_hz:
            raise ValueError('Límites de altura o B_UL_eq > B_ch')
        if np.any(xy < 0) or np.any(xy[:,0]>self.lx_m) or np.any(xy[:,1]>self.ly_m) or np.any(rates < 0):
            raise ValueError('UE fuera del área o tasas negativas')
        env = self.radio.environment
        if env.a <= 0 or env.b <= 0:
            raise ValueError('Parámetros A2G a,b deben ser positivos')
        xy.setflags(write=False); rates.setflags(write=False)
        object.__setattr__(self,'ue_xy_m',xy)
        object.__setattr__(self,'rates_bps',rates)

    @property
    def n(self): return len(self.rates_bps)

    @property
    def k_lb(self):
        return max(1, int(np.ceil(np.nextafter(np.sum(self.rates_bps)/(self.radio.b_ul_eq_hz*ETA_MAX),-np.inf))))

@dataclass
class Links:
    loss_db: np.ndarray
    received_dbm: np.ndarray
    noise_dbm: float
    snr_db: np.ndarray
    spectral_eff: np.ndarray
    covered: np.ndarray
    resource_hz: np.ndarray
    alpha: np.ndarray


def geometry(scenario, q):
    q=np.asarray(q,dtype=float).reshape(-1,3)
    if not len(q) or not np.all(np.isfinite(q)) or np.any(q[:,0]<0) or np.any(q[:,0]>scenario.lx_m) or np.any(q[:,1]<0) or np.any(q[:,1]>scenario.ly_m) or np.any(q[:,2]<scenario.hmin_m) or np.any(q[:,2]>scenario.hmax_m):
        raise ValueError('Posiciones UAV fuera de dominio')
    r=np.linalg.norm(scenario.ue_xy_m[:,None,:]-q[None,:,:2],axis=2)
    if scenario.terrain is None:
        delta_h = q[None,:,2]
    else:
        u_z = scenario.terrain.heights(scenario.ue_xy_m) + scenario.terrain.ue_height_m
        v_z = scenario.terrain.heights(q[:,:2]) + q[:,2]
        delta_h = v_z[None,:] - u_z[:,None]
    d=np.hypot(r,delta_h); theta=np.rad2deg(np.arctan2(delta_h,r))
    return r,d,theta


def links(scenario,q):
    _,d,theta=geometry(scenario,q)
    p=scenario.radio; env=p.environment
    p_los=expit(env.b*(theta-env.a)-np.log(env.a))
    loss=20*np.log10(4*np.pi*p.fc_hz*d/C)+p_los*env.eta_los_db+(1-p_los)*env.eta_nlos_db
    rx=p.p_ue_dbm+p.g_ue_dbi+p.g_uav_dbi-loss-p.loss_misc_db
    noise=-174+10*np.log10(p.b_ch_hz)+p.noise_figure_db
    snr=rx-noise
    eta=np.minimum(ETA_MAX,np.log1p(np.power(10,snr/10))/np.log(2))
    cov=snr>=GAMMA_MIN_DB+p.margin_cov_db
    if scenario.terrain is not None:
        # Fuera del dominio A2G cuando el UE se encuentra por encima de la UAV.
        u_z=scenario.terrain.heights(scenario.ue_xy_m)+scenario.terrain.ue_height_m
        v_z=scenario.terrain.heights(np.asarray(q,dtype=float).reshape(-1,3)[:,:2])+np.asarray(q,dtype=float).reshape(-1,3)[:,2]
        cov &= scenario.terrain.paths_clear(scenario.ue_xy_m,q,p.fc_hz)
    w=np.zeros_like(eta)
    np.divide(scenario.rates_bps[:,None],eta,out=w,where=cov & (eta>0))
    # Los enlaces sin cobertura se prohíben en MILP y usan coeficiente FINITO 0.
    w[~cov]=0
    return Links(loss,rx,float(noise),snr,eta,cov,w,w/p.b_ul_eq_hz)


def capacity_precheck(scenario):
    if np.any(scenario.rates_bps > scenario.radio.b_ul_eq_hz*ETA_MAX*(1+1e-12)):
        raise ValueError('Algún UE excede la capacidad individual máxima teórica')
    return scenario.k_lb
