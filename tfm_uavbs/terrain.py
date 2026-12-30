"""Submalla MDT05: elevación ortométrica del suelo interpolada bilinealmente.
La geometría de B incorpora solo cotas reales; no añade perdidas por bloqueo,
ni infiere visibilidad forestal de un modelo digital del TERRENO.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates

@dataclass(frozen=True)
class GeoTerrain:
    height: np.ndarray
    origin_e: float
    origin_n: float
    step_m: float
    sector_e: float
    sector_n: float
    ue_height_m: float = 0.0
    nodata: float = -32767.0
    def __post_init__(self):
        if self.step_m<=0 or self.height.ndim!=2 or not np.isfinite(self.height).all() or np.any(self.height==self.nodata):
            raise ValueError('Malla de altura no válida: nodata o paso incorrecto')
    def heights(self,xy):
        v=np.asarray(xy,float).reshape(-1,2)
        e=v[:,0]+self.sector_e
        n=v[:,1]+self.sector_n
        # Los píxeles representan puntos: origin_e,origin_n coordenadas del centro superior-izquierda
        col=(e-self.origin_e)/self.step_m
        row=(self.origin_n-n)/self.step_m
        if np.any(row<0) or np.any(col<0) or np.any(row>self.height.shape[0]-1) or np.any(col>self.height.shape[1]-1):
            raise ValueError('Muestreo fuera del MDT recortado')
        return map_coordinates(self.height.astype(float),[row,col],order=1,mode='nearest',prefilter=False)

    def paths_clear(self, ue_xy, uav_q, fc_hz, fresnel_fraction=0.6, n_samples=97):
        """Barrido geométrico DEM por enlace; condición conservadora de despeje.
        No calcula pérdidas de vegetación ni añade atenuación NLoS: los arcos
        que invaden el 60% de Fresnel se excluyen de la asociación.
        """
        xy=np.asarray(ue_xy,float).reshape(-1,2)
        q=np.asarray(uav_q,float).reshape(-1,3)
        n,k=xy.shape[0],q.shape[0]
        t=np.linspace(0.02,0.98,n_samples)
        e=xy[:,None,None,0]*(1-t[None,None,:])+q[None,:,None,0]*t[None,None,:]
        north=xy[:,None,None,1]*(1-t[None,None,:])+q[None,:,None,1]*t[None,None,:]
        points=np.stack([e,north],axis=-1).reshape(-1,2)
        floor=self.heights(points).reshape(n,k,n_samples)
        zu=self.heights(xy)[:,None,None]+self.ue_height_m
        zv=self.heights(q[:,:2])[None,:,None]+q[None,:,None,2]
        ray=zu+(zv-zu)*t[None,None,:]
        dist=np.sqrt(np.sum((xy[:,None,:]-q[None,:,:2])**2,axis=2)+(zv[:,:,0]-zu[:,:,0])**2)
        lam=299792458.0/fc_hz
        fresnel=np.sqrt(lam*dist[:,:,None]*t[None,None,:]*(1-t[None,None,:]))
        return np.all(ray-floor>=fresnel_fraction*fresnel-1e-8,axis=2) & (zv[:,:,0]>zu[:,:,0])
