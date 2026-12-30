"""Figuras cartográficas a partir de los resultados calculados."""
import json,sys,hashlib
from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib.lines import Line2D
from tfm_uavbs.campana import OUT,ROOT,setup

def make_background(s,title):
  t=s.terrain;h=t.height
  fig,ax=plt.subplots(figsize=(8.7,7.0))
  img=ax.imshow(h,cmap='gist_earth',origin='upper',extent=[t.origin_e-2.5,t.origin_e+5*(h.shape[1]-.5),t.origin_n-5*(h.shape[0]-.5),t.origin_n+2.5],zorder=0)
  from matplotlib.patches import Rectangle
  ax.add_patch(Rectangle((t.sector_e,t.sector_n),1000,1000,facecolor='none',edgecolor='black',lw=1.5,zorder=1))
  ax.set_xlim(t.sector_e-10,t.sector_e+1010);ax.set_ylim(t.sector_n-10,t.sector_n+1010)
  ax.ticklabel_format(style='plain',useOffset=False,axis='both')
  ax.set_xlabel('Coordenada E (m) · ETRS89 / UTM 30N');ax.set_ylabel('Coordenada N (m) · ETRS89 / UTM 30N')
  ax.set_title(title)
  fig.colorbar(img,ax=ax,fraction=.046,pad=.03).set_label('Cota ortométrica MDT05 (m)')
  return fig,ax

def map_association(s,rec,name):
  descripciones = {
    'nominal': 'nominal',
    'demanda_x4': 'demanda ×4',
    'separacion_800': 'separación de 800 m'
    }
  fig,ax=make_background(s, 'Despliegue georreferenciado · '+descripciones[name])
  t=s.terrain;uu=s.ue_xy_m+np.array([t.sector_e,t.sector_n]);bs=np.array(rec['positions']);bp=bs[:,:2]+np.array([t.sector_e,t.sector_n]);z=np.array(rec['associations'])
  for i in range(len(uu)):
    j=int(np.argmax(z[i]));ax.plot([uu[i,0],bp[j,0]],[uu[i,1],bp[j,1]],alpha=.14,lw=.5,color='black',zorder=2)
  ax.scatter(uu[:,0],uu[:,1],s=20,color='navy',zorder=4,label='UE sintéticos (34)')
  ax.scatter(bp[:,0],bp[:,1],s=155,color='darkred',marker='^',edgecolor='white',linewidth=.7,zorder=5,label='UAV-BS optimizadas')
  for k,(x,y) in enumerate(bp):
    ax.annotate('BS'+str(k+1)+f' ({bs[k,2]:.1f} m AGL)',(x,y),xytext=(14,14 if k==0 else -16),textcoords='offset points',fontsize=8,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.82,pad=1.5))
  ax.legend(loc='upper right',fontsize=8);fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(OUT/f'mapa_{name}.{ext}',dpi=190)
  plt.close(fig)

def plot3d(s,rec):
  from mpl_toolkits.mplot3d import Axes3D
  t=s.terrain
  gx=np.linspace(0,1000,55);gy=np.linspace(0,1000,55)
  xx,yy=np.meshgrid(gx,gy)
  zz=t.heights(np.column_stack([xx.ravel(),yy.ravel()])).reshape(xx.shape)
  fig=plt.figure(figsize=(10,7));ax=fig.add_subplot(111,projection='3d')
  ax.plot_surface(xx,yy,zz,cmap='gist_earth',alpha=.84,linewidth=0,antialiased=True)
  xy=s.ue_xy_m;uz=t.heights(xy)
  ax.scatter(xy[:,0],xy[:,1],uz,c='navy',s=13,depthshade=False)
  q=np.array(rec['positions']);bz=t.heights(q[:,:2])+q[:,2]
  ax.scatter(q[:,0],q[:,1],bz,c='darkred',marker='^',s=100,depthshade=False)
  for k in range(len(q)):
    ax.plot([q[k,0],q[k,0]],[q[k,1],q[k,1]],[float(t.heights([q[k,:2]])[0]),bz[k]],ls='--',c='darkred',lw=1)
  ax.set_xlabel('X local (m)');ax.set_ylabel('Y local (m)');ax.set_zlabel('Cota ortométrica (m)')
  ax.set_title('Despliegue nominal sobre el MDT05 (cotas reales)')
  ax.view_init(elev=25,azim=-60);fig.tight_layout()
  for ext in ['png','pdf']:fig.savefig(OUT/f'posiciones_nominal_relieve_3d.{ext}',dpi=170)
  plt.close(fig)


def ortho_maps(s,nom,x4):
  """Ortofoto georreferenciada: contexto e inspección de usuarios con resultados ."""
  import rasterio
  from matplotlib.patches import Rectangle
  image_path=ROOT/'datos/pnoa_sector.tif'
  with rasterio.open(image_path) as ds:
    if str(ds.crs)!='EPSG:25830' or ds.count!=3:
      raise ValueError('Ortofoto: sistema de referencia o bandas no compatibles')
    bounds=ds.bounds
    expected=[s.terrain.sector_e,s.terrain.sector_n,s.terrain.sector_e+1000,s.terrain.sector_n+1000]
    if not np.allclose([bounds.left,bounds.bottom,bounds.right,bounds.top],expected,rtol=0,atol=1e-8):
      raise ValueError('Ortofoto no cubre exactamente el sector del modelo')
    rgb=np.moveaxis(ds.read(),0,-1)
  ue=s.ue_xy_m+np.array([s.terrain.sector_e,s.terrain.sector_n])
  def make(title):
    fig,ax=plt.subplots(figsize=(9.6,8.4))
    ax.imshow(rgb,extent=[bounds.left,bounds.right,bounds.bottom,bounds.top],origin='upper',zorder=0)
    ax.add_patch(Rectangle((bounds.left,bounds.bottom),1000,1000,fill=False,ec='white',lw=1.4,zorder=1))
    ax.set_xlim(bounds.left,bounds.right);ax.set_ylim(bounds.bottom,bounds.top)
    ax.set_aspect('equal');ax.ticklabel_format(style='plain',useOffset=False,axis='both')
    ax.set_xlabel('Coordenada E · ETRS89 / UTM 30N (m)')
    ax.set_ylabel('Coordenada N · ETRS89 / UTM 30N (m)')
    ax.set_title(title,fontsize=12)
    ax.annotate('N ↑',xy=(.04,.94),xycoords='axes fraction',fontsize=11,fontweight='bold',color='white',bbox=dict(facecolor='black',alpha=.65,edgecolor='none',pad=3))
    ax.plot([bounds.left+40,bounds.left+240],[bounds.bottom+35,bounds.bottom+35],color='white',lw=5,zorder=10)
    ax.text(bounds.left+140,bounds.bottom+48,'200 m',ha='center',color='white',fontweight='bold',bbox=dict(facecolor='black',alpha=.65,pad=1),zorder=10)
    return fig,ax
  fig,ax=make('Sector de estudio sobre ortofotografía PNOA')
  ax.scatter(ue[:,0],ue[:,1],s=38,c='#ffe066',edgecolors='#9e2f24',linewidths=1.0,zorder=4,label='34 UE sintéticos')
  ax.legend(loc='lower right',fontsize=9)
  fig.text(.5,.015,'PNOA (IGN/CNIG): terreno real · Posiciones de intervinientes: hipótesis de modelado',ha='center',fontsize=8)
  fig.tight_layout(rect=(0,.03,1,1))
  for ext in ('png','pdf'):fig.savefig(OUT/f'ortofoto_sector_usuarios.{ext}',dpi=200)
  plt.close(fig)
  for record,tag,descriptor in ((nom,'nominal','nominal'),(x4,'demanda_x4','demanda ×4')):
    fig,ax=make(f'Acceso radioeléctrico sobre ortofotografía · {descriptor}')
    pos=np.asarray(record['positions']);assoc=np.asarray(record['associations']); bs=pos[:,:2]+np.array([s.terrain.sector_e,s.terrain.sector_n])
    for i in range(len(ue)):
      j=int(np.argmax(assoc[i]));ax.plot([ue[i,0],bs[j,0]],[ue[i,1],bs[j,1]],color='#ffdf80',lw=.65,alpha=.65,zorder=2)
    ax.scatter(ue[:,0],ue[:,1],s=36,c='#ffe066',edgecolors='#9e2f24',linewidths=.9,zorder=4,label='UE sintéticos')
    ax.scatter(bs[:,0],bs[:,1],marker='^',s=160,c='#d42727',edgecolors='white',linewidths=1.0,zorder=6,label='UAV-BS: resultados del modelo')
    for k,(e,n) in enumerate(bs):
      ax.annotate(f'BS{k+1} · {pos[k,2]:.1f} m AGL',xy=(e,n),xytext=(9,9),textcoords='offset points',weight='bold',fontsize=8,color='black',bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=2))
    ax.legend(loc='lower right',fontsize=8)
    fig.text(.5,.015,'Ortofoto real PNOA · UE y UAV-BS hipotéticos/optimizados; no son posiciones históricas',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.03,1,1))
    for ext in ('png','pdf'):fig.savefig(OUT/f'ortofoto_{tag}.{ext}',dpi=200)
    plt.close(fig)

def main(raster):
  info=json.loads((OUT/'resultados.json').read_text())
  if info['status']!='COMPLETE':raise ValueError('Campaña incompleta')
  s,_=setup(raster,info['sector']);r=info['results']
  nom=next(x for x in r if x['case']=='nominal' and x['seed']==2)
  x4=next(x for x in r if x['case']=='demanda_x4' and x['seed']==2)
  map_association(s,nom,'nominal');map_association(s,x4,'demanda_x4');plot3d(s,nom);ortho_maps(s,nom,x4)
  manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in OUT.glob('*.*') if f.suffix in ('.png','.pdf')}
  (OUT/'manifest_figuras.json').write_text(json.dumps(manifest,indent=2))
  print('Figuras  generadas',len(manifest))
if __name__=='__main__':
  main(sys.argv[1] if len(sys.argv)>1 else str(ROOT/'datos/mdt05_sector.tif'))
