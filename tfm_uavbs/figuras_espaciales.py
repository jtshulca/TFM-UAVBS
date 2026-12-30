"""Figuras de la evaluación espacial a partir de los datos calculados."""
from pathlib import Path
import sys, csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from rasterio.io import MemoryFile
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
out=Path(os.environ.get('TFM_REPRO_OUT',root))/'Figuras';out.mkdir(parents=True,exist_ok=True)
def read(name):
    with (root/'datos_derivados'/name).open() as f:return list(csv.DictReader(f))
coords=read('coordenadas_figura_espacial.csv');hist=read('historial_DE.csv')
import rasterio
with rasterio.open(Path(__file__).resolve().parent.parent/'datos/MDT05_Tres_Cantos_3x3km.tif') as d:
    h=d.read(1); b=d.bounds
    assert d.crs.to_epsg()==25830 and h.shape==(600,600)
# Coordenadas del modelo (origen 5 m dentro del ráster).
extent=[(b.left-442432)/1000,(b.right-442432)/1000,(b.bottom-4497460)/1000,(b.top-4497460)/1000]
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,'savefig.dpi':300})
colors=['#0065a8','#d55e00']; cmap=plt.get_cmap('terrain')
fig,axs=plt.subplots(1,2,figsize=(10,5.2),layout='constrained')
for ax,sep in zip(axs,[1000,2000]):
    rows=[r for r in coords if int(r['separation_m'])==sep]; assert len(rows)==34
    im=ax.imshow(h,extent=extent,origin='upper',cmap=cmap,interpolation='nearest')
    for j in sorted({int(r['station']) for r in rows}):
        rr=[r for r in rows if int(r['station'])==j]; r=rr[0]; sx,sy,alt=[float(r[k]) for k in ['station_x_m','station_y_m','station_H_agl_m']]; sx/=1000;sy/=1000
        x=np.array([float(r['x_m']) for r in rr])/1000;y=np.array([float(r['y_m']) for r in rr])/1000;c=colors[j-1]
        for xx,yy in zip(x,y):ax.plot([xx,sx],[yy,sy],color=c,lw=.7,alpha=.55,zorder=2)
        ax.scatter(x,y,s=17,c=c,edgecolors='white',linewidth=.45,zorder=3)
        ax.scatter(sx,sy,s=70,marker='^',facecolors='none',edgecolors=c,linewidth=1.6,zorder=4)
        ax.annotate(f'BS {j}: {alt:.1f} m AGL'.replace('.',','),(sx,sy),xytext=(0,-18),textcoords='offset points',ha='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.92,pad=2),zorder=6)
    ax.add_patch(Rectangle((.995,.995),1,1,fill=False,ls='--',lw=1,ec='#333333',zorder=5))
    ax.annotate('Sector nominal\n(1 × 1 km)',(1.995,1.995),xytext=(-4,-4),textcoords='offset points',ha='right',va='top',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2),zorder=6)
    ax.set(xlim=(0,2.99),ylim=(0,2.99),xticks=[0,1,2,2.99],yticks=[0,1,2,2.99],xticklabels=['0','1','2','2,99'],yticklabels=['0','1','2','2,99'],xlabel='Este local (km)',title=f'Separación {sep//1000} km; $K={len(set(r["station"] for r in rows))}$');ax.set_aspect('equal')
axs[0].set_ylabel('Norte local (km)');axs[1].tick_params(labelleft=False)
fig.colorbar(im,ax=axs,shrink=.8,pad=.025,label='Cota del terreno (m)')
fig.legend(handles=[Line2D([],[],marker='o',ls='none',color=c,label=f'UE de BS {i}') for i,c in enumerate(colors,1)]+[Line2D([],[],marker='^',ls='none',markerfacecolor='none',color='#555555',label='UAV-BS (color de celda)')],loc='outside lower center',ncols=3,frameon=False)
fig.savefig(out/'despliegues_separacion.png',bbox_inches='tight');plt.close(fig)
# Historial completo: escala horizontal logarítmica para distinguir el inicio.
fig,axs=plt.subplots(1,2,figsize=(9,3.55),layout='constrained')
for ax,sep in zip(axs,[1000,2000]):
    for seed,ls in zip([2,7,19],['-','--',':']):
        rr=[r for r in hist if int(r['separation_m'])==sep and int(r['seed'])==seed]
        assert len(rr)==80
        ax.step([int(r['generation']) for r in rr],[float(r['objective']) for r in rr],where='post',label=f'Semilla {seed}',ls=ls,lw=1.5)
    ax.set(xlabel='Generación (escala log.)',title=f'Separación {sep//1000} km; $K=1$',xscale='log',yscale='log' if sep==1000 else 'linear',xlim=(1,80))
    ax.set_xticks([1,2,5,10,20,40,80],labels=['1','2','5','10','20','40','80']);ax.grid(alpha=.22);ax.legend(frameon=False)
axs[0].set_ylabel('Función objetivo $F_K$ (escala log.)');axs[1].set_ylabel('Función objetivo $F_K$ (escala lineal)')
fig.savefig(out/'convergencia_DE_espacial.png',bbox_inches='tight');plt.close(fig)
# Malla: máximo de cobertura entre las cinco alturas para cada coordenada horizontal.
from matplotlib.colors import BoundaryNorm
rows=[r for r in read('malla_2km.csv') if float(r['ue_height_m'])==1.5 and r['alternate_registration']=='False']
assert len(rows)==1125
xy={}
for r in rows:
    key=(int(r['x_m']),int(r['y_m']));xy.setdefault(key,[]).append(int(r['covered']))
assert len(xy)==225 and all(len(v)==5 for v in xy.values())
full=[r for r in rows if int(r['covered'])==34];assert len(full)==1
f=full[0];assert (int(f['x_m']),int(f['y_m']),int(f['H_agl_m']))==(1700,1300,120)
fig,ax=plt.subplots(figsize=(6.6,5.3),layout='constrained')
ax.imshow(h,extent=extent,origin='upper',cmap='Greys',alpha=.16)
a=np.array(list(xy)); vals=np.array([max(v) for v in xy.values()]);im=ax.scatter(a[:,0]/1000,a[:,1]/1000,c=vals,cmap='viridis',vmin=0,vmax=34,marker='s',s=90,edgecolors='none')
ax.scatter(1.7,1.3,s=170,facecolors='none',edgecolors='#d62728',linewidth=2,marker='o',zorder=4)
ax.annotate(f'34 UE; 120 m AGL\nRecurso requerido: {100*float(f["required_fraction_if_full"]):.2f} %'.replace('.',','),(1.7,1.3),xytext=(.5,-.17),textcoords='axes fraction',ha='center',arrowprops=dict(arrowstyle='->',color='#d62728'),bbox=dict(facecolor='white',edgecolor='#d62728',pad=3),fontsize=9,zorder=5)
ax.set(xlim=(0,2.99),ylim=(0,2.99),xlabel='Este local (km)',ylabel='Norte local (km)',xticks=[0,1,2,2.99],yticks=[0,1,2,2.99],xticklabels=['0','1','2','2,99'],yticklabels=['0','1','2','2,99']);ax.set_aspect('equal')
fig.colorbar(im,ax=ax,label='Máximo de UE con cobertura',ticks=[0,5,10,15,20,25,30,34],shrink=.9)
fig.savefig(out/'malla_cobertura_2km.png',bbox_inches='tight');plt.close(fig)
