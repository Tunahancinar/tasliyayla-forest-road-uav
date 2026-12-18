"""Fig. 1 location map: (a) Türkiye and (b) Bolu province on Google Earth imagery, (c) June 2021 orthophoto.

The Google Earth images are NOT distributed with this repository (Google Earth terms of use).
To redraw panels (a) and (b), capture the views listed in TILES_A and TILES_B in Google Earth
(web or Pro) with the "Clean" map style, a vertical field of view of 35 degrees, tilt 0 and
heading 0, using a camera URL of the form
    https://earth.google.com/web/@LAT,LON,0a,DISTANCEd,35y,0h,0t,0r
and save each full-window screenshot (1316 x 905 px in the original) as work/ge_tiles/<key>.jpg.
YTOP is the first image row below the Google Earth toolbar. Each screenshot is georeferenced
from its camera parameters (perspective camera at DISTANCE above LAT, LON).
A GeoJSON of Turkish provincial boundaries is also required (PROVINCES below).
"""
import os
from config import WORK_DIR, OUT_DIR, DATA_DIR, GCP_PROFILE, GCP_GNSS, FIG_DIR, ROOT
GE_TILES = os.environ.get("TASLIYAYLA_GE_TILES", str(WORK_DIR / "ge_tiles"))
PROVINCES = os.environ.get("TASLIYAYLA_PROVINCES", str(ROOT / "data" / "boundaries" / "turkey_provinces.geojson"))
import json, numpy as np, matplotlib.pyplot as plt, rasterio
import matplotlib.ticker as mt, matplotlib.patheffects as pe
from matplotlib.patches import Polygon as MPoly, Rectangle, Patch
from matplotlib.lines import Line2D
from pyproj import Transformer
from PIL import Image
from scipy.ndimage import map_coordinates
plt.rcParams['font.family']='serif'; plt.rcParams['font.serif']=['Times New Roman','Liberation Serif','DejaVu Serif']
LCC="+proj=lcc +lat_1=37 +lat_2=41 +lat_0=39 +lon_0=35 +datum=WGS84 +units=m"
tr=Transformer.from_crs("EPSG:4326",LCC,always_xy=True); inv=Transformer.from_crs(LCC,"EPSG:4326",always_xy=True)
R=6371000.
def ecef(lat,lon):
    la,lo=np.radians(lat),np.radians(lon); return np.stack([np.cos(la)*np.cos(lo),np.cos(la)*np.sin(lo),np.sin(la)],-1)
def proj(lat,lon,lat0,lon0,d,f,cx,cy):
    n0=ecef(lat0,lon0); e=np.array([-np.sin(np.radians(lon0)),np.cos(np.radians(lon0)),0]); u=np.cross(n0,e)
    P=R*ecef(lat,lon)-(R+d)*n0; x=P@e; y=P@u; z=-(P@n0); return cx+f*x/z, cy-f*y/z
def mosaic(tiles,x0,x1,y0,y1,res):
    xs=np.arange(x0,x1,res)+res/2; ys=np.arange(y1,y0,-res)-res/2
    X,Y=np.meshgrid(xs,ys); lon,lat=inv.transform(X,Y)
    out=np.zeros(X.shape+(3,)); wsum=np.zeros(X.shape)
    for key,lat0,lon0,d,ytop in tiles:
        im=np.asarray(Image.open(os.path.join(GE_TILES, f'{key}.jpg'))).astype(float); H,W=im.shape[:2]
        f=(H/2)/np.tan(np.radians(17.5)); px,py=proj(lat,lon,lat0,lon0,d,f,W/2,H/2)
        ok=(px>5)&(px<W-5)&(py>ytop)&(py<870); ok&=~((px<75)&(py>805)); ok&=~((px>1070)&(py>820))
        w=np.clip(np.minimum(np.minimum(px-5,W-5-px),np.minimum(py-ytop,870-py)),0,80)/80.0*ok
        for c in range(3):
            out[...,c]+=map_coordinates(im[...,c],[py.ravel(),px.ravel()],order=1,mode='nearest').reshape(X.shape)*w
        wsum+=w
    m=wsum>0; out[m]/=wsum[m][:,None]; print('coverage',m.mean())
    return np.clip(out,0,255).astype(np.uint8)
sx,sy=tr.transform(31.628,40.558)
extA=(-890e3,820e3,-330e3,430e3)
TILES_A=[('maw2vv',40.8,29.5,1030000,122),('gmjd8p',40.8,36.5,1030000,122),('14pt2t',40.8,43.0,1030000,122),
         ('koaizq',37.2,29.5,1030000,122),('den767',37.2,36.5,1030000,122),('l7370v',37.2,43.0,1030000,122)]
imgA=mosaic(TILES_A,*extA,750)
cxB,cyB=-290.4e3,183.1e3
extB=(cxB-95e3,cxB+95e3,cyB-113e3,cyB+113e3)
TILES_B=[('g8tdrs',41.15,31.55,250000,75),('ggqxlz',40.3,31.55,250000,122),('wucnze',39.6,31.55,250000,122)]
imgB=mosaic(TILES_B,*extB,160)
prov=json.load(open(PROVINCES))['features']
def pname(f): return f['properties'].get('name') or f['properties'].get('NAME') or ''
bolu=[f for f in prov if pname(f).lower().startswith('bolu')]
def rings(geom):
    polys=geom['coordinates'] if geom['type']=='MultiPolygon' else [geom['coordinates']]
    for p in polys:
        r=np.asarray(p[0]); x,y=tr.transform(r[:,0],r[:,1]); yield np.c_[x,y]
halo=[pe.withStroke(linewidth=2.2,foreground='black')]
def north_arrow(ax,x=0.93,y=0.80,h=0.11):
    tf=ax.transAxes; w=h*0.42*ax.bbox.height/ax.bbox.width
    ax.add_patch(Rectangle((x-w*0.95,y-0.02),w*1.9,h+0.085,transform=tf,fc='white',ec='none',alpha=0.85,zorder=19))
    ax.add_patch(MPoly([(x,y+h),(x+w/2,y),(x,y+h*0.28),(x-w/2,y)],closed=True,fc='black',ec='black',lw=0.6,transform=tf,zorder=20))
    ax.text(x,y+h+0.012,'N',transform=tf,ha='center',va='bottom',fontsize=9,fontweight='bold',zorder=20)
def scale_bar(ax,unit_len,label_vals,unit_name,x0f=0.60,yf=0.07,fs=7):
    x0,x1=ax.get_xlim(); y0,y1=ax.get_ylim(); X0=x0+x0f*(x1-x0); Y=y0+yf*(y1-y0); th=0.014*(y1-y0); vmax=label_vals[-1]
    ax.plot([X0,X0+vmax*unit_len],[Y,Y],color='black',lw=0.9,zorder=20,solid_capstyle='butt')
    for t in np.linspace(0,vmax,9): ax.plot([X0+t*unit_len]*2,[Y-th,Y+th],color='black',lw=0.9,zorder=20)
    for v in label_vals: ax.text(X0+v*unit_len,Y+1.6*th,f"{v:g}",ha='center',va='bottom',fontsize=fs,fontweight='bold',zorder=20)
    ax.text(X0+vmax*unit_len,Y-1.6*th,unit_name,ha='right',va='top',fontsize=fs,fontweight='bold',zorder=20)
def lab(ax,lon,lat,txt,dx=0,dy=0,ha='left'):
    x,y=tr.transform(lon,lat); ax.plot(x,y,'o',ms=3,mfc='white',mec='black',mew=0.5,zorder=8)
    ax.text(x+dx,y+dy,txt,color='white',fontsize=7,fontweight='bold',ha=ha,va='center',path_effects=halo,zorder=9)
def big(ax,lon,lat,txt,fs):
    x,y=tr.transform(lon,lat); ax.text(x,y,txt,color='white',fontsize=fs,fontweight='bold',ha='center',va='center',path_effects=halo,zorder=9)
with rasterio.open(str(DATA_DIR / '20210612_RTK_ORTO_5cm.tif')) as src:
    k=4; img=src.read([1,2,3],out_shape=(3,src.height//k,src.width//k)); b=src.bounds
    alpha=src.read(4,out_shape=(src.height//k,src.width//k)) if src.count>=4 else None
img=np.moveaxis(img,0,-1).astype(float); img=img/img.max() if img.max()>255 else img/255.
mask=(img.sum(-1)<=0.0)|((alpha==0) if alpha is not None else False); rgba=np.dstack([img,(~mask).astype(float)])
g=json.load(open(DATA_DIR / 'grid.json'))
NC=np.load(WORK_DIR / 'NC.npy'); S=np.load(WORK_DIR / 'S.npy'); ny,nx=NC.shape
xs=g['sol']+(np.arange(nx)+0.5)*0.1; ys=g['ust']-(np.arange(ny)+0.5)*0.1
plat=((NC>=-3.0)&(NC<=2.5)&(S>=-90)&(S<=110)).astype(float)
gn=np.loadtxt(GCP_GNSS,delimiter=',')
pr=np.loadtxt(GCP_PROFILE)
bc=tr.transform(31.606,40.735)
fig=plt.figure(figsize=(7.2,8.6))
gs=fig.add_gridspec(2,2,height_ratios=[1,1.45],width_ratios=[1,1.0],hspace=0.10,wspace=0.06)
axA=fig.add_subplot(gs[0,:]); axB=fig.add_subplot(gs[1,0]); axC=fig.add_subplot(gs[1,1])
axA.imshow(imgA,extent=extA,interpolation='bilinear')
for f in bolu:
    for r in rings(f['geometry']): axA.add_patch(MPoly(r,fill=False,ec='#FFD400',lw=1.0,zorder=5))
axA.set_xlim(extA[0],extA[1]); axA.set_ylim(extA[2],extA[3]); axA.set_aspect('equal')
axA.add_patch(Rectangle((extB[0],extB[2]),extB[1]-extB[0],extB[3]-extB[2],fill=False,ec='white',lw=1.0,zorder=6))
axA.plot(sx,sy,marker='*',ms=11,mfc='#D62728',mec='white',mew=0.6,zorder=7,ls='none'); axA.set_xticks([]); axA.set_yticks([])
lab(axA,28.98,41.01,'İstanbul',dx=-15e3,dy=22e3,ha='right'); lab(axA,32.85,39.93,'Ankara',dx=15e3)
lab(axA,31.606,40.735,'Bolu',dx=-12e3,dy=-28e3,ha='right')
big(axA,34.6,42.35,'BLACK SEA',9); big(axA,31.0,36.25,'MEDITERRANEAN SEA',8); big(axA,36.3,38.9,'TÜRKİYE',10)
north_arrow(axA,x=0.955,y=0.70,h=0.17)
axA.add_patch(Rectangle((0.585,0.02),0.38,0.17,transform=axA.transAxes,fc='white',ec='none',alpha=0.85,zorder=15))
scale_bar(axA,1000,[0,100,200,400],'Kilometers',x0f=0.61,yf=0.10)
axA.legend(handles=[Patch(fc='none',ec='#FFD400',lw=1.0,label='Bolu province'),
    Line2D([],[],marker='*',ms=10,mfc='#D62728',mec='black',ls='none',label='Study area'),
    Rectangle((0,0),1,1,fill=False,ec='black',lw=1.0,label='Extent of (b)')],
    loc='lower left',frameon=True,framealpha=0.9,edgecolor='none',prop={'weight':'bold','size':7})
axB.imshow(imgB,extent=extB,interpolation='bilinear')
for f in bolu:
    for r in rings(f['geometry']): axB.add_patch(MPoly(r,fill=False,ec='#FFD400',lw=1.2,zorder=5))
axB.plot(*bc,marker='s',ms=5,mfc='white',mec='black',mew=0.8,ls='none',zorder=7)
axB.text(bc[0]+4e3,bc[1],'Bolu',color='white',fontsize=7,fontweight='bold',ha='left',va='center',path_effects=halo,zorder=9)
axB.plot(sx,sy,marker='*',ms=13,mfc='#D62728',mec='white',mew=0.6,ls='none',zorder=7)
axB.set_xlim(extB[0],extB[1]); axB.set_ylim(extB[2],extB[3]); axB.set_aspect('equal',adjustable='box'); axB.set_xticks([]); axB.set_yticks([])
big(axB,31.05,41.32,'BLACK SEA',8)
north_arrow(axB,x=0.90,y=0.82,h=0.10)
axB.add_patch(Rectangle((0.50,0.015),0.48,0.115,transform=axB.transAxes,fc='white',ec='none',alpha=0.85,zorder=15))
scale_bar(axB,1000,[0,10,20,40],'Kilometers',x0f=0.55,yf=0.065)
axB.legend(handles=[Patch(fc='none',ec='#FFD400',lw=1.2,label='Bolu province'),
    Line2D([],[],marker='s',ms=5,mfc='white',mec='black',ls='none',label='Bolu city centre'),
    Line2D([],[],marker='*',ms=10,mfc='#D62728',mec='black',ls='none',label='Study area')],
    loc='lower left',frameon=True,framealpha=0.9,edgecolor='none',prop={'weight':'bold','size':7})
axC.imshow(rgba,extent=(b.left,b.right,b.bottom,b.top),origin='upper',interpolation='bilinear')
axC.contourf(xs,ys,plat,levels=[0.5,1.5],colors=['#3A7BD5'],alpha=0.45,zorder=4)
axC.contour(xs,ys,np.where((S>=-90)&(S<=110),NC,np.nan),levels=[0],colors=['#D62728'],linewidths=1.0,zorder=5)
axC.plot(pr[:,1],pr[:,2],'^',ms=5,mfc='#F2A600',mec='black',mew=0.6,zorder=6,ls='none')
axC.plot(gn[:,2],gn[:,1],'o',ms=5,mfc='#00B894',mec='black',mew=0.6,zorder=6,ls='none')
axC.set_xlim(383735,383905); axC.set_ylim(4492330,4492555); axC.set_aspect('equal',adjustable='box')
axC.set_xticks([383760,383820,383880]); axC.set_yticks([4492350,4492400,4492450,4492500])
for a in (axC.xaxis,axC.yaxis): a.set_major_formatter(mt.FormatStrFormatter('%d'))
axC.tick_params(labelsize=7); axC.yaxis.tick_right(); axC.yaxis.set_label_position('right')
plt.setp(axC.get_yticklabels(),rotation=90,va='center')
axC.set_xlabel('Easting, TUREF/TM33 (m)',fontsize=9); axC.set_ylabel('Northing, TUREF/TM33 (m)',fontsize=9)
north_arrow(axC,x=0.90,y=0.82,h=0.10)
axC.add_patch(Rectangle((0.50,0.015),0.48,0.115,transform=axC.transAxes,fc='white',ec='none',alpha=0.85,zorder=15))
scale_bar(axC,1,[0,12.5,25,50],'Meters',x0f=0.55,yf=0.065)
axC.legend(handles=[Patch(fc='#3A7BD5',alpha=0.45,label='Road platform'),Line2D([],[],color='#D62728',lw=1.0,label='Road axis'),
    Line2D([],[],marker='^',ms=5,mfc='#F2A600',mec='black',ls='none',label='Profile GCPs'),
    Line2D([],[],marker='o',ms=5,mfc='#00B894',mec='black',ls='none',label='GNSS GCPs')],
    loc='lower left',frameon=True,framealpha=0.9,edgecolor='none',prop={'weight':'bold','size':7})
for ax,l in ((axA,'a'),(axB,'b'),(axC,'c')):
    ax.text(0.012,0.985,f'({l})',transform=ax.transAxes,ha='left',va='top',fontsize=9,fontweight='bold',bbox=dict(fc='white',ec='none',alpha=0.85,pad=1.5),zorder=25)

fig.savefig(FIG_DIR / 'Fig_01_location_map.png', dpi=350)
print('saved', FIG_DIR / 'Fig_01_location_map.png')
