import numpy as np, cv2
from scipy import ndimage as ndi
R=0.1
def slope_aspect(z):
    gy,gx=np.gradient(z,R)          # gy: satır yönü (güneye doğru artar)
    gN=-gy                          # kuzeye doğru eğim
    slope=np.arctan(np.hypot(gx,gN))
    aspect=np.arctan2(gx,gN)        # kuzeyden saat yönünde (bakı)
    return slope,aspect
def shift(z,dx,dy):
    # dx doğu (m), dy kuzey (m) kaydırma: yeni[i,j]=z[i+dy/R, j-dx/R]
    zf=np.where(np.isfinite(z),z,0).astype('float32'); m=np.isfinite(z).astype('float32')
    M=np.float32([[1,0,dx/R],[0,1,-dy/R]])
    a=cv2.warpAffine(zf,M,(z.shape[1],z.shape[0]),flags=cv2.INTER_LINEAR,borderValue=0)
    mm=cv2.warpAffine(m,M,(z.shape[1],z.shape[0]),flags=cv2.INTER_LINEAR,borderValue=0)
    a[mm<0.999]=np.nan; return a
def nmad(x): x=x[np.isfinite(x)]; return 1.4826*np.median(np.abs(x-np.median(x)))
def design(X,Y,order):
    cols=[np.ones_like(X),X,Y]
    if order>=2: cols+= [X*X,X*Y,Y*Y]
    return np.stack(cols,1)
def robust_poly(X,Y,dh,order,it=5):
    keep=np.ones(dh.size,bool)
    for _ in range(it):
        A=design(X[keep],Y[keep],order); c,*_=np.linalg.lstsq(A,dh[keep],rcond=None)
        res=dh-design(X,Y,order)@c; s=nmad(res); keep=np.abs(res-np.median(res))<3*s
    return c
def coregister(ref,z,stable,order=1,max_it=8,rng=np.random.default_rng(0)):
    H,W=ref.shape
    yy,xx=np.mgrid[0:H,0:W]; X=(xx*R-W*R/2)/100; Y=(-(yy*R)+H*R/2)/100
    slope,aspect=slope_aspect(ref)
    dx=dy=0.0; zc=z.copy(); log=[]
    corr=np.zeros_like(ref)
    for k in range(max_it):
        dh=zc-corr-ref
        m=stable&np.isfinite(dh)&(slope>np.radians(5))&(slope<np.radians(45))
        idx=np.flatnonzero(m); idx=rng.choice(idx,min(300000,idx.size),replace=False)
        y=dh.ravel()[idx]/np.tan(slope.ravel()[idx]); asp=aspect.ravel()[idx]
        med=np.median(dh.ravel()[idx]); s=nmad(dh.ravel()[idx]); ok=np.abs(dh.ravel()[idx]-med)<3*s
        # y = a*cos(b-asp)+c = p*cos(asp)+q*sin(asp)+c
        A=np.stack([np.cos(asp[ok]),np.sin(asp[ok]),np.ones(ok.sum())],1)
        (p,q,c),*_=np.linalg.lstsq(A,y[ok],rcond=None)
        # dh = z_t - z_ref ≈ -(shift·grad) ; çözüm: kayma vektörü (q,p) doğu,kuzey
        ddx, ddy = q, p
        dx+=ddx; dy+=ddy
        zc=shift(z,dx,dy)
        dh=zc-ref
        m2=stable&np.isfinite(dh)
        idx=np.flatnonzero(m2); idx=rng.choice(idx,min(300000,idx.size),replace=False)
        cpoly=robust_poly(X.ravel()[idx],Y.ravel()[idx],dh.ravel()[idx],order)
        corr=(design(X.ravel(),Y.ravel(),order)@cpoly).reshape(H,W).astype('float32')
        res=(dh-corr)[m2]
        log.append((k,dx,dy,float(np.median(res)),nmad(res)))
        if np.hypot(ddx,ddy)<0.005: break
    return zc-corr, dict(dx=dx,dy=dy,poly=cpoly.tolist(),order=order,log=log,corr=corr)

def coregister2(ref,z,stable,order=2,rng=np.random.default_rng(0),fitmask=None):
    """A: NK + düzlem yakınsayana kadar. B: dirençli polinom (order) yüzeyi. C: son NK."""
    if fitmask is None: fitmask=np.ones_like(stable)
    zc,info=coregister(ref,z,stable&fitmask,1,max_it=10)
    H,W=ref.shape
    yy,xx=np.mgrid[0:H,0:W]; X=((xx*R)-W*R/2)/100; Y=(-(yy*R)+H*R/2)/100
    dh=zc-ref; m=stable&fitmask&np.isfinite(dh)
    idx=np.flatnonzero(m); idx=rng.choice(idx,min(400000,idx.size),replace=False)
    def des(X,Y,o):
        cols=[np.ones_like(X)]
        for n in range(1,o+1):
            for i in range(n+1): cols.append(X**(n-i)*Y**i)
        return np.stack(cols,1)
    keep=np.ones(idx.size,bool); y=dh.ravel()[idx]; Xs=X.ravel()[idx]; Ys=Y.ravel()[idx]
    for _ in range(6):
        c,*_=np.linalg.lstsq(des(Xs[keep],Ys[keep],order),y[keep],rcond=None)
        r=y-des(Xs,Ys,order)@c; s=nmad(r); keep=np.abs(r-np.median(r))<3*s
    surf=(des(X.ravel(),Y.ravel(),order)@c).reshape(H,W).astype('float32')
    out=zc-surf
    info.update(order2=order,coef2=c.tolist(),surf=surf)
    return out,info

def lowpass_surface(dh,mask,shape,bin_m=10,sigma_m=20):
    """Stabil piksel artıklarının bin medyanı + normalize Gauss yumuşatma (boşlukları da doldurur)."""
    H,W=shape; b=int(bin_m/R)
    hb,wb=int(np.ceil(H/b)),int(np.ceil(W/b))
    med=np.full((hb,wb),np.nan,'float32')
    ys,xs=np.nonzero(mask); vals=dh[ys,xs]; by=ys//b; bx=xs//b; key=by*wb+bx
    o=np.argsort(key); key=key[o]; vals=vals[o]
    u,st=np.unique(key,return_index=True); en=np.r_[st[1:],key.size]
    for kk,s,e in zip(u,st,en):
        if e-s>=50: med.flat[kk]=np.median(vals[s:e])
    w=np.isfinite(med).astype('float32'); m0=np.where(np.isfinite(med),med,0).astype('float32')
    sg=sigma_m/bin_m
    num=cv2.GaussianBlur(m0,(0,0),sg); den=cv2.GaussianBlur(w,(0,0),sg)
    # geniş boşluklar için daha büyük ölçekle doldur
    num2=cv2.GaussianBlur(m0,(0,0),sg*4); den2=cv2.GaussianBlur(w,(0,0),sg*4)
    s=np.where(den>0.05,num/np.maximum(den,1e-6),num2/np.maximum(den2,1e-6)).astype('float32')
    return cv2.resize(s,(W,H),interpolation=cv2.INTER_LINEAR)[:H,:W]

def coregister3(ref,z,stable,bias_mask,sigma_m=20,fitmask=None):
    if fitmask is None: fitmask=np.ones_like(stable)
    zc,info=coregister(ref,z,stable&fitmask,1,max_it=10)
    surf=lowpass_surface(zc-ref,stable&bias_mask&fitmask&np.isfinite(zc-ref),ref.shape,sigma_m=sigma_m)
    zc2=zc-surf
    # bükülme kalktıktan sonra son bir yatay kayma düzeltmesi
    zc3,info2=coregister(ref,zc2,stable&fitmask,1,max_it=6)
    info.update(surf=surf,dx2=info2['dx'],dy2=info2['dy'],sigma=sigma_m)
    return zc3,info

def axis_coords(road):
    ys,xs=np.nonzero(road); P=np.stack([xs*R,-ys*R],1); mu=P.mean(0)
    u,s,vt=np.linalg.svd(P-mu,full_matrices=False); e1=vt[0]; e2=np.array([-e1[1],e1[0]])
    return mu,e1,e2
def sn_grid(shape,mu,e1,e2):
    H,W=shape; yy,xx=np.mgrid[0:H,0:W]; X=xx*R-mu[0]; Y=-yy*R-mu[1]
    return (X*e1[0]+Y*e1[1]).astype('float32'),(X*e2[0]+Y*e2[1]).astype('float32')
def des_sn(s,n,kind):
    s=s/100; n=n/100
    if kind=='plane': return np.stack([np.ones_like(s),s,n],1)
    if kind=='s2': return np.stack([np.ones_like(s),s,n,s*s,s*n],1)
    if kind=='s3': return np.stack([np.ones_like(s),s,n,s*s,s*n,s**3,s*s*n],1)
def corridor_coreg(ref,z,stable,fitm,S,N,kind,rng=np.random.default_rng(1)):
    dx=dy=0.0; zc=z.copy(); corr=np.zeros_like(ref)
    slope,aspect=slope_aspect(ref)
    for it in range(10):
        dh=zc-corr-ref
        m=stable&fitm&np.isfinite(dh)&(slope>np.radians(5))&(slope<np.radians(45))
        idx=np.flatnonzero(m); idx=rng.choice(idx,min(300000,idx.size),replace=False)
        v=dh.ravel()[idx]; med=np.median(v); sd=nmad(v); ok=np.abs(v-med)<3*sd
        asp=aspect.ravel()[idx][ok]; y=v[ok]/np.tan(slope.ravel()[idx][ok])
        (p,q,c),*_=np.linalg.lstsq(np.stack([np.cos(asp),np.sin(asp),np.ones(asp.size)],1),y,rcond=None)
        dx+=q; dy+=p; zc=shift(z,dx,dy)
        dh=zc-ref; m2=stable&fitm&np.isfinite(dh)
        idx=np.flatnonzero(m2); idx=rng.choice(idx,min(300000,idx.size),replace=False)
        y=dh.ravel()[idx]; s=S.ravel()[idx]; n=N.ravel()[idx]; keep=np.ones(y.size,bool)
        for _ in range(6):
            cc,*_=np.linalg.lstsq(des_sn(s[keep],n[keep],kind),y[keep],rcond=None)
            r=y-des_sn(s,n,kind)@cc; sd=nmad(r); keep=np.abs(r-np.median(r))<3*sd
        corr=(des_sn(S.ravel(),N.ravel(),kind)@cc).reshape(ref.shape).astype('float32')
        if np.hypot(q,p)<0.003: break
    return zc-corr,dict(dx=dx,dy=dy,coef=cc.tolist(),kind=kind,corr=corr,it=it+1)
