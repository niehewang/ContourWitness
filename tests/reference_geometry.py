"""Fixed comparison between signed-distance registration mechanisms."""
import numpy as np
from scipy import ndimage as ndi
def sdf(m):
    assert m.ndim==2 and m.dtype==bool
    if m.all() or not m.any():return np.full(m.shape,(1 if m.all() else -1)*max(m.shape),np.float32)
    return np.where(m,ndi.distance_transform_edt(m)-.5,.5-ndi.distance_transform_edt(~m)).astype('f')
def centered_kernel(delta,h):
    return np.exp(-np.abs(delta-np.median(delta))/h).mean()
def fields(ms):
    x=np.stack([sdf(m) for m in ms])
    gx=np.gradient(x,axis=2)
    gy=np.gradient(x,axis=1)
    return x,gx,gy
names=['self_center','source_mae','symmetric_center','normal','transport','normal_only','profile','peak','coherent_peak','one_sided_peak']
def onemask(a,b,h=2.,w=4.):
    s,dx,dy=a;t,ex,ey=b
    left=np.abs(s)<=w;right=np.abs(t)<=w
    if left.sum()<16 or right.sum()<16:return np.zeros(len(names))
    band=left|right
    u=(s-t)[left];dif=(s-t)[band]
    L=np.median(u);M=np.median(dif)
    dot=dx[band]*ex[band]+dy[band]*ey[band]
    leng=np.hypot(dx[band],dy[band])*np.hypot(ex[band],ey[band])
    normal=np.clip(dot/np.maximum(leng,1e-5),0,1)
    # Gaussian offset kernel; empirical density evaluated on a frozen pixel grid.
    grid=np.arange(-4.,4.01,.5,dtype='f')[:,None]
    support=np.exp(-.5*((dif[None,:]-grid)/1.5)**2)
    best=support.mean(1).max()
    align=normal**2
    z=(support*align).mean(1).max()
    right_d=(s-t)[right]
    # Band-balanced center uses both directed profiles.
    mc=(np.median(u)+np.median(right_d))*.5
    quant=np.exp(-abs(dif-M)/h)
    # Local gain discounting distant mismatches is bounded.
    return np.array([np.exp(-abs(u-L)/h).mean(),-np.abs(u-L).mean(),quant.mean(),
                     (quant*align).mean(),.5*(np.exp(-abs(u-mc)/h).mean()+np.exp(-abs(right_d-mc)/h).mean()),
                     align.mean(),np.mean(np.exp(-abs(dif-M)/.7)),best,z,np.max(np.exp(-.5*((u[None,:]-grid)/1.5)**2).mean(1))])
def controls():
    a=np.zeros((3,44,44),bool);a[0,10:34,10:34]=1;a[1,8:36,8:36]=1;a[2,9:20,12:34]=1
    x=list(zip(*fields(a)))
    self=onemask(x[0],x[0]); assert self[0]==1 and self[1]==0 and self[7]==1
    assert onemask(x[0],x[1])[7] > onemask(x[0],x[2])[7]
    assert np.allclose(onemask(x[0],x[2])[2:9],onemask(x[2],x[0])[2:9])
    e=list(zip(*fields(np.zeros((2,44,44),bool))))
    assert np.all(onemask(e[0],x[0])==0)
    assert centered_kernel(np.arange(10.),2)==centered_kernel(np.arange(10.)-3,2)
