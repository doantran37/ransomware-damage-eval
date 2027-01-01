"""Re-implementation of the lost extract_ext3.py from Table 2 / Section 3.2 of the manuscript.
One npz per execution: features for several window lengths + damage curves + write stream for replay."""
import sys, os, numpy as np, pandas as pd
HI, LO, SPAN = 0.9, 0.3, 240.0           # LO is not stated in the manuscript: assumption
def rd(p, cols):
    src=p
    if not os.path.exists(p) and os.path.exists(p[:-4]+'.zip'):
        import zipfile; zf=zipfile.ZipFile(p[:-4]+'.zip'); nm=[n for n in zf.namelist() if n.endswith('.csv')]; assert len(nm)==1,nm
        src=zf.open(nm[0]); p=p[:-4]+'.zip'
    if not os.path.exists(p) or os.path.getsize(p)==0: return np.zeros((0,1+len(cols)))
    a=pd.read_csv(src,header=None,usecols=[0,1]+cols,dtype=np.float64,on_bad_lines='skip',engine='c').to_numpy()
    a=np.column_stack([a[:,0]+a[:,1]*1e-9,a[:,2:]]); return a[np.argsort(a[:,0],kind='stable')]
def first_occ(keys):
    """mask of first occurrence, in order"""
    m=np.zeros(len(keys),bool)
    if len(keys): m[np.unique(keys,return_index=True)[1]]=True
    return m
def expand(lba,n):
    idx=np.repeat(np.arange(len(lba)),n); off=np.arange(len(idx))-np.repeat(np.cumsum(n)-n,n)
    return idx,lba[idx]+off
def feats(w,m,r,t0,W):
    T=int(round(SPAN/W)); last=max([x[-1,0] for x in (w,m,r) if len(x)])
    L=min(T,int((last-t0)//W)+1); F=np.zeros((T,24),np.float32)
    def b(x):
        i=((x[:,0]-t0)//W).astype(int); k=(i>=0)&(i<T); return i[k],x[k]
    bc=lambda i,v:np.bincount(i,v,T)
    def ms(i,v):
        n=np.maximum(np.bincount(i,minlength=T),1); mu=bc(i,v)/n
        return mu,np.sqrt(np.maximum(bc(i,v*v)/n-mu*mu,0))
    def mx(i,v):
        o=np.zeros(T); np.maximum.at(o,i,v); return o
    def addr(i,lba):
        d=np.diff(lba,prepend=lba[:1]) if len(lba) else lba
        seq=ms(i,(d==8).astype(float))[0]; disp=ms(i,np.log1p(np.abs(d)))[0]
        c=lba-lba.mean() if len(lba) else lba
        return seq,disp,np.log1p(ms(i,c)[1])
    i,x=b(w); s,e=x[:,2],x[:,3]; n=np.bincount(i,minlength=T)
    F[:,0]=np.log1p(n); F[:,1]=np.log1p(bc(i,s)); F[:,2],F[:,3]=ms(i,e); F[:,4]=mx(i,e)
    F[:,5]=ms(i,(e>HI).astype(float))[0]; F[:,6]=ms(i,(e<LO).astype(float))[0]
    F[:,7],F[:,8],F[:,9]=addr(i,x[:,1]); wi,wp=i,(x[:,1].astype(np.int64)>>3)
    D=bc(i,(e>HI).astype(float))
    i,x=b(m); s,e=x[:,2],x[:,3]
    F[:,10]=np.log1p(np.bincount(i,minlength=T)); F[:,11]=np.log1p(bc(i,s)); F[:,12],F[:,13]=ms(i,e)
    F[:,14]=mx(i,e); F[:,15]=ms(i,(e>HI).astype(float))[0]
    i,x=b(r); F[:,16]=np.log1p(np.bincount(i,minlength=T)); F[:,17]=np.log1p(bc(i,x[:,2]))
    F[:,18],F[:,19],F[:,20]=addr(i,x[:,1]); F[:,21]=F[:,16]
    if len(x):
        k,pg=expand(x[:,1].astype(np.int64)>>3,np.maximum(1,np.ceil(x[:,2]/4096)).astype(int)); pw=i[k]
        f=first_occ(pg); up,uw=pg[f],pw[f]; o=np.argsort(up); up,uw=up[o],uw[o]
        F[:,23]=np.log1p(np.cumsum(np.bincount(uw,minlength=T)))
        if len(wp):
            q=np.minimum(np.searchsorted(up,wp),len(up)-1); hit=(up[q]==wp)&(uw[q]<wi)
            F[:,22]=ms(wi,hit.astype(float))[0]
    F[L:]=0
    return F,D,L
def one(d,out):
    w=rd(d+'/ata_write.csv',[2,3,4]); r=rd(d+'/ata_read.csv',[2,3]); m=rd(d+'/mem_write.csv',[2,3,4])
    t0=min(x[0,0] for x in (w,m,r) if len(x)); o={}
    for W in (0.25,0.5,1.0,2.0):
        o[f'X{W}'],o[f'D{W}'],o[f'L{W}']=feats(w,m,r,t0,W)
    # damage curves on 0.25 s grid (cumulative at window END), bytes
    t=w[:,0]-t0; lba=w[:,1].astype(np.int64); sz=w[:,2]; e=w[:,3]; G=np.arange(1,int(SPAN/0.25)+1)*0.25
    cum=lambda tt,v:np.concatenate([[0],np.cumsum(v)])[np.searchsorted(tt,G)]
    for c in (0.8,0.9,0.95): o[f'ops{c}']=cum(t,(e>c)*4096.); o[f'byt{c}']=cum(t,(e>c)*sz)
    n=np.maximum(1,np.ceil(sz/512)).astype(int); idx,bl=expand(lba,n)
    for c in (0.8,0.9,0.95):
        h=e[idx]>c; f=first_occ(bl[h]); o[f'uni{c}']=cum(t[idx[h][f]],np.full(f.sum(),512.))
    f=first_occ(bl); o['L']=cum(t[idx[f]],np.full(f.sum(),512.)); o['L_total']=f.sum()*512.; o['all']=cum(t,sz)
    o.update(wt=t,wl=lba,wn=n.astype(np.int32),wtot=sz.sum(),nops=len(w),dur=t[-1] if len(t) else 0,nread=len(r))
    np.savez_compressed(out,**o)
if __name__=='__main__':
    d=sys.argv[1]; out=sys.argv[2]
    if not os.path.exists(out): one(d,out)
