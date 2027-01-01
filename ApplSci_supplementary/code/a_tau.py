from an1 import *
print('== calibration benign n per protocol/fold, seed 0')
for p in ('fam','famvar','hw','celfam','famonly'):
    z=sc('gbdt',p,0)
    if z is None: continue
    T=np.where((z['fold']>=0)&d.keep)[0]; print(p,[(int((d.y[T[z['fold'][T]!=k]]==0).sum()),int((d.y[T[z['fold'][T]!=k]]==1).sum()),'test',int((d.y[z[f'te{k}']]==0).sum()),int((d.y[z[f'te{k}']]==1).sum())) for k in range(6)])
for m in sys.argv[1].split(','):
    for p,mode in (('fam','oof'),('fam','strict'),('famvar','oof')):
        for b in (.01,.02,.05,.1,.2):
            r=[]
            for nm,ru in (('code',tau_code),('sec3.5',tau_ms),('above-max',tau_above)):
                q=summ(m,p,b,ru,mode); r.append(nm+' '+('infeasible' if q is None else f"FP {q['fp']:.3f} det {q['det']:.2f} E {q['E']:.1f} nex {q['nex']:.0f} "))
            print(p,mode,m,b,' || '.join(r),flush=True)
