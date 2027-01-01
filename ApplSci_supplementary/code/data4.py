"""Per-execution records, thresholds and calibration outcomes behind the tables of the main text -> CSV files in argv[1]"""
from pol import *; import csv
O=sys.argv[1]; rid=[str(x) for x in (d.rid if hasattr(d,'rid') else np.arange(d.N))]
wr=lambda n:csv.writer(open(f'{O}/{n}','w',newline=''),lineterminator='\n')
T=wr('thresholds_all.csv'); T.writerow('model protocol calibration budget seed fold tau failed n_benign_cal n_ransomware_cal fp_calibration'.split())
A=wr('results_b05.csv'); A.writerow('model protocol calibration seed fold index label peak_score crossing_window E_MB'.split())
C=wr('calibration_sets.csv'); C.writerow('protocol seed fold role indices'.split())
seen=set()
for m in MOD:
    for p in ('fam','famvar','hw','hwonly','cel','mix','rand'):
        for mode in (('strict','oof') if p in('fam','famvar','hw','cel') else ('strict',)):
            for s in range(nseed(m) if p!='rand' else 10 if nseed(m)>1 else 1):
                for k,(te,RM,cal,RC) in enumerate(folds(p,m,s,mode)):
                    pk=peak(d,RC); bc=cal[d.y[cal]==0]
                    key=(p,s if p in('rand',) else 'all',k)
                    if key not in seen: seen.add(key); C.writerow([*key,'calibration',' '.join(map(str,cal))]); C.writerow([*key,'test',' '.join(map(str,te))])
                    for b in ((.01,.02,.05,.1,.2) if p in('fam','famvar') else (.05,)):
                        t=tau_code(d,RC,pk,cal,b); f=t is None
                        if f: t=float(np.nextafter(np.float32(pk[bc].max()),np.float32(9)))
                        T.writerow([m,p,mode,b,s,k,repr(float(t)),int(f),len(bc),len(cal)-len(bc),round(float((pk[bc]>=t).mean()),4)])
                        if b==.05:
                            j=first(d,RM,te,t); e=dm(d,te,j); q=peak(d,RM)[te]
                            for i,jj,ee,qq in zip(te,j,e,q): A.writerow([m,p,mode,s,k,i,int(d.y[i]),f'{qq:.6g}',jj if jj>=0 else '',round(float(ee),4) if d.y[i]==1 else ''])
Z=wr('termination_per_seed.csv'); Z.writerow('model calibration budget seed program terminated of'.split())
for m in MOD:
    for mode in ('strict','oof'):
        for b in (.01,.02,.05,.1,.2):
            K=J(m,b,mode)[0]
            for s in range(len(K)):
                for q in BEN: I=B[d.app[B]==q]; Z.writerow([m,mode,b,s,q,int((K[s,I]>=0).sum()),len(I)])
print('ok')
