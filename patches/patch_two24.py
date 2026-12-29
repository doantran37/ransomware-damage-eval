#!/usr/bin/env python3
"""
patch_two24.py -- rewrite the threshold-selection block of exp_two24.py so both
thresholds are chosen out-of-fold, then append a Table-2 printer.

WHAT IS WRONG IN exp_two24.py
-----------------------------
    taus = np.quantile(peak[OI], ...)
    act  = [... over BENI ...]        # ALL benign executions (the test set)
    los  = [... over RANI ...]        # ALL ransomware executions (the test set)
    b2   = ok[np.argmin(los[ok])]              -> t2  (block threshold)
    ok1  = np.where(los <= max(5.0, los.min()))
    b1   = ok1[np.argmax(taus[ok1])]           -> t1  (snapshot threshold)

BOTH thresholds are picked by optimising a metric measured on the same
executions that are then reported. Table 2 (loss / restore volume / shadow) is
therefore an optimistically biased estimate, exactly like Table 1 was.

THE FIX
-------
For each app-fold k, t1 and t2 are selected using only the out-of-fold scores of
the other five folds, then applied to fold k without further tuning. The VAR
cohort (unseen Conti variants) is disjoint from OI, so thresholds selected on
OI remain honest for it and are used unchanged.

No retraining logic changes -- the model fitting is untouched.

USAGE
    cd ~/doan_ransomware
    python patch_two24.py            # writes exp_two24_nested.py
    python exp_two24_nested.py
"""

import io, os, re, sys

SRC = os.path.expanduser('~/doan_ransomware/exp_two24.py')
DST = os.path.expanduser('~/doan_ransomware/exp_two24_nested.py')

START_ANCHOR = 'RM=np.zeros((N,T),np.float32)'
END_ANCHOR = "blocked=int(j2>=0),snap=int(j1>=0),shadow=np.nan,lead=np.nan))"

NEW_BLOCK = '''        RM=np.zeros((N,T),np.float32); fold=np.full(N,-1,np.int8)
        for k in range(6):
            tr=np.array([i for i in OI if app[i] not in (RAN[k],BEN[k])])
            te=np.array([i for i in OI if app[i] in (RAN[k],BEN[k])])
            r=rmx(conf(fit(mdl,tr,seed,BEST['%s|%d'%(mdl,k)])))
            RM[te]=r[te]; fold[te]=k
            if k==0: RM[VAR]=r[VAR]
        peak=np.array([RM[i,int(L[i])-1] for i in range(N)])

        def _sel(cal_idx,cal_ben,cal_ran,g,_RM=RM,_peak=peak):
            """Pick (t1,t2) using ONLY the calibration executions.
            Same selection rule as the original; the fix is which executions
            the rule is allowed to see."""
            if len(cal_ben)==0 or len(cal_ran)==0: return None
            taus=np.unique(np.quantile(_peak[cal_idx],np.linspace(0,1,161)))
            act=np.array([np.mean([tix(_RM,i,t_)>=0 for i in cal_ben]) for t_ in taus])
            los=np.array([np.mean([(MBD[i,tix(_RM,i,t_)] if tix(_RM,i,t_)>=0 else ENDD[i])
                                   for i in cal_ran]) for t_ in taus])
            ok=np.where(act<=g)[0]
            if len(ok)==0: return None
            t2=float(taus[ok[int(np.argmin(los[ok]))]])
            ok1=np.where(los<=max(5.0,los.min()))[0]
            t1=float(taus[ok1[int(np.argmax(taus[ok1]))]]) if len(ok1) else float(taus[0])
            return t1,t2

        for g in TARGETS:
            # ---- OI: nested, one threshold pair per held-out fold ----------
            for k in range(6):
                te_k=[i for i in OI if fold[i]==k]
                cal=np.array([i for i in OI if fold[i]!=k])
                cal_b=[i for i in cal if y[i]==0]; cal_r=[i for i in cal if y[i]==1]
                sel=_sel(cal,cal_b,cal_r,g)
                if sel is None: continue
                t1,t2=sel
                for i in te_k:
                    j1=tix(RM,i,t1); j2=tix(RM,i,t2)
                    endw=(CUMW[i,j2] if j2>=0 else ENDW[i])
                    shr=max(endw-(CUMW[i,j1] if j1>=0 else ENDW[i]),0)
                    if y[i]==1:
                        rows.append(dict(kind='r',model=mdl,seed=seed,target=g,app=str(app[i]),rid=int(i),
                            perm=float(MBD[i,j1] if j1>=0 else ENDD[i]),
                            single=float(MBD[i,j2] if j2>=0 else ENDD[i]),total=float(ENDD[i]),
                            blocked=int(j2>=0),snap=int(j1>=0),shadow=float(shr),
                            lead=float((ONSET[i]-j2)*W) if j2>=0 else np.nan))
                    else:
                        rows.append(dict(kind='b',model=mdl,seed=seed,target=g,app=str(app[i]),rid=int(i),
                            perm=np.nan,single=np.nan,total=np.nan,
                            blocked=int(j2>=0),snap=int(j1>=0),
                            shadow=float(shr),lead=np.nan))
            # ---- VAR: disjoint from OI, so OI-selected thresholds are honest
            selv=_sel(OI,BENI,RANI,g)
            if selv is not None:
                t1v,t2v=selv
                for i in VAR:
                    j1=tix(RM,i,t1v); j2=tix(RM,i,t2v)
                    rows.append(dict(kind='v',model=mdl,seed=seed,target=g,app=str(app[i]),rid=int(i),
                        perm=float(MBD[i,j1] if j1>=0 else ENDD[i]),
                        single=float(MBD[i,j2] if j2>=0 else ENDD[i]),total=float(ENDD[i]),
                        blocked=int(j2>=0),snap=int(j1>=0),shadow=np.nan,lead=np.nan))
'''

TABLE2 = '''

# ===================================================================
# Table 2 of the paper, printed directly (nested thresholds)
# ===================================================================
print('\\n' + '='*74)
print('TABLE 2 (paper)  --  nested thresholds, model=cnn, FPR budget <= 5%')
print('='*74)
_g, _m = 0.05, 'cnn'
_sng = S('r', _g, _m, 'single')     # 1-tier: block only, no snapshot
_prm = S('r', _g, _m, 'perm')       # 2-tier: permanent loss after snapshot
_shd = S('r', _g, _m, 'shadow')     # shadow storage between t1 and t2
_blk = S('r', _g, _m, 'blocked')
if _sng:
    _tot  = float(np.mean([ENDD[i] for i in RANI]))   # damage with no response
    _totw = float(np.mean([ENDW[i] for i in RANI]))   # full write volume
    print('%-18s %10s %12s %12s' % ('대응 정책', '영구 손실', '복구 대상량', '섀도 저장량'))
    print('%-18s %10.0f %12s %12.0f' % ('대응 없음',        _tot, '-', 0))
    print('%-18s %10.1f %12.0f %12.0f' % ('차단만 수행',     np.mean(_sng), 0, 0))
    print('%-18s %10.0f %12.0f %12.0f' % ('스냅숏만 수행',   0, _tot, _totw))
    print('%-18s %10.1f %12.1f %12.1f' % ('스냅숏+학습차단', np.mean(_prm),
                                          np.mean(_sng), np.mean(_shd)))
    print('\\n  차단율 %.0f%%   (모든 값은 실행당 MB, 10시드 평균)'
          % (100*np.mean(_blk)))
    print('  이 수치는 평가 대상 폴드를 제외한 폴드에서 선택한 임계값으로 산출되었습니다.')
else:
    print('  (no threshold met the 5% budget for cnn)')
'''


def main():
    if not os.path.exists(SRC):
        sys.exit(f'not found: {SRC}')
    lines = io.open(SRC, encoding='utf-8').read().split('\n')

    starts = [i for i, l in enumerate(lines) if START_ANCHOR in l]
    ends = [i for i, l in enumerate(lines) if END_ANCHOR in l]
    if len(starts) != 1 or len(ends) != 1:
        sys.exit(f'anchor match failed (start={len(starts)}, end={len(ends)}). '
                 'The file differs from what the patch expects -- stopping '
                 'rather than corrupting it.')
    s, e = starts[0], ends[0]
    if s >= e:
        sys.exit('anchors out of order -- stopping.')

    out = lines[:s] + NEW_BLOCK.rstrip('\n').split('\n') + lines[e + 1:]
    text = '\n'.join(out) + TABLE2

    io.open(DST, 'w', encoding='utf-8').write(text)

    import py_compile
    py_compile.compile(DST, doraise=True)

    print(f'replaced source lines {s+1}-{e+1}')
    print(f'wrote {DST}  ({len(text)} bytes, syntax OK)')
    print('\nnext:  python exp_two24_nested.py')


if __name__ == '__main__':
    main()
