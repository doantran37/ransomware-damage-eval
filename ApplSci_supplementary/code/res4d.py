"""Out-of-fold counterpart of the window-length runs"""
import os as _os; CODE=_os.path.dirname(_os.path.abspath(__file__)); ROOT=_os.environ.get('RERUN',_os.path.join(_os.path.dirname(CODE),'rerun'))
import os; os.environ['M']='gbdt,mlp'; from res4b import *
W=float(os.environ['WIN'])
for m in have:
    R4[f'W{W}_|{m}|oof']=r=pack('fam',m,tag=f'W{W}_',mode='oof'); print(W,m,round(r['E'],1),round(r['fp'],3),round(r['det'],2))
json.dump(R4,open(ROOT+'/res4.json','w'))
