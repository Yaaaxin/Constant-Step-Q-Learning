"""Check saddlepoint interpolation at extra levels near the event boundary."""
import time
import numpy as np
import rate as R
import rate_markov as RM
from paired_weight_comparison import RES,PREFIX,load,save
from joint_paths import JointPaths,direction


def refine():
    data=load('prediction');rates=load('rates');model=JointPaths()
    start=time.time()
    for name in ['RR','variance','rate']:
        item=data['methods'][name]
        if 'interpolation_refinement' in item:
            continue
        w,c2=item['w'],rates['methods'][name]['leading_variance']
        path=np.load(RES/(PREFIX+'path_'+name+'.npz'))
        coarse=np.array(item['curve'])
        extra=[]
        for level in [-4.5,-5.5,-5.75]:
            y=path['y'].copy();y[:4*R.n]*=level/(-R.GAP)
            select=np.unique(np.linspace(0,len(path['x'])-1,min(1000,len(path['x']))).astype(int))
            try:
                I,dI,_=model.instanton(direction(w),level,
                    guess=(path['x'][select],y[:,select],float(path['T'][0])),max_nodes=32000)
            except RuntimeError:
                I,dI,_=model.instanton(direction(w),level,max_nodes=32000)
            extra.append([level,I,dI])
            print(name,'refined level',level,'elapsed',time.time()-start,flush=True)
        curve=np.array(sorted([*coarse.tolist(),*extra],key=lambda row:abs(row[0])))
        cgf=R.CGF(curve,(c2,0,0))
        changes={}
        for a,row in item['predictions'].items():
            new=RM.hybrid2(float(a),cgf,c2,row['mean_gap']-R.GAP,row['variance_gap'])
            old=row['hybrid']
            row['hybrid_before_refinement']=old
            row['hybrid']=new
            changes[a]=(new-old)/old
        item['curve']=curve.tolist()
        item['interpolation_refinement']={'additional_levels':extra,'relative_prediction_change':changes,
            'interpretation':'interpolation sensitivity only; does not bound the hybrid approximation error'}
        save('prediction',data)
        print(name,'refinement',changes,'elapsed',time.time()-start,flush=True)
    return data


if __name__=='__main__':
    refine()
