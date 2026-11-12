"""Independent-run bootstrap and exact-moment checks of saved simulations."""
import json
import numpy as np
import pilot as P
from paired_weight_comparison import RES,PREFIX,load,save,read_runs


def verify_results():
    pred=load('prediction')
    raw=read_runs()
    rng=np.random.default_rng(9917)
    d=np.zeros(8);d[P.idx(1,'W')]=1;d[P.idx(1,'R')]=-1
    v1,v2=np.r_[d,np.zeros(8)],np.r_[np.zeros(8),d]
    out={}
    for alpha in [.2,.1,.07,.05]:
        rows=[r for r in raw if r['alpha']==alpha]
        obs=np.array([r['observations'] for r in rows])
        means=np.array([r['linear_moments_sum'] for r in rows])/obs[:,None]
        m=np.array(pred['moments'][str(alpha)]['mean'])
        C=np.array(pred['moments'][str(alpha)]['covariance'])
        ga,gb=P.gaps[0]+v1@m,P.gaps[0]+v2@m
        exact=np.array([ga,gb,ga*ga+v1@C@v1,gb*gb+v2@C@v2,ga*gb+v1@C@v2])
        se=means.std(axis=0,ddof=1)/np.sqrt(len(rows))
        z=(means.mean(axis=0)-exact)/se
        probabilities=np.array([r['real_count'] for r in rows])/obs[:,None]
        indices=rng.integers(len(rows),size=(5000,len(rows)))
        resampled=probabilities[indices].mean(axis=1)
        ratio=resampled[:,2]/resampled[:,1]
        if np.max(abs(z))>4:
            raise AssertionError(f'linear moment check exceeds four marginal MC standard errors: {alpha}, {z}')
        out[str(alpha)]={'linear_gap_moments_MC':means.mean(axis=0).tolist(),
            'linear_gap_moments_exact':exact.tolist(),'z_scores':z.tolist(),
            'rate_to_variance_ratio_bootstrap95':np.quantile(ratio,[.025,.975]).tolist()}
    save('diagnostics',out)
    return out


if __name__=='__main__':
    print(json.dumps(verify_results(),indent=2))
