"""Exact-max open-loop replay for toy2d; numerical feasibility, not interval certification."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import logsumexp, xlogy


def validate_control(ts, probabilities):
    ts = np.asarray(ts, float)
    p = np.asarray(probabilities, float)
    if (ts.ndim != 1 or len(ts) < 2 or ts[0] != 0 or
            not np.isfinite(ts).all() or not (np.diff(ts) > 0).all()):
        raise ValueError("control times must start at zero and increase strictly")
    if p.shape == (len(ts), 2):
        p = np.column_stack((p, 1-p.sum(axis=1)))
    if p.shape != (len(ts), 3) or not np.isfinite(p).all():
        raise ValueError("expected two or three probabilities per knot")
    if (p < -1e-14).any() or not np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-13):
        raise ValueError("control probabilities must belong to the simplex")
    p = np.maximum(p, 0)
    return ts, p/p.sum(axis=1, keepdims=True)


def amplify_control(ts, probabilities, baseline, strength):
    """Scale log likelihood ratios, then normalize; zero probabilities are admissible."""
    ts, p = validate_control(ts, probabilities)
    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("strength must be positive")
    with np.errstate(divide="ignore"):
        logits = np.log(baseline) + strength*(np.log(p)-np.log(baseline))
    p = np.exp(logits-logsumexp(logits, axis=1, keepdims=True))
    return p


def replay_control(w, ts, probabilities, *, margin=.005, extra=20., max_step=.02,
                   rtol=1e-10, atol=1e-12, trace=False):
    """Start EXACTLY at q*, interpolate admissible controls, then use baseline (zero cost).

    Stop on the first crossing of gap=-margin. A failed replay still reports its closest
    approach. Integration error is not interval bounded: this is a numerical candidate.
    """
    import toy2d as model
    ts, p = validate_control(ts, probabilities)
    if margin <= 0 or extra < 0 or max_step <= 0:
        raise ValueError("require a strict positive margin, nonnegative extra, positive max_step")
    baseline = model.P0

    def gap(y):
        return model.DELTA+(1+w)*y[0]-w*y[1]

    def rhs(t, y, free=False):
        pi = baseline if free else np.array([np.interp(t, ts, p[:, k]) for k in range(3)])
        x = y[:2]
        v = pi[0]*(model.RL+model.GAM*np.maximum(model.QS+x, model.B)-model.QS-x)
        v += pi[1]*(model.RE-model.QS-x)
        return np.array([v[0], model.C*v[1], xlogy(pi, pi/baseline).sum()])

    def event(t, y):
        return gap(y)+margin
    event.terminal = True
    event.direction = -1

    solutions = []
    y = np.zeros(3)  # no Gaussian initial offset, and no uncharged initial bridge
    for start, end, free in ((0., ts[-1], False), (ts[-1], ts[-1]+extra, True)):
        if end <= start:
            continue
        solution = solve_ivp(lambda t,y: rhs(t,y,free), (start,end), y,
                             method="DOP853", rtol=rtol, atol=atol,
                             max_step=max_step, events=event, dense_output=True)
        if not solution.success:
            raise RuntimeError(solution.message)
        solutions.append(solution)
        y = solution.y[:,-1]
        if len(solution.t_events[0]):
            break
    times = np.concatenate([s.t for s in solutions])
    states = np.concatenate([s.y for s in solutions], axis=1)
    gaps = model.DELTA+(1+w)*states[0]-w*states[1]
    closest = int(np.argmin(gaps))
    result = {"status": "numerical_feasible_path" if gap(y) <= -margin+1e-9 else "did_not_reach_margin",
              "certified": False, "initial_deviations": [0.,0.], "margin": margin,
              "cost": float(y[2]), "time": float(times[-1]),
              "learner_gaps": (model.DELTA+y[:2]).tolist(), "terminal_gap": float(gap(y)),
              "minimum_sampled_gap": float(gaps[closest]), "closest_time": float(times[closest]),
              "closest_cost": float(states[2,closest]), "control_end": float(ts[-1]),
              "after_control": "baseline probabilities; zero additional KL cost",
              "max_step": max_step, "rtol": rtol, "atol": atol}
    if trace:
        result["times"], result["states"] = times, states
    return result


def fixed_step_endpoint(w, ts, probabilities, end, dt):
    """Independent classical RK4 replay at a specified time (no event interpolation)."""
    import toy2d as model
    ts, p = validate_control(ts, probabilities)
    if end <= 0 or dt <= 0:
        raise ValueError("end and dt must be positive")

    def rhs(t, y, free):
        pi = model.P0 if free else np.array([np.interp(t, ts, p[:, k]) for k in range(3)])
        x = y[:2]
        v = pi[0]*(model.RL+model.GAM*np.maximum(model.QS+x,model.B)-model.QS-x)
        v += pi[1]*(model.RE-model.QS-x)
        return np.array([v[0],model.C*v[1],xlogy(pi,pi/model.P0).sum()])

    y = np.zeros(3)
    for start, stop, free in ((0., min(end,ts[-1]), False), (ts[-1],end,True)):
        if stop <= start:
            continue
        n = int(np.ceil((stop-start)/dt)); h = (stop-start)/n
        for k in range(n):
            t = start+k*h
            k1=rhs(t,y,free); k2=rhs(t+h/2,y+h*k1/2,free)
            k3=rhs(t+h/2,y+h*k2/2,free); k4=rhs(t+h,y+h*k3,free)
            y += h*(k1+2*k2+2*k3+k4)/6
    return {"dt":dt, "time":end, "cost":float(y[2]),
            "learner_gaps":(model.DELTA+y[:2]).tolist(),
            "terminal_gap":float(model.DELTA+(1+w)*y[0]-w*y[1])}
