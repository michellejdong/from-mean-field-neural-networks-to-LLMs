"""Interpret only saved train and held-out checkpoints in a named depth comparison window."""

TARGETS = (25, 50, 75, 90)
PLATEAU_MIN_TAU = 100
PLATEAU_MAX_SPREAD = .05


def sustained_intermediate(points):
    """The longest observed 25–<90% segment meeting the pilot's plateau rule."""
    best = None
    for start, (t0, first) in enumerate(points):
        if not .25 <= first < .9:
            continue
        lo = hi = first
        for end in range(start + 1, len(points)):
            t, held = points[end]
            if not .25 <= held < .9:
                break
            lo, hi = min(lo, held), max(hi, held)
            if hi - lo > PLATEAU_MAX_SPREAD + 1e-12:
                break
            span = t - t0
            if end - start >= 2 and span >= PLATEAU_MIN_TAU and (best is None or span > best["span"]):
                best = {"start": t0, "end": t, "span": span, "low": lo, "high": hi}
    return best


def saved_milestones(log, cutoff):
    observed = [(t, tr, te) for s,t,tr,te in zip(log["step"],log["tau"],log["acc_tr"],log["acc_te"],strict=True)
                if s > 0 and t <= cutoff]
    fit_index = next((i for i,(_,tr,_) in enumerate(observed) if tr>=.99),None)
    fit = observed[fit_index] if fit_index is not None else (None,None,None)
    after = [(t,a) for t,_,a in observed[fit_index+1:]] if fit_index is not None else []
    milestones = {p:next((t for t,a in after if a>=p/100),None) for p in TARGETS}
    first_90 = next((t for t,_,a in observed if a>=.9), None)
    first_25 = next((t for t,_,a in observed if a>=.25), None)
    if fit_index is None:
        outcome = "99% train fit not observed"
    elif first_90 is not None:
        outcome = "immediate high generalization" if first_90 <= 2 * fit[0] else "delayed high generalization"
    elif first_25 is not None:
        outcome = "early partial improvement" if first_25 <= 2 * fit[0] else "delayed partial improvement"
    else:
        outcome = "stayed low in the window"
    return {
        "last_logged_tau": observed[-1][0] if observed else None,
        "final_held_out": observed[-1][2] if observed else None,
        "best_after_initialization": max((a for _,_,a in observed), default=None),
        "tau_at_train_99": fit[0], "held_out_at_train_99": fit[2],
        "best_strictly_after_fit": max((a for _,a in after), default=None),
        **{f"first_post_fit_{p}": t for p,t in milestones.items()},
        "plateau": sustained_intermediate(after), "outcome": outcome,
    }
