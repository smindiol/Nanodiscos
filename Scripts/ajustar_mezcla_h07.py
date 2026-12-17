"""Gaussian mixture fits used to describe H07 final observables."""

from collections import Counter

import numpy as np
from scipy.special import logsumexp, xlogy

COVARIANCE_FLOOR = 0.0025
CANDIDATES = range(1, 6)
CRITERIA = ("aicc", "bic", "icl")
MIN_GROUP = 5
DELTA = 2.0
PILOT_SEED = 20261216
H07_GRID_INDEX = 4

def constrain(covariances):
    values, vectors = np.linalg.eigh(covariances)
    return (vectors * np.maximum(values, COVARIANCE_FLOOR)[..., None, :]) @ vectors.swapaxes(-2,-1)

def probabilities(x, weights, means, cov):
    delta = x[:,None,:] - means
    quad = np.einsum("nki,kij,nkj->nk",delta,np.linalg.inv(cov),delta)
    log_density = np.log(weights) - .5*(x.shape[1]*np.log(2*np.pi) + np.linalg.slogdet(cov)[1] + quad)
    norm = logsumexp(log_density,axis=1)
    return float(norm.sum()),np.exp(log_density-norm[:,None])

def em(x, k, rng):
    n = len(x)
    mean = x[rng.choice(n,k,replace=False)]
    delta = x-x.mean(axis=0)
    cov = np.repeat(constrain(delta.T@delta/n)[None],k,axis=0)
    weights = np.full(k,1/k)
    previous = -np.inf
    for _ in range(400):
        likelihood,p = probabilities(x,weights,mean,cov)
        if abs(likelihood-previous) < 1e-7:
            break
        previous = likelihood
        mass = p.sum(axis=0)
        if np.any(mass < 1e-8):
            return None
        weights = mass/n
        mean = (p.T@x)/mass[:,None]
        local = x[:,None,:]-mean
        cov = constrain(np.einsum("nk,nki,nkj->kij",p,local,local)/mass[:,None,None])
    likelihood,p = probabilities(x,weights,mean,cov)
    counts=np.bincount(p.argmax(axis=1),minlength=k)
    if np.any(counts<MIN_GROUP):
        return None
    d = x.shape[1]
    parameters = k * (1 + d + d * (d + 1) // 2) - 1
    aic = -2 * likelihood + 2 * parameters
    aicc = aic + 2 * parameters * (parameters + 1) / (n - parameters - 1)
    return {"bic":float(-2*likelihood+parameters*np.log(n)),
            "aic":float(aic),"aicc":float(aicc),"weights":weights,
            "means":mean,"covariances":cov,"probabilities":p}

def fitted(values, rng, starts):
    n,d=values.shape
    scale=values.std(axis=0)
    x=(values-values.mean(axis=0))/np.where(scale>0,scale,1)
    scores={}
    fits={}
    for k in CANDIDATES:
        p=k*(1+d+d*(d+1)//2)-1
        if p>=n-1:
            continue
        candidates=[]
        for _ in range(1 if k==1 else starts):
            model=em(x,k,rng)
            if model is None:
                continue
            assignments=model["probabilities"].argmax(axis=1)
            if np.bincount(assignments,minlength=k).min()>=MIN_GROUP:
                candidates.append(model)
        if not candidates:
            continue
        model=min(candidates,key=lambda r:r["bic"])
        prob=model["probabilities"]
        scores[k]={c:float(model[c]) for c in ("aicc","bic")}
        scores[k]["icl"]=float(model["bic"]-2*xlogy(prob,prob).sum())
        fits[k]=model
    chosen={c:min(k for k in scores if scores[k][c]-min(r[c] for r in scores.values())<=DELTA)
            for c in CRITERIA}
    k=chosen["icl"]
    model=fits[k]
    order=np.argsort(model["means"][:,d-1],kind="stable")
    prob=model["probabilities"][:,order]
    return scores,chosen,prob

def fit_h07(state):
    """Run the original E, Mz, E+Mz sequence to preserve the random stream."""
    replicas = state["replicas"]
    values = np.array([(r["energy"], r["mz"]) for r in replicas])
    rng = np.random.default_rng(PILOT_SEED + H07_GRID_INDEX)
    for columns in ((0,), (1,), (0, 1)):
        scores, chosen, probability = fitted(values[:, columns], rng, 16)
    labels = probability.argmax(axis=1) + 1
    contingency = Counter((r["group"], int(label)) for r, label in zip(replicas, labels, strict=True))
    return {
        "seed": PILOT_SEED + H07_GRID_INDEX,
        "selected_components": chosen,
        "scores_by_components": scores,
        "contingency": [
            {"morphology_group": group, "mixture_component": component, "count": count}
            for (group, component), count in sorted(contingency.items())
        ],
    }
