"""Paired resampling and familywise error control."""

from itertools import product

import numpy as np


def holm_adjust(p_values):
    p = np.asarray(p_values, float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("p-values must be a finite vector on [0, 1]")
    order = np.argsort(p,kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def paired_hierarchical_interval(differences, *, seed, draws=4000, confidence=.95):
    """Resample independent clusters, then paired observations within each cluster."""
    groups = [np.asarray(x,float) for x in differences]
    if (len(groups)<2 or any(x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() for x in groups)
            or draws < 2 or not 0 < confidence < 1):
        raise ValueError("need at least two clusters and two finite paired observations per cluster")
    rng=np.random.default_rng(seed)
    # Draw rows separately before drawing clusters so every occurrence of a
    # repeated cluster within a bootstrap trial has an independent resample.
    resampled=np.stack([x[rng.integers(len(x),size=(draws,len(groups),len(x)))].mean(axis=2) for x in groups])
    cluster_indices=rng.integers(len(groups),size=(draws,len(groups)))
    samples=resampled[cluster_indices,np.arange(draws)[:,None],np.arange(len(groups))[None,:]].mean(axis=1)
    endpoints=[(1-confidence)/2,(1+confidence)/2]
    return float(np.mean([x.mean() for x in groups])),np.quantile(samples,endpoints)


def paired_signflip(differences):
    """Exact two-sided randomization p-value for sign-exchangeable cluster differences."""
    values=np.asarray(differences,float)
    if values.ndim!=1 or not 1<=len(values)<=16 or not np.isfinite(values).all():
        raise ValueError("exact sign flip accepts 1–16 finite cluster effects")
    signs=np.asarray(list(product((-1,1),repeat=len(values))))
    observed=abs(values.sum())
    return float(np.mean(np.abs(signs@values)>=observed-4*np.finfo(float).eps*np.abs(values).sum()))
