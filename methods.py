"""Reusable implementations of the two MPRA activity-calling frameworks."""
import numpy as np
from scipy import stats, optimize, special

def bh(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    q = np.empty(m); q[o] = np.minimum.accumulate((p[o]*m/np.arange(1, m+1))[::-1])[::-1]
    return np.clip(q, 0, 1)

def _fit_fdist(s2, df1):
    z = np.log(s2); e = z - special.digamma(df1/2) + np.log(df1/2)
    evar = e.var(ddof=1) - special.polygamma(1, df1/2)
    if evar > 0:
        f = lambda x: special.polygamma(1, np.exp(x)/2) - evar
        d0 = 2*np.exp(optimize.brentq(f, -20, 20))
        s0_2 = np.exp(e.mean() + special.digamma(d0/2) - np.log(d0/2))
    else:
        d0, s0_2 = np.inf, np.exp(e.mean())
    return d0, s0_2

def method_A(dna, rna, dna_lib, rna_lib):
    """Ratio-based linear model with empirical Bayes variance moderation (mpralm-style)."""
    J = dna.shape[1]
    lr = np.log2((rna+1)/rna_lib) - np.log2((dna+1)/dna_lib)
    lr = lr - np.median(lr, axis=0, keepdims=True)
    m = lr.mean(1); s2 = lr.var(1, ddof=1); dfree = J-1
    d0, s0_2 = _fit_fdist(s2, dfree)
    if np.isinf(d0):
        s2p = np.full_like(s2, s0_2); dft = np.full(len(s2), 1e6)
    else:
        s2p = (d0*s0_2 + dfree*s2)/(d0+dfree); dft = np.full(len(s2), d0+dfree)
    t = m/np.sqrt(s2p/J)
    p = 2*stats.t.sf(np.abs(t), dft)
    return dict(effect=m, stat=t, p=p, fdr=bh(p), raw_var=s2, post_var=s2p, d0=d0, s0_2=s0_2)

def _nll(beta, y, off, phi):
    mu = np.exp(off+beta); r = 1.0/phi
    return -np.sum(special.gammaln(y+r)-special.gammaln(r)-special.gammaln(y+1)
                   + r*np.log(r/(r+mu)) + y*np.log(mu/(r+mu)))

def _fit_beta(y, off, phi):
    return optimize.minimize_scalar(_nll, bounds=(-15,15), args=(y,off,phi),
                                    method='bounded').x

def method_B(dna, rna, dna_lib, rna_lib, phi=None):
    """NB GLM on RNA counts with DNA as offset (MPRAnalyze-style)."""
    n = dna.shape[0]
    sj = (rna_lib/rna_lib.sum())/(dna_lib/dna_lib.sum())
    off = np.log(np.clip(dna, 0.5, None)) + np.log(sj)[None, :]
    if phi is None:
        def tot(lp):
            ph = np.exp(lp)
            return sum(_nll(_fit_beta(rna[i], off[i], ph), rna[i], off[i], ph) for i in range(n))
        phi = np.exp(optimize.minimize_scalar(tot, bounds=(np.log(1e-3), np.log(10)),
                                              method='bounded').x)
    r = 1.0/phi; beta = np.zeros(n); se = np.zeros(n)
    for i in range(n):
        b = _fit_beta(rna[i], off[i], phi); mu = np.exp(off[i]+b)
        I = np.sum(mu*r/(r+mu))
        beta[i] = b; se[i] = 1/np.sqrt(I) if I > 0 else np.nan
    z = beta/se; p = 2*stats.norm.sf(np.abs(z))
    return dict(effect=beta/np.log(2), stat=z, p=p, fdr=bh(p), se=se/np.log(2), phi=phi)
