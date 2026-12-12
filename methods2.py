"""Two-group (differential activity) versions of both frameworks."""
import numpy as np
from scipy import stats, optimize, special
from methods import bh, _fit_fdist

def logratio(dna, rna, dna_lib, rna_lib):
    lr = np.log2((rna+1)/rna_lib) - np.log2((dna+1)/dna_lib)
    return lr - np.median(lr, axis=0, keepdims=True)

def A_2group(dna, rna, dna_lib, rna_lib, g):
    """Ratio + empirical Bayes moderated two-sample t (mpralm-style)."""
    lr = logratio(dna, rna, dna_lib, rna_lib)
    g = np.asarray(g, bool)
    n1, n2 = g.sum(), (~g).sum()
    m1 = lr[:, g].mean(1); m2 = lr[:, ~g].mean(1)
    ss = ((lr[:, g]-m1[:,None])**2).sum(1) + ((lr[:,~g]-m2[:,None])**2).sum(1)
    dfree = n1+n2-2
    s2 = ss/dfree
    d0, s0_2 = _fit_fdist(np.clip(s2, 1e-12, None), dfree)
    if np.isinf(d0):
        s2p = np.full_like(s2, s0_2); dft = np.full(len(s2), 1e6)
    else:
        s2p = (d0*s0_2 + dfree*s2)/(d0+dfree); dft = np.full(len(s2), d0+dfree)
    diff = m1-m2
    t = diff/np.sqrt(s2p*(1/n1+1/n2))
    p = 2*stats.t.sf(np.abs(t), dft)
    return dict(effect=diff, stat=t, p=p, fdr=bh(p), d0=d0)

def _nll2(par, y, off, x, phi):
    mu = np.exp(off + par[0] + par[1]*x); r = 1.0/phi
    return -np.sum(special.gammaln(y+r)-special.gammaln(r)-special.gammaln(y+1)
                   + r*np.log(r/(r+mu)) + y*np.log(mu/(r+mu)))

def B_2group(dna, rna, dna_lib, rna_lib, g, phi=None):
    """NB GLM with group term, DNA as offset (MPRAnalyze-style)."""
    n = dna.shape[0]; x = np.asarray(g, float)
    sj = (rna_lib/rna_lib.sum())/(dna_lib/dna_lib.sum())
    off = np.log(np.clip(dna, 0.5, None)) + np.log(sj)[None, :]
    def fit(i, ph):
        return optimize.minimize(_nll2, [0.0, 0.0], args=(rna[i], off[i], x, ph),
                                 method='Nelder-Mead',
                                 options=dict(xatol=1e-6, fatol=1e-8, maxiter=2000)).x
    if phi is None:
        def tot(lp):
            ph = np.exp(lp)
            return sum(_nll2(fit(i, ph), rna[i], off[i], x, ph) for i in range(n))
        phi = np.exp(optimize.minimize_scalar(tot, bounds=(np.log(1e-3), np.log(10)),
                                              method='bounded', options=dict(xatol=1e-3)).x)
    r = 1.0/phi; beta = np.zeros(n); se = np.zeros(n)
    for i in range(n):
        par = fit(i, phi); mu = np.exp(off[i] + par[0] + par[1]*x)
        w = mu*r/(r+mu)
        # 2x2 observed information for (intercept, group)
        I = np.array([[w.sum(), (w*x).sum()], [(w*x).sum(), (w*x*x).sum()]])
        try: V = np.linalg.inv(I)
        except np.linalg.LinAlgError: V = np.full((2,2), np.nan)
        beta[i] = par[1]; se[i] = np.sqrt(V[1,1]) if V[1,1] > 0 else np.nan
    z = beta/se; p = 2*stats.norm.sf(np.abs(z))
    return dict(effect=beta/np.log(2), stat=z, p=p, fdr=bh(p), phi=phi)
