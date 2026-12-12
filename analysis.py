"""
Comparison of two statistical frameworks for MPRA activity calling.
Data: Lambert et al. 2021 eLife, in vivo AAV MPRA, P7 mouse cortex (STAR408).
Method A: ratio-based linear model with empirical Bayes variance moderation (mpralm-style)
Method B: negative binomial GLM on counts with DNA as offset (MPRAnalyze-style)
"""
import numpy as np, pandas as pd
from scipy import stats, optimize, special

rng = np.random.default_rng(0)
df = pd.read_csv('STAR408_counts.csv', index_col=0)

DNA = ['L1-gDNA_S70','L2-gDNA_S71','L3-gDNA_S72','L4-gDNA_S73']
RNA = ['OldL1-cDNA_S75','OldL2-cDNA_S76','OldL3-cDNA_S77','NewL4-cDNA_S78']

# --- Filter as in the original study: >=200 reads in the pre-viral library ---
keep = df['Maxiprep_S80'] >= 200
d = df[keep].copy()
print(f"Amplicons: {len(df)} -> {keep.sum()} after library filter (>=200 Maxiprep reads)")

dna = d[DNA].to_numpy(float)
rna = d[RNA].to_numpy(float)
names = d['Amp_name'].to_numpy()
n, J = dna.shape

# library sizes from the FULL table (before filtering)
dna_lib = df[DNA].sum().to_numpy(float)
rna_lib = df[RNA].sum().to_numpy(float)

# =====================================================================
# METHOD A : mpralm-style  (log2 ratio + moderated t)
# =====================================================================
# normalised log2(RNA/DNA) with a 1-count prior, per biological replicate
lr = (np.log2((rna + 1) / rna_lib) - np.log2((dna + 1) / dna_lib))
# centre each replicate (removes replicate-level offset, as mpralm's normalisation does)
lr = lr - np.median(lr, axis=0, keepdims=True)

mean_lr = lr.mean(axis=1)
s2 = lr.var(axis=1, ddof=1)          # per-amplicon residual variance
dfree = J - 1

def fit_fdist(s2, df1):
    """Smyth (2004) method-of-moments estimate of prior variance d0,s0^2."""
    z = np.log(s2)
    e = z - special.digamma(df1/2) + np.log(df1/2)
    emean = e.mean()
    evar = e.var(ddof=1) - special.polygamma(1, df1/2)
    if evar > 0:
        # solve trigamma(d0/2) = evar
        f = lambda x: special.polygamma(1, np.exp(x)/2) - evar
        lo, hi = -20.0, 20.0
        d0 = 2*np.exp(optimize.brentq(f, lo, hi))
        s0_2 = np.exp(emean + special.digamma(d0/2) - np.log(d0/2))
    else:
        d0, s0_2 = np.inf, np.exp(emean)
    return d0, s0_2

d0, s0_2 = fit_fdist(s2, dfree)
print(f"[A] empirical Bayes prior: d0={d0:.2f}, s0^2={s0_2:.4f}")

# moderated variance and t statistic
if np.isinf(d0):
    s2_post = np.full_like(s2, s0_2); df_total = np.full(n, 1e6)
else:
    s2_post = (d0*s0_2 + dfree*s2) / (d0 + dfree)
    df_total = np.full(n, d0 + dfree)

t_mod = mean_lr / np.sqrt(s2_post / J)
p_A = 2*stats.t.sf(np.abs(t_mod), df_total)

# =====================================================================
# METHOD B : MPRAnalyze-style (NB GLM, DNA as offset)
# =====================================================================
# log mu_ij = log(DNA_ij) + log(s_j) + beta_i ; test beta_i = 0
sj = (rna_lib / rna_lib.sum()) / (dna_lib / dna_lib.sum())
offset = np.log(np.clip(dna, 0.5, None)) + np.log(sj)[None, :]

def nb_nll_beta(beta, y, off, phi):
    mu = np.exp(off + beta)
    r = 1.0/phi
    return -np.sum(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y+1)
                   + r*np.log(r/(r+mu)) + y*np.log(mu/(r+mu)))

def fit_beta(y, off, phi):
    res = optimize.minimize_scalar(nb_nll_beta, bounds=(-15, 15),
                                   args=(y, off, phi), method='bounded')
    return res.x

def total_nll(log_phi):
    phi = np.exp(log_phi)
    tot = 0.0
    for i in range(n):
        b = fit_beta(rna[i], offset[i], phi)
        tot += nb_nll_beta(b, rna[i], offset[i], phi)
    return tot

# common dispersion across amplicons (edgeR-style shared estimate)
opt = optimize.minimize_scalar(total_nll, bounds=(np.log(1e-3), np.log(10)), method='bounded')
phi = np.exp(opt.x)
print(f"[B] common NB dispersion phi = {phi:.4f}  (BCV = {np.sqrt(phi):.3f})")

beta = np.zeros(n); se = np.zeros(n)
r = 1.0/phi
for i in range(n):
    b = fit_beta(rna[i], offset[i], phi)
    mu = np.exp(offset[i] + b)
    # observed Fisher information for beta in NB with log link
    I = np.sum(mu*r/(r+mu))
    beta[i] = b; se[i] = 1/np.sqrt(I) if I > 0 else np.nan

z = beta/se
p_B = 2*stats.norm.sf(np.abs(z))

# =====================================================================
def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    q = np.empty(m); q[o] = np.minimum.accumulate((p[o]*m/np.arange(1, m+1))[::-1])[::-1]
    return np.clip(q, 0, 1)

out = pd.DataFrame({
    'amplicon': names,
    'mean_log2_ratio': mean_lr,
    'raw_var': s2, 'post_var': s2_post,
    't_mod': t_mod, 'p_A': p_A, 'fdr_A': bh(p_A),
    'beta_nb': beta/np.log(2), 'se_nb': se/np.log(2), 'z_nb': z,
    'p_B': p_B, 'fdr_B': bh(p_B),
    'dna_mean': dna.mean(1), 'rna_mean': rna.mean(1),
    'maxiprep': d['Maxiprep_S80'].to_numpy(),
})
out.to_csv('results.csv', index=False)

A = out.fdr_A < 0.05
B = out.fdr_B < 0.05
print(f"\n--- Active amplicons at FDR < 0.05 ---")
print(f"  Method A (ratio + moderated t): {A.sum()}")
print(f"  Method B (NB GLM):              {B.sum()}")
print(f"  Both:      {(A & B).sum()}")
print(f"  A only:    {(A & ~B).sum()}")
print(f"  B only:    {(B & A.map(lambda x: not x)).sum()}")
print(f"  Neither:   {(~A & ~B).sum()}")
jac = (A & B).sum() / (A | B).sum()
print(f"  Jaccard:   {jac:.3f}")
rho = stats.spearmanr(out.t_mod, out.z_nb).statistic
print(f"  Spearman rho (test statistics): {rho:.3f}")
