import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':200})
res = pd.read_csv('results.csv')
pA = np.load('null2_pA.npy'); pB = np.load('null2_pB.npy')
CA, CB = '#1f6f8b', '#c1483a'

# ---- Figure 1: concordance between the two frameworks ----
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.9))
A = res.fdr_A < .05; B = res.fdr_B < .05
col = np.where(A & B, 'both', np.where(B, 'B only', np.where(A, 'A only', 'neither')))
for lab, c, s in [('neither','#cfcfcf',6), ('A only',CA,14), ('B only',CB,14), ('both','#4a3f6b',16)]:
    m = col == lab
    ax[0].scatter(res.t_mod[m], res.z_nb[m], s=s, c=c, label=f'{lab} (n={m.sum()})',
                  linewidths=0, alpha=.85)
ax[0].axhline(0, lw=.5, c='k'); ax[0].axvline(0, lw=.5, c='k')
ax[0].set_xlabel('Method A  moderated $t$'); ax[0].set_ylabel('Method B  Wald $z$')
ax[0].legend(fontsize=6, frameon=False, loc='upper left')
rho = res[['t_mod','z_nb']].corr(method='spearman').iloc[0,1]
ax[0].set_title(f'Element ranking agrees ($\\rho$ = {rho:.2f})', fontsize=9)

ax[1].bar(['Method A','Method B'], [A.sum(), B.sum()], color=[CA,CB], width=.55)
ax[1].bar(['Method A','Method B'], [(A&B).sum()]*2, color='#4a3f6b', width=.55, label='called by both')
for i, v in enumerate([A.sum(), B.sum()]):
    ax[1].text(i, v+1.5, str(v), ha='center', fontsize=8)
ax[1].set_ylabel('amplicons called active (FDR < 0.05)')
ax[1].legend(fontsize=6, frameon=False)
ax[1].set_title('but the number of calls does not', fontsize=9)
fig.tight_layout(); fig.savefig('fig1_concordance.png', bbox_inches='tight'); plt.close()

# ---- Figure 2: null calibration QQ ----
fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.9))
for p, c, lab in [(pA,CA,'Method A (ratio + eBayes)'), (pB,CB,'Method B (NB GLM)')]:
    o = -np.log10(np.sort(p)+1e-12); e = -np.log10(np.linspace(1/len(p),1,len(p))[::-1])
    ax[0].plot(np.sort(e)[::-1], o, '.', ms=2.5, c=c, label=lab)
lim = max(-np.log10(1/len(pA)), 0)
ax[0].plot([0,lim],[0,lim],'k--',lw=.7)
ax[0].set_xlim(0, lim*1.05); ax[0].set_ylim(0, 13)
ax[0].set_xlabel('expected $-\\log_{10}p$ (uniform)'); ax[0].set_ylabel('observed $-\\log_{10}p$')
ax[0].legend(fontsize=6, frameon=False); ax[0].set_title('Null p-values: animal-split comparison', fontsize=9)

lev = [0.01, 0.05, 0.10]
x = np.arange(len(lev)); w = .35
ax[1].bar(x-w/2, [(pA<l).mean() for l in lev], w, color=CA, label='Method A')
ax[1].bar(x+w/2, [(pB<l).mean() for l in lev], w, color=CB, label='Method B')
for i,l in enumerate(lev):
    ax[1].plot([i-.5, i+.5],[l,l],'k--',lw=.8)
ax[1].set_xticks(x); ax[1].set_xticklabels([f'$\\alpha$={l}' for l in lev])
ax[1].set_ylabel('observed type-I error'); ax[1].legend(fontsize=6, frameon=False)
ax[1].set_title('dashed = nominal rate', fontsize=9)
fig.tight_layout(); fig.savefig('fig2_calibration.png', bbox_inches='tight'); plt.close()

# ---- Figure 3: dispersion is the culprit ----
phis = np.array([1.13,2,4,8,16]); t1 = np.array([.180,.136,.066,.024,.005])
fig, ax = plt.subplots(figsize=(3.4,2.8))
ax.plot(np.sqrt(phis), t1, 'o-', c=CB, ms=5)
ax.axhline(.05,ls='--',c='k',lw=.8)
ax.axvline(np.sqrt(1.13), ls=':', c='grey', lw=.9)
ax.text(np.sqrt(1.13)+.05, .16, 'ML estimate\n(BCV 1.06)', fontsize=6.5, color='grey')
ax.text(2.05, .075, 'calibrated\n(BCV ≈ 2.0)', fontsize=6.5, color=CB)
ax.set_xlabel('biological coefficient of variation (= $\\sqrt{\\phi}$)')
ax.set_ylabel('observed type-I error at $\\alpha$ = 0.05')
ax.set_title('Method B needs ~4× the dispersion\nits own likelihood estimates', fontsize=8.5)
fig.tight_layout(); fig.savefig('fig3_dispersion.png', bbox_inches='tight'); plt.close()
print("wrote fig1_concordance.png fig2_calibration.png fig3_dispersion.png")
