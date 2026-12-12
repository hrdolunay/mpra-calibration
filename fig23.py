import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,
                     'axes.spines.right':False,'figure.dpi':200})
pA=np.load('null2_pA.npy'); pB=np.load('null2_pB.npy')
CA,CB='#1f6f8b','#c1483a'
fig,ax=plt.subplots(1,3,figsize=(9.2,2.7))
for p,c,lab in [(pA,CA,'A: ratio + eBayes'),(pB,CB,'B: NB GLM')]:
    o=-np.log10(np.sort(p)+1e-12); e=-np.log10(np.linspace(1/len(p),1,len(p))[::-1])
    ax[0].plot(np.sort(e)[::-1],o,'.',ms=2.5,c=c,label=lab)
lim=-np.log10(1/len(pA))
ax[0].plot([0,lim],[0,lim],'k--',lw=.7); ax[0].set_xlim(0,lim*1.05); ax[0].set_ylim(0,13)
ax[0].set_xlabel('expected $-\\log_{10}p$'); ax[0].set_ylabel('observed $-\\log_{10}p$')
ax[0].legend(fontsize=6,frameon=False); ax[0].set_title('A  Null p-values',fontsize=8.5,loc='left')
lev=[0.01,0.05,0.10]; x=np.arange(3); w=.35
ax[1].bar(x-w/2,[(pA<l).mean() for l in lev],w,color=CA,label='Method A')
ax[1].bar(x+w/2,[(pB<l).mean() for l in lev],w,color=CB,label='Method B')
for i,l in enumerate(lev): ax[1].plot([i-.5,i+.5],[l,l],'k--',lw=.8)
ax[1].set_xticks(x); ax[1].set_xticklabels([f'$\\alpha$={l}' for l in lev])
ax[1].set_ylabel('observed type-I error'); ax[1].legend(fontsize=6,frameon=False)
ax[1].set_title('B  Rejection vs nominal rate',fontsize=8.5,loc='left')
phis=np.array([1.13,2,4,8,16]); t1=np.array([.180,.136,.066,.024,.005])
ax[2].plot(np.sqrt(phis),t1,'o-',c=CB,ms=4.5)
ax[2].axhline(.05,ls='--',c='k',lw=.8); ax[2].axvline(np.sqrt(1.13),ls=':',c='grey',lw=.9)
ax[2].text(np.sqrt(1.13)+.06,.155,'ML estimate',fontsize=6.5,color='grey')
ax[2].text(2.1,.072,'calibrated',fontsize=6.5,color=CB)
ax[2].set_xlabel('biological coefficient of variation'); ax[2].set_ylabel('type-I error at $\\alpha$=0.05')
ax[2].set_title('C  Dispersion required',fontsize=8.5,loc='left')
fig.tight_layout(); fig.savefig('fig2_combined.png',bbox_inches='tight'); plt.close()
print('ok')
