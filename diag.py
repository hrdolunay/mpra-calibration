import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from methods2 import A_2group, B_2group, logratio
from scipy import stats

df = pd.read_csv('STAR408_counts.csv', index_col=0)
DNA=['L1-gDNA_S70','L2-gDNA_S71','L3-gDNA_S72','L4-gDNA_S73']
RNA=['OldL1-cDNA_S75','OldL2-cDNA_S76','OldL3-cDNA_S77','NewL4-cDNA_S78']
d = df[df['Maxiprep_S80']>=200]
dna=d[DNA].to_numpy(float); rna=d[RNA].to_numpy(float)
dna_lib=df[DNA].sum().to_numpy(float); rna_lib=df[RNA].sum().to_numpy(float)

# Does a LARGER, element-specific dispersion rescue Method B?
print("Does inflating the NB dispersion rescue Method B's calibration?")
print(f"{'phi':>8}{'BCV':>8}{'typeI @0.05':>14}{'FDR<0.05 FPs':>15}")
for phi in [1.13, 2.0, 4.0, 8.0, 16.0]:
    ps=[]; fp=0
    for g in ([1,1,0,0],[1,0,1,0],[1,0,0,1]):
        b=B_2group(dna,rna,dna_lib,rna_lib,np.array(g,bool),phi=phi)
        ps.append(b['p']); fp+=(b['fdr']<0.05).sum()
    ps=np.concatenate(ps)
    print(f"{phi:>8.2f}{np.sqrt(phi):>8.2f}{(ps<0.05).mean():>14.3f}{fp/3:>15.1f}")

# Where does the extra variability live?
lr = logratio(dna,rna,dna_lib,rna_lib)
obs_var = lr.var(1, ddof=1)
# variance predicted by NB sampling alone (delta method on log2 ratio)
phi=1.13
pred_var = ((1/np.clip(rna,1,None) + phi) + (1/np.clip(dna,1,None))).mean(1)/np.log(2)**2
ratio = obs_var/pred_var
print(f"\nObserved variance of log2(RNA/DNA) vs variance predicted by the NB count model:")
print(f"  median ratio observed/predicted = {np.median(ratio):.2f}")
print(f"  fraction of amplicons where observed > predicted = {(ratio>1).mean():.2f}")
print(f"  90th percentile of ratio = {np.percentile(ratio,90):.2f}")

# Replicate subsampling: effect of number of animals (one-sample discovery)
from methods import method_A, method_B
import itertools
print(f"\nEffect of number of animals on discovery (one-sample activity, FDR<0.05):")
print(f"{'n animals':>10}{'mean hits A':>14}{'mean hits B':>14}")
for k in (2,3,4):
    hA=[]; hB=[]
    for combo in itertools.combinations(range(4), k):
        c=list(combo)
        a=method_A(dna[:,c], rna[:,c], dna_lib[c], rna_lib[c])
        b=method_B(dna[:,c], rna[:,c], dna_lib[c], rna_lib[c])
        hA.append((a['fdr']<0.05).sum()); hB.append((b['fdr']<0.05).sum())
    print(f"{k:>10}{np.mean(hA):>14.1f}{np.mean(hB):>14.1f}")
