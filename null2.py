import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from methods2 import A_2group, B_2group

df = pd.read_csv('STAR408_counts.csv', index_col=0)
DNA=['L1-gDNA_S70','L2-gDNA_S71','L3-gDNA_S72','L4-gDNA_S73']
RNA=['OldL1-cDNA_S75','OldL2-cDNA_S76','OldL3-cDNA_S77','NewL4-cDNA_S78']
d = df[df['Maxiprep_S80']>=200]
dna=d[DNA].to_numpy(float); rna=d[RNA].to_numpy(float)
dna_lib=df[DNA].sum().to_numpy(float); rna_lib=df[RNA].sum().to_numpy(float)

print("="*78)
print("NULL CALIBRATION 2: split the 4 animals into two groups of 2.")
print("Same tissue, same condition -> truth is NO differential activity.")
print("Every rejection is a false positive.")
print("="*78)
splits = {'{1,2} vs {3,4}':[1,1,0,0], '{1,3} vs {2,4}':[1,0,1,0], '{1,4} vs {2,3}':[1,0,0,1]}
print(f"{'split':<18}{'A p<0.05':>10}{'B p<0.05':>10}{'A FDR<.05':>11}{'B FDR<.05':>11}"
      f"{'A med p':>9}{'B med p':>9}")
pA=[]; pB=[]
for name, g in splits.items():
    g=np.array(g,bool)
    a=A_2group(dna,rna,dna_lib,rna_lib,g)
    b=B_2group(dna,rna,dna_lib,rna_lib,g)
    pA.append(a['p']); pB.append(b['p'])
    print(f"{name:<18}{(a['p']<0.05).mean():>10.3f}{(b['p']<0.05).mean():>10.3f}"
          f"{(a['fdr']<0.05).sum():>11}{(b['fdr']<0.05).sum():>11}"
          f"{np.median(a['p']):>9.3f}{np.median(b['p']):>9.3f}")
pA=np.concatenate(pA); pB=np.concatenate(pB)
print(f"\nPooled ({len(pA)} tests per method):")
print(f"  Method A type-I error @0.05 = {(pA<0.05).mean():.4f}   (target 0.05)")
print(f"  Method B type-I error @0.05 = {(pB<0.05).mean():.4f}   (target 0.05)")
print(f"  Method A @0.01 = {(pA<0.01).mean():.4f} (target 0.01)")
print(f"  Method B @0.01 = {(pB<0.01).mean():.4f} (target 0.01)")
np.save('null2_pA.npy',pA); np.save('null2_pB.npy',pB)
