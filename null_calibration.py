import numpy as np, pandas as pd, itertools
from methods import method_A, method_B

df = pd.read_csv('STAR408_counts.csv', index_col=0)
DNA = ['L1-gDNA_S70','L2-gDNA_S71','L3-gDNA_S72','L4-gDNA_S73']
RNA = ['OldL1-cDNA_S75','OldL2-cDNA_S76','OldL3-cDNA_S77','NewL4-cDNA_S78']
d = df[df['Maxiprep_S80'] >= 200]
dna = d[DNA].to_numpy(float); rna = d[RNA].to_numpy(float)
dna_lib = df[DNA].sum().to_numpy(float); rna_lib = df[RNA].sum().to_numpy(float)

print("="*68)
print("NULL CALIBRATION: DNA vs DNA (no transcription -> every hit is a false positive)")
print("="*68)
print(f"{'rotation':<14}{'A: FDR<0.05':>14}{'B: FDR<0.05':>14}{'A: p<0.05':>12}{'B: p<0.05':>12}")
rowsA, rowsB, pA_all, pB_all = [], [], [], []
for shift in (1, 2, 3):
    idx = [(i+shift) % 4 for i in range(4)]
    nrna = dna[:, idx]; nrna_lib = dna_lib[idx]
    a = method_A(dna, nrna, dna_lib, nrna_lib)
    b = method_B(dna, nrna, dna_lib, nrna_lib)
    rowsA.append((a['fdr']<0.05).sum()); rowsB.append((b['fdr']<0.05).sum())
    pA_all.append(a['p']); pB_all.append(b['p'])
    print(f"{'+'+str(shift):<14}{(a['fdr']<0.05).sum():>14}{(b['fdr']<0.05).sum():>14}"
          f"{(a['p']<0.05).mean():>12.3f}{(b['p']<0.05).mean():>12.3f}")

pA_all = np.concatenate(pA_all); pB_all = np.concatenate(pB_all)
print(f"\nPooled over 3 null rotations (n={len(pA_all)} tests each):")
print(f"  Method A: observed type-I error at nominal 0.05 = {(pA_all<0.05).mean():.4f}")
print(f"  Method B: observed type-I error at nominal 0.05 = {(pB_all<0.05).mean():.4f}")
print(f"  Method A: median null p-value = {np.median(pA_all):.3f} (expect 0.50)")
print(f"  Method B: median null p-value = {np.median(pB_all):.3f} (expect 0.50)")
np.save('null_pA.npy', pA_all); np.save('null_pB.npy', pB_all)
