import numpy as np, pandas as pd
from methods import method_A, method_B

df = pd.read_csv('STAR408_counts.csv', index_col=0)
DNA = ['L1-gDNA_S70','L2-gDNA_S71','L3-gDNA_S72','L4-gDNA_S73']
RNA = ['OldL1-cDNA_S75','OldL2-cDNA_S76','OldL3-cDNA_S77','NewL4-cDNA_S78']
dna_lib = df[DNA].sum().to_numpy(float); rna_lib = df[RNA].sum().to_numpy(float)

def subset(minc):
    d = df[(df['Maxiprep_S80'] >= 200) &
           (df[DNA].mean(1) >= minc) & (df[RNA].mean(1) >= minc)]
    return d[DNA].to_numpy(float), d[RNA].to_numpy(float), d

print("="*94)
print("EFFECT OF ABUNDANCE FILTER ON CALIBRATION AND DISCOVERY")
print("="*94)
print(f"{'min mean count':>15}{'n':>6}"
      f"{'NULL typeI A':>14}{'NULL typeI B':>14}"
      f"{'NULL FP A':>11}{'NULL FP B':>11}{'real hits A':>13}{'real hits B':>13}")
rows=[]
for minc in [0, 10, 25, 50, 100, 250, 500]:
    dna, rna, d = subset(minc); n = len(d)
    if n < 40: continue
    a = method_A(dna, rna, dna_lib, rna_lib)
    b = method_B(dna, rna, dna_lib, rna_lib)
    tA=[]; tB=[]; fpA=0; fpB=0
    for shift in (1,2,3):
        idx=[(i+shift)%4 for i in range(4)]
        na = method_A(dna, dna[:,idx], dna_lib, dna_lib[idx])
        nb = method_B(dna, dna[:,idx], dna_lib, dna_lib[idx])
        tA.append(na['p']); tB.append(nb['p'])
        fpA += (na['fdr']<0.05).sum(); fpB += (nb['fdr']<0.05).sum()
    tA=np.concatenate(tA); tB=np.concatenate(tB)
    rows.append(dict(minc=minc, n=n, tA=(tA<0.05).mean(), tB=(tB<0.05).mean(),
                     fpA=fpA/3, fpB=fpB/3,
                     hA=(a['fdr']<0.05).sum(), hB=(b['fdr']<0.05).sum(),
                     d0=a['d0'], s0=a['s0_2'], phi=b['phi']))
    r=rows[-1]
    print(f"{minc:>15}{n:>6}{r['tA']:>14.3f}{r['tB']:>14.3f}"
          f"{r['fpA']:>11.1f}{r['fpB']:>11.1f}{r['hA']:>13}{r['hB']:>13}")

print(f"\n{'min count':>12}{'EB d0':>9}{'EB s0^2':>10}{'NB phi':>9}{'BCV':>8}")
for r in rows:
    print(f"{r['minc']:>12}{r['d0']:>9.2f}{r['s0']:>10.3f}{r['phi']:>9.3f}{np.sqrt(r['phi']):>8.3f}")
pd.DataFrame(rows).to_csv('sensitivity.csv', index=False)
