# Ratio-based vs count-based activity calling in in vivo MPRA

Code for the BIOT E-104 final project. Reanalysis of the in vivo AAV MPRA of
Lambert et al. (2021, eLife 10:e69479; GEO GSE172058), comparing two statistical
frameworks for calling regulatory activity from MPRA counts.

## Frameworks compared

- **Method A — ratio + empirical Bayes** (`methods.py: method_A`, `methods2.py: A_2group`).
  Library-size-normalised `log2(RNA/DNA)` per element per replicate, analysed with a
  linear model and a moderated t statistic. Prior degrees of freedom and prior variance
  are estimated by the method of moments of Smyth (2004). This is the logic of **mpralm**
  (Myint et al., 2019).
- **Method B — negative binomial GLM** (`methods.py: method_B`, `methods2.py: B_2group`).
  RNA counts modelled directly with a negative binomial, `log(DNA)` as an offset, shared
  dispersion estimated by maximum likelihood, Wald test on the activity coefficient.
  This is the logic of **MPRAnalyze** (Ashuach et al., 2019).

These are reimplementations of each framework's statistical core, not wrappers around
the released Bioconductor packages. See the Limitations section of the paper.

## Getting the data

    curl -LO https://raw.githubusercontent.com/NordNeurogenomicsLab/STAR408/master/STAR408_counts.csv

408 amplicons; four animals, each with paired gDNA and reporter cDNA; plus the
pre-viral Maxiprep library. Amplicons with <200 Maxiprep reads are dropped, leaving 346.

## Reproducing the analysis

    python analysis.py          # activity calling with both frameworks -> results.csv
    python null2.py             # animal-split null calibration (the key experiment)
    python sensitivity.py       # does an abundance filter rescue calibration? (no)
    python diag.py              # dispersion needed for calibration; replicate subsampling
    python figures.py           # Figure 1
    python fig23.py             # Figure 2 (3 panels)

`null_calibration.py` is retained to document a rejected design: permuting DNA columns
forces the mean log ratio to exactly zero for any permutation, so it cannot serve as a
null for a one-sample test. `null2.py` supersedes it.

## Main results

| | Method A | Method B |
|---|---|---|
| Active at FDR < 0.05 | 36 | 73 |
| Type-I error at nominal 0.05 (null) | 0.067 | 0.226 |
| Type-I error at nominal 0.01 (null) | 0.030 | 0.179 |
| False discoveries under null (FDR < 0.05) | 0 of 346 | 55–70 of 346 |

Spearman correlation of the two test statistics: 0.87. The count framework's maximum
likelihood dispersion is 1.13 (BCV 1.06); roughly 4.0 (BCV 2.0) is required for correct
calibration.

## Requirements

Python 3 with numpy, scipy, pandas, matplotlib. No Bioconductor dependency.

## References

Ashuach et al. (2019) *Genome Biology* 20:183. Lambert et al. (2021) *eLife* 10:e69479.
Myint et al. (2019) *BMC Genomics* 20:209. Smyth (2004) *SAGMB* 3:Article 3.
