# Mellin Phase Separation up to θ = 164/303, Second Moment up to θ = 4/7, Commutative Affine-Lattice 4-Cycles, and Fourth-Moment Reduction for the Two-Arm Turán–Kubilius Matrix

**Author:** Leonardo Arzeno ([ORCID 0009-0006-0536-4673](https://orcid.org/0009-0006-0536-4673))  
**Date:** December 26, 2026 (`v1.0.1`)  
**MSC 2020:** `Primary 11N37, 11K65; Secondary 11L05, 11F72, 15B52`    
**Repository:** https://github.com/LeonardoArzeno/two-arm-turan-kubilius-164-303-and-4-7  
**Zenodo DOI:** [10.5281/zenodo.25663505](https://doi.org/10.5281/zenodo.25663505) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25663505.svg)](https://doi.org/10.5281/zenodo.25663505)

## Overview

Establishes a three-tier unconditional hierarchy for the two-arm Turán–Kubilius Gram matrix of n(n+h): (1) An elementary Plancherel–Mellin phase-separation lemma coupled with our double spectral large sieve (doi:10.5281/zenodo.25537215) pushes ||Delta_cruz||_2 -> 0, precision trace divergence, sharp dual Turán–Kubilius, and symmetric Expander Mixing to theta < 164/303 unconditionally (6/11 under Selberg; 207/389 via Pascadi). (2) Exploiting C_{pq}^2 = C_{pq} and Heath-Brown K=4 dispersion extends ||Delta_cruz||_F^2 ~ pi(z)^2/(2X), v^T S v = L^2 + o(1), and asymmetric mixing to theta < 4/7 unconditionally. (3) Proves commutative affine-lattice 4-cycles T_{k,b1} o T_{k,b2} = T_{k,b2} o T_{k,b1}, congruence locking, sub-Wigner Schur decay ||S^(k)||_2 = o(sqrt(2M/X)), and a six-term fourth-moment reduction up to theta <= 2/3.

## Scope and Dependencies

Tier 1 (164/303) builds on companion preprint doi:10.5281/zenodo.25537215 (and independently gives 207/389 via Pascadi arXiv:2611.34917). Tier 2 (4/7) builds on our Heath-Brown K=4 dispersion for reducible quadratics (Pascadi 2026 / Deshouillers–Iwaniec 1982). Tier 3 (commutative 4-cycles, Schur decay, and fourth-moment reduction) is 100% elementary and self-contained.

## Repository Contents & MD5 Checksums (`v1.0.1`)

| File | Size (bytes) | MD5 |
|---|---:|---|
| `paper/Artigo2_TwoArm_164_303_and_4_7.pdf` | 710,902 | `451C582FD9CB8E4B6446BBEBDE3D4DBF` |
| `paper/Artigo2_TwoArm_164_303_and_4_7.tex` | 40,925 | `7351D69F37E68A4F03F81E9154CCBB68` |
| `scripts/research_spikes_and_tr4.py` | 15,057 | `CC72705A8958297FF310B6C4F4F7E134` |
| `scripts/research_spikes_and_tr4_part2.py` | 12,430 | `1F9D9A30DE37A35FCCC9E5744B7662FB` |
| `scripts/research_commutative_squares_and_h.py` | 10,959 | `A77A86E3A4ECCC94DC614ABF3D0735A6` |
| `scripts/research_verify_6term_and_schur.py` | 6,472 | `C128523EC5CF6F7D167526D6C627B753` |

## Reproducing Verification & PDF

```bash
python scripts/research_spikes_and_tr4.py
python scripts/research_spikes_and_tr4_part2.py
python scripts/research_commutative_squares_and_h.py
python scripts/research_verify_6term_and_schur.py
pdflatex -interaction=nonstopmode paper/Artigo2_TwoArm_164_303_and_4_7.tex
pdflatex -interaction=nonstopmode paper/Artigo2_TwoArm_164_303_and_4_7.tex
```

## Changelog (`v1.0.1`)

- Corrected manuscript and metadata title wording from `Beyond \theta = 164/303` to `up to \theta = 164/303` to match the proved unconditional range $\theta < 164/303$ (Theorem 1.1).

## License

Preprint and accompanying documentation are released under **CC BY 4.0**; verification scripts are released under **MIT**.
