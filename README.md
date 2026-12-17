# Decision-relevant scenario selection under deep uncertainty

Computational reproducibility materials for the manuscript *An Automated Approach for Decision-Relevant Scenario Selection under Deep Uncertainty*, including the water-management benchmark and additional equal-budget comparisons.

## Contents

- `supplementary/reproduce_all_v10.py`: generates the guarded water-management scenario ensemble, impact-stratified representatives, fixed-budget comparisons, paired tests, sensitivity analyses, and eight PDF plots.
- `supplementary/reproduce_table4_figures2_3.py` and `supplementary/reproduce_tables5_6_figures4_9.py`: original convenience entry points; each runs the full V10 script.
- `supplementary/*.csv`: original full-precision numerical outputs for the water benchmark.
- `run_new.py`: additional fixed-budget comparison of proposed, random, maximin, Ward input clustering and multi-output regression-tree selection.
- `new_comparison_raw.csv`: original replication-level results for the additional comparison (150 rows).

## Run

Tested with Python 3.12 and the package versions in `requirements.txt`. From the repository root:

```bash
python -m venv .venv
# On macOS/Linux:
source .venv/bin/activate
# On Windows PowerShell, instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python supplementary/reproduce_all_v10.py
python run_new.py
```

The scripts generate their own synthetic scenarios; no external dataset is needed. Running them overwrites the CSV outputs and writes plots to `supplementary/figures/`. Use a fresh clone if you want to preserve the original outputs.

The main illustration retains 10,000 independent scenarios (NumPy seed 202700) with the numerical admissibility guard `abs(beta - 2.28) >= 0.0005`. The deterministic class-based selection yields 8, 12 and 12 objective-wise selections, or 31 distinct scenarios after deduplication. Fixed-budget replication experiments use 2,500 scenarios per ensemble, 15 replications per ensemble type, and budgets of 16, 32 and 64; the additional comparison uses budget 32. The three uncertain objective impacts are evaluated at a fixed reference decision. The comparisons measure representation, not newly optimized policy performance.

## Verification

Both main and additional scripts were rerun using the pinned dependencies. All nine supplied CSVs matched the corresponding regenerated tables numerically (relative and absolute tolerances of 1e-12). Plot files were generated successfully; PDF byte identity is not asserted. The original computational scripts and CSVs are preserved unchanged.

## Citation and permissions

Please cite the associated manuscript when referring to this research. The repository makes the computational files publicly viewable. 

 Seiti, H., & Shavazipour, B. (2026). An Automated Approach for Decision-Relevant Scenario Selection under Deep Uncertainty. Available at SSRN 6628379.
