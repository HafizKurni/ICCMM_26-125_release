# results/

`paper/` is the authoritative output set; everything in the manuscript is
generated there by `code/paper_analysis.py`.

- `paper/table3_pretty.csv` — main performance table (converged runs)
- `paper/table3_converged.csv` — same, full precision with confidence intervals
- `paper/table3_all.csv` — including the one failed run
- `paper/stats_pairwise_converged.csv` — paired t-tests, Holm-adjusted p, McNemar
- `paper/anova_converged.csv` — two-way depth × capacity ANOVA
- `paper/table_scale_converged.csv` — test error by training-set size
- `paper/table5_converged.csv` — zero-shot EMNIST-Digits and USPS
- `paper/table4_efficiency.csv` — parameters, MMACs, size, latency, throughput
- `paper/per_run_all.csv` — one row per run, all 76
- `paper/paper_numbers.json` — every reported number, machine-readable
- `paper/fig_*.png` — test error, accuracy vs size, training size, confusion, ROC

Inputs kept at this level and read by the analysis script:

- `table4_efficiency.csv` — single-device efficiency benchmark
- `xdata_per_run.csv` — per-run cross-dataset accuracies
- `table2_models.csv` — parameter counts per architecture

Files produced during earlier pilot runs were removed: they came from a
different prediction set and contradicted the final numbers. Regenerate instead
of reinstating them.
