# Expected outputs

The notebooks are published without executed outputs. These are the CSVs they produced on the runs
reported in [`../3D_results.md`](../3D_results.md). To check a reproduction, diff against them
instead of reading prose:

```python
import pandas as pd
a = pd.read_csv('delta_B_vs_A.csv').set_index('assay').sort_index()
b = pd.read_csv('docs/expected_outputs/delta_B_vs_A.csv').set_index('assay').sort_index()
print((a - b).abs().max().max())   # atteso: 0.0
```

| File | Produced by | Contents |
|---|---|---|
| `rho_all_models.csv` | notebook 02, cell 3 | out-of-fold Spearman for nine model configurations across 13 assays |
| `delta_B_vs_A.csv` | notebook 02, cell 4 | paired difference, bootstrap interval and BH-adjusted bootstrap tail |
| `fusione.csv` | notebook 03, cell 6 | early against late fusion |

These were reproduced **identically to the bit**, bootstrap included, on two independent machines
(one Colab CPU runtime, one Linux container). Cells 7 and 8 of notebook 03 print rather than write;
their expected output is the `g scelti [1, 1, 1, 1, 1]` across all four assays and the weight shares
tabulated in §4 of the results document.

`fusione.csv` was produced before the column `p` in notebook 02 was renamed `p_boot`; it is unaffected,
as it carries no p column.
