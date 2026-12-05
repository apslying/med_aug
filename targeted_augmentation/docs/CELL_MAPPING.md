# Refactoring map

The new notebook contains fewer cells; superseded inspections and runtime-recovery duplicates were omitted.

| New stage | Original code-cell position (0-based) | Description |
|---|---:|---|
| 01 | 9 | Load NIH ChestX-ray14 |
| 02 | 10 | Create patient-disjoint splits |
| 03 | 11 | Define real-data loaders |
| 04 | 12 | Initialize baseline ResNet18 |
| 05 | 13 | Train baseline |
| 06 | 17 | Configure standard augmentation and weighting |
| 07 | 18 | Train standard model |
| 08 | 20 | Load and partition RoentGen-v2 |
| 09 | 21 | Sample diagnostic and augmentation candidates |
| 10 | 23 | Initialize BiomedCLIP |
| 11 | 24 | Score diagnostic candidates |
| 12 | 25 | Visually inspect BiomedCLIP scores |
| 13 | 26 | Set validation thresholds for diagnosis |
| 14 | 27 | Diagnose synthetic-image performance |
| 15 | 28 | Compare real and synthetic subgroups |
| 16 | 29 | Rank and select weak subgroups |
| 17 | 30 | Score augmentation candidates |
| 18 | 31 | Create uniform and targeted manifests |
| 19 | 32 | Build masked-loss training datasets |
| 20 | 33 | Train uniform synthetic model |
| 21 | 34 | Train targeted synthetic model |
| 22 | 35 | Verify saved training artifacts |
| 23 | 36 | Evaluate all four models on real test images |
| 24 | 37 | Summarize test results and subgroup recall |
| 25 | 38 | Analyze label coverage and subgroup AP |

Omitted original 0–8 (exploration and first setup), 14 (redundant checkpoint inspection), 15–16 (reconnect and re-download), 19 (second authentication), and 22 (separate package installation). The one-image BiomedCLIP smoke test in original position 23 was removed; model initialization is retained.
