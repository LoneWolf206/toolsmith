# Real-error datasets

Dirty/clean pairs from the Raha/Baran data-cleaning benchmarks:
https://github.com/BigDaMa/raha/tree/master/datasets (Apache License 2.0)
Copied unchanged on 2026-12-13 from the master branch.

| Folder | Rows x cols | Erroneous cells | Typical errors |
|---|---|---|---|
| hospital | 1000 x 20 | 509 (2.5%) | a letter replaced by `x` (`jeffersxn` -> `jefferson`) |
| beers | 2410 x 11 | 4362 (16.5%) | formats (`12.0 oz` -> `12`), `N/A` -> empty |

Notes:
- Column names differ between dirty.csv and clean.csv; match columns by POSITION.
- Read both files as strings (`dtype=str, keep_default_na=False`) before comparing,
  otherwise pandas changes values like `N/A` and `0012` while loading.

Please cite:
- Mahdavi et al., "Raha: A configuration-free error detection system", SIGMOD 2019.
- Mahdavi & Abedjan, "Baran: Effective error correction via a unified context
  representation and transfer learning", PVLDB 13(11), 2020.
