# Raw Data

Place the **Online Retail II** dataset here as:

```text
data/raw/online_retail_II.csv
```

- Source: [UCI Machine Learning Repository — Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
- Note: `online_retail_II.csv` (~95 MB, 1,067,371 rows) is excluded from Git via `.gitignore`.
- Local convenience fallback: `src.data_prep.resolve_raw_data_path()` also checks `../online_retail_ii/online_retail_II.csv` if the file is not yet copied into `data/raw/`.
