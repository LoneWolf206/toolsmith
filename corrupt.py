import numpy as np
import pandas as pd


def load_clean(path="data/clean/superstore.csv"):
    df = pd.read_csv(path, encoding="latin-1")
    df = df.dropna().reset_index(drop=True)
    for c in ["Order Date", "Ship Date"]:
        df[c] = pd.to_datetime(df[c], format="%d/%m/%Y")
    return df


def _pick_rows(df, severity, rng):
    n = max(1, int(len(df) * severity))
    return rng.choice(df.index, size=n, replace=False)


def corrupt_missing_sentinel(df, col, severity, rng):
    df = df.copy()
    rows = _pick_rows(df, severity, rng)
    sentinels = [-999, "N/A", "?", ""]
    df[col] = df[col].astype(object)
    for r in rows:
        df.at[r, col] = sentinels[rng.integers(len(sentinels))]
    manifest = {"type": "missing_sentinel", "col": col,
                "rows": rows.tolist(), "severity": severity}
    return df, manifest

DATE_FORMATS = [
    "%Y-%m-%d",      # 2017-11-08
    "%d/%m/%Y",      # 08/11/2017
    "%m/%d/%Y",      # 11/08/2017   <- US style, the ambiguous one
    "%d %b %Y",      # 08 Nov 2017
    "%b %d, %y",     # Nov 08, 17
    "unix",          # 1510099200
]

def corrupt_dates(df, col, severity, rng):
    df = df.copy()
    rows = _pick_rows(df, severity, rng)
    df[col] = df[col].astype(object)
    details = []
    for r in rows:
        ts = df.at[r, col]
        fmt = DATE_FORMATS[rng.integers(len(DATE_FORMATS))]
        if fmt == "unix":
            new_val = int(ts.timestamp())
        else:
            new_val = ts.strftime(fmt)
        df.at[r, col] = new_val
        details.append({"row": int(r), "format": fmt})
    manifest = {"type": "dates", "col": col, "rows": rows.tolist(),
                "severity": severity, "details": details}
    return df, manifest


CORRUPTIONS = {
    "missing_sentinel": corrupt_missing_sentinel,
    "dates": corrupt_dates
}


def make_task(clean_df, plan, seed):
    rng = np.random.default_rng(seed)
    df, manifests = clean_df.copy(), []
    for ctype, col, sev in plan:
        df, m = CORRUPTIONS[ctype](df, col, sev, rng)
        manifests.append(m)
    return df, manifests


if __name__ == "__main__":
    df = load_clean()
    plan = [("dates", "Order Date", 0.3)]
    a, m1 = make_task(df, plan, seed=42)
    b, m2 = make_task(df, plan, seed=42)
    print("Same output both runs:", a.equals(b))
    rows = m1[0]["rows"][:10]
    print("Corrupted rows:", rows)
    print(a.loc[rows, "Order Date"])
    print("Original values:")
    print(df.loc[rows, "Order Date"]) 