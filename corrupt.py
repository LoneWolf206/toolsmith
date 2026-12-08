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

def make_typo(word, rng):
    kind = rng.integers(4)
    if len(word) < 5 and kind >= 2:      # short words: only case/whitespace
        kind = rng.integers(2)

    if kind == 0:
        return word.upper()
    elif kind == 1:
        sub = rng.integers(3)
        if sub == 0:
            return word + " "
        elif sub == 1:
            return " " + word
        else:
            return " " + word + " "
    elif kind == 2:
        i = rng.integers(len(word))
        return word[:i] + word[i+1:]
    elif kind == 3:
        i = rng.integers(len(word) - 1)   # so i+1 always exists
        return word[:i] + word[i+1] + word[i] + word[i+2:]


def corrupt_category_typos(df, col, severity, rng):
    df = df.copy()
    rows = _pick_rows(df, severity, rng)
    valid = set(df[col].unique())         # all real categories
    details = []
    for r in rows:
        original = df.at[r, col]
        for attempt in range(10):         # retry loop
            typo = make_typo(original, rng)
            if typo != original and typo not in valid:
                break
        else:
            continue                      # 10 failures → leave row clean
        df.at[r, col] = typo
        details.append({"row": int(r), "original": original, "typo": typo})
    manifest = {"type": "category_typos", "col": col,
                "rows": [d["row"] for d in details],
                "severity": severity, "details": details}
    return df, manifest      
    


CORRUPTIONS = {
    "missing_sentinel": corrupt_missing_sentinel,
    "dates": corrupt_dates,
    "category_typos": corrupt_category_typos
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
    plan = [
    ("dates", "Order Date", 0.2),
    ("category_typos", "City", 0.2),
    ("missing_sentinel", "Sales", 0.1)
    ]
    a, m1 = make_task(df, plan, seed=42)
    b, m2 = make_task(df, plan, seed=42)
    print("Same output both runs:", a.equals(b))
    rows = m1[0]["rows"][:10]
    print("Corrupted rows:", rows)
    for r in rows:
        print(repr(a.at[r, "City"]), "<-", repr(df.at[r, "City"]))
    print(a[["Order Date", "City", "Sales"]].sample(15, random_state=1))