from corrupt import make_task
from sandbox import run_code
from score import build_expected, score

# one validation task per (corruption, column); seeds 500+ never overlap train or test
VAL_SPECS = [("dates", "Order Date"), ("dates", "Ship Date"),
             ("category_typos", "City"), ("category_typos", "State"),
             ("category_typos", "Sub-Category"), ("missing_sentinel", "Sales")]

WRAPPER = '''

def clean(df):
    s = df[{col!r}]
    try:
        out = {name}(s.copy())
        if not isinstance(out, pd.Series) or len(out) != len(s):
            raise TypeError("not a Series")
    except Exception:
        out = s.map({name})            # maybe it works on single values instead
    df[{col!r}] = out.values
    return df
'''


def build_val_set(clean_df, severity=0.2):
    val = []
    for i, (ctype, col) in enumerate(VAL_SPECS):
        messy, man = make_task(clean_df, [(ctype, col, severity)], seed=500 + i)
        val.append({"ctype": ctype, "col": col, "messy": messy, "manifests": man,
                    "expected": build_expected(clean_df, man)})
    return val


def evaluate_helper(helper, library_source, val_set, min_gain=0.05, max_damage=0.002):
    """Apply the helper ALONE to each validation column. Keep it if it clearly helps somewhere."""
    good = []
    for v in val_set:
        code = helper["source"] + WRAPPER.format(col=v["col"], name=helper["name"])
        out, err = run_code(code, v["messy"], library_source, timeout=30)
        if err:
            continue
        s = score(v["expected"], out, v["manifests"])
        n_clean = len(v["messy"]) - len(v["manifests"][0]["rows"])
        dmg = s["damage_by_col"].get(v["col"], 0) / n_clean
        if s["repair_rate"] >= min_gain and dmg <= max_damage:
            good.append(f"{v['col']}: repair={s['repair_rate']:.2f} dmg={dmg:.4f}")
    return len(good) > 0, good