from collections import Counter

import numpy as np
import pandas as pd

ROMAN = "english word"
NATIVE = "native word"
ZHA = "\u0d34"
CHILLU_FIRST, CHILLU_LAST = "\u0d7a", "\u0d7f"
DIGRAPHS = ("zh", "th", "ch", "ng")
LENGTH_BINS = [0, 4, 8, np.inf]
LENGTH_LABELS = ["Short", "Medium", "Long"]


def _word_columns(df):
    """Accept either the dataset or specification's word-column names."""
    df = df.rename(columns={"english_roman": ROMAN, "malayalam_native": NATIVE})
    if not df.columns.is_unique or not {ROMAN, NATIVE}.issubset(df.columns):
        raise ValueError("Expected one Roman and one Malayalam word column.")
    return df


def load_clean_csv(path):
    """Read word strings without interpreting spellings such as 'na' as null."""
    df = _word_columns(pd.read_csv(path, encoding="utf-8-sig", dtype=str,
                                   keep_default_na=False))
    valid = df[ROMAN].str.strip().ne("") & df[NATIVE].str.strip().ne("")
    return df.loc[valid].reset_index(drop=True)


def has_chillu(word):
    """Check the six Malayalam chillu code points U+0D7A-U+0D7F."""
    return any(CHILLU_FIRST <= char <= CHILLU_LAST for char in word)


def prepare_features(df):
    """Add lengths, expansion ratio, approximate syllables and chillu flag."""
    out = _word_columns(df)
    out[ROMAN] = out[ROMAN].str.strip().str.lower()
    out[NATIVE] = out[NATIVE].str.strip()
    if out.empty or out[[ROMAN, NATIVE]].isna().any().any():
        raise ValueError("Analysis requires non-empty, cleaned word pairs.")
    out["roman_len"] = out[ROMAN].str.len()
    out["native_len"] = out[NATIVE].str.len()
    if (out[["roman_len", "native_len"]] == 0).any().any():
        raise ValueError("Word lengths must be positive.")
    out["expansion_ratio"] = compute_expansion_ratio(out["roman_len"], out["native_len"])
    # Estimate syllable nuclei: independent vowels + consonants - virama joins.
    word = out[NATIVE]
    out["syllable_count"] = (word.str.count("[\u0d05-\u0d14]")
                             + word.str.count("[\u0d15-\u0d39]")
                             - word.str.count("[\u0d15-\u0d39]\u0d4d"))
    out["has_chillaksharam"] = word.apply(has_chillu)
    return out


# Q4: NumPy expansion ratios

def compute_expansion_ratio(roman_len, native_len):
    """Compute native length / Roman length, using 0 for zero denominators."""
    x, y = np.asarray(roman_len, dtype=float), np.asarray(native_len, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("Length arrays must be one-dimensional and equal in shape.")
    return np.divide(y, x, out=np.zeros_like(x), where=x > 0)


def verify_expansion_ratio(roman_len, native_len, sample_size=20):
    """Verify sample ratios and full-distribution statistics using allclose."""
    x, y = np.asarray(roman_len), np.asarray(native_len)
    ratios = compute_expansion_ratio(x, y)
    if ratios.size == 0 or sample_size < 1:
        raise ValueError("Verification requires at least one observation.")
    n = min(sample_size, ratios.size)
    expected = np.array([b / a if a > 0 else 0.0 for a, b in zip(x[:n], y[:n])])
    reference = y / np.where(x > 0, x, 1)
    reference[x <= 0] = 0
    def stats(a):
        return [a.mean(), a.std(), a.min(), a.max()]
    ok = np.allclose(ratios[:n], expected) and np.allclose(stats(ratios), stats(reference))
    return {"ok": bool(ok), "has_non_finite": bool(not np.isfinite(ratios).all()),
            "n_checked": n}


# Q5: NumPy masking and set operations

def flag_ambiguous_digraphs(df, digraphs=DIGRAPHS, min_words=30, threshold=None):
    """Use variability in expansion ratios as a proxy for digraph ambiguity."""
    ratios = df["expansion_ratio"].to_numpy()
    rows = []
    for d in digraphs:
        mask = df[ROMAN].str.contains(d, regex=False).to_numpy(dtype=bool)
        values = ratios[mask]
        rows.append({"digraph": d, "n_words": int(mask.sum()),
                     "mean_ratio": np.mean(values) if values.size else np.nan,
                     "std_ratio": np.std(values) if values.size else np.nan})
    table = pd.DataFrame(rows, columns=["digraph", "n_words", "mean_ratio", "std_ratio"])
    if threshold is None:
        threshold = table["std_ratio"].mean()
    table["threshold"] = threshold
    table["high_variance"] = ((table["n_words"].to_numpy() >= min_words)
                              & (table["std_ratio"].to_numpy() > threshold))
    return table


def check_zha_mapping(df):
    """Check whether words containing zh also contain Malayalam ഴ."""
    zh = set(df.index[df[ROMAN].str.contains("zh", regex=False)])
    zha = set(df.index[df[NATIVE].str.contains(ZHA, regex=False)])
    return {"zh_words": len(zh), "zha_words": len(zha), "zh_without_zha": zh - zha,
            "zha_without_zh": zha - zh, "consistent": bool(zh) and not (zh - zha)}


# Q6: Ordinary least squares

def fit_ols(roman_len, native_len):
    """Fit native_len = intercept + slope * roman_len with least squares."""
    x, y = np.asarray(roman_len, dtype=float), np.asarray(native_len, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < 3:
        raise ValueError("OLS requires equal one-dimensional arrays with at least 3 rows.")
    if not (np.isfinite(x).all() and np.isfinite(y).all()) or np.ptp(x) == 0:
        raise ValueError("OLS requires finite observations and varying Roman lengths.")
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    predicted = X @ beta
    rss = float(np.sum((y - predicted) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    return {"intercept": float(beta[0]), "slope": float(beta[1]),
            "r2": 1 - rss / tss if tss > 0 else np.nan, "rss": rss, "tss": tss,
            "residual_variance": rss / (len(y) - 2), "predicted": predicted}


def verify_ols(roman_len, native_len):
    """Compare least squares with the normal equations."""
    fit = fit_ols(roman_len, native_len)
    x, y = np.asarray(roman_len, dtype=float), np.asarray(native_len, dtype=float)
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    return bool(np.allclose(beta, [fit["intercept"], fit["slope"]]))


# Q7: Descriptive statistics and corpus frequency tiers

def _length_stats(df):
    table = df[["roman_len", "native_len"]].copy()
    # A zero estimated syllable count is undefined, not infinite or zero.
    table["chars_per_syllable"] = df["native_len"] / df["syllable_count"].replace(0, np.nan)
    return table


def describe_lengths(df):
    """Summarize lengths and valid characters-per-estimated-syllable ratios."""
    return _length_stats(df).describe()


def tier_averages(df, tier_col="frequency_tier"):
    """Group by Roman spelling count: Low=1, Medium=2-5, High=6+.

    Counts are occurrences within the supplied corpus, not language usage rates.
    Pass tier_col='source' for a separate source-based comparison if needed.
    """
    table = _length_stats(df)
    if tier_col == "frequency_tier":
        counts = df[ROMAN].map(df[ROMAN].value_counts())
        tiers = pd.cut(counts, bins=[0, 1, 5, np.inf], labels=["Low", "Medium", "High"])
    else:
        tiers = df[tier_col]
    return table.groupby(tiers.rename(tier_col), observed=False).mean()


def chillaksharam_frequency(df):
    """Count rows with and without chillaksharam."""
    return df["has_chillaksharam"].value_counts()


# Q8: Word length groups and pivot table

def add_length_groups(df):
    out = df.copy()
    out["length_group"] = pd.cut(out["roman_len"], LENGTH_BINS, labels=LENGTH_LABELS)
    out["chillu_type"] = out["has_chillaksharam"].map(
        {True: "Chillaksharam", False: "Non-chillaksharam"})
    return out


def group_summary(df):
    grouped = add_length_groups(df[["roman_len", "native_len", "expansion_ratio",
                                    "has_chillaksharam"]]).groupby("length_group", observed=False)
    return grouped.agg(n_words=("roman_len", "count"), mean_ratio=("expansion_ratio", "mean"),
                       mean_native_len=("native_len", "mean"))


def expansion_pivot(df):
    data = add_length_groups(df[["roman_len", "expansion_ratio", "has_chillaksharam"]])
    pivot = data.pivot_table(values="expansion_ratio", index="length_group", columns="chillu_type",
                             aggfunc="mean", margins=True, observed=False)
    # Keep all specified categories even when a sample has no observations in one.
    return pivot.reindex(index=LENGTH_LABELS + ["All"],
                         columns=["Chillaksharam", "Non-chillaksharam", "All"])


# Q9: Digraph-character co-occurrences and ranking

def build_cooccurrence(df, digraphs=DIGRAPHS):
    """Count word pairs containing each Roman digraph and Malayalam character."""
    table = {}
    for d in digraphs:
        counts = Counter()
        for word in df.loc[df[ROMAN].str.contains(d, regex=False), NATIVE]:
            counts.update(set(word))
        table[d] = dict(counts)
    wide = pd.DataFrame(table).T.fillna(0).astype(int).sort_index(axis=1)
    wide.index.name = "Roman_Digraph"
    return wide


def top_digraph_mappings(wide, n=5):
    """Reshape with melt and rank only observed co-occurrences."""
    long = pd.melt(wide.reset_index(), id_vars="Roman_Digraph",
                   var_name="malayalam_char", value_name="count")
    long = long.loc[long["count"] > 0]
    if long.empty:
        return long.reset_index(drop=True)
    top = long.groupby("Roman_Digraph")["count"].nlargest(n)
    return long.loc[top.index.get_level_values(1)].reset_index(drop=True)


def top_digraphs_for_char(df, char, n=5):
    """Reverse ranking for the U+0D7D / U+0D7E viva exercise."""
    counts = Counter()
    for word in df.loc[df[NATIVE].str.contains(char, regex=False), ROMAN]:
        counts.update({word[i:i + 2] for i in range(len(word) - 1)})
    return pd.Series(counts, dtype=int).nlargest(n)


def analyze(df):
    """Run Q4-Q9 and return the same result keys as the original module."""
    data = prepare_features(df)
    wide = build_cooccurrence(data)
    return {"data": data,
            "expansion_check": verify_expansion_ratio(data["roman_len"], data["native_len"]),
            "digraph_flags": flag_ambiguous_digraphs(data), "zha_check": check_zha_mapping(data),
            "ols": fit_ols(data["roman_len"], data["native_len"]),
            "length_describe": describe_lengths(data), "tier_averages": tier_averages(data),
            "chillu_counts": chillaksharam_frequency(data), "group_summary": group_summary(data),
            "pivot": expansion_pivot(data), "cooccurrence": wide,
            "top_mappings": top_digraph_mappings(wide)}
