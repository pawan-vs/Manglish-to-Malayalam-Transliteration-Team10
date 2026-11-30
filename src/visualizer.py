import json
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import seaborn as sns
import plotly.express as px

ROMAN_COL, NATIVE_COL = "english word", "native word"
TIER_LABELS = ["Short", "Medium", "Long"]
CONSONANTS = "bcdfghjklmnpqrstvwxyz"


def add_features(df):
    """Add the features needed by the plots to a cleaned word-pair table."""
    out = df.copy()
    out["roman_len"] = out[ROMAN_COL].str.len()
    out["native_len"] = out[NATIVE_COL].str.len()
    out["expansion_ratio"] = out["native_len"] / out["roman_len"]
    out["tier"] = pd.cut(out["roman_len"], [0, 4, 8, np.inf], labels=TIER_LABELS)
    out["has_chillaksharam"] = out[NATIVE_COL].str.contains(r"[\u0d7a-\u0d7f]")
    return out


def prepare_visual_data(clean_csv, sample_frac=0.02, max_sample=100000,
                        chunk_size=100000, seed=42):
    """Aggregate all length/initial-character pairs and keep a bounded sample."""
    if not 0 < sample_frac <= 1 or chunk_size < 1 or max_sample < 1:
        raise ValueError("Invalid sample fraction, chunk size or sample limit.")
    lengths, initials = Counter(), Counter()
    rng = np.random.default_rng(seed)
    sample, first, total = pd.DataFrame(), None, 0
    reader = pd.read_csv(clean_csv, encoding="utf-8-sig", dtype=str,
                         keep_default_na=False, usecols=[ROMAN_COL, NATIVE_COL],
                         chunksize=chunk_size)
    for chunk in reader:
        chunk[ROMAN_COL] = chunk[ROMAN_COL].str.strip().str.lower()
        chunk[NATIVE_COL] = chunk[NATIVE_COL].str.strip()
        if (chunk[ROMAN_COL].eq("") | chunk[NATIVE_COL].eq("")).any():
            raise ValueError("Empty words found; use the cleaned CSV.")
        if chunk.empty:
            continue
        total += len(chunk)
        if first is None:
            first = chunk.iloc[:1].copy()
        lengths.update(zip(chunk[ROMAN_COL].str.len(), chunk[NATIVE_COL].str.len()))
        # A consonant prefix means the first Roman letter, if consonantal.
        mask = chunk[ROMAN_COL].str[0].isin(list(CONSONANTS))
        initials.update(zip(chunk.loc[mask, ROMAN_COL].str[0],
                            chunk.loc[mask, NATIVE_COL].str[0]))
        # Random priorities allow uniform sampling with a strict retained-size cap.
        priority = rng.random(len(chunk))
        part = chunk.loc[priority < sample_frac].copy()
        part["_priority"] = priority[priority < sample_frac]
        sample = pd.concat([sample, part], ignore_index=True).nsmallest(max_sample, "_priority")
    if not total:
        raise ValueError("The cleaned CSV is empty.")
    sample = first if sample.empty else sample.drop(columns="_priority")
    pairs = pd.DataFrame([(r, n, c) for (r, n), c in sorted(lengths.items())],
                         columns=["roman_len", "native_len", "count"])
    return {"pair_counts": pairs, "initial_counts": initials,
            "sample": add_features(sample.reset_index(drop=True)), "total_rows": total}


def transition_probability_matrix(initial_counts, top_n=15):
    """P(first native code point | first Roman consonant), before top-N slicing."""
    if top_n < 1 or not initial_counts:
        raise ValueError("No consonant-initial pairs or invalid top_n.")
    rows = [(r, n, c) for (r, n), c in initial_counts.items()]
    counts = pd.DataFrame(rows, columns=["roman", "native", "count"]).pivot_table(
        index="roman", columns="native", values="count", aggfunc="sum", fill_value=0)
    row_total, col_total = counts.sum(axis=1), counts.sum(axis=0)
    probabilities = counts.div(row_total, axis=0)
    return probabilities.loc[row_total.nlargest(top_n).index, col_total.nlargest(top_n).index]


def expansion_boundaries(pair_counts):
    """Observed 25th and 75th percentiles of the full-corpus expansion ratios."""
    ratios = pair_counts["native_len"] / pair_counts["roman_len"]
    counts = pair_counts.assign(ratio=ratios).sort_values("ratio")
    cumulative = counts["count"].cumsum().to_numpy()
    indices = np.searchsorted(cumulative, np.array([0.25, 0.75]) * cumulative[-1])
    return tuple(counts["ratio"].iloc[indices])


def plot_primary_envelope(pair_counts, b0, b1, out_path,
                          boundary_ratios=None, residual_std=None):
    """Q10: weighted length scatter, OLS line, boundaries and mean-fit envelope."""
    r, n, count = (pair_counts[k].to_numpy(dtype=float)
                   for k in ["roman_len", "native_len", "count"])
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(r, n, s=15 + 250 * np.sqrt(count / count.max()), alpha=0.45,
               label="Length pairs (size represents count)")
    x = np.linspace(r.min(), r.max(), 150)
    fitted = b0 + b1 * x
    ax.plot(x, fitted, color="red", label=f"OLS: y = {b0:.2f} + {b1:.2f}x")
    if boundary_ratios is None:
        boundary_ratios = expansion_boundaries(pair_counts)
        label = "Observed quartile"
    else:
        label = "Chosen boundary"
    for ratio in dict.fromkeys(boundary_ratios):
        ax.plot(x, ratio * x, "--", label=f"{label}: {ratio:.3f}")
    # Approximate 95% confidence band for the mean response (not individual words).
    total = count.sum()
    mean_x = np.average(r, weights=count)
    sxx = np.sum(count * (r - mean_x)**2)
    if residual_std is not None and total > 2 and sxx > 0:
        half = 1.96 * residual_std * np.sqrt(1 / total + (x - mean_x)**2 / sxx)
        ax.fill_between(x, fitted - half, fitted + half, color="red", alpha=0.2,
                        label="Approx. 95% mean-fit confidence band")
    ax.set(xlabel="Roman length", ylabel="Malayalam length (Unicode code points)",
           title="Roman vs Malayalam word length")
    ax.legend()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_transition_heatmap(matrix, out_path):
    """Q11: annotated conditional probabilities; omitted columns retain their mass."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ["Malayalam Sangam MN", "Noto Sans Malayalam", "Kartika", "Manjari"]
    font = next((name for name in fonts if name in installed), None)
    if font is None:
        print("WARNING: install a Malayalam-capable font if labels show as boxes.")
    with plt.rc_context({"font.family": [font]} if font else {}):
        fig, ax = plt.subplots(figsize=(11, 8))
        sns.heatmap(matrix, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="viridis",
                    annot_kws={"size": 8}, cbar_kws={"label": "Conditional probability"}, ax=ax)
        ax.set(xlabel="First Malayalam code point", ylabel="Initial Roman consonant",
               title="Initial-character transition probability (top observed categories)")
        ax.tick_params(axis="x", labelrotation=0)
        sns.despine(ax=ax, left=True, bottom=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return out_path


def plot_distribution_regimes(sample_df, out_path):
    """Compare sampled expansion ratios by Roman length and chillu presence."""
    df = sample_df.copy()
    df["Word type"] = np.where(df["has_chillaksharam"], "Has chillu", "No chillu")
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.violinplot(data=df, x="tier", y="expansion_ratio", hue="Word type",
                   order=TIER_LABELS, cut=0, inner="quart", ax=ax)
    ax.set(xlabel="Roman length tier", ylabel="Expansion ratio",
           title=f"Expansion ratios (sample of {len(df):,} words)")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_dashboard(sample_df, out_path, lookup_cap=20000, max_points=10000, seed=42):
    """Q12: offline exact lookup and interactive length filtering of sampled words."""
    if sample_df.empty or lookup_cap < 1 or max_points < 1:
        raise ValueError("Dashboard requires sample rows and positive limits.")
    df = sample_df
    forms = df.groupby(ROMAN_COL, sort=False)[NATIVE_COL].agg(lambda s: list(dict.fromkeys(s)))
    lookup = dict(list(forms.items())[:lookup_cap])
    pts = df.sample(n=min(max_points, len(df)), random_state=seed)
    fig = px.scatter(pts, x="roman_len", y="native_len", marginal_x="histogram",
                     marginal_y="histogram", render_mode="webgl", opacity=0.5,
                     custom_data=[ROMAN_COL, NATIVE_COL, "expansion_ratio"],
                     title="Manglish–Malayalam word-length explorer")
    main = next(i for i, t in enumerate(fig.data) if t.type in ("scatter", "scattergl"))
    hx = next(i for i, t in enumerate(fig.data) if t.type == "histogram" and t.x is not None)
    hy = next(i for i, t in enumerate(fig.data) if t.type == "histogram" and t.y is not None)
    fig.data[main].hovertemplate = ("Manglish: %{customdata[0]}<br>Malayalam: %{customdata[1]}"
                                   "<br>Roman length: %{x}<br>Native length: %{y}"
                                   "<br>Ratio: %{customdata[2]:.3f}<extra></extra>")
    points = [[int(r), int(n), [m, w, float(e)]] for r, n, m, w, e in
              pts[["roman_len", "native_len", ROMAN_COL, NATIVE_COL, "expansion_ratio"]].itertuples(index=False, name=None)]
    # Keep the browser code small; Plotly handles the chart rendering.
    script = """
const gd = document.getElementById('{plot_id}');
const lookup = __LOOKUP__, points = __POINTS__;
const panel = document.createElement('div');
panel.style.cssText = 'font:16px sans-serif;padding:16px';
panel.innerHTML = `<label>Manglish search <input id="mlSearch"></label>
  <span id="mlResult"></span><p>Search covers __WORDS__ distinct spellings in the sample only.</p>
  <label>Minimum Roman length <input type="range" id="mlMin"></label>
  <label>Maximum Roman length <input type="range" id="mlMax"></label>
  <p id="mlCount"></p>`;
gd.parentNode.insertBefore(panel, gd);
const search = panel.querySelector('#mlSearch'), result = panel.querySelector('#mlResult');
const low = panel.querySelector('#mlMin'), high = panel.querySelector('#mlMax');
const lengths = points.map(p => p[0]);
for (const control of [low, high]) {
  control.min = Math.min(...lengths); control.max = Math.max(...lengths); control.step = 1;
}
low.value = low.min; high.value = high.max;
search.oninput = () => {
  const q = search.value.trim().toLowerCase();
  result.textContent = !q ? '' : Object.prototype.hasOwnProperty.call(lookup, q)
    ? lookup[q].join(' | ') : 'Not found in sampled lookup';
};
function filter() {
  const lo = Math.min(+low.value, +high.value), hi = Math.max(+low.value, +high.value);
  const selected = points.filter(p => p[0] >= lo && p[0] <= hi);
  const x = selected.map(p => p[0]), y = selected.map(p => p[1]);
  Plotly.restyle(gd, {x:[x], y:[y], customdata:[selected.map(p => p[2])]}, [__MAIN__]);
  Plotly.restyle(gd, {x:[x]}, [__HX__]);
  Plotly.restyle(gd, {y:[y]}, [__HY__]);
  panel.querySelector('#mlCount').textContent = `${lo}–${hi}: ${selected.length} of ${points.length} plotted words`;
}
low.oninput = high.oninput = filter;
filter();
"""
    # Insert JSON last to avoid modifying text inside the word data.
    for token, value in {"__WORDS__": len(lookup), "__MAIN__": main, "__HX__": hx, "__HY__": hy}.items():
        script = script.replace(token, str(value))
    script = script.replace("__LOOKUP__", json.dumps(lookup, ensure_ascii=False).replace("</", "<\\/"))
    script = script.replace("__POINTS__", json.dumps(points, ensure_ascii=False).replace("</", "<\\/"))
    fig.write_html(str(out_path), include_plotlyjs=True, post_script=script)
    return out_path


def generate_all(clean_csv, report_dir, b0, b1, boundary_ratios=None,
                 residual_std=None, top_n=15, sample_frac=0.02, max_sample=100000,
                 lookup_cap=20000, chunk_size=100000, seed=42):
    """Create all four required outputs. Q11 probabilities are computed internally."""
    report_dir = Path(report_dir)
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    print("[visualizer] Reading cleaned CSV...")
    data = prepare_visual_data(clean_csv, sample_frac, max_sample, chunk_size, seed)
    matrix = transition_probability_matrix(data["initial_counts"], top_n)
    print(f"[visualizer] {data['total_rows']:,} rows; {len(data['sample']):,} sampled")
    paths = [plot_primary_envelope(data["pair_counts"], b0, b1,
                                   figures / "primary_envelope.png", boundary_ratios, residual_std),
             plot_transition_heatmap(matrix, figures / "correlation_heatmap.png"),
             plot_distribution_regimes(data["sample"], figures / "distribution_regimes.png"),
             build_dashboard(data["sample"], report_dir / "interactive_dashboard.html", lookup_cap, seed=seed)]
    print(f"[visualizer] Generated {len(paths)} files.")
    return paths
