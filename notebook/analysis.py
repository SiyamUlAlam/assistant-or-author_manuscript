# %% [markdown]
# # Final analysis — Bangladeshi students and ChatGPT in global comparison
#
# Secondary analysis of Ravšelj et al. (2025b), *Higher Education Students' Evolving
# Perceptions of ChatGPT: Global Survey Data 2024–2025*, Mendeley Data,
# doi:10.17632/nv2343nwsb.1. Cell 14 also needs the first-wave file
# (doi:10.17632/ymg9nsn6kn), saved with "wave1" in its file name.
#
# **Run cells in order.** Every number in the manuscript is produced here. The last
# cell writes `numbers.tex`, which the LaTeX manuscript reads, so the text and the
# analysis cannot drift apart.
#
# | Cells | Purpose |
# |---|---|
# | 1–2 | Setup, loading, cleaning, World Bank income groups |
# | 3 | Construct definitions, fixed from item wording before any comparison |
# | 4 | Response-style diagnostics |
# | 5 | Reliability, factor structure, cross-group congruence |
# | 6–7 | Tilt comparisons; item-level profiles |
# | 8 | Selection check: all 18,480 splits and 243 reasonable specifications |
# | 9–10 | Income-level comparison; country ranking |
# | 11 | Demographic controls |
# | 12 | Respondents nested in countries: ICC, random-intercept models, country percentiles |
# | 13 | Measurement invariance of the concern factors (multi-group CFA) |
# | 14 | Replication in the first survey wave (2023–2024) |
# | 15 | Independence of the two profiles; breadth and intensity |
# | 16 | The two findings that response style produced |
# | 17–18 | Outcome associations (null); predictors within Bangladesh |
# | 19 | Sample description |
# | 20–25 | Figures |
# | 26 | Summary and `numbers.tex` |

# %% CELL 1 — Setup
import os, glob, itertools, json, warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
from sklearn.decomposition import FactorAnalysis

warnings.filterwarnings("ignore")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 60)
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 8, "figure.dpi": 110})

CANDIDATES = [p for p in (glob.glob("/kaggle/input/**/*.xlsx", recursive=True)
              or glob.glob("data/*.xlsx") or glob.glob("../data/*.xlsx")
              or glob.glob("*.xlsx") or glob.glob("/mnt/user-data/uploads/*.xlsx")) if "wave1" not in p]
DATA_PATH = CANDIDATES[0]
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.environ.get("OUT", ".")
os.makedirs(OUT, exist_ok=True)
print("Data:", DATA_PATH, "| outputs ->", OUT)
N = {}     # every number the manuscript uses is stored here

# %% CELL 2 — Load, clean, filter, income groups
df_raw = pd.read_excel(DATA_PATH)
print("Raw shape:", df_raw.shape)

df_raw["Q3"] = pd.to_numeric(df_raw["Q3"], errors="coerce")
bad = (df_raw.Q3 < 18) | (df_raw.Q3 > 100)
print(f"Age: {bad.sum()} out-of-range values (birth years typed as age) set to missing")
df_raw.loc[bad, "Q3"] = np.nan

FOCUS = "Bangladesh"
df = df_raw[df_raw.Q13a == 1].copy()                 # ChatGPT users only
df["GROUP"] = np.where(df.Q4 == FOCUS, FOCUS, "Global")

# World Bank income classification of 1 July 2024 (FY2025), which covers the whole
# fieldwork period (October 2024 - February 2025). Country names as they appear
# in the dataset. Source: World Bank Country and Lending Groups, July 2024.
WB = {
 "LIC":  ["Gambia", "Mozambique", "Yemen", "Niger", "Syria", "Uganda", "Afghanistan", "Somalia"],
 "LMIC": ["Bangladesh", "Egypt", "India", "Tunisia", "The Philippines", "Tanzania", "Morocco",
          "Nigeria", "Jordan", "Palestinian State*", "Ghana", "Zambia", "Zimbabwe", "Pakistan",
          "Cape Verde", "Mauritania", "Angola", "Sri Lanka", "Nepal", "Lesotho", "Vietnam",
          "Lebanon", "Senegal", "East Timor", "Djibouti", "Tajikistan", "Cameroon"],
 "UMIC": ["Ecuador", "Turkey", "Mexico", "Ukraine", "Malaysia", "Colombia", "Bosnia & Herzegovina",
          "Macedonia", "China", "Indonesia", "Brazil", "Guatemala", "Georgia", "Albania", "Namibia",
          "Peru", "South Africa", "Dominican Republic", "Argentina", "Kazakhstan", "Serbia",
          "Paraguay", "Iran", "Algeria", "Fiji", "Turkmenistan", "Equatorial Guinea", "Cuba",
          "Libya", "Armenia", "Iraq", "Montenegro"],
 "HIC":  ["Romania", "Italy", "Poland", "Spain", "Croatia", "Slovenia", "Switzerland", "Germany",
          "Bulgaria", "Japan", "Saudi Arabia", "Greece", "Chile", "Cyprus", "Hungary", "Luxembourg",
          "France", "Estonia", "United Kingdom", "Israel", "Austria", "Finland", "Oman", "Lithuania",
          "Czech Republic", "Portugal", "United States of America", "Belgium", "Latvia",
          "The Netherlands", "Singapore", "Australia", "Andorra", "Canada", "Russia",
          "Antigua & Barbuda", "United Arab Emirates", "Guyana", "New Zealand", "Monaco", "Bahrain",
          "Slovakia", "Qatar", "Korea South"],
}
inc = {c: g for g, cs in WB.items() for c in cs}
df["INCOME"] = df.Q4.map(inc)
unmapped = df.loc[df.INCOME.isna(), "Q4"].value_counts()
print("Unclassified (excluded from income analyses):", unmapped.to_dict())

# Analysis blocs: Bangladesh; other lower-middle-income; upper-middle; high
df["BLOC"] = np.select([df.Q4 == FOCUS, df.INCOME == "LMIC", df.INCOME == "UMIC", df.INCOME == "HIC"],
                       [FOCUS, "Other LMIC", "UMIC", "HIC"], default="Other")

print(f"\nFull dataset : {len(df_raw):,}")
print(f"ChatGPT users: {len(df):,}")
print(df.GROUP.value_counts().to_string())
print(df.BLOC.value_counts().to_string())
N.update(n_raw=len(df_raw), n_users=len(df), n_bd=int((df.GROUP == FOCUS).sum()),
         n_global=int((df.GROUP == "Global").sum()), n_countries=int(df.Q4.nunique()),
         n_lmic_other=int((df.BLOC == "Other LMIC").sum()), n_lmic_countries=len(WB["LMIC"]) - 1,
         n_umic=int((df.BLOC == "UMIC").sum()), n_hic=int((df.BLOC == "HIC").sum()),
         n_bd_all=int((df_raw.Q4 == FOCUS).sum()), n_nonusers=len(df_raw) - len(df),
         n_lic=int((df.INCOME == "LIC").sum()),
         n_nocountry=int((df.Q4.isna() | (df.Q4 == "Other:")).sum()))
print(f"Non-users: {N['n_nonusers']:,}; low-income: {N['n_lic']}; no country named: {N['n_nocountry']}")

# %% CELL 3 — CONSTRUCT DEFINITIONS (from item wording, before any comparison)
#
# Usage rule, applied to the wording printed in the questionnaire:
#   PRODUCTION = the tool returns a finished artefact the student can use as the
#                result: a written text, a translation, a summary, a solution.
#   SUPPORT    = the tool returns an input to the student's own work: feedback,
#                ideas, practice, information, help.
#   Personal advice is not academic work and is excluded.
# Four items are arguable (translating, summarising, calculating, coding). Cell 8
# re-runs the comparison under every assignment of those items, so the result
# does not rest on this rule.

Q18 = [f"Q18{c}" for c in "abcdefghijkl"]
Q22 = [f"Q22{c}" for c in "abcdefghij"]
LAB18 = {"Q18a": "Academic writing", "Q18b": "Professional writing", "Q18c": "Creative writing",
         "Q18d": "Proofreading", "Q18e": "Brainstorming", "Q18f": "Translating",
         "Q18g": "Summarising", "Q18h": "Calculating help", "Q18i": "Study assistance",
         "Q18j": "Personal assistance", "Q18k": "Research assistance", "Q18l": "Coding assistance"}
LAB22 = {"Q22a": "Unethical behaviour", "Q22b": "Cheating", "Q22c": "Plagiarism",
         "Q22d": "Threatens study ethics", "Q22e": "Inaccurate information",
         "Q22f": "Invades privacy", "Q22g": "Reduces human interaction",
         "Q22h": "Replaces formal education", "Q22i": "Increases social isolation",
         "Q22j": "Hinders learning by doing the work"}

PRODUCTION = ["Q18a", "Q18b", "Q18c", "Q18f", "Q18g", "Q18h"]
SUPPORT    = ["Q18d", "Q18e", "Q18i", "Q18k", "Q18l"]
ARGUABLE   = ["Q18f", "Q18g", "Q18h", "Q18l", "Q18j"]

# Concern rule: does the worry concern human presence in education (interaction,
# formal education, isolation) or error and misconduct? Privacy and "hinders
# learning" fit neither cleanly and are excluded (Cell 5 shows they cross-load).
RELATIONAL = ["Q22g", "Q22h", "Q22i"]
EPISTEMIC  = ["Q22a", "Q22b", "Q22c", "Q22d", "Q22e"]

for nm, it, lab in [("PRODUCTION", PRODUCTION, LAB18), ("SUPPORT", SUPPORT, LAB18),
                    ("RELATIONAL", RELATIONAL, LAB22), ("EPISTEMIC", EPISTEMIC, LAB22)]:
    print(f"{nm:11s}: " + ", ".join(lab[i] for i in it))

df["PRODUCTION"]   = df[PRODUCTION].mean(axis=1)
df["SUPPORT"]      = df[SUPPORT].mean(axis=1)
df["USAGE_TILT"]   = df.PRODUCTION - df.SUPPORT
df["RELATIONAL"]   = df[RELATIONAL].mean(axis=1)
df["EPISTEMIC"]    = df[EPISTEMIC].mean(axis=1)
df["CONCERN_TILT"] = df.RELATIONAL - df.EPISTEMIC
df["BREADTH"]      = (df[Q18] >= 3).sum(axis=1)
df["INTENSITY"]    = df[Q18].mean(axis=1)

# %% CELL 4 — Response style
LIKERT = ([f"Q18{c}" for c in "abcdefghijkl"] + [f"Q19{c}" for c in "abcdefghij"] +
          [f"Q21{c}" for c in "abcd"] + [f"Q22{c}" for c in "abcdefghij"] +
          [f"Q23{c}" for c in "abcd"] + [f"Q24{c}" for c in "abcdefg"] +
          [f"Q25{c}" for c in "abcd"] + [f"Q26{c}" for c in "abcdefghij"] +
          [f"Q27{c}" for c in "abcdefghij"] + [f"Q28{c}" for c in "abcdefghi"] +
          [f"Q29{c}" for c in "abcdefghi"] + [f"Q30{c}" for c in "abcdefghijkl"] +
          [f"Q31{c}" for c in "abcd"] + [f"Q32{c}" for c in "abcdefghijklmno"] +
          [f"Q35{c}" for c in "abcdefghijklmn"] + [f"Q40{c}" for c in "abcdefghijklmno"])
LIKERT = [c for c in LIKERT if c in df.columns]
df["ARS"] = df[LIKERT].mean(axis=1)                  # acquiescence: mean of all items
df["ERS"] = df[LIKERT].isin([1, 5]).mean(axis=1)     # extremity: share of endpoint answers
df["U18"] = df[Q18].mean(axis=1)                     # own mean usage, to centre task items
N["n_likert"] = len(LIKERT)


def welch(a, b, label=""):
    """Welch t-test with Cohen's d and its 95% CI."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    n1, n2 = len(a), len(b)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    d = (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    se = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    return dict(measure=label, m1=a.mean(), sd1=a.std(), n1=n1, m2=b.mean(), sd2=b.std(), n2=n2,
                t=t, p=p, d=d, lo=d - 1.96 * se, hi=d + 1.96 * se)


A, B = df[df.GROUP == FOCUS], df[df.GROUP == "Global"]
ars, ers = welch(A.ARS, B.ARS, "Acquiescence"), welch(A.ERS, B.ERS, "Extremity")
print(pd.DataFrame([ars, ers])[["measure", "m1", "m2", "t", "p", "d", "lo", "hi"]].round(3).to_string(index=False))
N.update(ars_bd=ars["m1"], ars_gl=ars["m2"], ars_d=ars["d"], ars_lo=ars["lo"], ars_hi=ars["hi"],
         ers_bd=ers["m1"], ers_gl=ers["m2"], ers_d=ers["d"], ers_lo=ers["lo"], ers_hi=ers["hi"])

# %% CELL 5 — Reliability, factor structure, congruence
def alpha(d, cols):
    x = d[cols].dropna(); k = len(cols)
    return k / (k - 1) * (1 - x.var(axis=0, ddof=1).sum() / x.sum(axis=1).var(ddof=1))

for nm, cols in [("prod", PRODUCTION), ("supp", SUPPORT), ("rel", RELATIONAL), ("epi", EPISTEMIC)]:
    N[f"alpha_{nm}_bd"], N[f"alpha_{nm}_gl"] = alpha(A, cols), alpha(B, cols)
    print(f"alpha {nm}: {FOCUS} {N[f'alpha_{nm}_bd']:.3f}  Global {N[f'alpha_{nm}_gl']:.3f}")

# Reliability of the two tilts as individual difference scores. Because the two
# component scales are positively correlated, a difference score can be far less
# reliable than either component. Low reliability does not bias group means, and it
# makes d conservative (error inflates the SD), but it attenuates correlations.
def diff_reliability(d, a_cols, b_cols):
    x = d[a_cols + b_cols].dropna()
    a, b = x[a_cols].mean(axis=1), x[b_cols].mean(axis=1)
    ra, rb, r = alpha(x, a_cols), alpha(x, b_cols), np.corrcoef(a, b)[0, 1]
    sa, sb = a.std(ddof=1), b.std(ddof=1)
    return (sa**2 * ra + sb**2 * rb - 2 * r * sa * sb) / (sa**2 + sb**2 - 2 * r * sa * sb), r
for nm, (ac, bc) in [("ut", (PRODUCTION, SUPPORT)), ("ct", (RELATIONAL, EPISTEMIC))]:
    for g, d_ in [("bd", A), ("gl", B)]:
        N[f"{nm}_rel_{g}"], N[f"{nm}_rcomp_{g}"] = diff_reliability(d_, ac, bc)
    print(f"{nm}: component r {N[f'{nm}_rcomp_bd']:.2f}/{N[f'{nm}_rcomp_gl']:.2f}; "
          f"difference-score reliability {N[f'{nm}_rel_bd']:.2f}/{N[f'{nm}_rel_gl']:.2f}")


def kmo_bartlett(X):
    R = np.corrcoef(X.T); n, p = X.shape
    chi2 = -((n - 1) - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
    pval = stats.chi2.sf(chi2, p * (p - 1) / 2)
    Ri = np.linalg.inv(R); D = np.diag(1 / np.sqrt(np.diag(Ri)))
    P = -(D @ Ri @ D); np.fill_diagonal(P, 0)
    Rc = R.copy(); np.fill_diagonal(Rc, 0)
    return (Rc ** 2).sum() / ((Rc ** 2).sum() + (P ** 2).sum()), pval


def varimax(L, tol=1e-6, it=100):
    p, k = L.shape; R = np.eye(k); d = 0
    for _ in range(it):
        d0 = d; Lam = L @ R
        u, s, vt = np.linalg.svd(L.T @ (Lam ** 3 - Lam @ np.diag(np.diag(Lam.T @ Lam)) / p))
        R = u @ vt; d = s.sum()
        if d0 and d / d0 < 1 + tol: break
    return L @ R

loads = {}
for g, tag in [(FOCUS, "bd"), ("Global", "gl")]:
    X = df[df.GROUP == g][Q22].dropna()
    Xs = ((X - X.mean()) / X.std()).values
    kmo, bp = kmo_bartlett(Xs)
    L = varimax(FactorAnalysis(n_components=2, random_state=0).fit(Xs).components_.T)
    # orient so the epistemic factor is column 0 and loadings are positive
    if abs(L[1, 0]) < abs(L[1, 1]): L = L[:, ::-1]
    L = L * np.sign(L.sum(axis=0))
    loads[g] = L
    N[f"kmo_{tag}"], N[f"efa_n_{tag}"] = kmo, len(X)
    tbl = pd.DataFrame(L, index=[LAB22[c] for c in Q22], columns=["Epistemic", "Relational"]).round(2)
    print(f"\n=== {g} (n={len(X)}) KMO={kmo:.3f} Bartlett p={bp:.1e} ===\n{tbl.to_string()}")
    tbl.to_csv(f"{OUT}/table_efa_{tag}.csv")

phi = [abs(np.sum(loads[FOCUS][:, i] * loads["Global"][:, i]) /
           np.sqrt(np.sum(loads[FOCUS][:, i] ** 2) * np.sum(loads["Global"][:, i] ** 2))) for i in range(2)]
N["phi1"], N["phi2"] = phi
print(f"\nTucker congruence: {phi[0]:.3f}, {phi[1]:.3f} (>= .95 = equivalent)")

# %% CELL 6 — The two tilts: use and concern
main = pd.DataFrame([
    welch(A.USAGE_TILT, B.USAGE_TILT, "Usage tilt (production - support)"),
    welch(A.CONCERN_TILT, B.CONCERN_TILT, "Concern tilt (relational - epistemic)"),
    welch(A.PRODUCTION, B.PRODUCTION, "raw: production"),
    welch(A.SUPPORT, B.SUPPORT, "raw: support"),
    welch(A.RELATIONAL, B.RELATIONAL, "raw: relational"),
    welch(A.EPISTEMIC, B.EPISTEMIC, "raw: epistemic"),
])
print(main[["measure", "m1", "sd1", "n1", "m2", "sd2", "n2", "t", "p", "d", "lo", "hi"]].round(3).to_string(index=False))
main.to_csv(f"{OUT}/table_main.csv", index=False)
for i, tag in enumerate(["ut", "ct", "prod", "supp", "rel", "epi"]):
    r = main.iloc[i]
    N.update({f"{tag}_bd": r.m1, f"{tag}_bdsd": r.sd1, f"{tag}_bdn": r.n1, f"{tag}_gl": r.m2,
              f"{tag}_glsd": r.sd2, f"{tag}_gln": r.n2, f"{tag}_t": r.t, f"{tag}_p": r.p,
              f"{tag}_d": r.d, f"{tag}_lo": r.lo, f"{tag}_hi": r.hi})
print("\nRead the SIGN of each group mean. A negative usage tilt means the group")
print("still uses ChatGPT more for support than for production.")

# %% CELL 7 — Item-level profiles (no selection: every item reported)
def items(cols, labels, centre):
    rows = []
    for c in cols:
        a = (A[c] - A[centre]).dropna(); b = (B[c] - B[centre]).dropna()
        r = welch(a, b, labels[c]); r["item"] = c
        r["raw_bd"], r["raw_gl"] = A[c].mean(), B[c].mean()
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("d", ascending=False)
    t["p_holm"] = multipletests(t.p, method="holm")[1]
    return t

t18 = items(Q18, LAB18, "U18")       # centred on the respondent's own mean use
t22 = items(Q22, LAB22, "ARS")       # centred on the respondent's mean agreement
for t, nm in [(t18, "tasks"), (t22, "concerns")]:
    print(f"\n=== {nm} ===")
    print(t[["measure", "raw_bd", "raw_gl", "d", "lo", "hi", "p_holm"]].round(3).to_string(index=False))
t18.to_csv(f"{OUT}/table_items_usage.csv", index=False)
t22.to_csv(f"{OUT}/table_items_concern.csv", index=False)
for t in (t18, t22):
    for _, r in t.iterrows():
        N[f"item_{r['item']}_d"], N[f"item_{r['item']}_p"] = r.d, r.p_holm
N["n_sig_tasks"] = int((t18.p_holm < .05).sum())
N["n_sig_concerns"] = int((t22.p_holm < .05).sum())

# %% CELL 8 — SELECTION CHECK
# (a) Every way of splitting the 12 tasks 3 against 3, to show how large an effect
#     could be manufactured by choosing items after seeing the results.
ds = []
for P in itertools.combinations(Q18, 3):
    rest = [c for c in Q18 if c not in P]
    for S in itertools.combinations(rest, 3):
        t = df[list(P)].mean(axis=1) - df[list(S)].mean(axis=1)
        a, b = t[df.GROUP == FOCUS].dropna(), t[df.GROUP == "Global"].dropna()
        ds.append((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
ds = np.array(ds)
best = ["Q18a", "Q18c", "Q18i"], ["Q18d", "Q18e", "Q18k"]
tb = df[best[0]].mean(axis=1) - df[best[1]].mean(axis=1)
best_d = welch(tb[df.GROUP == FOCUS], tb[df.GROUP == "Global"])["d"]
N.update(n_splits=len(ds), splits_median=float(np.median(ds)), splits_max=float(ds.max()),
         splits_min=float(ds.min()), best_d=best_d, best_pct=float((ds < best_d).mean() * 100),
         splits_sd=float(ds.std()))
print(f"{len(ds):,} 3-v-3 splits: median d = {np.median(ds):+.3f}, range {ds.min():+.3f} to {ds.max():+.3f}")
print(f"Most extreme split (writing, creative, study vs proofreading, brainstorming, research):"
      f" d = {best_d:.3f}, percentile {(ds < best_d).mean()*100:.2f}")

# (b) Specification curve: every assignment of the five arguable items to
#     production, support or neither (3^5 = 243 specifications).
FIXED_P = [c for c in PRODUCTION if c not in ARGUABLE]
FIXED_S = [c for c in SUPPORT if c not in ARGUABLE]
spec = []
for combo in itertools.product(["P", "S", "X"], repeat=len(ARGUABLE)):
    P = FIXED_P + [c for c, k in zip(ARGUABLE, combo) if k == "P"]
    S = FIXED_S + [c for c, k in zip(ARGUABLE, combo) if k == "S"]
    t = df[P].mean(axis=1) - df[S].mean(axis=1)
    r = welch(t[df.GROUP == FOCUS], t[df.GROUP == "Global"])
    r_l = welch(t[df.BLOC == FOCUS], t[df.BLOC == "Other LMIC"])
    cm_ = t.groupby(df.Q4).mean()[df.Q4.value_counts().pipe(lambda v: v[v >= 150]).index]
    spec.append(dict(combo="".join(combo), d=r["d"], lo=r["lo"], hi=r["hi"], p=r["p"],
                     bd_mean=t[df.GROUP == FOCUS].mean(), d_lmic=r_l["d"], lo_lmic=r_l["lo"],
                     rank=int(cm_.rank(ascending=False)[FOCUS])))
spec = pd.DataFrame(spec).sort_values("d").reset_index(drop=True)
spec.to_csv(f"{OUT}/table_specification_curve.csv", index=False)
N.update(n_specs=len(spec), spec_min=spec.d.min(), spec_max=spec.d.max(), spec_med=spec.d.median(),
         spec_all_pos=int((spec.lo > 0).sum()), spec_lmic_min=spec.d_lmic.min(),
         spec_lmic_max=spec.d_lmic.max(), spec_lmic_pos=int((spec.lo_lmic > 0).sum()),
         spec_bdneg=int((spec.bd_mean < 0).sum()), spec_rank_min=int(spec["rank"].min()),
         spec_rank_max=int(spec["rank"].max()), spec_rank1=int((spec["rank"] == 1).sum()),
         spec_rank_top3=int((spec["rank"] <= 3).sum()))
prim_combo = "".join("P" if c in PRODUCTION else "S" if c in SUPPORT else "X" for c in ARGUABLE)
prim_row = spec[spec.combo == prim_combo].index[0]
N["spec_primary_pct"] = float((spec.d < spec.loc[prim_row, "d"]).mean() * 100)
print(f"Primary index sits at percentile {N['spec_primary_pct']:.0f} of the 243 specifications")
print(f"Bangladesh's rank across specifications: {spec['rank'].min()} to {spec['rank'].max()}; "
      f"first in {(spec['rank']==1).sum()}, top three in {(spec['rank']<=3).sum()}")
print(f"\n{len(spec)} specifications: d from {spec.d.min():.3f} to {spec.d.max():.3f} (median {spec.d.median():.3f})")
print(f"CI excludes zero in {(spec.lo > 0).sum()} of {len(spec)}")
print(f"vs other LMIC: d from {spec.d_lmic.min():.3f} to {spec.d_lmic.max():.3f}; CI > 0 in {(spec.lo_lmic > 0).sum()}")
print(f"Bangladeshi mean tilt negative (still support-leaning) in {(spec.bd_mean < 0).sum()} of {len(spec)}")

# (c) Leave one item out of the primary index
print("\nLeave-one-out:")
loo = []
for drop in PRODUCTION + SUPPORT:
    P = [x for x in PRODUCTION if x != drop]; S = [x for x in SUPPORT if x != drop]
    t = df[P].mean(axis=1) - df[S].mean(axis=1)
    r = welch(t[df.GROUP == FOCUS], t[df.GROUP == "Global"]); loo.append(r["d"])
    print(f"  without {LAB18[drop]:22s} d = {r['d']:.3f}")
N["loo_min"], N["loo_max"] = min(loo), max(loo)

# (d) Concern tilt under alternative groupings
cspec = {"primary": (RELATIONAL, EPISTEMIC),
         "factor-derived": (RELATIONAL + ["Q22j"], EPISTEMIC + ["Q22f"]),
         "narrow": (["Q22h", "Q22i"], ["Q22b", "Q22c", "Q22e"])}
for k, (R, E) in cspec.items():
    t = df[R].mean(axis=1) - df[E].mean(axis=1)
    r = welch(t[df.GROUP == FOCUS], t[df.GROUP == "Global"])
    N[f"cspec_{k.split('-')[0]}"] = r["d"]
    print(f"Concern tilt, {k:15s} d = {r['d']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")

# %% CELL 9 — National or income-level differences
g = {k: df[df.BLOC == k] for k in [FOCUS, "Other LMIC", "UMIC", "HIC"]}
rows = []
for v, lab in [("USAGE_TILT", "ut"), ("CONCERN_TILT", "ct")]:
    for a, b, tag in [(FOCUS, "Other LMIC", "bd_lmic"), (FOCUS, "HIC", "bd_hic"),
                      ("Other LMIC", "UMIC", "lmic_umic"), ("Other LMIC", "HIC", "lmic_hic"),
                      ("UMIC", "HIC", "umic_hic")]:
        r = welch(g[a][v], g[b][v], f"{lab}: {a} vs {b}")
        rows.append(r)
        N[f"{lab}_{tag}_d"], N[f"{lab}_{tag}_lo"], N[f"{lab}_{tag}_hi"] = r["d"], r["lo"], r["hi"]
bloc = pd.DataFrame(rows)
print(bloc[["measure", "m1", "n1", "m2", "n2", "d", "lo", "hi"]].round(3).to_string(index=False))
bloc.to_csv(f"{OUT}/table_bloc.csv", index=False)
means = df[df.BLOC != "Other"].groupby("BLOC")[["USAGE_TILT", "CONCERN_TILT"]].mean()
print("\nGroup means:\n", means.round(3).to_string())
for b_, tag in [("Other LMIC", "lmic"), ("UMIC", "umic"), ("HIC", "hic")]:
    N[f"ut_mean_{tag}"], N[f"ct_mean_{tag}"] = means.loc[b_, "USAGE_TILT"], means.loc[b_, "CONCERN_TILT"]

# %% CELL 10 — Country ranking (countries with at least 150 users)
vc = df.Q4.value_counts(); keep = vc[vc >= 150].index
ct = df[df.Q4.isin(keep)].groupby("Q4")[["USAGE_TILT", "CONCERN_TILT"]].mean()
ct["n"] = vc[keep]; ct["income"] = ct.index.map(inc)
N["k_countries"] = len(ct)
N["rank_ut"] = int(ct.USAGE_TILT.rank(ascending=False)[FOCUS])
N["rank_ct"] = int(ct.CONCERN_TILT.rank(ascending=False)[FOCUS])
N["n_ut_positive"] = int((ct.USAGE_TILT > 0).sum())
print(f"{len(ct)} countries. {FOCUS} rank: usage {N['rank_ut']}, concern {N['rank_ct']}")
print(f"Countries with a positive usage tilt: {N['n_ut_positive']}")
print(ct.sort_values("USAGE_TILT", ascending=False).head(8).round(3).to_string())
ct.sort_values("USAGE_TILT", ascending=False).to_csv(f"{OUT}/table_country.csv")
top = ct.sort_values("USAGE_TILT", ascending=False)
N["rank1_country"], N["rank1_ut"] = top.index[0], top.USAGE_TILT.iloc[0]

# %% CELL 11 — Demographic controls
df["BD"] = (df.GROUP == FOCUS).astype(int)
d = df[["USAGE_TILT", "CONCERN_TILT", "BD", "Q10", "Q8", "Q2", "Q3", "Q11"]].dropna()
d = d[d.Q2.isin([1, 2])]
N["n_adj"] = len(d)
for dv, tag in [("USAGE_TILT", "ut"), ("CONCERN_TILT", "ct")]:
    sd = d[dv].std()
    m0 = smf.ols(f"{dv} ~ BD", data=d).fit()
    m1 = smf.ols(f"{dv} ~ BD + C(Q10) + C(Q8) + C(Q2) + Q3 + C(Q11)", data=d).fit()
    N[f"{tag}_unadj_d"], N[f"{tag}_adj_d"], N[f"{tag}_adj_p"] = m0.params.BD / sd, m1.params.BD / sd, m1.pvalues.BD
    print(f"{dv}: unadjusted d = {m0.params.BD/sd:.3f}, adjusted d = {m1.params.BD/sd:.3f} (p = {m1.pvalues.BD:.1e})")

# %% CELL 12 — Respondents are nested in countries
# Bangladesh is one country. Individual-level tests treat 19,377 respondents as
# independent, but students in the same country answer alike. Here we (a) measure
# how much variance lies between countries (ICC), (b) refit the Bangladesh contrast
# with a random intercept for country, and (c) locate Bangladesh in the distribution
# of country means, which is the comparison a country-level claim requires.
cl = df[df.INCOME.notna() | (df.Q4 == FOCUS)].copy()      # named country of study
cl = cl[cl.Q4.notna() & (cl.Q4 != "Other:")]
cl["BD"] = (cl.Q4 == FOCUS).astype(int)
vc30 = cl.Q4.value_counts(); keep30 = vc30[vc30 >= 30].index
N["k_countries30"] = int(len(keep30) - 1)                   # countries other than Bangladesh
for v, tag in [("USAGE_TILT", "ut"), ("CONCERN_TILT", "ct")]:
    x = cl.dropna(subset=[v]); sd = x[v].std()
    m0 = smf.mixedlm(f"{v} ~ 1", x, groups=x.Q4).fit()
    icc = m0.cov_re.iloc[0, 0] / (m0.cov_re.iloc[0, 0] + m0.scale)
    m1 = smf.mixedlm(f"{v} ~ BD", x, groups=x.Q4).fit()
    b, se = m1.params["BD"], m1.bse["BD"]
    cm = x[x.Q4.isin(keep30)].groupby("Q4")[v].mean()
    others = cm.drop(FOCUS)
    pct = (others < cm[FOCUS]).mean() * 100
    N[f"{tag}_icc"], N[f"{tag}_ml_d"] = icc, b / sd
    N[f"{tag}_ml_lo"], N[f"{tag}_ml_hi"], N[f"{tag}_ml_p"] = (b - 1.96 * se) / sd, (b + 1.96 * se) / sd, m1.pvalues["BD"]
    N[f"{tag}_cpct"] = pct
    N[f"{tag}_cn_above"] = int((others > cm[FOCUS]).sum())
    print(f"{v}: ICC = {icc:.3f}; random-intercept d = {b/sd:.2f} [{(b-1.96*se)/sd:.2f}, {(b+1.96*se)/sd:.2f}], "
          f"p = {m1.pvalues['BD']:.3f}; Bangladesh above {pct:.1f}% of {len(others)} countries "
          f"({N[f'{tag}_cn_above']} higher)")

# Is the income gradient in concern a country-level pattern too?
cm_all = cl[cl.Q4.isin(keep30) & (cl.Q4 != FOCUS)].groupby("Q4")[["USAGE_TILT", "CONCERN_TILT"]].mean()
cm_all["inc"] = [{"LMIC": 1, "UMIC": 2, "HIC": 3}.get(inc.get(c)) for c in cm_all.index]
cm_all = cm_all.dropna(subset=["inc"])
for v, tag in [("USAGE_TILT", "ut"), ("CONCERN_TILT", "ct")]:
    rho, p = stats.spearmanr(cm_all.inc, cm_all[v])
    N[f"{tag}_inc_rho"], N[f"{tag}_inc_p"] = rho, p
    print(f"Country level ({len(cm_all)} countries): {v} vs income group, Spearman rho = {rho:.2f}, p = {p:.3g}")
N["k_inc_countries"] = len(cm_all)
x = cl[cl.BLOC.isin(["Other LMIC", "HIC"])].dropna(subset=["CONCERN_TILT"]).copy()
x["LMIC"] = (x.BLOC == "Other LMIC").astype(int)
m = smf.mixedlm("CONCERN_TILT ~ LMIC", x, groups=x.Q4).fit()
sd = x.CONCERN_TILT.std()
N["ct_lmic_hic_ml_d"], N["ct_lmic_hic_ml_p"] = m.params["LMIC"] / sd, m.pvalues["LMIC"]
N["ct_lmic_hic_ml_lo"] = (m.params["LMIC"] - 1.96 * m.bse["LMIC"]) / sd
N["ct_lmic_hic_ml_hi"] = (m.params["LMIC"] + 1.96 * m.bse["LMIC"]) / sd
print(f"Concern tilt, other LMIC vs HIC with country random intercept: d = {N['ct_lmic_hic_ml_d']:.2f} "
      f"[{N['ct_lmic_hic_ml_lo']:.2f}, {N['ct_lmic_hic_ml_hi']:.2f}], p = {m.pvalues['LMIC']:.2g}")

# %% CELL 13 — Measurement invariance of the concern factors
# Multi-group confirmatory factor analysis (maximum likelihood on covariance
# matrices) for the eight items that form the concern tilt: relational (g, h, i)
# and epistemic (a-e). Configural: same pattern, loadings free in each group.
# Metric: loadings equal across groups. Scalar invariance is not needed, because
# the tilt is a within-person difference and the comparison concerns relative
# emphasis, not latent means (see Methodology).
from scipy.optimize import minimize
CFA_ITEMS = EPISTEMIC + RELATIONAL                 # epistemic first, marker = first item of each factor
p_ = len(CFA_ITEMS); fac = np.array([0] * len(EPISTEMIC) + [1] * len(RELATIONAL))
free_idx = [i for i in range(p_) if i not in (0, len(EPISTEMIC))]   # non-marker loadings
grp = {}
for g, tag in [(FOCUS, "bd"), ("Global", "gl")]:
    X = df[df.GROUP == g][CFA_ITEMS].dropna().values
    grp[tag] = (np.cov(X, rowvar=False), len(X))
N["cfa_n_bd"], N["cfa_n_gl"] = grp["bd"][1], grp["gl"][1]

def sigma(lam_free, phi_par, theta_log):
    L = np.zeros((p_, 2)); L[0, 0] = 1; L[len(EPISTEMIC), 1] = 1
    for k, i in enumerate(free_idx): L[i, fac[i]] = lam_free[k]
    C = np.array([[np.exp(phi_par[0]), 0], [phi_par[1], np.exp(phi_par[2])]])
    return L @ (C @ C.T) @ L.T + np.diag(np.exp(theta_log))

def f_ml(S, Sig):
    sign, ld = np.linalg.slogdet(Sig)
    if sign <= 0: return 1e10
    return ld + np.trace(S @ np.linalg.inv(Sig)) - np.linalg.slogdet(S)[1] - p_

nl = len(free_idx)
def unpack(th, metric):
    out = {}; k = 0
    if metric: lam = th[:nl]; k = nl
    for tag in ["bd", "gl"]:
        if not metric: lam_g = th[k:k + nl]; k += nl
        else: lam_g = lam
        ph = th[k:k + 3]; k += 3; te = th[k:k + p_]; k += p_
        out[tag] = sigma(lam_g, ph, te)
    return out

def chisq(th, metric):
    sig = unpack(th, metric)
    return sum((grp[t][1] - 1) * f_ml(grp[t][0], sig[t]) for t in ["bd", "gl"])

def fit(metric):
    start_g = [np.log(0.5), 0.2, np.log(0.5)] + [np.log(0.5)] * p_
    th0 = ([1.0] * nl if metric else []) + sum([([] if metric else [1.0] * nl) + start_g for _ in range(2)], [])
    r = minimize(chisq, np.array(th0, float), args=(metric,), method="L-BFGS-B", options={"maxiter": 20000, "maxfun": 200000})
    return r.fun, len(th0)

moments = 2 * p_ * (p_ + 1) // 2
chi0 = sum((grp[t][1] - 1) * (np.log(np.diag(grp[t][0])).sum() - np.linalg.slogdet(grp[t][0])[1]) for t in grp)
df0 = 2 * p_ * (p_ - 1) // 2
ntot = grp["bd"][1] + grp["gl"][1]
inv = {}
for metric, tag in [(False, "conf"), (True, "metric")]:
    c, k = fit(metric); dfm = moments - k
    cfi = 1 - max(c - dfm, 0) / max(chi0 - df0, c - dfm, 1e-12)
    rmsea = np.sqrt(max(c - dfm, 0) / (dfm * (ntot - 2))) * np.sqrt(2)
    inv[tag] = (c, dfm, cfi, rmsea)
    N[f"inv_{tag}_chi"], N[f"inv_{tag}_df"], N[f"inv_{tag}_cfi"], N[f"inv_{tag}_rmsea"] = c, dfm, cfi, rmsea
    print(f"{tag:7s}: chi2({dfm}) = {c:.1f}, CFI = {cfi:.3f}, RMSEA = {rmsea:.3f}")
N["inv_dcfi"] = inv["metric"][2] - inv["conf"][2]
N["inv_drmsea"] = inv["metric"][3] - inv["conf"][3]
N["inv_dchi"], N["inv_ddf"] = inv["metric"][0] - inv["conf"][0], inv["metric"][1] - inv["conf"][1]
N["inv_dp"] = stats.chi2.sf(N["inv_dchi"], N["inv_ddf"])
print(f"Change: dCFI = {N['inv_dcfi']:.3f}, dRMSEA = {N['inv_drmsea']:.3f}, "
      f"dchi2({N['inv_ddf']}) = {N['inv_dchi']:.1f}, p = {N['inv_dp']:.3g}  (criteria: dCFI >= -.010, dRMSEA <= .015)")
pd.DataFrame(inv, index=["chi2", "df", "CFI", "RMSEA"]).T.round(3).to_csv(f"{OUT}/table_invariance.csv")

# %% CELL 14 — Replication in the first wave (2023–2024)
# The first wave of the same survey (Ravšelj et al., 2024 deposit, doi:10.17632/ymg9nsn6kn)
# asked identical Q18 and Q22 items of a different sample of students between
# October 2023 and February 2024. Everything below is fixed from the second-wave
# analysis and simply re-applied: same item classification, same specification
# curve, same income groups. The most extreme second-wave split is also re-applied,
# as an out-of-sample test of what item selection would have produced.
W1_PATH = (glob.glob("/kaggle/input/**/*wave1*.xlsx", recursive=True) or glob.glob("data/*wave1*.xlsx")
           or glob.glob("../data/*wave1*.xlsx") or glob.glob("*wave1*.xlsx")
           or glob.glob("/mnt/user-data/uploads/*wave1*.xlsx"))[0]
w1 = pd.read_excel(W1_PATH)
w1 = w1[w1.Q13 == 1].copy()                          # ChatGPT users (wave 1 asks Q13 as yes/no)
# Countries that appear only in wave 1, classified with the same July 2024 list
W1_EXTRA = {"Thailand": "UMIC", "Costa Rica": "UMIC", "Botswana": "UMIC", "Jamaica": "UMIC",
            "Azerbaijan": "UMIC", "Malta": "HIC", "Norway": "HIC", "Denmark": "HIC", "Sweden": "HIC",
            "Bahamas": "HIC", "Rwanda": "LIC", "Ethiopia": "LIC", "Malawi": "LIC", "Chad": "LIC",
            "Kenya": "LMIC", "Uzbekistan": "LMIC", "Bolivia": "LMIC", "Cote d’Ivoire": "LMIC"}
inc1 = {**inc, **W1_EXTRA}
w1["GROUP"] = np.where(w1.Q4 == FOCUS, FOCUS, "Global")
w1["INCOME"] = w1.Q4.map(inc1)
w1["BLOC"] = np.select([w1.Q4 == FOCUS, w1.INCOME == "LMIC", w1.INCOME == "UMIC", w1.INCOME == "HIC"],
                       [FOCUS, "Other LMIC", "UMIC", "HIC"], default="Other")
w1["USAGE_TILT"] = w1[PRODUCTION].mean(axis=1) - w1[SUPPORT].mean(axis=1)
w1["CONCERN_TILT"] = w1[RELATIONAL].mean(axis=1) - w1[EPISTEMIC].mean(axis=1)
LIK1 = [c for c in LIKERT if c in w1.columns]
w1["ARS"] = w1[LIK1].mean(axis=1)
N.update(w1_n_users=len(w1), w1_n_bd=int((w1.GROUP == FOCUS).sum()), w1_n_global=int((w1.GROUP == "Global").sum()),
         w1_n_countries=int(w1.Q4[w1.Q4 != "Other:"].nunique()))
print(f"Wave 1 users: {len(w1):,}; Bangladesh {N['w1_n_bd']}; elsewhere {N['w1_n_global']:,}")

A1, B1 = w1[w1.GROUP == FOCUS], w1[w1.GROUP == "Global"]
for v, tag in [("ARS", "ars"), ("USAGE_TILT", "ut"), ("CONCERN_TILT", "ct")]:
    r = welch(A1[v], B1[v], v)
    N[f"w1_{tag}_bd"], N[f"w1_{tag}_gl"], N[f"w1_{tag}_d"], N[f"w1_{tag}_lo"], N[f"w1_{tag}_hi"] = r["m1"], r["m2"], r["d"], r["lo"], r["hi"]
    print(f"{v:13s}: Bangladesh {r['m1']:+.3f} vs {r['m2']:+.3f}, d = {r['d']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
tb1 = w1[best[0]].mean(axis=1) - w1[best[1]].mean(axis=1)
r = welch(tb1[w1.GROUP == FOCUS], tb1[w1.GROUP == "Global"])
N["w1_best_d"], N["w1_best_lo"], N["w1_best_hi"] = r["d"], r["lo"], r["hi"]
print(f"Wave-2 'best' split applied to wave 1: d = {r['d']:.2f} (wave 2: {best_d:.2f})")

spec1 = []
for combo in itertools.product(["P", "S", "X"], repeat=len(ARGUABLE)):
    P = FIXED_P + [c for c, k in zip(ARGUABLE, combo) if k == "P"]
    S = FIXED_S + [c for c, k in zip(ARGUABLE, combo) if k == "S"]
    t = w1[P].mean(axis=1) - w1[S].mean(axis=1)
    r = welch(t[w1.GROUP == FOCUS], t[w1.GROUP == "Global"])
    spec1.append(dict(d=r["d"], lo=r["lo"], bd_mean=t[w1.GROUP == FOCUS].mean()))
spec1 = pd.DataFrame(spec1)
N.update(w1_spec_min=spec1.d.min(), w1_spec_max=spec1.d.max(), w1_spec_med=spec1.d.median(),
         w1_spec_pos=int((spec1.lo > 0).sum()), w1_spec_bdneg=int((spec1.bd_mean < 0).sum()))
print(f"Wave-1 specification curve: d {spec1.d.min():.2f} to {spec1.d.max():.2f}, median {spec1.d.median():.2f}; "
      f"CI > 0 in {N['w1_spec_pos']}; Bangladesh mean < 0 in {N['w1_spec_bdneg']} of {len(spec1)}")

for v, tag in [("USAGE_TILT", "ut"), ("CONCERN_TILT", "ct")]:
    for a, b, k in [(FOCUS, "Other LMIC", "bd_lmic"), ("Other LMIC", "HIC", "lmic_hic")]:
        r = welch(w1[w1.BLOC == a][v], w1[w1.BLOC == b][v])
        N[f"w1_{tag}_{k}_d"], N[f"w1_{tag}_{k}_lo"], N[f"w1_{tag}_{k}_hi"] = r["d"], r["lo"], r["hi"]
        print(f"{v}: {a} vs {b}: d = {r['d']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
    vc1 = w1.Q4.value_counts(); k30 = vc1[(vc1 >= 30) & (vc1.index != "Other:")].index
    cm1 = w1[w1.Q4.isin(k30)].groupby("Q4")[v].mean(); oth = cm1.drop(FOCUS)
    N[f"w1_{tag}_cpct"], N[f"w1_{tag}_cn_above"] = (oth < cm1[FOCUS]).mean() * 100, int((oth > cm1[FOCUS]).sum())
    N["w1_k30"] = len(oth)
    print(f"  Bangladesh above {N[f'w1_{tag}_cpct']:.1f}% of {len(oth)} countries")
cm1 = w1[w1.Q4.isin(k30) & (w1.Q4 != FOCUS)].groupby("Q4")["CONCERN_TILT"].mean().to_frame()
cm1["inc"] = [{"LMIC": 1, "UMIC": 2, "HIC": 3}.get(inc1.get(c)) for c in cm1.index]
cm1 = cm1.dropna()
rho, p = stats.spearmanr(cm1.inc, cm1.CONCERN_TILT)
N["w1_ct_inc_rho"], N["w1_ct_inc_p"], N["w1_k_inc"] = rho, p, len(cm1)
print(f"Wave 1, country level ({len(cm1)} countries): concern tilt vs income, rho = {rho:.2f}, p = {p:.3g}")

# Where did the Bangladeshi respondents study? (both waves)
pat = r"hajee|hstu|danesh|patuakhali|pstu"
for nm, d_, tag in [("wave 2", df, "w2"), ("wave 1", w1, "w1")]:
    q5 = d_[d_.GROUP == FOCUS].Q5.astype(str).str.lower()
    N[f"{tag}_two_inst"] = int(q5.str.contains(pat).sum())
    print(f"{nm}: {N[f'{tag}_two_inst']} of {len(q5)} Bangladeshi users named HSTU or PSTU")

# %% CELL 15 — Independence of the profiles; breadth and intensity
for g_, tag in [(FOCUS, "bd"), ("Global", "gl")]:
    x = df[df.GROUP == g_][["USAGE_TILT", "CONCERN_TILT"]].dropna()
    r, p = stats.pearsonr(x.USAGE_TILT, x.CONCERN_TILT)
    lo, hi = np.tanh(np.arctanh(r) + np.array([-1, 1]) * 1.96 / np.sqrt(len(x) - 3))
    N.update({f"ind_r_{tag}": r, f"ind_lo_{tag}": lo, f"ind_hi_{tag}": hi, f"ind_p_{tag}": p, f"ind_n_{tag}": len(x)})
    print(f"usage x concern, {g_}: r = {r:+.3f} [{lo:+.3f}, {hi:+.3f}], n = {len(x):,}")
for col, tag in [("BREADTH", "br"), ("INTENSITY", "int"), ("Q15", "ext")]:
    r = welch(A[col], B[col])
    N.update({f"{tag}_bd": r["m1"], f"{tag}_gl": r["m2"], f"{tag}_d": r["d"], f"{tag}_lo": r["lo"],
              f"{tag}_hi": r["hi"], f"{tag}_p": r["p"]})
    print(f"{col}: {r['m1']:.2f} vs {r['m2']:.2f}, d = {r['d']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]")

# %% CELL 16 — The two findings that response style produced
# (a) Benefit-concern relationship
BEN = [f"Q26{c}" for c in "abcdefghij"]
df["BEN"], df["CON"] = df[BEN].mean(axis=1), df[Q22].mean(axis=1)
def fisher(r1, n1, r2, n2):
    z = (np.arctanh(r1) - np.arctanh(r2)) / np.sqrt(1 / (n1 - 3) + 1 / (n2 - 3))
    return z, 2 * stats.norm.sf(abs(z))
for tag, (x, y) in {"raw": ("BEN", "CON"), "cen": ("BEN_c", "CON_c")}.items():
    df["BEN_c"], df["CON_c"] = df.BEN - df.ARS, df.CON - df.ARS
    rr = {}
    for g_ in [FOCUS, "Global"]:
        s = df[df.GROUP == g_][[x, y]].dropna()
        rr[g_] = (stats.pearsonr(s[x], s[y])[0], len(s))
    z, p = fisher(rr[FOCUS][0], rr[FOCUS][1], rr["Global"][0], rr["Global"][1])
    N.update({f"bc_{tag}_bd": rr[FOCUS][0], f"bc_{tag}_gl": rr["Global"][0], f"bc_{tag}_z": z, f"bc_{tag}_p": p})
    print(f"benefit x concern ({tag}): {FOCUS} r = {rr[FOCUS][0]:+.3f}, Global r = {rr['Global'][0]:+.3f}, z = {z:.2f}, p = {p:.4f}")

# (b) Socio-economic gradient within Bangladesh
f = df[df.GROUP == FOCUS].copy()
r, p = stats.spearmanr(*f[["Q39", "ARS"]].dropna().values.T)
N["ses_ars_rho"], N["ses_ars_p"] = r, p
print(f"\neconomic status x acquiescence in {FOCUS}: rho = {r:+.3f}, p = {p:.4f}")
grad = []
for nm, cols in [("benefit", BEN), ("higher-order thinking", ["Q29c", "Q29d", "Q29e"]),
                 ("satisfaction", [f"Q24{c}" for c in "abcdefg"])]:
    f["y"] = f[cols].mean(axis=1)
    s = f[["Q39", "y", "ARS"]].dropna()
    r1, p1 = stats.spearmanr(s.Q39, s.y); r2, p2 = stats.spearmanr(s.Q39, s.y - s.ARS)
    grad.append((nm, r1, p1, r2, p2))
    print(f"  {nm:22s} raw rho = {r1:+.3f} (p = {p1:.3f}) | corrected rho = {r2:+.3f} (p = {p2:.3f})")
N["ses_raw_rho"], N["ses_raw_p"], N["ses_cen_rho"], N["ses_cen_p"] = grad[0][1:]

# %% CELL 17 — Outcome associations
OUTC = {"Higher-order thinking": ["Q29c", "Q29d", "Q29e"], "Analytical skills (all)": [f"Q29{c}" for c in "abcdefghi"],
        "Information literacy": ["Q28h"], "Academic writing proficiency": ["Q28a"],
        "Learning enhancement": BEN, "Study efficiency": ["Q26e"], "Motivation to study": ["Q26f"],
        "Grades": ["Q27b"]}
rows = []
for lab, cols in OUTC.items():
    y = df[cols].mean(axis=1) - df.ARS
    z = pd.concat([df.USAGE_TILT, y], axis=1).dropna(); z.columns = ["x", "y"]
    r, p = stats.pearsonr(z.x, z.y)
    lo, hi = np.tanh(np.arctanh(r) + np.array([-1, 1]) * 1.96 / np.sqrt(len(z) - 3))
    rows.append(dict(outcome=lab, r=r, lo=lo, hi=hi, p=p, n=len(z), r2=100 * r ** 2))
out = pd.DataFrame(rows)
print(out.round({"r": 3, "p": 4, "r2": 2}).to_string(index=False))
out.to_csv(f"{OUT}/table_outcomes.csv", index=False)
N.update(out_rmin=out.r.min(), out_rmax=out.r.max(), out_r2max=out.r2.max(), out_nmin=int(out.n.min()))
# Ecological contrast: country means inflate the association
cm = df[df.Q4.isin(keep)].groupby("Q4").apply(
    lambda s: pd.Series({"x": s.USAGE_TILT.mean(), "y": (s[["Q29c", "Q29d", "Q29e"]].mean(axis=1) - s.ARS).mean()}))
r_eco = stats.pearsonr(cm.x, cm.y)
N["eco_r"], N["eco_p"] = r_eco
N["ind_hot_r"] = out.loc[out.outcome == "Higher-order thinking", "r"].iloc[0]
print(f"\nCountry-level r = {r_eco[0]:.3f} (p = {r_eco[1]:.3f}) vs individual r = {N['ind_hot_r']:.3f}")
print("Country means are reported only as a check. Never use them as evidence about students.")

# %% CELL 18 — Predictors of the usage tilt within Bangladesh
f = df[(df.GROUP == FOCUS) & df.Q2.isin([1, 2])].copy()
f["LEVEL"] = np.where(f.Q8 == 1, "UG", "PG")
f["MODE"] = np.where(f.Q11 == 1, "Traditional", "Online/blended")
f["FIELD"] = f.Q10.map({1: "Arts", 2: "Social", 3: "Applied", 4: "NatLife"})
f["POLICY"] = f.Q20.map({1: "Yes", 2: "No", 3: "DK"})
m = smf.ols("USAGE_TILT ~ C(FIELD) + C(LEVEL) + C(Q2) + Q3 + C(MODE) + C(POLICY) + Q39 + Q15", data=f).fit()
pr = pd.DataFrame({"b": m.params, "se": m.bse, "p": m.pvalues}).drop("Intercept")
print(f"n = {int(m.nobs)}, R2 = {m.rsquared:.3f}, adj R2 = {m.rsquared_adj:.3f}, F p = {m.f_pvalue:.4f}")
print(pr.round(3).to_string())
pr["p_holm"] = multipletests(pr.p, method="holm")[1]
N.update(pred_n=int(m.nobs), pred_r2=m.rsquared, pred_adjr2=m.rsquared_adj, pred_p=m.f_pvalue,
         pred_nsig_holm=int((pr.p_holm < .05).sum()))
print(f"Predictors significant after Holm correction: {N['pred_nsig_holm']}")

# %% CELL 19 — Sample description
MAPS = {"Q2": {1: "Male", 2: "Female"}, "Q8": {1: "Undergraduate", 2: "Postgraduate", 3: "Postgraduate"},
        "Q10": {1: "Arts and humanities", 2: "Social sciences", 3: "Applied sciences", 4: "Natural and life sciences"},
        "Q11": {1: "Traditional", 2: "Online", 3: "Blended"},
        "Q36": {1: "Urban", 2: "Suburban", 3: "Rural"},
        "Q20": {1: "Yes", 2: "No", 3: "Do not know"}}
rows = []
for g_ in [FOCUS, "Global"]:
    gg = df[df.GROUP == g_]
    r = {"group": g_, "n": len(gg), "age_m": gg.Q3.mean(), "age_sd": gg.Q3.std()}
    for col, mp in MAPS.items():
        pct = (gg[col].map(mp).value_counts(normalize=True) * 100)
        for k in dict.fromkeys(mp.values()):
            r[f"{col}:{k}"] = pct.get(k, 0)
    rows.append(r)
tab1 = pd.DataFrame(rows).set_index("group").T
print(tab1.round(1).to_string())
tab1.to_csv(f"{OUT}/table1_sample.csv")
for g_, tag in [(FOCUS, "bd"), ("Global", "gl")]:
    for col, mp in MAPS.items():
        for k in dict.fromkeys(mp.values()):
            N[f"s_{tag}_{col}_{k}"] = tab1.loc[f"{col}:{k}", g_]
    N[f"s_{tag}_age_m"], N[f"s_{tag}_age_sd"] = tab1.loc["age_m", g_], tab1.loc["age_sd", g_]
N["bd_english"] = int((A.source == "EN").sum())
N["bd_free"] = int((A.Q14 == 1).sum()); N["bd_q14n"] = int(A.Q14.notna().sum())
gb = [x.BREADTH.dropna() for _, x in A.groupby("Q20")]
F, p = stats.f_oneway(*gb)
N["pol_F"], N["pol_p"] = F, p
pm = A.groupby("Q20").BREADTH.mean()
N["pol_br_yes"], N["pol_br_no"], N["pol_br_dk"] = pm[1], pm[2], pm[3]
print(f"\nEnglish version: {N['bd_english']} of {len(A)}; free tier only: {N['bd_free']} of {N['bd_q14n']}")
print(f"Breadth by policy awareness: yes {pm[1]:.2f}, no {pm[2]:.2f}, don't know {pm[3]:.2f}; F = {F:.2f}, p = {p:.4f}")

# %% CELL 20 — Figure: item profiles
C_POS, C_NEG = "#9c3d3d", "#3d6a9c"
fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.2))
for ax, t, title in [(axes[0], t18, "(a) Tasks"), (axes[1], t22, "(b) Concerns")]:
    tt = t.sort_values("d"); y = np.arange(len(tt))
    ax.barh(y, tt.d, color=[C_POS if v > 0 else C_NEG for v in tt.d], height=.66)
    ax.errorbar(tt.d, y, xerr=[tt.d - tt.lo, tt.hi - tt.d], fmt="none", ecolor="#333", elinewidth=.7, capsize=1.6)
    for yi, (dv, ph) in enumerate(zip(tt.d, tt.p_holm)):
        if ph < .05:
            ax.text(tt.hi.iloc[yi] + .02 if dv > 0 else tt.lo.iloc[yi] - .02, yi, "*",
                    ha="left" if dv > 0 else "right", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(tt.measure, fontsize=7)
    ax.set_xlim(-0.62, 0.50)
    ax.axvline(0, color="black", lw=.8)
    ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left")
    ax.set_xlabel("Cohen's $d$ (positive = more emphasis in Bangladesh)", fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", ls=":", lw=.5, color="#bbb"); ax.set_axisbelow(True)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_items.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_items.png", dpi=300, bbox_inches="tight")
plt.show()

# %% CELL 21 — Figure: what item choice can do, and what it cannot
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1, 1.25]})
ax = axes[0]
ax.hist(ds, bins=80, color="#b9c2cc", edgecolor="none")
ax.axvspan(N["spec_min"], N["spec_max"], color=C_POS, alpha=.18, lw=0)
ax.axvline(best_d, color="black", lw=1.0, ls="--")
yl = ax.get_ylim()[1]
ax.text((N["spec_min"] + N["spec_max"]) / 2, yl * .97, "243 reasonable\nspecifications",
        color=C_POS, fontsize=6.3, ha="center", va="top")
ax.text(best_d - .02, yl * .55, f"Best-looking\nsplit\n$d$ = {best_d:.2f}", fontsize=6.3, ha="right", va="top")
ax.set_xlabel("Cohen's $d$, Bangladesh vs all others", fontsize=7)
ax.set_ylabel("Number of 3-v-3 item splits", fontsize=7)
ax.set_title(f"(a) All {len(ds):,} ways to split 12 tasks 3 v 3", fontsize=8, fontweight="bold", loc="left")
ax = axes[1]
x = np.arange(len(spec))
ax.fill_between(x, spec.lo, spec.hi, color=C_POS, alpha=.18, lw=0)
ax.plot(x, spec.d, color=C_POS, lw=1.2)
ax.scatter([prim_row], [spec.loc[prim_row, "d"]], s=18, c="black", zorder=5)
ax.annotate("Wording-based\nprimary index", (prim_row, spec.loc[prim_row, "d"]), xytext=(-62, 4),
            textcoords="offset points", fontsize=6.3, arrowprops=dict(arrowstyle="-", lw=.5))
ax.axhline(0, color="black", lw=.7)
ax.set_xlabel("Specification, ordered by effect size", fontsize=7)
ax.set_ylabel("Cohen's $d$ with 95% CI", fontsize=7)
ax.set_title("(b) Specification curve", fontsize=8, fontweight="bold", loc="left")
for a in axes:
    a.tick_params(labelsize=7)
    for sp in ["top", "right"]: a.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_selection.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_selection.png", dpi=300, bbox_inches="tight")
plt.show()

# %% CELL 22 — Figure: country means by income group
COL = {"HIC": "#a7b1ba", "UMIC": "#6f8fae", "LMIC": "#d39a4a", "LIC": "#7a5a2e"}
fig, ax = plt.subplots(figsize=(3.5, 3.0))
oth = ct.drop(FOCUS)
for grp, lab in [("HIC", "High income"), ("UMIC", "Upper-middle income"), ("LMIC", "Lower-middle income")]:
    s = oth[oth.income == grp]
    ax.scatter(s.USAGE_TILT, s.CONCERN_TILT, s=16, c=COL[grp], ec="white", lw=.4, label=lab, zorder=3)
ax.scatter(ct.loc[FOCUS, "USAGE_TILT"], ct.loc[FOCUS, "CONCERN_TILT"], s=60, c=C_POS, ec="black", lw=.7,
           marker="D", label=FOCUS, zorder=5)
for c_ in [FOCUS, "Colombia", "India", "Egypt", "China"]:
    if c_ in ct.index:
        ax.annotate(c_, (ct.loc[c_, "USAGE_TILT"], ct.loc[c_, "CONCERN_TILT"]), xytext=(4, 3),
                    textcoords="offset points", fontsize=6, color="#222")
ax.axhline(0, color="black", lw=.6); ax.axvline(0, color="black", lw=.6)
ax.set_xlabel("Usage tilt (production $-$ support)", fontsize=7)
ax.set_ylabel("Concern tilt (relational $-$ epistemic)", fontsize=7)
ax.tick_params(labelsize=7)
ax.legend(fontsize=6, loc="lower left", frameon=False, handletextpad=.2)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_countries.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_countries.png", dpi=300, bbox_inches="tight")
plt.show()

# %% CELL 23 — Figure: response style in the two groups
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9))
for ax, col, lab, ttl in [(axes[0], "ARS", "Mean of all items", "(a) Acquiescence"),
                          (axes[1], "ERS", "Share of endpoint answers", "(b) Extremity")]:
    bins = np.linspace(df[col].quantile(.005), df[col].quantile(.995), 36)
    for g_, c_, z_ in [("Global", "#9aa5ad", 1), (FOCUS, C_POS, 2)]:
        v = df.loc[df.GROUP == g_, col].dropna()
        ax.hist(v, bins=bins, density=True, color=c_, alpha=.55 if g_ == FOCUS else .7, zorder=z_,
                label="Bangladesh" if g_ == FOCUS else "Elsewhere")
        ax.axvline(v.mean(), color=c_, lw=1.1, ls="--", zorder=3)
    ax.set_title(ttl, fontsize=7.5, fontweight="bold", loc="left")
    ax.set_xlabel(lab, fontsize=6.5); ax.set_yticks([]); ax.tick_params(labelsize=6)
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
axes[0].legend(fontsize=5.8, frameon=False, loc="upper left")
plt.tight_layout(w_pad=.6)
plt.savefig(f"{OUT}/fig_response_style.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_response_style.png", dpi=300, bbox_inches="tight")
plt.show()

# %% CELL 24 — Figure: the two tilts by income group
order = [("HIC", "High\nincome"), ("UMIC", "Upper-\nmiddle"), ("Other LMIC", "Lower-\nmiddle"), (FOCUS, "Bangla-\ndesh")]
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95), sharey=False)
for ax, col, ttl in [(axes[0], "USAGE_TILT", "(a) Usage tilt"), (axes[1], "CONCERN_TILT", "(b) Concern tilt")]:
    for i, (b_, lab) in enumerate(order):
        v = df.loc[df.BLOC == b_, col].dropna()
        m, se = v.mean(), v.std() / np.sqrt(len(v))
        c_ = C_POS if b_ == FOCUS else ("#d39a4a" if b_ == "Other LMIC" else "#6f8fae" if b_ == "UMIC" else "#a7b1ba")
        ax.errorbar(i, m, yerr=1.96 * se, fmt="o", color=c_, ms=4, capsize=2, lw=1)
    ax.axhline(0, color="black", lw=.6)
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l in order], fontsize=5.8)
    ax.set_title(ttl, fontsize=7.5, fontweight="bold", loc="left")
    ax.tick_params(axis="y", labelsize=6); ax.set_xlim(-.5, 3.5)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Mean with 95% CI", fontsize=6.5)
plt.tight_layout(w_pad=.8)
plt.savefig(f"{OUT}/fig_income.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_income.png", dpi=300, bbox_inches="tight")
plt.show()

# %% CELL 25 — Figure: usage tilt and perceived learning gains
o = out.sort_values("r")
fig, ax = plt.subplots(figsize=(3.5, 2.1))
ax.axvspan(-.1, .1, color="#e8ecef", lw=0, zorder=0)
y = np.arange(len(o))
ax.errorbar(o.r, y, xerr=[o.r - o.lo, o.hi - o.r], fmt="o", color="#3d6a9c", ms=3.5, capsize=1.6, lw=.9, zorder=3)
ax.axvline(0, color="black", lw=.7)
ax.set_yticks(y); ax.set_yticklabels(o.outcome, fontsize=6.3)
ax.set_xlim(-.3, .3); ax.tick_params(axis="x", labelsize=6.3)
ax.set_xlabel("Correlation with usage tilt ($r$, 95% CI)", fontsize=6.5)
ax.text(0, len(o) - .3, "$r^2$ < 1%", ha="center", fontsize=6, color="#555")
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUT}/fig_outcomes.pdf", bbox_inches="tight"); plt.savefig(f"{OUT}/fig_outcomes.png", dpi=300, bbox_inches="tight")
plt.show()

# %% CELL 26 — Summary and numbers.tex (the manuscript reads this file)
def dec(v, k=2):                      # signed decimal with a typographic minus
    s_ = f"{abs(v):.{k}f}"
    return ("$-$" if v < 0 and float(s_) != 0 else "") + s_
def nolead(v, k=2):                   # correlations, alphas: no leading zero
    s_ = f"{abs(v):.{k}f}".lstrip("0")
    return ("$-$" if v < 0 and float(s_) != 0 else "") + s_
def pv(v):
    return "$<$.001" if v < .001 else "= " + f"{v:.3f}".lstrip("0")
def num(v):
    return f"{int(round(v)):,}".replace(",", "{,}")

M = {}
M["NRaw"], M["NUsers"], M["NBD"], M["NGlobal"] = num(N["n_raw"]), num(N["n_users"]), num(N["n_bd"]), num(N["n_global"])
M["NCountries"], M["NLMIC"], M["NLMICCountries"] = num(N["n_countries"]), num(N["n_lmic_other"]), num(N["n_lmic_countries"])
M["NUMIC"], M["NHIC"], M["NLikert"], M["NBDAll"] = num(N["n_umic"]), num(N["n_hic"]), num(N["n_likert"]), num(N["n_bd_all"])
M["NNonUsers"], M["NLIC"], M["NNoCountry"] = num(N["n_nonusers"]), num(N["n_lic"]), num(N["n_nocountry"])
for tag, mac in [("ars", "Ars"), ("ers", "Ers")]:
    M[f"{mac}BD"], M[f"{mac}GL"] = f"{N[tag+'_bd']:.2f}" if tag == "ars" else f"{N[tag+'_bd']:.3f}", \
                                   f"{N[tag+'_gl']:.2f}" if tag == "ars" else f"{N[tag+'_gl']:.3f}"
    M[f"{mac}D"], M[f"{mac}CI"] = dec(N[tag+"_d"]), f"[{dec(N[tag+'_lo'])}, {dec(N[tag+'_hi'])}]"
for tag, mac in [("prod", "Prod"), ("supp", "Supp"), ("rel", "Rel"), ("epi", "Epi")]:
    M[f"Alpha{mac}BD"], M[f"Alpha{mac}GL"] = nolead(N[f"alpha_{tag}_bd"]), nolead(N[f"alpha_{tag}_gl"])
M["KmoBD"], M["KmoGL"] = nolead(N["kmo_bd"], 3), nolead(N["kmo_gl"], 3)
M["EfaNBD"], M["EfaNGL"] = num(N["efa_n_bd"]), num(N["efa_n_gl"])
M["PhiOne"], M["PhiTwo"] = nolead(N["phi1"], 3), nolead(N["phi2"], 3)
for tag, mac in [("ut", "Ut"), ("ct", "Ct"), ("prod", "Prod"), ("supp", "Supp"), ("rel", "Rel"), ("epi", "Epi")]:
    M[f"{mac}BD"], M[f"{mac}GL"] = dec(N[tag+"_bd"]), dec(N[tag+"_gl"])
    M[f"{mac}BDsd"], M[f"{mac}GLsd"] = f"{N[tag+'_bdsd']:.2f}", f"{N[tag+'_glsd']:.2f}"
    M[f"{mac}BDn"], M[f"{mac}GLn"] = num(N[tag+"_bdn"]), num(N[tag+"_gln"])
    M[f"{mac}T"], M[f"{mac}P"] = dec(N[tag+"_t"]), pv(N[tag+"_p"])
    M[f"{mac}D"], M[f"{mac}CI"] = dec(N[tag+"_d"]), f"[{dec(N[tag+'_lo'])}, {dec(N[tag+'_hi'])}]"
for it in Q18 + Q22:
    M["Item" + it.replace("Q18", "T").replace("Q22", "C")] = dec(N[f"item_{it}_d"])
M["NSigTasks"], M["NSigConcerns"] = str(N["n_sig_tasks"]), str(N["n_sig_concerns"])
M["NSplits"], M["SplitsMax"], M["SplitsMed"] = num(N["n_splits"]), dec(N["splits_max"]), dec(N["splits_median"])
M["BestD"], M["BestPct"] = dec(N["best_d"]), f"{N['best_pct']:.2f}"
M["NSpecs"], M["SpecMin"], M["SpecMax"], M["SpecMed"] = str(N["n_specs"]), dec(N["spec_min"]), dec(N["spec_max"]), dec(N["spec_med"])
M["SpecAllPos"], M["SpecBDNeg"] = str(N["spec_all_pos"]), str(N["spec_bdneg"])
M["SpecLmicMin"], M["SpecLmicMax"], M["SpecLmicPos"] = dec(N["spec_lmic_min"]), dec(N["spec_lmic_max"]), str(N["spec_lmic_pos"])
M["SpecRankMin"], M["SpecRankMax"] = str(N["spec_rank_min"]), str(N["spec_rank_max"])
M["SpecRankOne"], M["SpecRankTopThree"] = str(N["spec_rank1"]), str(N["spec_rank_top3"])
M["SpecPrimaryPct"] = f"{N['spec_primary_pct']:.0f}"
M["LooMin"], M["LooMax"] = dec(N["loo_min"]), dec(N["loo_max"])
M["CspecPrimary"], M["CspecFactor"], M["CspecNarrow"] = dec(N["cspec_primary"]), dec(N["cspec_factor"]), dec(N["cspec_narrow"])
for v, mac in [("ut", "Ut"), ("ct", "Ct")]:
    for tag, m2 in [("bd_lmic", "BDLmic"), ("bd_hic", "BDHic"), ("lmic_umic", "LmicUmic"),
                    ("lmic_hic", "LmicHic"), ("umic_hic", "UmicHic")]:
        M[f"{mac}{m2}D"] = dec(N[f"{v}_{tag}_d"])
        M[f"{mac}{m2}CI"] = f"[{dec(N[f'{v}_{tag}_lo'])}, {dec(N[f'{v}_{tag}_hi'])}]"
    for tag, m2 in [("lmic", "Lmic"), ("umic", "Umic"), ("hic", "Hic")]:
        M[f"{mac}Mean{m2}"] = dec(N[f"{v}_mean_{tag}"])
M["KCountries"], M["RankUt"], M["RankCt"] = str(N["k_countries"]), str(N["rank_ut"]), str(N["rank_ct"])
M["NUtPositive"] = str(N["n_ut_positive"])
M["NAdj"] = num(N["n_adj"])
for v, mac in [("ut", "Ut"), ("ct", "Ct")]:
    M[f"{mac}UnadjD"], M[f"{mac}AdjD"] = dec(N[f"{v}_unadj_d"]), dec(N[f"{v}_adj_d"])
for tag, mac in [("bd", "BD"), ("gl", "GL")]:
    M[f"IndR{mac}"] = nolead(N[f"ind_r_{tag}"]); M[f"IndN{mac}"] = num(N[f"ind_n_{tag}"])
    M[f"IndCI{mac}"] = f"[{nolead(N[f'ind_lo_{tag}'])}, {nolead(N[f'ind_hi_{tag}'])}]"
M["IndPBD"] = pv(N["ind_p_bd"])
for tag, mac in [("br", "Br"), ("int", "Int"), ("ext", "Ext")]:
    M[f"{mac}BD"], M[f"{mac}GL"] = f"{N[tag+'_bd']:.2f}", f"{N[tag+'_gl']:.2f}"
    M[f"{mac}D"], M[f"{mac}CI"] = dec(N[tag+"_d"]), f"[{dec(N[tag+'_lo'])}, {dec(N[tag+'_hi'])}]"
M["ExtP"] = pv(N["ext_p"])
for tag, mac in [("raw", "Raw"), ("cen", "Cen")]:
    M[f"BC{mac}BD"], M[f"BC{mac}GL"] = nolead(N[f"bc_{tag}_bd"]), nolead(N[f"bc_{tag}_gl"])
    M[f"BC{mac}Z"], M[f"BC{mac}P"] = f"{N[f'bc_{tag}_z']:.2f}", pv(N[f"bc_{tag}_p"])
M["SesArsRho"], M["SesArsP"] = nolead(N["ses_ars_rho"]), pv(N["ses_ars_p"])
M["SesRawRho"], M["SesRawP"] = nolead(N["ses_raw_rho"]), pv(N["ses_raw_p"])
M["SesCenRho"], M["SesCenP"] = nolead(N["ses_cen_rho"]), pv(N["ses_cen_p"])
M["OutRMin"], M["OutRMax"], M["OutRTwoMax"], M["OutNMin"] = nolead(N["out_rmin"]), nolead(N["out_rmax"]), f"{N['out_r2max']:.2f}", num(N["out_nmin"])
M["EcoR"], M["IndHotR"] = nolead(N["eco_r"]), nolead(N["ind_hot_r"])
M["PredN"], M["PredRTwo"], M["PredAdjRTwo"], M["PredP"] = num(N["pred_n"]), nolead(N["pred_r2"]), nolead(N["pred_adjr2"]), pv(N["pred_p"])
M["PredNSig"] = str(N["pred_nsig_holm"])
for tag, mac in [("bd", "BD"), ("gl", "GL")]:
    M[f"Age{mac}"], M[f"AgeSD{mac}"] = f"{N[f's_{tag}_age_m']:.1f}", f"{N[f's_{tag}_age_sd']:.1f}"
    for col, mp in MAPS.items():
        for k in dict.fromkeys(mp.values()):
            colname = {"Q2": "Gender", "Q8": "Level", "Q10": "Field", "Q11": "Mode", "Q36": "Area", "Q20": "Policy"}[col]
            nm = "S" + mac + colname + "".join(w.capitalize() for w in k.split())
            M[nm] = f"{N[f's_{tag}_{col}_{k}']:.1f}"
M["BDEnglish"], M["BDFree"], M["BDQFourteenN"] = num(N["bd_english"]), num(N["bd_free"]), num(N["bd_q14n"])
M["PolF"], M["PolP"] = f"{N['pol_F']:.2f}", pv(N["pol_p"])
M["PolBrYes"], M["PolBrNo"], M["PolBrDK"] = f"{N['pol_br_yes']:.2f}", f"{N['pol_br_no']:.2f}", f"{N['pol_br_dk']:.2f}"

M["KCountriesThirty"], M["KIncCountries"] = str(N["k_countries30"]), str(N["k_inc_countries"])
for tag, mac in [("ut", "Ut"), ("ct", "Ct")]:
    M[f"{mac}ICC"] = nolead(N[f"{tag}_icc"])
    M[f"{mac}MlD"], M[f"{mac}MlCI"], M[f"{mac}MlP"] = dec(N[f"{tag}_ml_d"]), f"[{dec(N[f'{tag}_ml_lo'])}, {dec(N[f'{tag}_ml_hi'])}]", pv(N[f"{tag}_ml_p"])
    M[f"{mac}Cpct"], M[f"{mac}CnAbove"] = f"{N[f'{tag}_cpct']:.0f}", str(N[f"{tag}_cn_above"])
    M[f"{mac}IncRho"], M[f"{mac}IncP"] = nolead(N[f"{tag}_inc_rho"]), pv(N[f"{tag}_inc_p"])
M["CtLmicHicMlD"], M["CtLmicHicMlCI"], M["CtLmicHicMlP"] = dec(N["ct_lmic_hic_ml_d"]), f"[{dec(N['ct_lmic_hic_ml_lo'])}, {dec(N['ct_lmic_hic_ml_hi'])}]", pv(N["ct_lmic_hic_ml_p"])
M["CfaNBD"], M["CfaNGL"] = num(N["cfa_n_bd"]), num(N["cfa_n_gl"])
for tag, mac in [("conf", "Conf"), ("metric", "Metric")]:
    M[f"Inv{mac}Chi"], M[f"Inv{mac}Df"] = f"{N[f'inv_{tag}_chi']:.1f}", str(int(N[f"inv_{tag}_df"]))
    M[f"Inv{mac}Cfi"], M[f"Inv{mac}Rmsea"] = nolead(N[f"inv_{tag}_cfi"], 3), nolead(N[f"inv_{tag}_rmsea"], 3)
M["InvDCfi"], M["InvDRmsea"] = nolead(N["inv_dcfi"], 3), nolead(N["inv_drmsea"], 3)
M["InvDChi"], M["InvDDf"], M["InvDP"] = f"{N['inv_dchi']:.1f}", str(int(N["inv_ddf"])), pv(N["inv_dp"])

M["WoneNUsers"], M["WoneNBD"], M["WoneNGlobal"], M["WoneNCountries"] = num(N["w1_n_users"]), num(N["w1_n_bd"]), num(N["w1_n_global"]), num(N["w1_n_countries"])
for tag, mac in [("ars", "Ars"), ("ut", "Ut"), ("ct", "Ct"), ("best", "Best")]:
    M[f"Wone{mac}D"], M[f"Wone{mac}CI"] = dec(N[f"w1_{tag}_d"]), f"[{dec(N[f'w1_{tag}_lo'])}, {dec(N[f'w1_{tag}_hi'])}]"
for tag, mac in [("ut", "Ut"), ("ct", "Ct")]:
    M[f"Wone{mac}BD"], M[f"Wone{mac}GL"] = dec(N[f"w1_{tag}_bd"]), dec(N[f"w1_{tag}_gl"])
    for k, km in [("bd_lmic", "BDLmic"), ("lmic_hic", "LmicHic")]:
        M[f"Wone{mac}{km}D"], M[f"Wone{mac}{km}CI"] = dec(N[f"w1_{tag}_{k}_d"]), f"[{dec(N[f'w1_{tag}_{k}_lo'])}, {dec(N[f'w1_{tag}_{k}_hi'])}]"
    M[f"Wone{mac}Cpct"], M[f"Wone{mac}CnAbove"] = f"{N[f'w1_{tag}_cpct']:.0f}", str(N[f"w1_{tag}_cn_above"])
M["WoneSpecMin"], M["WoneSpecMax"], M["WoneSpecMed"] = dec(N["w1_spec_min"]), dec(N["w1_spec_max"]), dec(N["w1_spec_med"])
M["WoneSpecPos"], M["WoneSpecBDNeg"], M["WoneKThirty"] = str(N["w1_spec_pos"]), str(N["w1_spec_bdneg"]), str(N["w1_k30"])
M["WoneCtIncRho"], M["WoneCtIncP"], M["WoneKInc"] = nolead(N["w1_ct_inc_rho"]), pv(N["w1_ct_inc_p"]), str(N["w1_k_inc"])
M["WtwoTwoInst"], M["WoneTwoInst"] = num(N["w2_two_inst"]), num(N["w1_two_inst"])

for nm, mc in [("ut", "Ut"), ("ct", "Ct")]:
    for g, gm in [("bd", "BD"), ("gl", "GL")]:
        M[f"{mc}Rel{gm}"], M[f"{mc}Rcomp{gm}"] = nolead(N[f"{nm}_rel_{g}"]), nolead(N[f"{nm}_rcomp_{g}"])

import re as _re
with open(f"{OUT}/numbers.tex", "w") as fh:
    fh.write("% Generated by the analysis notebook (final cell). Do not edit by hand.\n")
    for k, v in M.items():
        assert _re.fullmatch(r"[A-Za-z]+", k), k
        fh.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
json.dump({k: (v if isinstance(v, str) else float(v)) for k, v in N.items()}, open(f"{OUT}/numbers.json", "w"), indent=1)
print(f"Wrote {len(M)} macros to numbers.tex")
print("\nKEY RESULTS")
print(f"  Usage tilt   : BD {N['ut_bd']:+.2f} vs {N['ut_gl']:+.2f}, d = {N['ut_d']:.2f} [{N['ut_lo']:.2f}, {N['ut_hi']:.2f}]")
print(f"  243 specs    : d {N['spec_min']:.2f} to {N['spec_max']:.2f}, median {N['spec_med']:.2f}; CI > 0 in {N['spec_all_pos']}")
print(f"  BD mean < 0  : in {N['spec_bdneg']} of {N['n_specs']} specifications")
print(f"  BD rank      : {N['spec_rank_min']} to {N['spec_rank_max']} of {N['k_countries']}")
print(f"  Concern tilt : BD {N['ct_bd']:+.2f} vs {N['ct_gl']:+.2f}, d = {N['ct_d']:.2f}")
print(f"  vs other LMIC: usage d = {N['ut_bd_lmic_d']:.2f}, concern d = {N['ct_bd_lmic_d']:.2f}")
print(f"  LMIC vs HIC  : usage d = {N['ut_lmic_hic_d']:.2f}, concern d = {N['ct_lmic_hic_d']:.2f}")
print(f"  Best split   : d = {N['best_d']:.2f} at percentile {N['best_pct']:.2f}")
