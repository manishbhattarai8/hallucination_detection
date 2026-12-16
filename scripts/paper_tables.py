"""Paired-bootstrap comparisons and LaTeX tables for the paper.

Reads results/<config_id>/{labels,scores,probe_cv,probe_transfer_cv}.jsonl and
results/summary/accuracy.csv; writes results/summary/paired.csv and paper/tables/*.tex.

Every comparison is on all N questions (the paper's primary split), paired by qid, with
1,000 bootstrap resamples of questions (seed 0); the CI is the 2.5/97.5 percentile of the
AUROC difference, and p is the two-sided bootstrap p-value.

    python scripts/paper_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT_TEX = ROOT / "paper" / "tables"
SIZES = [0.5, 1.5, 3.0, 7.0]
PRECS = ["fp16", "int8", "nf4"]
DATASETS = ["triviaqa", "nq_open"]
DETS = ["neg_mean_logprob", "mean_entropy", "semantic_entropy", "probe_cv"]
DET_TEX = {"neg_mean_logprob": "NLL", "mean_entropy": "Ent", "semantic_entropy": "SE",
           "probe_cv": "Probe"}
DS_TEX = {"triviaqa": "TriviaQA", "nq_open": "NQ-Open"}
B, SEED = 1000, 0


def cid(size, prec, ds):
    return f"qwen2.5-{size:g}b_{prec}_{ds}"


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load(config_id) -> pd.DataFrame:
    d = RES / config_id
    lab = {r["qid"]: int(r["label"]) for r in _jsonl(d / "labels.jsonl")}
    df = pd.DataFrame(_jsonl(d / "scores.jsonl"))
    df = df[df.qid.isin(lab)].copy()
    df["label"] = df.qid.map(lab)
    df["probe_cv"] = df.qid.map({r["qid"]: r["probe_cv"] for r in _jsonl(d / "probe_cv.jsonl")})
    t = d / "probe_transfer_cv.jsonl"
    if t.exists():
        df["transfer"] = df.qid.map({r["qid"]: r["probe_transfer_cv"] for r in _jsonl(t)})
    return df.set_index("qid").sort_index()


def _auc(y, s):
    ok = np.isfinite(s)
    return roc_auc_score(y[ok], s[ok])


def paired(ya, sa, yb, sb, rng_seed):
    """AUROC(a) - AUROC(b) with a paired bootstrap over questions."""
    rng = np.random.default_rng(rng_seed)
    n = len(ya)
    d0 = _auc(ya, sa) - _auc(yb, sb)
    ds = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if ya[i].min() == ya[i].max() or yb[i].min() == yb[i].max():
            continue
        ds.append(_auc(ya[i], sa[i]) - _auc(yb[i], sb[i]))
    ds = np.array(ds)
    p = min(1.0, 2 * min((ds <= 0).mean(), (ds >= 0).mean()))
    return d0, np.percentile(ds, 2.5), np.percentile(ds, 97.5), p


def build_paired() -> pd.DataFrame:
    data = {cid(s, p, d): load(cid(s, p, d)) for s in SIZES for p in PRECS for d in DATASETS}
    rows = []
    k = 0
    for d in DATASETS:
        for s in SIZES:
            for p in PRECS:
                df = data[cid(s, p, d)]
                y = df.label.to_numpy()
                for a, b in [("probe_cv", "neg_mean_logprob"), ("probe_cv", "mean_entropy"),
                             ("semantic_entropy", "neg_mean_logprob")]:
                    k += 1
                    r = paired(y, df[a].to_numpy(float), y, df[b].to_numpy(float), k)
                    rows.append(dict(kind="detector", dataset=d, size_b=s, precision=p,
                                     a=a, b=b, diff=r[0], lo=r[1], hi=r[2], p=r[3]))
                if p != "fp16":
                    base = data[cid(s, "fp16", d)]
                    q = df.index.intersection(base.index)
                    for det in DETS:
                        k += 1
                        r = paired(df.loc[q, "label"].to_numpy(), df.loc[q, det].to_numpy(float),
                                   base.loc[q, "label"].to_numpy(), base.loc[q, det].to_numpy(float), k)
                        rows.append(dict(kind="precision", dataset=d, size_b=s, precision=p,
                                         a=det, b=f"{det}@fp16", diff=r[0], lo=r[1], hi=r[2], p=r[3]))
                    k += 1
                    r = paired(y, df["transfer"].to_numpy(float), y, df["probe_cv"].to_numpy(float), k)
                    rows.append(dict(kind="transfer", dataset=d, size_b=s, precision=p,
                                     a="probe_fp16_transfer", b="probe_cv_native",
                                     diff=r[0], lo=r[1], hi=r[2], p=r[3]))
    return pd.DataFrame(rows)


def f3(x):
    return f"{x:.3f}".replace("0.", ".", 1) if x >= 0 else f"$-${-x:.3f}".replace("0.", ".", 1)


def star(p):
    return "$^{*}$" if p < 0.05 else ""


def tex_accuracy(acc: pd.DataFrame) -> str:
    L = [r"\begin{tabular}{l" + "ccc" * 2 + "}", r"\toprule",
         r" & \multicolumn{3}{c}{TriviaQA} & \multicolumn{3}{c}{NQ-Open} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Model & fp16 & int8 & nf4 & fp16 & int8 & nf4 \\", r"\midrule"]
    for s in SIZES:
        cells = []
        for d in DATASETS:
            for p in PRECS:
                a = acc.loc[acc.config_id == cid(s, p, d), "accuracy"].item()
                cells.append(f"{100 * a:.1f}")
        L.append(f"Qwen2.5-{s:g}B & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_auroc(met: pd.DataFrame, d: str) -> str:
    m = met[(met.split == "all") & (met.dataset == d)]
    L = [r"\begin{tabular}{ll" + "c" * len(DETS) + "}", r"\toprule",
         "Size & Prec. & " + " & ".join(DET_TEX[x] for x in DETS) + r" \\", r"\midrule"]
    for s in SIZES:
        for j, p in enumerate(PRECS):
            r = m[(m.size_b == s) & (m.precision == p)].set_index("detector")
            best = r.loc[DETS, "auroc"].max()
            cells = []
            for det in DETS:
                v, lo, hi = r.loc[det, ["auroc", "auroc_lo", "auroc_hi"]]
                txt = f"{v:.3f}"
                if np.isclose(v, best):
                    txt = r"\textbf{" + txt + "}"
                cells.append(txt + r"{\tiny\,$\pm$" + f"{(hi - lo) / 2:.3f}".lstrip("0") + "}")
            lead = f"{s:g}B" if j == 0 else ""
            L.append(f"{lead} & {p} & " + " & ".join(cells) + r" \\")
        if s != SIZES[-1]:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_gain(pr: pd.DataFrame) -> str:
    g = pr[(pr.kind == "detector") & (pr.a == "probe_cv") & (pr.b == "neg_mean_logprob")]
    L = [r"\begin{tabular}{l" + "ccc" * 2 + "}", r"\toprule",
         r" & \multicolumn{3}{c}{TriviaQA} & \multicolumn{3}{c}{NQ-Open} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Size & fp16 & int8 & nf4 & fp16 & int8 & nf4 \\", r"\midrule"]
    for s in SIZES:
        cells = []
        for d in DATASETS:
            for p in PRECS:
                r = g[(g.dataset == d) & (g.size_b == s) & (g.precision == p)].iloc[0]
                cells.append(f3(r["diff"]) + star(r.p))
        L.append(f"{s:g}B & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_precision(pr: pd.DataFrame) -> str:
    g = pr[pr.kind == "precision"]
    L = [r"\begin{tabular}{ll" + "cccc" + "}", r"\toprule",
         "Dataset & Size & " + " & ".join(DET_TEX[x] for x in DETS) + r" \\", r"\midrule"]
    for d in DATASETS:
        for i, s in enumerate(SIZES):
            cells = []
            for det in DETS:
                r = g[(g.dataset == d) & (g.size_b == s) & (g.precision == "nf4") & (g.a == det)].iloc[0]
                cells.append(f3(r["diff"]) + star(r.p))
            lead = DS_TEX[d] if i == 0 else ""
            L.append(f"{lead} & {s:g}B & " + " & ".join(cells) + r" \\")
        if d != DATASETS[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tex_transfer(tr: pd.DataFrame, met: pd.DataFrame, pr: pd.DataFrame) -> str:
    tr = tr[tr.method == "cv"]
    m = met[(met.split == "all") & (met.detector == "probe_cv")]
    g = pr[pr.kind == "transfer"]
    L = [r"\begin{tabular}{llccc}", r"\toprule",
         r"Dataset & Size / prec. & Native & fp16$\to$quant. & $\Delta$ \\", r"\midrule"]
    for d in DATASETS:
        first = True
        for s in SIZES:
            for p in ["int8", "nf4"]:
                nat = m[(m.config_id == cid(s, p, d))].auroc.item()
                t = tr[(tr.dataset == d) & (tr.size_b == s) & (tr.test_precision == p)].auroc.item()
                r = g[(g.dataset == d) & (g.size_b == s) & (g.precision == p)].iloc[0]
                lead = DS_TEX[d] if first else ""
                first = False
                L.append(f"{lead} & {s:g}B {p} & {nat:.3f} & {t:.3f} & {f3(r['diff'])}{star(r.p)}" + r" \\")
        if d != DATASETS[-1]:
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    summ = RES / "summary"
    pr = build_paired()
    pr.to_csv(summ / "paired.csv", index=False)
    met = pd.read_csv(summ / "metrics.csv")
    acc = pd.read_csv(summ / "accuracy.csv")
    tr = pd.read_csv(summ / "transfer.csv")
    OUT_TEX.mkdir(parents=True, exist_ok=True)
    (OUT_TEX / "accuracy.tex").write_text(tex_accuracy(acc), encoding="utf-8")
    for d in DATASETS:
        (OUT_TEX / f"auroc_{d}.tex").write_text(tex_auroc(met, d), encoding="utf-8")
    (OUT_TEX / "probe_gain.tex").write_text(tex_gain(pr), encoding="utf-8")
    (OUT_TEX / "precision_nf4.tex").write_text(tex_precision(pr), encoding="utf-8")
    (OUT_TEX / "transfer.tex").write_text(tex_transfer(tr, met, pr), encoding="utf-8")
    print(f"wrote {summ / 'paired.csv'} ({len(pr)} rows) and {len(list(OUT_TEX.glob('*.tex')))} tables")


if __name__ == "__main__":
    main()
