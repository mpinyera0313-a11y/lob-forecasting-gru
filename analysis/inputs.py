"""Ridge pre-screen of the optional input-feature families (connectome/features.py), one family at a time.

    python -m analysis.inputs                        # fit 1000 seq (folds 2-4), select on 200 (fold 1), score all
    python -m analysis.inputs --n-fit 100 --n-select 50 --valid-limit 100 --holdout-limit 100 --n-boot 200  # quick
    python -m analysis.inputs --families event_timing cross drop_aux       # only these -> inputs_<families>.json

Same setup as analysis.history (A2) and analysis.linear: |y|-weighted ridge in closed form over all required rows of
the same 1000 train sequences, columns standardised on the fit sample, lambda per model from analysis.linear.LAMBDAS on
the same 200 fold-1 sequences (mask "all"), scored with the official GlobalAccumulator on full valid and full fold 0.
Its "current_row" model is A2's current-row ridge (112 features + intercept), so it reproduces analysis.linear.

Models: current_row; drop_aux (current_row without a0-a7); +<family> (current_row plus that family's columns) for
every other family; and all_families (current_row plus every family's columns, for reference only, when there are two
or more). --families restricts the families (default: all). The family columns
are computed by the model's own module (InputFeatures.compute, from row 0 of each sequence, as at inference), so the
ridge sees exactly what a GRU with model.inputs would see.
Gain = WP(model) - WP(current_row), with a paired bootstrap over sequences (2,000 resamples) on valid all and holdout.

Checks (on the first --n-check fit sequences):
  - causality: columns computed on the whole sequence vs on its first 5,000 rows only (must be 0)
  - tick_hint vs the EDA's quiet value (modal value of i0_dv0 over the whole sequence, analysis.trades): share of
    sequences whose last-row hint is that value, share of rows whose causal hint is it, share of rows still unknown
  - "traded" vs the EDA's "active" (the 4 dv not all at their sequence modal values): share of rows that agree
  - share of rows where i0 and i1 both moved, and among those the share with the same direction
Writes reports/eda/inputs.json (inputs_<families>.json with --families).
"""
from __future__ import annotations

import time

import numpy as np

from analysis import common as C
from analysis.history import CURRENT_ROW_RIDGE, bootstrap, fit, score, select
from analysis.linear import BASELINE, LAMBDAS
from connectome.data import SequenceFile, select_indices
from connectome.evaluate import pooled_wp
from connectome.features import FAMILIES, N_AUX, QUIET_VALUES, InputFeatures
from utils import N_FEATURES

def configure(families) -> None:
    """Set the module-level layout (MODULE, NAMES, FAMILY_COLUMNS, VARIANTS) for the screened families."""
    global FAMILIES_SCREENED, MODULE, NAMES, FAMILY_COLUMNS, VARIANTS
    FAMILIES_SCREENED = [f for f in FAMILIES if f in families]
    derived = [f for f in FAMILIES_SCREENED if f != "drop_aux"]
    MODULE = InputFeatures(derived)                          # every derived column once
    columns = MODULE.names[N_FEATURES:]
    FAMILY_COLUMNS = {f: [1 + N_FEATURES + columns.index(c) for c in InputFeatures([f]).names[N_FEATURES:]]
                      for f in derived}                      # indices into the design matrix
    NAMES = ["intercept"] + C.NAMES + columns
    current = np.arange(1 + N_FEATURES)
    VARIANTS = {"current_row": current} | ({"drop_aux": current[:-N_AUX]} if "drop_aux" in families else {})
    VARIANTS |= {f"+{f}": np.concatenate([current, cols]) for f, cols in FAMILY_COLUMNS.items()}
    if len(derived) > 1:
        VARIANTS["all_families"] = np.arange(len(NAMES))


configure(FAMILIES)


def design(seq) -> np.ndarray:
    """[1, 112 current-row features, every family's columns] for every row of the sequence (float64)."""
    derived = MODULE.compute(seq.features)[:, N_FEATURES:]
    return np.hstack([np.ones((len(seq.features), 1)), seq.features.astype(np.float64), derived.astype(np.float64)])


def checks(indices, quiet: bool) -> dict:
    tick = InputFeatures(["tick_hint", "trade_flow", "cross"])
    names = tick.names
    hint_cols = [names.index(f"tick_quiet_{q}") for q in QUIET_VALUES]
    unknown, traded = names.index("tick_unknown"), names.index("traded_i0")
    cross = names.index("direction_i0_x_i1")
    seq_match, row_match, row_unknown, traded_agree, both_moved, same_dir, causal = [], [], [], [], [], [], 0.0
    eda_values = {}
    for seq in C.stream("train", indices, quiet, label="inputs/checks"):
        z = tick.compute(seq.features)
        causal = max(causal, float(np.abs(MODULE.compute(seq.features)[:5000]
                                          - MODULE.compute(seq.features[:5000])).max()))
        dv = seq.features[:, 48:52]
        modal = np.array([v[np.argmax(c)] for v, c in (np.unique(dv[:, j], return_counts=True) for j in range(4))])
        eda = modal[0]
        eda_values[round(float(eda), 6)] = eda_values.get(round(float(eda), 6), 0) + 1
        target = np.isclose(QUIET_VALUES, eda, atol=1e-6)
        hint = z[:, hint_cols]
        seq_match.append(bool(target.any() and (hint[-1] == target).all()))
        row_match.append(float((hint == target).all(1).mean()) if target.any() else 0.0)
        row_unknown.append(float(z[:, unknown].mean()))
        traded_agree.append(float((z[:, traded] == ~(dv == modal).all(1)).mean()))
        moved_both = z[:, cross] != 0
        both_moved.append(float(moved_both.mean()))
        if moved_both.any():
            same_dir.append(float((z[moved_both, cross] > 0).mean()))
    return {
        "sequences": len(seq_match),
        "causality_max_abs_diff": causal,
        "eda_quiet_values_i0": eda_values,
        "tick_hint_last_row_equals_eda_quiet_value_share_sequences": float(np.mean(seq_match)),
        "tick_hint_equals_eda_quiet_value_share_rows": C.describe(row_match),
        "tick_unknown_share_rows": C.describe(row_unknown),
        "traded_i0_agrees_with_eda_active_share_rows": C.describe(traded_agree),
        "i0_and_i1_both_moved_share_rows": C.describe(both_moved),
        "same_direction_share_of_both_moved_rows": C.describe(same_dir),
    }


def gains(sums: np.ndarray, n_boot: int, seed: int) -> dict:
    """WP(model) - WP(current_row) with a paired bootstrap over sequences; sums is (sequences, models, 2, 6)."""
    point, boot = bootstrap(sums, n_boot, seed)
    ref = list(VARIANTS).index("current_row")
    out = {}
    for i, v in enumerate(VARIANTS):
        diff = boot[:, i] - boot[:, ref]
        out[v] = {"gain": point[i] - point[ref], "ci95": np.quantile(diff, [0.025, 0.975]),
                  "share_resamples_not_better": float((diff <= 0).mean())}
    return out


def main() -> None:
    parser = C.base_parser(__doc__)
    parser.add_argument("--n-fit", type=int, default=1000, help="fit sequences from folds 2-4")
    parser.add_argument("--n-select", type=int, default=200, help="lambda-selection sequences from fold 1")
    parser.add_argument("--n-check", type=int, default=200, help="first n fit sequences used for the checks")
    parser.add_argument("--valid-limit", type=int, help="score on a seeded subset of valid (default: all)")
    parser.add_argument("--holdout-limit", type=int, help="score on a seeded subset of fold 0 (default: all)")
    parser.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples of sequences")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, help="screen only these (default: all)")
    args = parser.parse_args()
    if args.families:
        configure(args.families)
    started = time.time()
    fit_idx = C.sample_indices("train", args.n_fit, args.seed, only_folds=(2, 3, 4))
    sel_idx = C.sample_indices("train", args.n_select, args.seed, only_folds=(1,))
    train, valid = SequenceFile("train"), SequenceFile("valid")
    holdout = set(C.folds()[0])
    hold_idx = select_indices(len(train), args.holdout_limit, exclude=set(range(len(train))) - holdout, seed=args.seed)
    valid_idx = select_indices(len(valid), args.valid_limit, seed=args.seed)

    check = checks(fit_idx[:args.n_check], args.quiet)
    models, sd = fit(fit_idx, design, len(NAMES), VARIANTS, args.quiet, label="inputs")
    selection = select(models, sel_idx, design, args.quiet, label="inputs")
    lam = {v: max(LAMBDAS, key=lambda l: selection[(v, l)]["weighted_pearson"]) for v in VARIANTS}
    W = np.hstack([models[(v, lam[v])] for v in VARIANTS])
    names = list(VARIANTS)
    res_valid, sums_valid = score("valid", valid_idx, W, ("scored", "all"), design, names, args.quiet, label="inputs")
    res_hold, sums_hold = score("train", hold_idx, W, ("all",), design, names, args.quiet, label="inputs")
    boot = {"valid_all": gains(sums_valid["all"], args.n_boot, args.seed),
            "holdout_fold0_all": gains(sums_hold["all"], args.n_boot, args.seed),
            "valid_scored": gains(sums_valid["scored"], args.n_boot, args.seed)}
    check["bootstrap_sums_vs_official_accumulator_max_abs_diff"] = max(
        abs(pooled_wp(sums_valid["all"].sum(0))[i] - res_valid[(v, "all")]["weighted_pearson"])
        for i, v in enumerate(names))

    def brief(r: dict) -> dict:
        return {k: r[k] for k in ("weighted_pearson", "t0", "t1")}

    results = {v: {"lambda": lam[v], "n_columns": len(VARIANTS[v]) - 1,
                   "valid_all": brief(res_valid[(v, "all")]), "holdout_fold0_all": brief(res_hold[(v, "all")]),
                   "valid_scored": brief(res_valid[(v, "scored")]),
                   "gain_vs_current_row": {k: b[v] for k, b in boot.items()}} for v in VARIANTS}
    if not args.quiet:
        print(f"{'model':16s} {'cols':>4s} {'lambda':>7s} {'valid all':>10s} {'holdout':>9s} {'scored':>8s}   "
              f"gain vs current_row: valid all [95% CI] | holdout [95% CI]")
        for v, r in results.items():
            g = r["gain_vs_current_row"]
            print(f"{v:16s} {r['n_columns']:4d} {r['lambda']:7.0e} {r['valid_all']['weighted_pearson']:10.4f} "
                  f"{r['holdout_fold0_all']['weighted_pearson']:9.4f} {r['valid_scored']['weighted_pearson']:8.4f}   "
                  + " | ".join(f"{g[k]['gain']:+.4f} [{g[k]['ci95'][0]:+.4f}, {g[k]['ci95'][1]:+.4f}]"
                               for k in ("valid_all", "holdout_fold0_all")))
        print({k: v for k, v in check.items() if not isinstance(v, dict) or "median" in v})
    full = models[("all_families", lam["all_families"])] if "all_families" in VARIANTS else None
    out = {
        "provenance": C.provenance(args, {"fit_folds_2_4": fit_idx, "select_fold_1": sel_idx}),
        "scored_on": {"valid_sequences": len(valid_idx), "holdout_fold0_sequences": len(hold_idx)},
        "references": {"current_row_ridge": CURRENT_ROW_RIDGE, "baseline_gru": BASELINE},
        "families": {f: [NAMES[j] for j in cols] for f, cols in FAMILY_COLUMNS.items()}
                    | ({"drop_aux": C.NAMES[-N_AUX:]} if "drop_aux" in VARIANTS else {}),
        "checks": check,
        "lambda_selection_fold1_all": {f"{v}/lambda={l}": selection[(v, l)]["weighted_pearson"]
                                       for v in VARIANTS for l in LAMBDAS},
        "results": results,
        "all_families_coefficients_per_std": None if full is None else
                                             {NAMES[j]: full[j] * sd[j - 1] for j in range(1 + N_FEATURES, len(NAMES))},
        "bootstrap": {"resamples": args.n_boot, "unit": "sequence", "paired": True,
                      "gain": "WP(model) - WP(current_row) on the same resamples"},
        "seconds": time.time() - started,
    }
    C.write_json("inputs" if FAMILIES_SCREENED == list(FAMILIES) else "inputs_" + "_".join(FAMILIES_SCREENED), out)


if __name__ == "__main__":
    main()
