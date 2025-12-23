import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    brier_score_loss,
)


XLSX_PATH = r"c:\Users\ilyes\OneDrive\Desktop\scoring\Livrable_Projet_Scoring.xlsx"
RAW_CSV_PATH = r"c:\Users\ilyes\OneDrive\Desktop\scoring\Base\base_SNI.csv"
OUT_DIR = r"c:\Users\ilyes\OneDrive\Desktop\scoring\report\outputs"
TABLES_DIR = r"c:\Users\ilyes\OneDrive\Desktop\scoring\report\tables"


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return float(x)
    except Exception:
        return None


def _fmt_pct(x: float) -> str:
    return f"{100.0 * x:.2f}%"


def _ensure_dirs() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)


def _write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _to_latex_table(df: pd.DataFrame, caption: str, label: str, float_fmt: str = "%.4f") -> str:
    # Compatibilité: certaines versions de pandas ne supportent pas l'argument `booktabs`.
    # Le format par défaut utilise généralement \toprule/\midrule/\bottomrule.
    latex = df.to_latex(
        index=False,
        escape=True,
        na_rep="non disponible",
        float_format=lambda v: float_fmt % v,
        longtable=False,
        caption=caption,
        label=label,
        bold_rows=False,
        multicolumn=False,
        multicolumn_format="c",
    )
    return latex


def _binary_metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return {
        "threshold": float(threshold),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "flagged_rate": float(y_pred.mean()),
    }


def _find_best_threshold_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    thresholds = np.linspace(0.01, 0.99, 99)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        m = _binary_metrics_at_threshold(y_true, y_score, float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return best_t


def _find_best_threshold_youden(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y_true, y_score)
    youden = tpr - fpr
    i = int(np.argmax(youden))
    return float(thr[i])


def _ks_stat(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(np.max(tpr - fpr))


@dataclass
class SplitMetrics:
    partition: str
    n: int
    bad_rate: float
    auc_roc: Optional[float]
    gini: Optional[float]
    ks: Optional[float]
    avg_precision: Optional[float]
    brier: Optional[float]


def _compute_split_metrics(df: pd.DataFrame, partition: str) -> SplitMetrics:
    part = df[df["Partition"] == partition].copy()
    y = part["flag_défaut"].astype(int).to_numpy()
    p = part["pd_pred"].astype(float).to_numpy()

    n = int(len(part))
    bad_rate = float(y.mean()) if n else float("nan")

    # AUC not defined if only one class
    if len(np.unique(y)) < 2:
        auc = None
        ap = None
        ks = None
    else:
        auc = float(roc_auc_score(y, p))
        ap = float(average_precision_score(y, p))
        ks = _ks_stat(y, p)

    gini = (2.0 * auc - 1.0) if auc is not None else None

    try:
        brier = float(brier_score_loss(y, p))
    except Exception:
        brier = None

    return SplitMetrics(
        partition=partition,
        n=n,
        bad_rate=bad_rate,
        auc_roc=auc,
        gini=gini,
        ks=ks,
        avg_precision=ap,
        brier=brier,
    )


def main() -> None:
    _ensure_dirs()

    if not os.path.exists(XLSX_PATH):
        raise FileNotFoundError(f"Excel introuvable: {XLSX_PATH}")

    xl = pd.ExcelFile(XLSX_PATH)

    data_complete = pd.read_excel(XLSX_PATH, sheet_name="Data_Complete")
    train_test_woe = pd.read_excel(XLSX_PATH, sheet_name="Train_Test_Result")
    iv_table = pd.read_excel(XLSX_PATH, sheet_name="IV_Table")
    coef_table = pd.read_excel(XLSX_PATH, sheet_name="Model_Coefficients")
    score_bands = pd.read_excel(XLSX_PATH, sheet_name="Score_Bands")

    # ----------------------
    # Raw dataset (avant prétraitement) — calculs EDA de base
    # ----------------------
    raw_scope: Dict[str, Any] = {
        "n_raw": None,
        "bad_rate_raw": None,
        "id_tiers_duplicates_raw": None,
    }
    raw_missing_top15 = pd.DataFrame({"variable": [], "missing_rate_pct": []})
    if os.path.exists(RAW_CSV_PATH):
        raw_df = pd.read_csv(RAW_CSV_PATH)
        raw_scope["n_raw"] = int(len(raw_df))
        if "DPD 12M" in raw_df.columns:
            raw_scope["bad_rate_raw"] = float((raw_df["DPD 12M"] >= 90).mean())
        if "id_tiers" in raw_df.columns:
            raw_scope["id_tiers_duplicates_raw"] = int(raw_df.duplicated(subset=["id_tiers"]).sum())

        raw_missing = (raw_df.isna().mean() * 100.0).sort_values(ascending=False).reset_index()
        raw_missing.columns = ["variable", "missing_rate_pct"]
        raw_missing_top15 = raw_missing.head(15).copy()

    # ----------------------
    # Dataset scope
    # ----------------------
    # Constant cols (WoE table)
    woe_feature_cols = [c for c in train_test_woe.columns if c not in ["Partition", "flag_défaut", "row_index"]]

    scope = {
        "n_total": int(len(data_complete)),
        "n_train": int((data_complete["Partition"] == "Train").sum()),
        "n_test": int((data_complete["Partition"] == "Test").sum()),
        "bad_rate_total": float(data_complete["flag_défaut"].mean()),
        "bad_rate_train": float(data_complete.loc[data_complete["Partition"] == "Train", "flag_défaut"].mean()),
        "bad_rate_test": float(data_complete.loc[data_complete["Partition"] == "Test", "flag_défaut"].mean()),
        "n_features_raw": int(data_complete.shape[1] - 4) if set(["flag_défaut", "Partition", "pd_pred", "score"]).issubset(data_complete.columns) else None,
        "n_features_woe": int(len(woe_feature_cols)),
    }

    # ----------------------
    # Data quality checks
    # ----------------------
    missing = (data_complete.isna().mean().sort_values(ascending=False)).reset_index()
    missing.columns = ["variable", "missing_rate"]
    missing["missing_rate_pct"] = missing["missing_rate"].apply(lambda v: 100.0 * float(v))

    duplicates = {}
    if "id_tiers" in data_complete.columns:
        duplicates["id_tiers_duplicates"] = int(data_complete.duplicated(subset=["id_tiers"]).sum())
    else:
        duplicates["id_tiers_duplicates"] = None

    # Constant cols (WoE table)
    nunique = train_test_woe[woe_feature_cols].nunique(dropna=False)
    constant_cols = nunique[nunique <= 1].index.tolist()

    # Leakage suspects from IV table
    leakage_suspects = []
    if set(["Variable", "suspect_leakage"]).issubset(iv_table.columns):
        leakage_suspects = iv_table.loc[iv_table["suspect_leakage"] == True, "Variable"].astype(str).tolist()

    # Drift train vs test on WoE features
    drift_rows: List[Dict[str, Any]] = []
    train_part = train_test_woe[train_test_woe["Partition"] == "Train"]
    test_part = train_test_woe[train_test_woe["Partition"] == "Test"]

    for col in woe_feature_cols:
        mean_tr = float(train_part[col].mean())
        std_tr = float(train_part[col].std(ddof=0))
        mean_te = float(test_part[col].mean())
        std_te = float(test_part[col].std(ddof=0))
        drift = abs(mean_tr - mean_te) / std_tr if std_tr > 0 else np.nan
        drift_rows.append(
            {
                "Variable": col,
                "mean_train": mean_tr,
                "std_train": std_tr,
                "mean_test": mean_te,
                "std_test": std_te,
                "drift": float(drift),
            }
        )

    drift_df = pd.DataFrame(drift_rows).sort_values("drift", ascending=False)

    # ----------------------
    # Performance metrics
    # ----------------------
    m_train = _compute_split_metrics(data_complete, "Train")
    m_test = _compute_split_metrics(data_complete, "Test")

    # Thresholds (optimize on Test; note: reported explicitly in report)
    y_test = data_complete.loc[data_complete["Partition"] == "Test", "flag_défaut"].astype(int).to_numpy()
    p_test = data_complete.loc[data_complete["Partition"] == "Test", "pd_pred"].astype(float).to_numpy()

    thr_f1 = _find_best_threshold_f1(y_test, p_test) if len(np.unique(y_test)) == 2 else 0.5
    thr_youden = _find_best_threshold_youden(y_test, p_test) if len(np.unique(y_test)) == 2 else 0.5

    # confusion metrics for Train/Test at t=0.5, t=thr_f1, t=thr_youden
    perf_rows = []
    for partition in ["Train", "Test"]:
        y = data_complete.loc[data_complete["Partition"] == partition, "flag_défaut"].astype(int).to_numpy()
        p = data_complete.loc[data_complete["Partition"] == partition, "pd_pred"].astype(float).to_numpy()
        for name, thr in [("0.50", 0.5), ("F1_opt(Test)", thr_f1), ("Youden_opt(Test)", thr_youden)]:
            row = _binary_metrics_at_threshold(y, p, float(thr))
            row.update({"partition": partition, "rule": name})
            perf_rows.append(row)

    perf_df = pd.DataFrame(perf_rows)

    # Score bands already computed; keep both Train/Test
    score_bands = score_bands.copy()

    # ----------------------
    # Variable importance (coefficients)
    # ----------------------
    coef_out = coef_table.copy()
    if "coef" in coef_out.columns:
        coef_out["abs_coef"] = coef_out["coef"].abs()
        coef_out = coef_out.sort_values("abs_coef", ascending=False)

    # ----------------------
    # Robustness by Segment (if possible)
    # ----------------------
    segment_auc_rows = []
    if "Segment" in data_complete.columns:
        test_dc = data_complete[data_complete["Partition"] == "Test"].copy()
        # Only compute segment AUC if both classes present with enough events
        for seg, g in test_dc.groupby("Segment"):
            y = g["flag_défaut"].astype(int).to_numpy()
            p = g["pd_pred"].astype(float).to_numpy()
            n = int(len(g))
            n_bad = int(y.sum())
            auc = None
            if n >= 100 and n_bad >= 5 and len(np.unique(y)) == 2:
                auc = float(roc_auc_score(y, p))
            segment_auc_rows.append({"Segment": str(seg), "n": n, "n_bad": n_bad, "auc_roc": auc})

    segment_auc_df = pd.DataFrame(segment_auc_rows)
    if not segment_auc_df.empty:
        segment_auc_df = segment_auc_df.sort_values(["n_bad", "n"], ascending=False)

    # ----------------------
    # Write machine-readable outputs
    # ----------------------
    out = {
        "scope": scope,
        "scope_raw": raw_scope,
        "metrics_train": asdict(m_train),
        "metrics_test": asdict(m_test),
        "thresholds": {"thr_f1_opt_test": float(thr_f1), "thr_youden_opt_test": float(thr_youden)},
        "data_quality": {
            "id_tiers_duplicates": duplicates.get("id_tiers_duplicates"),
            "constant_cols_woe": constant_cols,
            "leakage_suspects_iv": leakage_suspects,
        },
    }
    _write_text(os.path.join(OUT_DIR, "report_numbers.json"), json.dumps(out, indent=2, ensure_ascii=False))

    # Macros LaTeX pour réutiliser les chiffres sans saisie manuelle
    def _latex_num(x: Optional[float], digits: int = 4) -> str:
        if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
            return "non disponible"
        return f"{x:.{digits}f}"

    numbers_tex = "".join(
        [
            "% Auto-generated: do not edit manually\n",
            "\\newcommand{\\NRaw}{%s}\n" % (str(raw_scope.get("n_raw")) if raw_scope.get("n_raw") is not None else "non disponible"),
            "\\newcommand{\\BadRateRaw}{%s}%%\n" % ("non disponible" if raw_scope.get("bad_rate_raw") is None else _latex_num(100.0 * float(raw_scope["bad_rate_raw"]), 2)),
            "\\newcommand{\\DupRaw}{%s}\n" % (str(raw_scope.get("id_tiers_duplicates_raw")) if raw_scope.get("id_tiers_duplicates_raw") is not None else "non disponible"),
            "\\newcommand{\\NTotal}{%d}\n" % scope["n_total"],
            "\\newcommand{\\NTrain}{%d}\n" % scope["n_train"],
            "\\newcommand{\\NTest}{%d}\n" % scope["n_test"],
            "\\newcommand{\\NFeaturesWoe}{%d}\n" % scope["n_features_woe"],
            "\\newcommand{\\BadRateTotal}{%s}%%\n" % _latex_num(100.0 * scope["bad_rate_total"], 2),
            "\\newcommand{\\BadRateTrain}{%s}%%\n" % _latex_num(100.0 * scope["bad_rate_train"], 2),
            "\\newcommand{\\BadRateTest}{%s}%%\n" % _latex_num(100.0 * scope["bad_rate_test"], 2),
            "\\newcommand{\\AUCTrain}{%s}\n" % _latex_num(m_train.auc_roc, 4),
            "\\newcommand{\\AUCTest}{%s}\n" % _latex_num(m_test.auc_roc, 4),
            "\\newcommand{\\GiniTrain}{%s}\n" % _latex_num(m_train.gini, 4),
            "\\newcommand{\\GiniTest}{%s}\n" % _latex_num(m_test.gini, 4),
            "\\newcommand{\\KSTrain}{%s}\n" % _latex_num(m_train.ks, 4),
            "\\newcommand{\\KSTest}{%s}\n" % _latex_num(m_test.ks, 4),
            "\\newcommand{\\APTrain}{%s}\n" % _latex_num(m_train.avg_precision, 4),
            "\\newcommand{\\APTest}{%s}\n" % _latex_num(m_test.avg_precision, 4),
            "\\newcommand{\\BrierTrain}{%s}\n" % _latex_num(m_train.brier, 6),
            "\\newcommand{\\BrierTest}{%s}\n" % _latex_num(m_test.brier, 6),
            "\\newcommand{\\ThrFOneOpt}{%s}\n" % _latex_num(thr_f1, 2),
            "\\newcommand{\\ThrYoudenOpt}{%s}\n" % _latex_num(thr_youden, 2),
        ]
    )
    _write_text(os.path.join(OUT_DIR, "numbers.tex"), numbers_tex)

    # ----------------------
    # Write LaTeX tables
    # ----------------------
    # 1) Key metrics table
    def _row_from_split(m: SplitMetrics) -> Dict[str, Any]:
        return {
            "Partition": m.partition,
            "N": m.n,
            "Taux défaut": 100.0 * m.bad_rate,
            "AUC": m.auc_roc,
            "Gini": m.gini,
            "KS": m.ks,
            "AP": m.avg_precision,
            "Brier": m.brier,
        }

    key_metrics_df = pd.DataFrame([_row_from_split(m_train), _row_from_split(m_test)])

    key_metrics_tex = _to_latex_table(
        key_metrics_df,
        caption="Métriques clés de performance (Train vs Test).",
        label="tab:key-metrics",
        float_fmt="%.4f",
    )
    _write_text(os.path.join(TABLES_DIR, "key_metrics.tex"), key_metrics_tex)

    # 2) Threshold metrics
    # Format percent columns in LaTeX by keeping numeric and describing in report
    thr_metrics_df = perf_df[[
        "partition",
        "rule",
        "threshold",
        "precision",
        "recall",
        "specificity",
        "f1",
        "flagged_rate",
        "tn",
        "fp",
        "fn",
        "tp",
    ]].copy()

    thr_metrics_tex = _to_latex_table(
        thr_metrics_df,
        caption="Métriques au seuil (0.5, seuil optimal F1 sur Test, seuil optimal Youden sur Test).",
        label="tab:threshold-metrics",
        float_fmt="%.4f",
    )
    _write_text(os.path.join(TABLES_DIR, "threshold_metrics.tex"), thr_metrics_tex)

    # 3) Drift top 10
    drift_top = drift_df.head(10).copy()
    drift_top_tex = _to_latex_table(
        drift_top,
        caption="Top 10 variables WoE par drift Train vs Test (|mean_train-mean_test|/std_train).",
        label="tab:drift-top10",
        float_fmt="%.4f",
    )
    _write_text(os.path.join(TABLES_DIR, "drift_top10.tex"), drift_top_tex)

    # 4) Missing top 15
    missing_top = missing.head(15).copy()
    missing_top_tex = _to_latex_table(
        missing_top[["variable", "missing_rate_pct"]],
        caption=r"Top 15 variables par taux de valeurs manquantes (après prétraitement, dans Data\_Complete).",
        label="tab:missing-top15",
        float_fmt="%.2f",
    )
    _write_text(os.path.join(TABLES_DIR, "missing_top15.tex"), missing_top_tex)

    raw_missing_tex = _to_latex_table(
        raw_missing_top15,
        caption=r"Top 15 variables par taux de valeurs manquantes (avant prétraitement, base\_SNI.csv).",
        label="tab:missing-raw-top15",
        float_fmt="%.2f",
    )
    _write_text(os.path.join(TABLES_DIR, "missing_raw_top15.tex"), raw_missing_tex)

    # 5) Leakage suspects IV
    if leakage_suspects:
        leak_df = pd.DataFrame({"Variable": leakage_suspects})
    else:
        leak_df = pd.DataFrame({"Variable": []})
    leak_tex = _to_latex_table(
        leak_df,
        caption="Variables suspectées de fuite de cible (règle IV>1.0).",
        label="tab:leakage",
        float_fmt="%.4f",
    )
    _write_text(os.path.join(TABLES_DIR, "leakage_suspects.tex"), leak_tex)

    # 6) Coefficients top 10
    coef_top = coef_out[["Variable", "coef"]].head(10).copy()
    coef_top_tex = _to_latex_table(
        coef_top,
        caption="Top 10 variables par |coefficient| (régression logistique sur WoE).",
        label="tab:coef-top10",
        float_fmt="%.6f",
    )
    _write_text(os.path.join(TABLES_DIR, "coef_top10.tex"), coef_top_tex)

    # 7) Score bands (as provided)
    sb_tex = _to_latex_table(
        score_bands,
        caption="Score bands (déciles) et taux de défaut observé/prédit.",
        label="tab:score-bands",
        float_fmt="%.4f",
    )
    _write_text(os.path.join(TABLES_DIR, "score_bands.tex"), sb_tex)

    # 8) Segment AUC (if any)
    if not segment_auc_df.empty:
        seg_tex = _to_latex_table(
            segment_auc_df,
            caption="AUC par segment (Test) lorsque calculable (n\u2265100 et \u22655 défauts).",
            label="tab:segment-auc",
            float_fmt="%.4f",
        )
    else:
        seg_tex = _to_latex_table(
            pd.DataFrame({"Segment": [], "n": [], "n_bad": [], "auc_roc": []}),
            caption="AUC par segment (Test) lorsque calculable (n\u2265100 et \u22655 défauts).",
            label="tab:segment-auc",
            float_fmt="%.4f",
        )
    _write_text(os.path.join(TABLES_DIR, "segment_auc.tex"), seg_tex)

    # 9) Data dictionary (inferred)
    # Role inference based on known columns
    role_map = {}
    for col in data_complete.columns:
        if col in ["flag_défaut"]:
            role_map[col] = "cible"
        elif col in ["Partition"]:
            role_map[col] = "split"
        elif col in ["pd_pred"]:
            role_map[col] = "prédiction"
        elif col in ["score"]:
            role_map[col] = "score"
        elif col in ["id_tiers", "code_client"]:
            role_map[col] = "identifiant"
        else:
            role_map[col] = "variable explicative"

    dd = pd.DataFrame({
        "Variable": data_complete.columns.astype(str),
        "Type (pandas)": [str(t) for t in data_complete.dtypes],
        "Rôle (inféré)": [role_map.get(c, "variable explicative") for c in data_complete.columns],
        "% manquants": (100.0 * data_complete.isna().mean()).round(2).to_list(),
        "Nb valeurs uniques": [int(data_complete[c].nunique(dropna=True)) for c in data_complete.columns],
    })

    # Put key variables on top for readability
    order_key = ["id_tiers", "code_client", "flag_défaut", "Partition", "pd_pred", "score"]
    dd["_order"] = dd["Variable"].apply(lambda x: order_key.index(x) if x in order_key else 999)
    dd = dd.sort_values(["_order", "Variable"]).drop(columns=["_order"])

    dd_tex = _to_latex_table(
        dd,
        caption="Dictionnaire de variables (inféré automatiquement depuis Data\\_Complete).",
        label="tab:data-dictionary",
        float_fmt="%.2f",
    )
    _write_text(os.path.join(TABLES_DIR, "data_dictionary.tex"), dd_tex)

    print("OK: assets générés")
    print("-", os.path.join(OUT_DIR, "report_numbers.json"))
    print("-", os.path.join(OUT_DIR, "numbers.tex"))
    print("- tables:", TABLES_DIR)


if __name__ == "__main__":
    main()
