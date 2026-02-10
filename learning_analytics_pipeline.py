"""
Learning Analytics Pipeline for Sustainable Design Intention (Wenjuanxing survey)

Inputs
------
- survey_data.xlsx: Wenjuanxing export (raw responses)

Outputs (saved to the working directory)
---------------------------------------
- LA_cleaned_data.xlsx: cleaned respondents + engineered features
- LA_Table2_sample_characteristics.csv
- LA_Table3_reliability.csv
- LA_Table4_regression.csv
- LA_Model_fit.csv
- LA_VIF.csv
- LA_Year_level_means.csv
- LA_shap_feature_importance.csv
- LA_shap_summary.png (beeswarm)
- LA_shap_bar.png (global importance bar)
- LA_outputs.xlsx (all results in one workbook)

Notes
-----
- The pipeline follows the module architecture described in the manuscript:
  M1 Ingestion -> M2 Quality assurance -> M3 Reliability -> M4 Feature engineering
  -> M5 Predictive modeling + diagnostics -> Explainability (SHAP) -> M6 Trend mining.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import os

# Disable numba JIT to keep runtime stable in constrained environments
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")
os.environ.setdefault("NUMBA_DISABLE_COVERAGE", "1")

# Compatibility patch: some environments ship 'coverage' without newer typing aliases
# that recent 'numba' expects at import time (used only for annotations).
try:
    import coverage  # type: ignore
    if hasattr(coverage, "types"):
        _missing = [
            "Tracer",
            "TTraceData",
            "TShouldTraceFn",
            "TFileDisposition",
            "TShouldStartContextFn",
            "TWarnFn",
            "TTraceFn",
        ]
        for _name in _missing:
            if not hasattr(coverage.types, _name):
                setattr(coverage.types, _name, object)
except Exception:
    pass

import numpy as np
import pandas as pd

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from sklearn.linear_model import LinearRegression

import matplotlib.pyplot as plt


# -------------------------
# Config
# -------------------------

@dataclass
class PipelineConfig:
    xlsx_path: str = "survey_data.xlsx"
    sheet_name: str = "Sheet1"
    response_time_col: str = "所用时间"
    attention_qn: int = 22
    attention_pass_value: int = 4               # Likert option "同意" typically coded as 4
    response_time_threshold_sec: float = 120.0  # as in provided scripts
    output_prefix: str = "LA_"                  # output file prefix


# -------------------------
# Module 1: Data ingestion
# -------------------------

def load_wenjuanxing_xlsx(cfg: PipelineConfig) -> pd.DataFrame:
    return pd.read_excel(cfg.xlsx_path, sheet_name=cfg.sheet_name)


def map_question_number_to_col(df: pd.DataFrame) -> Dict[int, str]:
    """Map question number (e.g., 14) -> column name (e.g., '14、...')."""
    q_cols: Dict[int, str] = {}
    for c in df.columns:
        m = re.match(r"^(\d+)[、\.]", str(c))
        if m:
            q_cols[int(m.group(1))] = c
    return q_cols


def parse_seconds(x) -> float:
    """Parse Wenjuanxing '所用时间' values like '359秒' into seconds."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    m = re.search(r"(\d+)", str(x))
    return float(m.group(1)) if m else np.nan


# -------------------------
# Module 2: Data-quality assurance
# -------------------------

def apply_quality_filters(df: pd.DataFrame, q_cols: Dict[int, str], cfg: PipelineConfig) -> pd.DataFrame:
    df2 = df.copy()

    if cfg.response_time_col not in df2.columns:
        raise KeyError(f"Response time column '{cfg.response_time_col}' not found.")

    df2["resp_seconds"] = df2[cfg.response_time_col].apply(parse_seconds)

    if cfg.attention_qn not in q_cols:
        raise KeyError(f"Attention-check question number {cfg.attention_qn} not found.")
    attn_col = q_cols[cfg.attention_qn]

    mask = (df2[attn_col] == cfg.attention_pass_value) & (df2["resp_seconds"] >= cfg.response_time_threshold_sec)
    return df2.loc[mask].copy()


# -------------------------
# Module 3: Reliability modeling
# -------------------------

def cronbach_alpha(df_items: pd.DataFrame) -> float:
    """Cronbach's alpha for a set of item columns."""
    X = df_items.dropna().to_numpy(dtype=float)
    k = X.shape[1]
    if k < 2:
        return np.nan
    item_var = X.var(axis=0, ddof=1)
    total_var = X.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return (k / (k - 1.0)) * (1.0 - item_var.sum() / total_var)


# -------------------------
# Module 4: Feature engineering
# -------------------------

def reverse_1to5(s: pd.Series) -> pd.Series:
    return 6 - pd.to_numeric(s, errors="coerce")


def build_constructs(df: pd.DataFrame, q_cols: Dict[int, str]) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """
    Constructs (aligned with your existing scripts):
      C1 knowledge: Q6–Q11
      C2 attitudes: Q12–Q17, with Q14 reverse-coded
      C3 self-efficacy/readiness: Q18–Q21, with Q20 reverse-coded
      C4 barriers: Q23–Q27
      C5 support: Q28–Q30
      C6 intention: Q31–Q34
    """
    df2 = df.copy()

    items_knowledge = list(range(6, 12))
    items_attitudes = list(range(12, 18))   # Q14 reverse
    items_selfeff   = list(range(18, 22))   # Q20 reverse
    items_barriers  = list(range(23, 28))
    items_support   = list(range(28, 31))
    items_intent    = list(range(31, 35))

    # Reverse-coded items
    df2["Q14R"] = reverse_1to5(df2[q_cols[14]])
    df2["Q20R"] = reverse_1to5(df2[q_cols[20]])

    knowledge_cols = [q_cols[q] for q in items_knowledge]
    att_cols = [q_cols[q] for q in items_attitudes if q != 14] + ["Q14R"]
    selfeff_cols = [q_cols[q] for q in items_selfeff if q != 20] + ["Q20R"]
    barriers_cols = [q_cols[q] for q in items_barriers]
    support_cols = [q_cols[q] for q in items_support]
    intent_cols = [q_cols[q] for q in items_intent]

    for c in knowledge_cols + att_cols + selfeff_cols + barriers_cols + support_cols + intent_cols:
        df2[c] = pd.to_numeric(df2[c], errors="coerce")

    df2["knowledge_idx"] = df2[knowledge_cols].mean(axis=1)
    df2["attitudes_idx"] = df2[att_cols].mean(axis=1)
    df2["selfeff_idx"]   = df2[selfeff_cols].mean(axis=1)
    df2["barriers_idx"]  = df2[barriers_cols].mean(axis=1)
    df2["support_idx"]   = df2[support_cols].mean(axis=1)
    df2["intent_idx"]    = df2[intent_cols].mean(axis=1)

    item_cols = {
        "Knowledge and understanding": knowledge_cols,
        "Perceptions and attitudes": att_cols,
        "Self-efficacy / readiness": selfeff_cols,
        "Perceived barriers": barriers_cols,
        "Perceived support": support_cols,
        "Behavioral intentions": intent_cols,
    }
    return df2, item_cols


def build_controls(df: pd.DataFrame, q_cols: Dict[int, str]) -> pd.DataFrame:
    """Controls consistent with your scripts."""
    df2 = df.copy()
    df2["grade"] = pd.to_numeric(df2[q_cols[1]], errors="coerce")
    df2["gender"] = pd.to_numeric(df2[q_cols[2]], errors="coerce")
    df2["training_yes"] = (pd.to_numeric(df2[q_cols[3]], errors="coerce") == 1).astype(int)  # 1 treated as Yes
    df2["simexp_any"] = (pd.to_numeric(df2[q_cols[4]], errors="coerce") != 1).astype(int)    # 1 treated as No
    df2["sim_conf"] = pd.to_numeric(df2[q_cols[5]], errors="coerce")
    return df2


# -------------------------
# Module 5: Predictive modeling + diagnostics
# -------------------------

def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    X_num = X.astype(float).copy()
    out = []
    for i, col in enumerate(X_num.columns):
        out.append((col, float(variance_inflation_factor(X_num.values, i))))
    return pd.DataFrame(out, columns=["Predictor", "VIF"]).sort_values("VIF", ascending=False)


def fit_ols_statsmodels(df: pd.DataFrame) -> Tuple[sm.regression.linear_model.RegressionResultsWrapper, pd.DataFrame, pd.DataFrame]:
    X = df[
        [
            "knowledge_idx", "attitudes_idx", "selfeff_idx", "barriers_idx", "support_idx",
            "grade", "gender", "training_yes", "simexp_any", "sim_conf",
        ]
    ].copy()
    y = df["intent_idx"].copy()

    Xc = sm.add_constant(X)
    model = sm.OLS(y, Xc, missing="drop").fit()

    ci = model.conf_int()
    table = pd.DataFrame(
        {
            "Predictor": model.params.index,
            "B": model.params.values,
            "SE": model.bse.values,
            "t": model.tvalues.values,
            "p": model.pvalues.values,
            "95% CI (low)": ci[0].values,
            "95% CI (high)": ci[1].values,
        }
    )
    table = table[table["Predictor"] != "const"].copy()

    fit = pd.DataFrame(
        [
            {
                "N": int(model.nobs),
                "R²": float(model.rsquared),
                "Adj. R²": float(model.rsquared_adj),
                "F": float(model.fvalue) if model.fvalue is not None else np.nan,
                "Model p": float(model.f_pvalue) if model.f_pvalue is not None else np.nan,
            }
        ]
    )

    return model, table, fit


# -------------------------
# Explainability: SHAP
# -------------------------

def shap_explain_linear(df: pd.DataFrame, out_prefix: str) -> pd.DataFrame:
    """
    Fit scikit-learn LinearRegression on the same predictors as OLS,
    then compute SHAP values and save summary plots.
    """
    features = [
        "knowledge_idx", "attitudes_idx", "selfeff_idx", "barriers_idx", "support_idx",
        "grade", "gender", "training_yes", "simexp_any", "sim_conf",
    ]
    X = df[features].astype(float).to_numpy()
    y = df["intent_idx"].astype(float).to_numpy()

    lr = LinearRegression()
    lr.fit(X, y)

    # SHAP < 0.41 uses deprecated numpy aliases on newer numpy
    if not hasattr(np, "bool"):
        np.bool = np.bool_  # type: ignore[attr-defined]

    import shap  # noqa: F401

    explainer = shap.LinearExplainer(lr, X, feature_perturbation="interventional")
    shap_values = explainer(X)

    mean_abs = np.abs(shap_values.values).mean(axis=0)
    imp = pd.DataFrame({"Feature": features, "MeanAbsSHAP": mean_abs}).sort_values("MeanAbsSHAP", ascending=False)

    plt.figure()
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(f"{out_prefix}shap_summary.png", dpi=300)
    plt.close()

    plt.figure()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(f"{out_prefix}shap_bar.png", dpi=300)
    plt.close()

    imp.to_csv(f"{out_prefix}shap_feature_importance.csv", index=False)
    return imp


# -------------------------
# Module 6: Trend mining
# -------------------------

def year_level_means(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["knowledge_idx", "attitudes_idx", "selfeff_idx", "barriers_idx", "support_idx", "intent_idx"]
    return df.groupby("grade")[cols].mean().rename_axis("Year").reset_index()


# -------------------------
# Reporting helpers
# -------------------------

def build_table2_sample_characteristics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def freq(series: pd.Series, name: str, labels: Optional[Dict] = None):
        counts = series.value_counts(dropna=False).sort_index()
        total = counts.sum()
        for k, v in counts.items():
            lab = labels.get(k, str(k)) if labels else str(k)
            rows.append([name, lab, int(v), round(float(v) / float(total) * 100, 1)])

    freq(df["grade"], "Grade level (Q1)")
    freq(df["gender"], "Gender (Q2)")
    freq(df["training_yes"], "Prior green-building course/training (Q3 recode)", {0: "No", 1: "Yes"})
    freq(df["simexp_any"], "Prior simulation experience (Q4 recode)", {0: "No", 1: "Any experience"})

    tab = pd.DataFrame(rows, columns=["Variable", "Category", "n", "%"])
    tab = pd.concat(
        [
            tab,
            pd.DataFrame(
                [
                    {
                        "Variable": "Simulation confidence (Q5)",
                        "Category": f"{df['sim_conf'].mean():.2f} ± {df['sim_conf'].std(ddof=1):.2f}",
                        "n": int(df.shape[0]),
                        "%": np.nan,
                    },
                    {
                        "Variable": "Response time (seconds)",
                        "Category": f"{df['resp_seconds'].mean():.1f} ± {df['resp_seconds'].std(ddof=1):.1f}",
                        "n": int(df.shape[0]),
                        "%": np.nan,
                    },
                ]
            ),
        ],
        ignore_index=True,
    )
    return tab


def build_table3_reliability(item_cols: Dict[str, List[str]], df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scale, cols in item_cols.items():
        rows.append([scale, ", ".join(cols), cronbach_alpha(df[cols])])

    overall_cols = []
    for qn in range(6, 35):
        if qn == 14:
            overall_cols.append("Q14R")
        elif qn == 20:
            overall_cols.append("Q20R")
        else:
            overall_cols.append(next(c for c in df.columns if re.match(rf"^{qn}[、\.]", str(c))))
    rows.append(["Overall (Q6–Q34)", ", ".join(overall_cols), cronbach_alpha(df[overall_cols])])

    tab = pd.DataFrame(rows, columns=["Scale", "Items (columns)", "Cronbach's α"])
    tab["Cronbach's α"] = tab["Cronbach's α"].round(3)
    return tab


# -------------------------
# Orchestration
# -------------------------

def run_pipeline(cfg: PipelineConfig) -> None:
    # M1
    df_raw = load_wenjuanxing_xlsx(cfg)
    q_cols = map_question_number_to_col(df_raw)

    # M2
    df_q = apply_quality_filters(df_raw, q_cols, cfg)

    # M4
    df_feat, item_cols = build_constructs(df_q, q_cols)
    df_feat = build_controls(df_feat, q_cols)

    # Tables
    table2 = build_table2_sample_characteristics(df_feat)
    table3 = build_table3_reliability(item_cols, df_feat)

    # M5
    _, table4, fit = fit_ols_statsmodels(df_feat)

    X_for_vif = df_feat[
        [
            "knowledge_idx", "attitudes_idx", "selfeff_idx", "barriers_idx", "support_idx",
            "grade", "gender", "training_yes", "simexp_any", "sim_conf",
        ]
    ].copy()
    vif = compute_vif(X_for_vif)

    # Explainability
    shap_imp = shap_explain_linear(df_feat, cfg.output_prefix)

    # M6
    trends = year_level_means(df_feat)

    # Save outputs
    df_feat.to_excel(f"{cfg.output_prefix}cleaned_data.xlsx", index=False)
    table2.to_csv(f"{cfg.output_prefix}Table2_sample_characteristics.csv", index=False)
    table3.to_csv(f"{cfg.output_prefix}Table3_reliability.csv", index=False)
    table4.to_csv(f"{cfg.output_prefix}Table4_regression.csv", index=False)
    fit.to_csv(f"{cfg.output_prefix}Model_fit.csv", index=False)
    vif.to_csv(f"{cfg.output_prefix}VIF.csv", index=False)
    trends.to_csv(f"{cfg.output_prefix}Year_level_means.csv", index=False)

    with pd.ExcelWriter(f"{cfg.output_prefix}outputs.xlsx", engine="openpyxl") as w:
        table2.to_excel(w, sheet_name="Table2", index=False)
        table3.to_excel(w, sheet_name="Table3", index=False)
        table4.to_excel(w, sheet_name="Table4", index=False)
        fit.to_excel(w, sheet_name="ModelFit", index=False)
        vif.to_excel(w, sheet_name="VIF", index=False)
        shap_imp.to_excel(w, sheet_name="SHAP_Importance", index=False)
        trends.to_excel(w, sheet_name="YearMeans", index=False)

    print("Pipeline completed.")
    print("Retained N:", df_feat.shape[0])
    print("Model fit:", fit.to_dict(orient="records")[0])
    print("Top SHAP features:", shap_imp.head(5).to_dict(orient="records"))


if __name__ == "__main__":
    cfg = PipelineConfig(
        xlsx_path="survey_data.xlsx",
        output_prefix="LA_",
        response_time_threshold_sec=120.0,
    )
    run_pipeline(cfg)
