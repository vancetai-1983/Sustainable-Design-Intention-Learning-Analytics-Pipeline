\# Sustainable Design Intention Learning Analytics Pipeline



This repository contains a reproducible learning-analytics pipeline for processing Wenjuanxing questionnaire exports and modeling architecture students’ sustainable design behavioral intention. The workflow implements automated data-quality screening, construct reliability estimation, feature engineering (including reverse-coded items), predictive modeling with regression diagnostics, year-level trend mining, and SHAP-based explainability.



\## What this repository provides

\- End-to-end pipeline from Wenjuanxing `.xlsx` export to publication-ready tables and figures.

\- Regression diagnostics (R², adjusted R², F-test, VIF) and SHAP explanations to support transparent reporting.

\- Consolidated outputs in a single Excel workbook for manuscript insertion.



\## Repository structure

\- `learning\_analytics\_pipeline.py`  

&nbsp; Main script implementing Modules 1–6 and SHAP explainability.

\- `survey\_data.xlsx`  

&nbsp; Wenjuanxing export used as input (include only if permitted by ethics/consent).  

\- `LA\_outputs.xlsx`  

&nbsp; Consolidated outputs (tables and key results).  

\- `LA\_shap\_summary.png`, `LA\_shap\_bar.png`  

&nbsp; SHAP explainability plots.



If you do not publish the raw data, replace `survey\_data.xlsx` with an anonymized dataset (recommended) or provide a synthetic example dataset plus a data dictionary.



\## Methods implemented (pipeline modules)

1\. \*\*Data ingestion\*\* (Wenjuanxing `.xlsx`)

2\. \*\*Data-quality assurance\*\* (attention-check and response-time filtering)

3\. \*\*Reliability modeling\*\* (Cronbach’s alpha)

4\. \*\*Feature engineering\*\* (reverse coding and construct composites)

5\. \*\*Predictive modeling\*\* (multiple linear regression + diagnostics + VIF)

6\. \*\*Trend mining\*\* (year-level cohort means)

7\. \*\*Explainability\*\* (SHAP feature contributions)



\## Requirements

\- Python 3.9+



Install dependencies:

```bash

pip install -r requirements.txt



