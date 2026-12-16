# 🏥 Hospital Readmission Risk Analysis Among Patients with Diabetes (Part 3)

**Predictive Modelling with Binary Logistic Regression | Python & Clinical Analytics**  
*By Nrs Umar Ramadan — Healthcare / Clinical Data Analyst | Registered Nurse*

> **Disclaimer:** Builds on [Part 1](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part1) and [Part 2](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part2) using 100,114 de-identified inpatient encounters across 130 US hospitals (UCI Machine Learning Repository, 1999–2008). Demonstrates predictive modelling and odds-ratio evaluation; does not establish causality, constitute medical advice, or serve as a clinical decision tool.

---

## 📌 Executive Summary & Business Problem

Unplanned 30-day hospital readmissions strain bed capacity, increase operational costs, and erode patient satisfaction—damaging a hospital's community reputation, weakening trust, and hurting its ability to attract and retain new patients. While Parts 1 and 2 showed *which* factors and patient groups are associated with readmission (**11.34%** overall rate across **100,114 encounters**), hospitals need to know whether existing clinical and administrative records can reliably predict 30-day readmission before discharge.

Using **Python (pandas, NumPy, scikit-learn, Matplotlib)**, I trained a **binary logistic regression model** (`class_weight="balanced"`) on the **26 reliable, significant factors** from Part 1 (117 encoded/scaled columns), split **80/20 by patient** (`GroupShuffleSplit`: **80,039** train encounters across **56,351** patients; **20,075** test encounters across **14,088** patients):
* **Modest Predictive Power, Not a Stand-Alone Tool:** On unseen test encounters, the model achieved an **AUC of 0.657** (~0.66), **67.0% accuracy**, **54.1% recall** (1,247 of 2,305 readmissions caught), **18.3% precision** (1.6× the 11.5% test baseline, flagging 34% of encounters), and an **F1 score of 0.274**—with near-identical train vs. test performance showing no overfitting, just limited signal in the available features.
* **Earlier Drivers Hold After Adjustment:** **Discharge destination** and **previous inpatient admissions** remained the strongest signals alongside **neoplasms** as a secondary/additional diagnosis and **insulin dose changes**, while **length of stay**, **previous outpatient visits**, and **primary injury** lost independent impact once other factors were controlled.

---

## 📊 Model Performance & Key Odds Ratios (Test Set)

### Classification Performance (20,075 Unseen Test Encounters)

| Metric | Test Score | Train Score | Practical Meaning |
|---|---|---|---|
| **AUC** | **0.657** (~0.66) | 0.673 | Ranks readmitted encounters above non-readmitted ones ~66% of the time (0.50 = chance). |
| **Recall** | **54.1%** | 55.1% | Captures 1,247 of 2,305 actual 30-day readmissions; misses 1,058. |
| **Precision** | **18.3%** | 18.4% | 18.3% of flagged encounters (6,807 total, or 34% of test set) readmitted vs. 11.5% baseline. |
| **F1 Score** | **0.274** | 0.275 | Modest precision–recall balance under `balanced` class weighting and a 0.50 threshold. |
| **Accuracy** | **67.0%** | 67.2% | Below a naive all-"No" baseline (88.5%) due to intentional recall-focused weighting. |

### Strongest Adjusted Odds Ratios (All Other Factors Held Constant)

| Factor / Category | Comparison / Scale | Odds Ratio | Direction |
|---|---|---|---|
| **Discharge: Psychiatric hospital** | vs. Home | **4.85** | Much higher odds |
| **Discharge: Rehabilitation facility** | vs. Home | **4.03** | Much higher odds |
| **Discharge: Other inpatient institution** | vs. Home | **2.81** | Much higher odds |
| **Discharge: Short-term hospital** | vs. Home | **1.86** | Higher odds |
| **Discharge: Skilled nursing facility** | vs. Home | **1.58** | Higher odds |
| **Secondary diagnosis: Neoplasms** | vs. Circulatory | **1.45** | Higher odds |
| **Previous inpatient admissions** | Per +1 SD | **1.44** | Higher odds |
| **Additional diagnosis: Neoplasms** | vs. Circulatory | **1.34** | Higher odds |
| **Insulin dose decreased** | vs. Not prescribed | **1.21** | Slightly higher odds |
| **Number of diagnoses** | Per +1 SD | **1.12** | Slightly higher odds |
| **Previous emergency visits** | Per +1 SD | **1.08** | Small effect |
| **Discharge: Hospice at home** | vs. Home | **0.40** | Lower odds |
| **Age 0–10 years** | vs. 70–80 years | **0.37** | Lower odds |

*Note:* `scikit-learn` logistic regression outputs odds ratios without $p$-values or confidence intervals, and small subgroups (e.g., psychiatric hospital $n = 139$, Workers' compensation $n = 135$) warrant caution.

---

## 💡 Recommendations (For Quality Improvement & Further Study)

* **Do Not Rely on the Model Alone for Individual Care:** With an AUC of ~0.66, 18.3% precision, and 34% of encounters flagged, use the model cautiously rather than as a standalone clinical decision tool.
* **Prioritise High-Risk Discharges and Repeat Admissions:** Focus post-discharge planning on patients discharged to **psychiatric hospitals (OR 4.85)**, **rehabilitation facilities (OR 4.03)**, and **other inpatient institutions (OR 2.81)**, and on patients with **prior inpatient admissions (OR 1.44 per SD)**.
* **Monitor Insulin Adjustments and Neoplasm Comorbidities:** Maintain follow-up attention for patients with **insulin dose changes** (decreased OR **1.21**, increased OR **1.13**) or **neoplasms** as a secondary (**OR 1.45**) or additional (**OR 1.34**) diagnosis.
* **Deprioritise Factors That Drop Out After Adjustment:** Do not select patients using **length of stay (OR 1.00)**, **previous outpatient visits (OR 1.00)**, **primary injury (OR 0.87 vs. circulatory)**, **race (OR 0.98–1.02)**, or **admission type (elective OR 0.91)** when other factors are accounted for.
* **Calibrate Thresholds & Enrich Clinical Data:** Any future operational tool should tune decision thresholds to realistic follow-up capacity and incorporate richer clinical predictors beyond this historical dataset.

---

## 🛠️ Methodology & Reproducibility

* **Data & Feature Prep:** Used `cleaned_diabetic_data.csv` (**100,114 rows × 48 columns**, **70,439 patients**, **11.34%** 30-day readmission rate) from Part 1; grouped categories with $< 100$ encounters into `"Other (small groups)"`, one-hot encoded the 18 categorical factors (most common category as reference), and standardised the 8 numerical factors on the training set only (**117** total columns).
* **Patient-Grouped Split & Model:** Used `GroupShuffleSplit` (`random_state=42`) to hold out **20%** of patients in the test set, and fit `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`.

---

## 📂 Repository Deliverables

* 📄 **[Full Technical Report (11-Page PDF)](Diabetes_Readmission_Part3_Report.pdf)** — Complete evaluation metrics, confusion matrix, odds-ratio charts, and comparison with Parts 1 and 2.
* 📓 **[Jupyter Analysis Notebook](Diabetes_Readmission_Part3.ipynb)** — Reproducible Python workflow for data prep, patient-level splitting, logistic regression, and evaluation.
* 🔗 **Prior Project Parts:** [Part 1 (Hypothesis & Effect-Size Analysis)](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part1) | [Part 2 (Pairwise & Holm Correction)](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part2).

---

## 🚀 Limitations & Next Steps

* **Key Limitations:** Observational US data (1999–2008); no $p$-values or confidence intervals from scikit-learn; single 80/20 split; balanced weights with a 0.50 cutoff inflate false positives; feature selection drew on Part 1 findings; overlapping medication variables (`insulin`, `change`, `diabetesMed`).
* **Next Steps:**
  1. Explore **cross-validation**, alternative probability **cut-offs**, and **non-linear/tree-based models** to test whether predictive performance can improve.
  2. Build an interactive **Power BI dashboard** to communicate findings across Parts 1–3.

---

## ⚡ Quick Start

```bash
git clone [https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part3.git](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part3.git)
cd diabetes-30day
