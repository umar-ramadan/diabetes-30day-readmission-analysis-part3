# 🏥 30-Day Hospital Readmission Risk Analysis Among Patients with Diabetes (Part 3)

## Predicting 30-Day Readmission with Binary Logistic Regression on 100,111 Inpatient Encounters from 130 US Hospitals in Python

This project builds on [Part 1](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part1) (univariable GEE) and [Part 2](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part2) (multivariable GEE). Part 3 tests whether the same factors can flag higher-risk patients.

- **Overall 30-Day Readmission Rate:** `11.34%`
- **Factors in the Model:** `30`
- **Test Set:** `20,011` encounters from `14,088` patients not seen in training
- **Accuracy:** `0.665`
- **Precision:** `0.181`
- **Recall:** `0.551`
- **F1 Score:** `0.273`
- **AUC:** `0.655` (modest)
- **Tools:** Python (`pandas`, `NumPy`, `scikit-learn`, `Matplotlib`) in Jupyter Notebook
- **Data Source:** [UCI Machine Learning Repository — Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

<img width="755" height="671" alt="part3_confusion_matrix" src="https://github.com/user-attachments/assets/50b8f230-8022-484c-9429-f7818842b675" />

## Business Problem
Hospitals cannot give the same level of follow-up to every patient. Knowing which factors are linked to readmission is not enough. The question is whether they can identify, before patients return, who is at higher risk.

## Project Objective
To build and test a binary logistic regression model that uses information known by discharge to flag diabetic patients at higher risk of 30-day readmission, and to measure how well it works on patients it has not seen.

### Key Findings
1. **Readmissions found:** The model flagged `1,257` of `2,280` readmissions in the test set (**recall 55%**) and missed `1,023`.
2. **False alarms:** About **18%** of flagged encounters were readmitted, compared with **11%** overall. `5,682` flags were false alarms.
3. **Workload:** About **35%** of test encounters were flagged.
4. **No serious overfitting:** AUC was `0.676` in training and `0.655` in testing.
5. **Balancing matters:** Without class balancing, accuracy rose to `0.886` but the model found **less than 1%** of readmissions.
6. **Agreement with Part 2:** All `13` compared categories point in the same direction.

<img width="1333" height="717" alt="part3_top_risk_factors" src="https://github.com/user-attachments/assets/3f02d6d2-5e3e-4e0a-8c0f-f899e5c71868" />


*Note: these odds ratios come from the model's coefficients. There are no p-values or confidence intervals, and small groups can look extreme.*

## Project Files
1. **Full Project Report (PDF):** 15-page report with tables and charts — [View File](Diabetes_Readmission_Analysis_Report_Part3.pdf)
2. **Jupyter Notebook (`.ipynb`):** Model training and evaluation — [View File](Diabetes_Readmission_Analysis_Code_Part3.ipynb)
3. **Cleaned Data (`.csv`):** Prepared in Part 1 — [View File](https://github.com/umar-ramadan/diabetes-30day-readmission-analysis-part1/blob/main/cleaned_diabetic_data.csv)

<details>
<summary>Methodology</summary>

- **Variables:** The same 30 categorical factors and reference categories as Parts 1 and 2.
- **Split:** 80% of patients for training and 20% for testing with `GroupShuffleSplit`, so no patient is in both.
- **Model:** scikit-learn `LogisticRegression` with `class_weight="balanced"`. The risk score ranks patients and is not the real chance of readmission.
- **Evaluation:** Accuracy, precision, recall, F1 score, AUC and a confusion matrix.

</details>

<details>
<summary>Recommendations</summary>

1. Use a flag only to decide whom to review first, together with clinical judgement. Never withhold follow-up because a patient is not flagged.
2. Keep the Part 2 priorities: previous inpatient admissions, discharge destination, previous emergency visits and number of diagnoses.
3. Check staff capacity, since about 35% of encounters are flagged.
4. Do not use the model for real care until it has been reviewed and tested on recent local data.

For details, see the [PDF report](Diabetes_Readmission_Analysis_Report_Part3.pdf), page 12.

</details>

<details>
<summary>Limitations</summary>

- **I am not a data scientist:** I used one simple model with default settings and did not tune it.
- **Modest performance:** Many readmissions are missed and there are many false alarms.
- **One split:** Results come from one train and test split.
- **No outside test:** The test patients come from the same dataset.
- **Fairness not checked:** Performance was not compared across patient groups.
- **Old, US data:** 1999–2008 data may not reflect current care or other countries, including Nigeria.

</details>

<details>
<summary>Next Steps</summary>

- **Expert review:** Work with a data scientist to tune the model and compare other models.
- **Better testing:** Use cross-validation by patient and test on recent data from another hospital.
- **Power BI dashboard:** Present the findings on one screen for managers.

</details>

## Contact
**Nrs Umar Ramadan** — Healthcare Data Analyst | Registered Nurse
- **Email:** [umarramadan206@gmail.com](mailto:umarramadan206@gmail.com)
- **LinkedIn:** [Umar Ramadan](https://www.linkedin.com/in/umar-ramadan-b11a1a445)
