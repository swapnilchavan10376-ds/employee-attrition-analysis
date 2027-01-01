# Employee attrition analysis and prediction

**Swapnil Chavan** · Python · SQLite · scikit-learn

Of 1,470 employees, **237 left (16.1%)**. The rate was 30.5% among employees working overtime and 10.4% among those who did not. Reviewing repeated overtime and improving support for new hires are two practical starting points for HR.

[Read the two-page report](Attrition_Report.pdf) · [Explore the executed notebook](Employee_Attrition.ipynb) · [View the ten SQL queries](queries.sql) · [Download the results workbook](results.xlsx)

![Employee exits, department rates and the monthly income distribution](overview.png)

## Findings and retention actions

The figures describe this dataset. There are no dates to establish an annual rate or a forecast horizon. Income is expressed in the original units.

| Finding | Action to test | Measure |
|---|---|---|
| **Overtime** · 127 of 416 employees working overtime left, compared with 110 of 1,054 without overtime. | Rotate extra shifts and review staffing on teams with recurring overtime. | Extra hours and subsequent exits in comparable teams |
| **Experience** · 43.9% left among employees with 0–2 years of experience, compared with 7.7% among those with over 20 years. | Assign a buddy and schedule onboarding reviews at 30, 60 and 90 days. | Six-month retention by prior experience |
| **Income** · Median monthly income was 3,202 for leavers and 5,204 for those who stayed. | Compare pay within similar roles, levels and experience bands. | Pay gaps and exits within each group |
| **Satisfaction** · Exit rates were 22.8% at the lowest job satisfaction rating and 11.3% at the highest. | Collect anonymous feedback, publish actions and repeat the survey. | Satisfaction and action completion |
| **Work-life balance** · 25 of the 80 people with the lowest rating left. | Pilot predictable shift schedules and regular workload reviews. | Share rating balance at 1 and subsequent attrition |
| **Department** · Sales had the highest rate (20.6%). Research & Development had the most exits (133). | Review Sales targets and territory coverage with the team. | Exit themes and the department rate |

![Attrition by overtime, satisfaction, balance, salary, experience and age](segments.png)

**Statistical check.** A Pearson chi-square test of independence between overtime and attrition gives χ²(1) = 89.04 and p ≈ 3.86 × 10⁻²¹. The rate ratio is 2.93, with an approximate 95% interval of 2.33–3.68. The test assumes independent observations. Role, experience and staffing may influence both overtime and exits, so a controlled pilot is needed to estimate any intervention effect.

## Model comparison

The stratified 80/20 split leaves **1,176 training records and 294 test records**. The training folds determine preprocessing, hyperparameters and decision cutoffs. Both models use the same split and the same positive class, `Attrition = Yes`.

| Held-out model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic regression** | **86.4%** | **58.5%** | 51.1% | 0.545 | **0.807** | **0.579** |
| Random forest | 83.7% | 49.2% | **66.0%** | **0.564** | 0.768 | 0.418 |
| Always predict “stayed” | 84.0% | 0.0% | 0.0% | 0.000 | 0.500 | 0.160 |

**Selection.** Logistic regression had the highest mean average precision in five-fold training validation (0.674 vs 0.559). This metric focuses on ranking the minority class across cutoffs. The selected model identified 24 of 47 exits with 17 false positives. The forest identified 31 with 32 false positives. The forest offers higher recall if missed exits are more costly. The majority baseline flags nobody, so its undefined precision is reported as zero.

![Test ROC and precision-recall curves with confusion matrices](evaluation.png)

### Example prediction

The [prediction output](prediction.json) records the supplied profile, the actual model inputs, the estimated probability and each feature's contribution.

| Input or output | Value |
|---|---|
| Supplied profile | Age 28, Sales, five years of experience, three years at the company, three years since promotion, satisfaction 2, work-life balance 2, overtime Yes |
| Income adjustment | 35,000 exceeds the training range of 1,009–19,973. The model uses 4,730, the median for 94 Sales training records with 3–7 years of experience. Other unspecified fields use the same group's medians or modes. |
| Selected model | Logistic regression, regularisation parameter C = 1 |
| Prediction | **Yes** at **36.92%**, just above the **35.84%** cutoff selected using out-of-fold training predictions |
| Largest upward contributions | Overtime, promotion gap and department, measured relative to the mean training log-odds |

The cutoff maximises training out-of-fold F1. A “Yes” classification can therefore occur below 50%. The example is close to the cutoff and depends on assumed inputs. The model is for analysis only. Never use a score alone to make decisions about an employee.

## Reproduce the assessment

Use **Python 3.12**. Run these commands in a terminal.

```bash
git clone https://github.com/swapnilchavan10376-ds/employee-attrition-analysis.git
cd employee-attrition-analysis
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate.bat` in Windows Command Prompt, `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run the following commands.

```bash
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

The script reads the supplied CSV and rebuilds the cleaned data, charts, workbook, evaluation CSV and prediction JSON. It also creates a local SQLite database and a Joblib bundle containing the fitted pipeline, ordered feature list and cutoff. These two generated files are excluded from version control. The PDF and notebook are saved submission snapshots.

For an interactive walkthrough, run `python -m pip install jupyterlab` followed by `python -m jupyterlab Employee_Attrition.ipynb` from the repository root. The notebook uses the same Python modules as the script. To run the queries separately, open the generated `attrition.sqlite` in a SQLite client and execute [queries.sql](queries.sql) against the `employees` table.

### Reuse the locally trained model

Run this snippet after building the project. It loads the model you generated locally and applies its saved cutoff to the worked example.

```python
import json
from pathlib import Path
import joblib
import pandas as pd

bundle = joblib.load("attrition.joblib")
example = json.loads(Path("prediction.json").read_text(encoding="utf-8"))
row = pd.DataFrame([example["used"]])[bundle["features"]]
probability = bundle["pipeline"].predict_proba(row)[0, 1]
label = "Yes" if probability >= bundle["threshold"] else "No"
print(label, f"{probability:.2%}")
```

## Implementation notes

- **Data quality.** The [original CSV](WA_Fn-UseC_-HR-Employee-Attrition.csv) has 35 fields, no missing values and no duplicate rows. The [cleaned CSV](employees_clean.csv) drops three constants and adds four fixed bands for age, income, experience and promotion gap. Potential outliers are flagged with the 1.5 × IQR rule and retained when plausible. Employee numbers are used for SQL only.
- **Preprocessing.** Median imputation and standardisation for numeric features, most-frequent imputation and one-hot encoding for categories. The pipeline fits those steps within each training fold. The random seed is 42.
- **Tuning.** GridSearchCV compares four regularisation strengths and four forest settings. After model selection by average precision, each cutoff is chosen using training-fold predictions. Only the holdout scores assess the selected settings independently.
- **Interpretation.** The [correlation heatmap](correlations.png) shows why income and job level need care (r = 0.95). The workbook groups model terms by original field. It includes the full correlation matrix, descriptive statistics, group counts, hypothesis test, validation scores and subgroup error rates.
- **Limitations.** Age, gender and marital status are excluded from prediction. Other variables can still act as proxies. The smallest age group has three test exits. Check subgroup errors, probability calibration and stability on newer data before any operational use.

## Submission files

| Purpose | Files |
|---|---|
| Walkthrough and findings | [Notebook](Employee_Attrition.ipynb) · [Report](Attrition_Report.pdf) |
| Python implementation | [Analysis](analysis.py) · [Charts](charts.py) · [Tests](test_analysis.py) · [Dependencies](requirements.txt) |
| Data and SQL | [Original](WA_Fn-UseC_-HR-Employee-Attrition.csv) · [Cleaned](employees_clean.csv) · [SQL](queries.sql) · [Full results](results.xlsx) |
| Figures | [Overview](overview.png) · [Group comparisons](segments.png) · [Correlations](correlations.png) · [Evaluation](evaluation.png) |
| Machine learning outputs | [Metrics](metrics.csv) · [Sample prediction](prediction.json) |

**Dataset reference** · [IBM HR Analytics Employee Attrition & Performance on Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset). The analysis uses the CSV supplied with the assessment.
