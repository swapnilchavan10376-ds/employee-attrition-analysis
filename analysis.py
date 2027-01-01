"""Rebuild the IBM employee attrition analysis. Run with Python 3.12."""
from pathlib import Path
import json
import sqlite3
import re

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
SEED = 42
CONSTANTS = ["EmployeeCount", "Over18", "StandardHours"]
TEXT = ["Attrition", "BusinessTravel", "Department", "EducationField", "Gender",
        "JobRole", "MaritalStatus", "Over18", "OverTime"]
# Fixed cut points are defined in dataset units, independently of observed outcomes.
BANDS = {
    "AgeBand": ("Age", [25, 35, 45, 55], ["18–24", "25–34", "35–44", "45–54", "55+"]),
    "IncomeBand": ("MonthlyIncome", [3000, 6000, 10000],
                   ["<3,000", "3,000–5,999", "6,000–9,999", "10,000+"]),
    "ExperienceBand": ("TotalWorkingYears", [3, 6, 11, 21],
                       ["0–2", "3–5", "6–10", "11–20", "21+"]),
    "PromotionGap": ("YearsSinceLastPromotion", [1, 3, 6], ["0", "1–2", "3–5", "6+"]),
}
SEGMENTS = ["Department", "OverTime", "JobSatisfaction", "WorkLifeBalance",
            "ExperienceBand", "IncomeBand", "AgeBand", "PromotionGap"]
# Exclude IDs, demographic attributes and arbitrary rate fields from the model.
NUM = [
    "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany", "YearsSinceLastPromotion",
    "JobSatisfaction", "WorkLifeBalance", "EnvironmentSatisfaction", "JobInvolvement",
    "DistanceFromHome", "NumCompaniesWorked", "TrainingTimesLastYear", "JobLevel",
    "RelationshipSatisfaction", "YearsInCurrentRole", "YearsWithCurrManager",
    "PercentSalaryHike", "StockOptionLevel",
]
CAT = ["Department", "OverTime", "JobRole", "BusinessTravel", "IncomeBand",
       "ExperienceBand", "PromotionGap"]
FEATURES = NUM + CAT


def engineer(df):
    """Use the same deterministic features for historical and new records."""
    out = df.copy()
    for name, (source, breaks, labels) in BANDS.items():
        if source in out:
            out[name] = pd.cut(out[source], [-np.inf, *breaks, np.inf],
                               labels=labels, right=False)
    return out


def prepare(raw):
    df = raw.copy()
    for col in df:
        if col in TEXT:
            df[col] = df[col].str.strip().replace("", np.nan)
        else:
            df[col] = pd.to_numeric(df[col], errors="raise")
    df = df.drop_duplicates().dropna(subset=["Attrition"]).reset_index(drop=True)
    if df.EmployeeNumber.isna().any() or not df.EmployeeNumber.is_unique:
        raise ValueError("Resolve missing or conflicting employee IDs before splitting.")
    if set(df.Attrition) != {"Yes", "No"}:
        raise ValueError("The target must use Yes and No.")
    if (df[CONSTANTS].nunique() > 1).any():
        raise ValueError("An expected constant now varies. Review the input schema.")
    if ((df.YearsAtCompany > df.TotalWorkingYears) |
            (df.YearsSinceLastPromotion > df.YearsAtCompany) | (df.MonthlyIncome <= 0)).any():
        raise ValueError("Check income, tenure, experience and promotion fields.")
    # Keep IDs for the SQL tasks. Fit imputers only inside the training pipeline.
    return engineer(df.drop(columns=CONSTANTS))


def describe(raw, df):
    audit = pd.DataFrame({"dtype": raw.dtypes.astype(str), "missing": raw.isna().sum(),
                          "distinct": raw.nunique(), "role": "analysis only"})
    audit.loc[NUM + [x for x in CAT if x in raw], "role"] = "model input"
    audit.loc[CONSTANTS, "role"] = "constant, dropped"
    audit.loc["EmployeeNumber", "role"] = "SQL identifier"
    audit.loc["Attrition", "role"] = "target"
    numeric = df.select_dtypes(include="number").drop(columns="EmployeeNumber")
    stats = numeric.describe().T.rename(columns={"25%": "Q1", "50%": "median", "75%": "Q3"})
    stats["variance"] = numeric.var(ddof=1)
    stats["mode"] = [", ".join(map(str, numeric[c].mode())) for c in numeric]
    stats["IQR"] = stats.Q3 - stats.Q1
    stats["lower_fence"] = stats.Q1 - 1.5 * stats.IQR
    stats["upper_fence"] = stats.Q3 + 1.5 * stats.IQR
    stats["flagged"] = ((numeric < stats.lower_fence) | (numeric > stats.upper_fence)).sum()
    corr = numeric.assign(Attrition=df.Attrition.eq("Yes").astype(int),
                          OverTime=df.OverTime.eq("Yes").astype(int)).corr()
    return audit, stats, corr


def sql_results(df, db_path=ROOT / "attrition.sqlite"):
    """Run the actual SQL submission and keep the full row sets for export."""
    queries = re.split(r"(?m)(?=^-- Q\d\d )", (ROOT / "queries.sql").read_text("utf-8"))[1:]
    results = {}
    connection = sqlite3.connect(str(db_path))
    try:
        df.to_sql("employees", connection, index=False, if_exists="replace")
        for query in queries:
            key = query.split()[1]
            results[key] = pd.read_sql_query(query, connection)
    finally:
        connection.close()
    if len(results) != 10:
        raise ValueError("Expected exactly 10 SQL results.")
    return results


def group_rates(df, field):
    groups = df.groupby(field, observed=True).Attrition
    table = groups.agg(employees="size", exits=lambda s: s.eq("Yes").sum())
    table["rate"] = table.exits / table.employees
    return table


def overtime_test(df):
    """Pearson's independence test plus an approximate 95% risk-ratio interval."""
    counts = pd.crosstab(df.OverTime, df.Attrition).loc[["Yes", "No"], ["Yes", "No"]]
    chi2, p, dof, expected = chi2_contingency(counts, correction=False)
    (a, b), (c, d) = counts.to_numpy()
    ratio = (a / (a + b)) / (c / (c + d))
    se = np.sqrt(1/a - 1/(a+b) + 1/c - 1/(c+d))
    low, high = np.exp(np.log(ratio) + np.array([-1, 1]) * 1.96 * se)
    return dict(chi_square=chi2, df=dof, p_value=p, min_expected=expected.min(),
                risk_ratio=ratio, ci_lower=low, ci_upper=high)


def pipeline(estimator):
    numerical = Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", numerical, NUM), ("cat", categorical, CAT)])
    return Pipeline([("preprocess", pre), ("model", estimator)])


def split(df):
    target = df.Attrition.eq("Yes").astype(int)
    return train_test_split(df[FEATURES], target, test_size=0.2, stratify=target,
                            random_state=SEED)


def train(x, y):
    """Rank by validation average precision. Fix cutoffs before opening the test set."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    candidates = {
        "Logistic regression": (LogisticRegression(max_iter=2000, random_state=SEED),
                                {"model__C": [0.01, 0.1, 1, 10]}),
        "Random forest": (RandomForestClassifier(n_estimators=200, random_state=SEED,
                                                  n_jobs=1),
                          {"model__max_depth": [6, None], "model__min_samples_leaf": [2, 6]}),
    }
    models, rows = {}, []
    for name, (classifier, grid) in candidates.items():
        search = GridSearchCV(pipeline(classifier), grid, scoring="average_precision",
                              cv=cv, return_train_score=True, error_score="raise")
        search.fit(x, y)
        model = search.best_estimator_
        oof = cross_val_predict(model, x, y, cv=cv, method="predict_proba")[:, 1]
        precision, recall, thresholds = precision_recall_curve(y, oof)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        best = np.argmax(f1[:-1])
        cutoff = float(thresholds[best])
        models[name] = (model, cutoff)
        scores, idx = search.cv_results_, search.best_index_
        rows.append(dict(model=name, train_AP=scores["mean_train_score"][idx],
                         cv_AP=search.best_score_, cv_sd=scores["std_test_score"][idx],
                         threshold=cutoff, oof_F1=f1[best], settings=str(search.best_params_)))
    summary = pd.DataFrame(rows).set_index("model").sort_values("cv_AP", ascending=False)
    return models, summary, summary.index[0]


def evaluate(models, x, y, train_rate):
    rows, predictions = [], {}
    for name in [*models, "Majority baseline"]:
        if name in models:
            model, threshold = models[name]
            prob = model.predict_proba(x)[:, 1]
        else:
            prob, threshold = np.full(len(y), train_rate), 0.5
        pred = (prob >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(dict(model=name, threshold=threshold, accuracy=accuracy_score(y, pred),
                         precision=precision_score(y, pred, zero_division=0),
                         recall=recall_score(y, pred, zero_division=0),
                         F1=f1_score(y, pred, zero_division=0), ROC_AUC=roc_auc_score(y, prob),
                         AP=average_precision_score(y, prob), Brier=brier_score_loss(y, prob),
                         TN=tn, FP=fp, FN=fn, TP=tp))
        predictions[name] = (prob, pred)
    return pd.DataFrame(rows).set_index("model"), predictions


def group_audit(test, y, pred):
    audit = test[["Gender", "AgeBand"]].copy()
    audit["predicted"] = pred
    audit["actual"] = y
    rows = []
    for field in ["Gender", "AgeBand"]:
        for group, sample in audit.groupby(field, observed=True):
            tn, fp, fn, tp = confusion_matrix(sample.actual, sample.predicted,
                                              labels=[0, 1]).ravel()
            rows.append(dict(field=field, group=group, n=len(sample), exits=tp+fn,
                             recall=tp/(tp+fn) if tp+fn else np.nan,
                             false_positive_rate=fp/(fp+tn) if fp+tn else np.nan))
    return pd.DataFrame(rows)


def explain(model, x, sample):
    """Group one-hot and band terms back to raw variables, relative to training means."""
    if not isinstance(model["model"], LogisticRegression):
        raise TypeError("This coefficient explanation is specific to logistic regression.")
    pre = model["preprocess"]
    means = np.asarray(pre.transform(x).mean(axis=0)).ravel()
    example = np.asarray(pre.transform(sample)).ravel()
    weights = model["model"].coef_[0]
    enc = pre.named_transformers_["cat"]["encode"]
    fields = NUM + [col for col, levels in zip(CAT, enc.categories_) for _ in levels]
    names = [BANDS[col][0] if col in BANDS else col for col in fields]
    terms = pd.DataFrame({"feature": names, "log_odds": (example - means) * weights,
                          "importance": np.abs(weights) * np.asarray(
                              pre.transform(x).std(axis=0)).ravel()})
    grouped = terms.groupby("feature").sum().sort_values("importance", ascending=False)
    base = model["model"].intercept_[0] + means @ weights
    np.testing.assert_allclose(base + grouped.log_odds.sum(), model.decision_function(sample)[0])
    return grouped, base


def sample_prediction(models, selected, x):
    model, threshold = models[selected]
    supplied = dict(Age=28, Department="Sales", MonthlyIncome=35000, TotalWorkingYears=5,
                    YearsAtCompany=3, JobSatisfaction=2, WorkLifeBalance=2,
                    OverTime="Yes", YearsSinceLastPromotion=3)
    peers = x[x.Department.eq("Sales") & x.TotalWorkingYears.between(3, 7)]
    record = supplied.copy()
    limits = [int(x.MonthlyIncome.min()), int(x.MonthlyIncome.max())]
    if not limits[0] <= record["MonthlyIncome"] <= limits[1]:
        record["MonthlyIncome"] = int(peers.MonthlyIncome.median())
    for name in FEATURES:
        if name not in record and name not in BANDS:
            record[name] = (int(peers[name].median()) if name in NUM
                            else str(peers[name].mode().iat[0]))
    sample = engineer(pd.DataFrame([record]))[FEATURES]
    probability = float(model.predict_proba(sample)[0, 1])
    result = dict(model=selected, supplied=supplied, training_income_range=limits,
                  reference_group="Sales with 3–7 years of experience in training",
                  reference_count=len(peers), used=sample.to_dict("records")[0],
                  probability=probability, threshold=threshold,
                  predicted_attrition="Yes" if probability >= threshold else "No",
                  note="Income replaced by peer median. Other missing inputs use peer medians "
                       "or modes. Age excluded. This is an illustrative scenario only.")
    if isinstance(model["model"], LogisticRegression):
        effects, base = explain(model, x, sample)
        result["mean_training_log_odds"] = float(base)
        result["contributions_log_odds"] = effects.log_odds.sort_values(ascending=False).to_dict()
    else:
        # Group tree importances by original input for an alternative training outcome.
        enc = model["preprocess"].named_transformers_["cat"]["encode"]
        fields = NUM + [c for c, levels in zip(CAT, enc.categories_) for _ in levels]
        names = [BANDS[c][0] if c in BANDS else c for c in fields]
        effects = pd.DataFrame({"importance": model["model"].feature_importances_},
                               index=names).groupby(level=0).sum().sort_values(
                                   "importance", ascending=False)
    return result, effects


def export_tables(tables):
    """Build a filterable workbook with one sheet per query and analysis table."""
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    from openpyxl.formatting.rule import ColorScaleRule

    with pd.ExcelWriter(ROOT / "results.xlsx", engine="openpyxl") as writer:
        for title, frame in tables.items():
            frame.to_excel(writer, sheet_name=title, index=False)
            sheet = writer.sheets[title]
            sheet.freeze_panes = "B2"
            sheet.sheet_view.showGridLines = False
            sheet.auto_filter.ref = sheet.dimensions
            sheet.sheet_properties.pageSetUpPr.fitToPage = True
            sheet.page_setup.orientation = "landscape"
            sheet.page_setup.fitToWidth = 1
            sheet.page_setup.fitToHeight = 0
            sheet.sheet_properties.tabColor = "08796F" if title.startswith("Q") else "245479"
            sheet.row_dimensions[1].height = 26
            for col in sheet.columns:
                label = col[0].value
                letter = col[0].column_letter
                width = max(len(str(c.value)) for c in col if c.value is not None) + 5
                sheet.column_dimensions[letter].width = min(65, max(13, width))
                for cell in col:
                    if cell.row == 1:
                        cell.font = Font(name="Calibri", bold=True, color="FFFFFF")
                        cell.fill = PatternFill("solid", fgColor="142E43")
                        cell.alignment = Alignment(vertical="center")
                    elif cell.row % 2 == 0:
                        cell.fill = PatternFill("solid", fgColor="ECF5F4")
                    if isinstance(cell.value, float):
                        if label in ["rate", "accuracy", "precision", "recall", "false_positive_rate"]:
                            cell.number_format = "0.00%"
                        elif label == "p_value":
                            cell.number_format = "0.000E+00"
                        else:
                            cell.number_format = "#,##0.0000"
            if title == "Correlations":
                last = get_column_letter(sheet.max_column)
                sheet.conditional_formatting.add(f"B2:{last}{sheet.max_row}", ColorScaleRule(
                    start_type="num", start_value=-1, start_color="EB977A",
                    mid_type="num", mid_value=0, mid_color="FFFFFF",
                    end_type="num", end_value=1, end_color="64C5B5"))


def run():
    import charts

    raw = pd.read_csv(SOURCE)
    print("Source dimensions", raw.shape)
    print(raw.head().to_string(), raw.tail().to_string(), sep="\n")
    print("Missing cells", raw.isna().sum().sum(), "duplicate rows", raw.duplicated().sum())
    print("Numeric columns", raw.select_dtypes(include="number").columns.tolist())
    print("Categorical columns", raw.select_dtypes(exclude="number").columns.tolist())
    print(raw.Attrition.value_counts(), raw.Attrition.value_counts(normalize=True))
    df = prepare(raw)
    df.to_csv(ROOT / "employees_clean.csv", index=False)
    audit, stats, corr = describe(raw, df)
    print(stats.to_string())
    queries = sql_results(df)
    for name, table in queries.items():
        print(name, len(table), "rows", table.head(10).to_string(index=False), sep="\n")
    rates = {field: group_rates(df, field) for field in SEGMENTS}
    segments = pd.concat([table.rename_axis("group").reset_index().assign(field=field)
                          for field, table in rates.items()], ignore_index=True)
    test_stats = overtime_test(df)
    print(segments.to_string(index=False), test_stats, sep="\n")
    charts.overview(df, rates)
    charts.segments(df, rates)
    charts.heatmap(corr)

    x_train, x_test, y_train, y_test = split(df)
    models, cv, selected = train(x_train, y_train)
    scores, predictions = evaluate(models, x_test, y_test, y_train.mean())
    charts.validation(y_test, scores, predictions)
    scores.to_csv(ROOT / "metrics.csv", float_format="%.8f")
    groups = group_audit(df.loc[x_test.index], y_test, predictions[selected][1])
    sample, effects = sample_prediction(models, selected, x_train)
    (ROOT / "prediction.json").write_text(json.dumps(sample, indent=2, ensure_ascii=False)
                                          + "\n", encoding="utf-8")
    # Model artifact is generated locally so there is no need to trust a downloaded pickle.
    joblib.dump(dict(pipeline=models[selected][0], threshold=models[selected][1],
                     features=FEATURES, selected=selected), ROOT / "attrition.joblib", compress=3)
    print(cv.to_string(), scores.to_string(), groups.to_string(), sep="\n")
    print("Selected", selected, "Prediction", sample["predicted_attrition"], sample["probability"])
    query_names = re.findall(r"^-- (Q\d\d) (.*)$", (ROOT / "queries.sql").read_text("utf-8"), re.M)
    index = pd.DataFrame([(k, title, len(queries[k])) for k, title in query_names],
                         columns=["Query sheet", "Question", "Rows returned"])
    tables = {
        "SQL index": index, **queries, "Segments": segments[
            ["field", "group", "employees", "exits", "rate"]],
        "Schema": audit.rename_axis("column").reset_index(),
        "Statistics": stats.rename_axis("column").reset_index(),
        "Correlations": corr.rename_axis("column").reset_index(),
        "Overtime test": pd.DataFrame([test_stats]), "CV": cv.reset_index(),
        "Holdout": scores.reset_index(), "Group audit": groups,
        "Model effects": effects.rename_axis("feature").reset_index(),
    }
    export_tables(tables)
    return selected


if __name__ == "__main__":
    run()
