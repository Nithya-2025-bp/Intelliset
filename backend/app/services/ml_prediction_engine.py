import pandas as pd

from app.services.column_role_analyser import is_missing
from app.services.prediction_context_builder import build_prediction_context


MAX_SOURCE_VALUE_LENGTH = 200
MAX_SAMPLE_RESULTS = 25
MAX_PREDICTION_ROWS = 100
MAX_CANDIDATES = 5
AUTO_FILL_CONFIDENCE_THRESHOLD = 0.7
REVIEW_CONFIDENCE_THRESHOLD = 0.4


def get_sklearn():
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import SGDClassifier
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
    except ModuleNotFoundError:
        return {
            "error": "Missing dependency",
            "details": "scikit-learn is required for ML prediction. Install backend requirements and restart the API."
        }

    return {
        "TfidfVectorizer": TfidfVectorizer,
        "SGDClassifier": SGDClassifier,
        "train_test_split": train_test_split,
        "Pipeline": Pipeline
    }


def response_value(value):
    if is_missing(value):
        return ""

    text = str(value)

    if len(text) > MAX_SOURCE_VALUE_LENGTH:
        return text[:MAX_SOURCE_VALUE_LENGTH] + "..."

    return text


def normalize_target(value) -> str:
    return str(value).strip()


def build_source_values(row, helper_columns: list[dict]) -> dict:
    return {
        col["column"]: response_value(row[col["column"]])
        for col in helper_columns
        if col["column"] in row.index
    }


def build_feature_text(row, helper_columns: list[dict]) -> str:
    parts = []

    for col in helper_columns:
        column = col["column"]
        role = col["role"]

        if column not in row.index or is_missing(row[column]):
            continue

        value = str(row[column]).strip()

        if not value:
            continue

        parts.append(f"{column} {role} {value}")

    return " ".join(parts)


def build_ml_rows(df: pd.DataFrame, target_column: str, helper_columns: list[dict]):
    completed_rows = df[
        ~df[target_column].apply(is_missing)
    ].copy()

    missing_rows = df[
        df[target_column].apply(is_missing)
    ].copy()

    completed_rows["_ml_feature_text"] = completed_rows.apply(
        lambda row: build_feature_text(row, helper_columns),
        axis=1
    )

    missing_rows["_ml_feature_text"] = missing_rows.apply(
        lambda row: build_feature_text(row, helper_columns),
        axis=1
    )

    completed_rows["_ml_target"] = completed_rows[target_column].apply(normalize_target)

    return completed_rows, missing_rows


def get_completed_and_missing_rows(df: pd.DataFrame, target_column: str):
    completed_rows = df[
        ~df[target_column].apply(is_missing)
    ].copy()

    missing_rows = df[
        df[target_column].apply(is_missing)
    ].copy()

    return completed_rows, missing_rows


def add_ml_features(df: pd.DataFrame, helper_columns: list[dict]):
    featured_df = df.copy()
    featured_df["_ml_feature_text"] = featured_df.apply(
        lambda row: build_feature_text(row, helper_columns),
        axis=1
    )

    return featured_df


def sample_rows(df: pd.DataFrame, max_rows: int, random_seed: int):
    if len(df) <= max_rows:
        return df

    return df.sample(n=max_rows, random_state=random_seed)


def make_pipeline(sklearn_modules: dict, random_seed: int):
    TfidfVectorizer = sklearn_modules["TfidfVectorizer"]
    SGDClassifier = sklearn_modules["SGDClassifier"]
    Pipeline = sklearn_modules["Pipeline"]

    return Pipeline([
        ("features", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=2,
            max_features=75000,
            sublinear_tf=True
        )),
        ("classifier", SGDClassifier(
            loss="modified_huber",
            alpha=0.0001,
            max_iter=1000,
            tol=1e-3,
            random_state=random_seed,
            class_weight="balanced"
        ))
    ])


def top_candidates_from_scores(classes, scores, limit: int = MAX_CANDIDATES):
    indexed_scores = sorted(
        enumerate(scores),
        key=lambda item: item[1],
        reverse=True
    )[:limit]

    positive_scores = [max(score, 0) for _, score in indexed_scores]
    total_positive_score = sum(positive_scores)

    candidates = []

    for rank, (class_index, score) in enumerate(indexed_scores, start=1):
        positive_score = max(score, 0)
        confidence = (
            positive_score / total_positive_score
            if total_positive_score
            else 1 / len(indexed_scores)
        )

        candidates.append({
            "rank": rank,
            "value": str(classes[class_index]),
            "score": round(float(score), 3),
            "confidence": round(float(confidence), 3)
        })

    return candidates


def get_prediction_status(candidates: list[dict]) -> tuple[str, str]:
    if not candidates:
        return "LOW_CONFIDENCE", "The ML model did not return a candidate."

    confidence = candidates[0]["confidence"]

    if confidence >= AUTO_FILL_CONFIDENCE_THRESHOLD:
        return "HIGH_CONFIDENCE", "ML model is strongly confident in the top candidate."

    if confidence >= REVIEW_CONFIDENCE_THRESHOLD:
        return "REVIEW_RECOMMENDED", "ML model found a plausible candidate for human review."

    return "LOW_CONFIDENCE", "ML model confidence is low."


def evaluate_categorical_model(
    df: pd.DataFrame,
    target_column: str,
    max_train_rows: int = 50000,
    max_eval_rows: int = 5000,
    random_seed: int = 42
):
    sklearn_modules = get_sklearn()

    if "error" in sklearn_modules:
        return sklearn_modules

    context = build_prediction_context(df, target_column)

    if "error" in context:
        return context

    helper_columns = context["helper_columns"]
    completed_rows, _ = get_completed_and_missing_rows(df, target_column)

    if len(completed_rows) < 20:
        return {
            "error": "Not enough completed rows to train an ML model.",
            "completed_row_count": int(len(completed_rows))
        }

    completed_rows["_ml_target"] = completed_rows[target_column].apply(normalize_target)
    unique_target_count = completed_rows["_ml_target"].nunique()

    if unique_target_count < 2:
        return {
            "error": "Target column must contain at least two distinct values.",
            "unique_target_count": int(unique_target_count)
        }

    sampled_rows = sample_rows(
        completed_rows,
        max_train_rows + max_eval_rows,
        random_seed
    )

    train_test_split = sklearn_modules["train_test_split"]

    train_rows, eval_rows = train_test_split(
        sampled_rows,
        test_size=min(max_eval_rows, max(1, int(len(sampled_rows) * 0.2))),
        random_state=random_seed,
        shuffle=True
    )

    if len(train_rows) > max_train_rows:
        train_rows = sample_rows(train_rows, max_train_rows, random_seed)

    train_rows = add_ml_features(train_rows, helper_columns)
    eval_rows = add_ml_features(eval_rows, helper_columns)

    model = make_pipeline(sklearn_modules, random_seed)
    model.fit(train_rows["_ml_feature_text"], train_rows["_ml_target"])

    score_matrix = model.decision_function(eval_rows["_ml_feature_text"])
    classes = model.named_steps["classifier"].classes_

    if len(classes) == 2 and len(score_matrix.shape) == 1:
        score_matrix = pd.DataFrame({
            classes[0]: -score_matrix,
            classes[1]: score_matrix
        }).to_numpy()

    results = []
    top_1_correct = 0
    top_3_correct = 0
    status_summary = {
        "HIGH_CONFIDENCE": 0,
        "REVIEW_RECOMMENDED": 0,
        "LOW_CONFIDENCE": 0
    }

    for (row_index, row), scores in zip(eval_rows.iterrows(), score_matrix):
        actual_value = row["_ml_target"]
        candidates = top_candidates_from_scores(classes, scores)
        predicted_values = [candidate["value"] for candidate in candidates]
        predicted_value = predicted_values[0] if predicted_values else None
        status, reason = get_prediction_status(candidates)

        is_top_1_correct = predicted_value == actual_value
        is_top_3_correct = actual_value in predicted_values[:3]

        top_1_correct += int(is_top_1_correct)
        top_3_correct += int(is_top_3_correct)
        status_summary[status] += 1

        results.append({
            "row_index": int(row_index),
            "actual_value": actual_value,
            "predicted_value": predicted_value,
            "status": status,
            "reason": reason,
            "top_1_correct": is_top_1_correct,
            "top_3_correct": is_top_3_correct,
            "candidates": candidates[:3]
        })

    evaluated_count = len(eval_rows)

    return {
        "model_type": "categorical_text_classifier",
        "target_column": target_column,
        "helper_columns_used": helper_columns,
        "completed_row_count": int(len(completed_rows)),
        "unique_target_count": int(unique_target_count),
        "training_row_count": int(len(train_rows)),
        "evaluated_row_count": int(evaluated_count),
        "random_seed": random_seed,
        "top_1_accuracy": round(top_1_correct / evaluated_count, 3) if evaluated_count else 0,
        "top_3_accuracy": round(top_3_correct / evaluated_count, 3) if evaluated_count else 0,
        "status_summary": status_summary,
        "sample_results": results[:MAX_SAMPLE_RESULTS]
    }


def predict_missing_with_categorical_model(
    df: pd.DataFrame,
    target_column: str,
    max_train_rows: int = 50000,
    max_rows: int = 50,
    sample_rows_for_prediction: bool = False,
    random_seed: int = 42
):
    sklearn_modules = get_sklearn()

    if "error" in sklearn_modules:
        return sklearn_modules

    context = build_prediction_context(df, target_column)

    if "error" in context:
        return context

    helper_columns = context["helper_columns"]
    completed_rows, missing_rows = get_completed_and_missing_rows(df, target_column)

    if len(completed_rows) < 20:
        return {
            "error": "Not enough completed rows to train an ML model.",
            "completed_row_count": int(len(completed_rows))
        }

    if len(missing_rows) == 0:
        return {
            "target_column": target_column,
            "completed_row_count": int(len(completed_rows)),
            "missing_row_count": 0,
            "prediction_rows": []
        }

    train_rows = sample_rows(completed_rows, max_train_rows, random_seed)
    train_rows["_ml_target"] = train_rows[target_column].apply(normalize_target)
    train_rows = add_ml_features(train_rows, helper_columns)

    prediction_rows = missing_rows.head(max_rows)

    if sample_rows_for_prediction and len(missing_rows) > max_rows:
        prediction_rows = missing_rows.sample(n=max_rows, random_state=random_seed)

    prediction_rows = add_ml_features(prediction_rows, helper_columns)

    model = make_pipeline(sklearn_modules, random_seed)
    model.fit(train_rows["_ml_feature_text"], train_rows["_ml_target"])

    score_matrix = model.decision_function(prediction_rows["_ml_feature_text"])
    classes = model.named_steps["classifier"].classes_

    if len(classes) == 2 and len(score_matrix.shape) == 1:
        score_matrix = pd.DataFrame({
            classes[0]: -score_matrix,
            classes[1]: score_matrix
        }).to_numpy()

    results = []
    status_summary = {
        "HIGH_CONFIDENCE": 0,
        "REVIEW_RECOMMENDED": 0,
        "LOW_CONFIDENCE": 0
    }

    for (row_index, row), scores in zip(prediction_rows.iterrows(), score_matrix):
        candidates = top_candidates_from_scores(classes, scores)
        status, reason = get_prediction_status(candidates)
        status_summary[status] += 1

        results.append({
            "row_index": int(row_index),
            "source_values": build_source_values(row, helper_columns),
            "status": status,
            "reason": reason,
            "candidates": candidates
        })

    return {
        "model_type": "categorical_text_classifier",
        "target_column": target_column,
        "helper_columns_used": helper_columns,
        "completed_row_count": int(len(completed_rows)),
        "missing_row_count": int(len(missing_rows)),
        "training_row_count": int(len(train_rows)),
        "returned_row_count": int(len(results)),
        "sample_rows": sample_rows_for_prediction,
        "random_seed": random_seed if sample_rows_for_prediction else None,
        "status_summary": status_summary,
        "prediction_rows": results[:MAX_PREDICTION_ROWS]
    }
