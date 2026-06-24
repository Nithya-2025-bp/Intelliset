import re
import pandas as pd
from collections import defaultdict

from app.services.column_role_analyser import is_missing
from app.services.prediction_context_builder import build_prediction_context


LOW_CONFIDENCE_MIN_SCORE = 0.05
REVIEW_CONFIDENCE_THRESHOLD = 0.4
AUTO_FILL_CONFIDENCE_THRESHOLD = 0.7
MAX_SOURCE_VALUE_LENGTH = 200
MAX_EVIDENCE_ITEMS = 10
MAX_CANDIDATES_PER_ROW = 5
MAX_EVALUATION_SAMPLE_ROWS = 25
CONFIDENCE_BANDS = [
    ("very_high", 0.8, 1.01),
    ("high", 0.7, 0.8),
    ("medium", 0.4, 0.7),
    ("low", 0.0, 0.4),
]


def tokenize_text(value: str) -> list[str]:
    tokens = re.findall(r"[A-Z0-9]+", str(value).upper())

    return [
        token.strip()
        for token in tokens
        if len(token.strip()) >= 4
    ]


def to_response_value(value):
    if is_missing(value):
        return ""

    text = str(value)

    if len(text) > MAX_SOURCE_VALUE_LENGTH:
        return text[:MAX_SOURCE_VALUE_LENGTH] + "..."

    return text


def get_source_values(row, helper_columns: list[dict]) -> dict:
    return {
        col["column"]: to_response_value(row[col["column"]])
        for col in helper_columns
        if col["column"] in row.index
    }


def get_prediction_status(candidates: list[dict]) -> tuple[str, str]:
    if not candidates:
        return "LOW_CONFIDENCE", "No matching evidence found in completed rows."

    top_candidate = candidates[0]
    top_score = top_candidate["score"]
    top_confidence = top_candidate["confidence"]

    if top_score < LOW_CONFIDENCE_MIN_SCORE:
        return "LOW_CONFIDENCE", "Not enough supporting evidence from helper columns."

    if top_confidence >= AUTO_FILL_CONFIDENCE_THRESHOLD:
        return "HIGH_CONFIDENCE", "Candidate is strong enough for low-risk review or auto-fill."

    if top_confidence >= REVIEW_CONFIDENCE_THRESHOLD:
        return "REVIEW_RECOMMENDED", "Candidate is plausible but should be reviewed."

    return "LOW_CONFIDENCE", "Top candidate is weak compared with alternatives."


def get_confidence_band(confidence: float) -> str:
    for band, lower, upper in CONFIDENCE_BANDS:
        if lower <= confidence < upper:
            return band

    return "low"


def build_feature_tokens(row, helper_columns: list[dict]) -> list[tuple[str, float, str]]:
    feature_tokens = []

    for col in helper_columns:
        column = col["column"]
        role = col["role"]
        weight = col.get("weight", 1.0)

        if column not in row.index or is_missing(row[column]):
            continue

        if role == "description_field":
            for token in tokenize_text(row[column]):
                feature_tokens.append((f"{column}:token:{token}", weight, token))

        elif role in ["categorical_field", "categorical_code_field", "identifier_field"]:
            value = str(row[column]).strip().upper()
            feature_tokens.append((f"{column}:value:{value}", weight, value))

    return feature_tokens


def build_feature_target_counts(completed_rows: pd.DataFrame, target_column: str, helper_columns: list[dict]):
    feature_to_target_counts = defaultdict(lambda: defaultdict(float))
    feature_row_counts = defaultdict(int)

    for _, row in completed_rows.iterrows():
        target_value = str(row[target_column]).strip()
        row_feature_keys = set()

        for feature_key, weight, _ in build_feature_tokens(row, helper_columns):
            feature_to_target_counts[feature_key][target_value] += weight
            row_feature_keys.add(feature_key)

        for feature_key in row_feature_keys:
            feature_row_counts[feature_key] += 1

    return {
        "feature_to_target_counts": feature_to_target_counts,
        "feature_row_counts": feature_row_counts,
        "training_row_count": int(len(completed_rows))
    }


def rank_candidates_for_row(
    row,
    helper_columns: list[dict],
    feature_model,
    excluded_target_value: str | None = None
):
    candidate_scores = defaultdict(float)
    candidate_evidence = defaultdict(set)
    feature_to_target_counts = feature_model["feature_to_target_counts"]
    feature_row_counts = feature_model["feature_row_counts"]
    training_row_count = feature_model["training_row_count"]

    for feature_key, weight, evidence in build_feature_tokens(row, helper_columns):
        if feature_key not in feature_to_target_counts:
            continue

        feature_total = sum(feature_to_target_counts[feature_key].values())
        feature_row_count = feature_row_counts[feature_key]

        if feature_total <= 0 or feature_row_count <= 0:
            continue

        rarity = 1 - (feature_row_count / training_row_count) if training_row_count else 0

        for target_value, count in feature_to_target_counts[feature_key].items():
            adjusted_count = count

            if excluded_target_value == target_value:
                adjusted_count -= weight

            if adjusted_count <= 0:
                continue

            target_probability_for_feature = adjusted_count / feature_total
            candidate_scores[target_value] += target_probability_for_feature * rarity * weight
            candidate_evidence[target_value].add(evidence)

    ranked = sorted(
        candidate_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    total_score = sum(candidate_scores.values())

    return [
        {
            "value": target_value,
            "score": round(score, 3),
            "confidence": round(score / total_score, 3) if total_score else 0,
            "evidence": sorted(candidate_evidence[target_value])[:MAX_EVIDENCE_ITEMS]
        }
        for target_value, score in ranked[:MAX_CANDIDATES_PER_ROW]
    ]


def generate_candidates_for_missing_rows(
    df: pd.DataFrame,
    target_column: str,
    max_rows: int = 50,
    sample_rows: bool = False,
    random_seed: int = 42
):
    context = build_prediction_context(df, target_column)

    if "error" in context:
        return context

    helper_columns = context["helper_columns"]

    completed_rows = df[
        ~df[target_column].apply(is_missing)
    ]

    missing_rows = df[
        df[target_column].apply(is_missing)
    ]

    selected_missing_rows = missing_rows.head(max_rows)

    if sample_rows and len(missing_rows) > max_rows:
        selected_missing_rows = missing_rows.sample(
            n=max_rows,
            random_state=random_seed
        )

    feature_to_target_counts = build_feature_target_counts(
        completed_rows,
        target_column,
        helper_columns
    )

    results = []
    status_summary = {
        "HIGH_CONFIDENCE": 0,
        "REVIEW_RECOMMENDED": 0,
        "LOW_CONFIDENCE": 0
    }

    for row_index, row in selected_missing_rows.iterrows():
        ranked_candidates = rank_candidates_for_row(
            row,
            helper_columns,
            feature_to_target_counts
        )
        status, reason = get_prediction_status(ranked_candidates)
        status_summary[status] += 1

        results.append({
            "row_index": int(row_index),
            "source_values": get_source_values(row, helper_columns),
            "status": status,
            "reason": reason,
            "candidates": ranked_candidates
        })

    return {
        "target_column": target_column,
        "helper_columns_used": helper_columns,
        "completed_row_count": int(len(completed_rows)),
        "missing_row_count": int(len(missing_rows)),
        "returned_row_count": int(len(results)),
        "sample_rows": sample_rows,
        "random_seed": random_seed if sample_rows else None,
        "status_summary": status_summary,
        "candidate_rows": results
    }


def evaluate_candidate_baseline(
    df: pd.DataFrame,
    target_column: str,
    max_rows: int = 200,
    random_seed: int = 42
):
    context = build_prediction_context(df, target_column)

    if "error" in context:
        return context

    helper_columns = context["helper_columns"]
    known_rows = df[
        ~df[target_column].apply(is_missing)
    ]

    total_known_rows = len(known_rows)

    if total_known_rows < 2:
        return {
            "error": "Not enough completed rows to evaluate predictions.",
            "completed_row_count": int(total_known_rows)
        }

    feature_to_target_counts = build_feature_target_counts(
        known_rows,
        target_column,
        helper_columns
    )

    evaluation_row_count = min(max_rows, total_known_rows)
    evaluation_rows = known_rows.sample(
        n=evaluation_row_count,
        random_state=random_seed
    )
    results = []
    confidence_band_stats = {
        band: {
            "count": 0,
            "top_1_correct": 0,
            "top_3_correct": 0
        }
        for band, _, _ in CONFIDENCE_BANDS
    }
    top_1_correct = 0
    top_3_correct = 0
    attempted = 0

    for row_index, row in evaluation_rows.iterrows():
        actual_value = str(row[target_column]).strip()

        candidates = rank_candidates_for_row(
            row,
            helper_columns,
            feature_to_target_counts,
            excluded_target_value=actual_value
        )

        predicted_values = [candidate["value"] for candidate in candidates]
        predicted_value = predicted_values[0] if predicted_values else None
        top_confidence = candidates[0]["confidence"] if candidates else 0
        confidence_band = get_confidence_band(top_confidence)

        is_top_1_correct = predicted_value == actual_value
        is_top_3_correct = actual_value in predicted_values[:3]

        if candidates:
            attempted += 1
            top_1_correct += int(is_top_1_correct)
            top_3_correct += int(is_top_3_correct)
            confidence_band_stats[confidence_band]["count"] += 1
            confidence_band_stats[confidence_band]["top_1_correct"] += int(is_top_1_correct)
            confidence_band_stats[confidence_band]["top_3_correct"] += int(is_top_3_correct)

        results.append({
            "row_index": int(row_index),
            "actual_value": actual_value,
            "predicted_value": predicted_value,
            "confidence_band": confidence_band,
            "top_1_correct": is_top_1_correct,
            "top_3_correct": is_top_3_correct,
            "candidates": candidates[:3]
        })

    confidence_band_summary = []

    for band, _, _ in CONFIDENCE_BANDS:
        stats = confidence_band_stats[band]
        count = stats["count"]

        confidence_band_summary.append({
            "band": band,
            "count": count,
            "top_1_accuracy": round(stats["top_1_correct"] / count, 3) if count else 0,
            "top_3_accuracy": round(stats["top_3_correct"] / count, 3) if count else 0
        })

    return {
        "target_column": target_column,
        "helper_columns_used": helper_columns,
        "completed_row_count": int(total_known_rows),
        "evaluated_row_count": int(len(evaluation_rows)),
        "random_seed": random_seed,
        "attempted_prediction_count": int(attempted),
        "coverage": round(attempted / len(evaluation_rows), 3) if len(evaluation_rows) else 0,
        "top_1_accuracy": round(top_1_correct / attempted, 3) if attempted else 0,
        "top_3_accuracy": round(top_3_correct / attempted, 3) if attempted else 0,
        "confidence_band_summary": confidence_band_summary,
        "sample_results": results[:MAX_EVALUATION_SAMPLE_ROWS]
    }
