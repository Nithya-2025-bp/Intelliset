import re
from collections import Counter

import pandas as pd

from app.services.column_role_analyser import is_missing
from app.services.prediction_context_builder import build_prediction_context


DEFAULT_CODE_LENGTH = 4
MAX_SOURCE_VALUE_LENGTH = 200
MAX_SUGGESTIONS_PER_ROW = 5


def clean_tokens(value: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[A-Z0-9]+", str(value).upper())
        if len(token) >= 2
    ]


def clean_code(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value).upper())


def response_value(value):
    if is_missing(value):
        return ""

    text = str(value)

    if len(text) > MAX_SOURCE_VALUE_LENGTH:
        return text[:MAX_SOURCE_VALUE_LENGTH] + "..."

    return text


def get_source_column(context: dict, preferred_source_column: str | None):
    helper_columns = context["helper_columns"]

    if preferred_source_column:
        matched_column = next(
            (
                col
                for col in helper_columns
                if col["column"].strip().lower() == preferred_source_column.strip().lower()
            ),
            None
        )

        if matched_column:
            return matched_column["column"]

        return None

    for role in ["description_field", "identifier_field", "categorical_field", "categorical_code_field"]:
        matched_column = next(
            (col for col in helper_columns if col["role"] == role),
            None
        )

        if matched_column:
            return matched_column["column"]

    return None


def infer_code_profile(completed_rows: pd.DataFrame, target_column: str):
    codes = [
        clean_code(value)
        for value in completed_rows[target_column]
        if not is_missing(value) and clean_code(value)
    ]

    length_counts = Counter(len(code) for code in codes)
    most_common_length = (
        length_counts.most_common(1)[0][0]
        if length_counts
        else DEFAULT_CODE_LENGTH
    )

    alpha_code_count = sum(code.isalpha() for code in codes)
    alnum_code_count = sum(code.isalnum() for code in codes)

    return {
        "known_codes": set(codes),
        "most_common_length": most_common_length,
        "known_code_count": len(codes),
        "unique_known_code_count": len(set(codes)),
        "alpha_ratio": round(alpha_code_count / len(codes), 3) if codes else 0,
        "alphanumeric_ratio": round(alnum_code_count / len(codes), 3) if codes else 0,
        "top_lengths": [
            {"length": length, "count": count}
            for length, count in length_counts.most_common(5)
        ]
    }


def normalize_code_length(code: str, length: int) -> str:
    code = clean_code(code)

    if len(code) >= length:
        return code[:length]

    return code


def dedupe_repeated_letters(value: str) -> str:
    result = []

    for char in value:
        if not result or result[-1] != char:
            result.append(char)

    return "".join(result)


def first_letter_plus_consonants(token: str, length: int) -> str:
    token = clean_code(token)

    if not token:
        return ""

    consonants = "".join(char for char in token[1:] if char not in "AEIOU")
    candidate = token[0] + consonants

    if len(candidate) < length:
        candidate = token[0] + "".join(char for char in token[1:] if char not in "AEIOU") + token[-1]

    return normalize_code_length(candidate, length)


def first_letters(tokens: list[str], length: int) -> str:
    return normalize_code_length("".join(token[0] for token in tokens if token), length)


def significant_word_abbreviation(tokens: list[str], length: int) -> str:
    if not tokens:
        return ""

    significant_tokens = [
        token
        for token in tokens
        if token not in {"THE", "AND", "FOR", "WITH", "FROM", "AREA", "SYSTEM"}
    ] or tokens

    if len(significant_tokens) == 1:
        token = dedupe_repeated_letters(significant_tokens[0])
        consonant_candidate = first_letter_plus_consonants(token, length)

        if len(consonant_candidate) >= length:
            return consonant_candidate

        return normalize_code_length(token, length)

    candidate = "".join(token[:2] for token in significant_tokens[:2])

    if len(candidate) < length:
        candidate += "".join(token[0] for token in significant_tokens[2:])

    return normalize_code_length(candidate, length)


def compact_phrase(tokens: list[str], length: int) -> str:
    compact = dedupe_repeated_letters("".join(tokens))
    return normalize_code_length(compact, length)


def make_unique_code(candidate: str, known_codes: set[str], proposed_codes: set[str], length: int):
    candidate = normalize_code_length(candidate, length)

    if not candidate or len(candidate) < length:
        return None

    if candidate in proposed_codes:
        return None

    if candidate not in known_codes:
        return candidate

    base = candidate[: max(1, length - 1)]

    for number in range(1, 10):
        alternate = normalize_code_length(f"{base}{number}", length)

        if alternate not in known_codes and alternate not in proposed_codes:
            return alternate

    return None


def generate_code_candidates(source_value: str, code_profile: dict, proposed_codes: set[str], max_suggestions: int):
    tokens = clean_tokens(source_value)
    length = code_profile["most_common_length"]
    known_codes = code_profile["known_codes"]

    raw_candidates = [
        (
            significant_word_abbreviation(tokens, length),
            "Uses the most significant word(s) from the source text."
        ),
        (
            first_letters(tokens, length),
            "Uses initials from the source text."
        ),
        (
            compact_phrase(tokens, length),
            "Compacts the source text into the target code length."
        )
    ]

    if tokens:
        raw_candidates.append((
            first_letter_plus_consonants(tokens[-1], length),
            "Uses the final significant token with vowels reduced."
        ))

    suggestions = []
    seen = set()

    for candidate, reason in raw_candidates:
        unique_candidate = make_unique_code(candidate, known_codes, proposed_codes | seen, length)

        if not unique_candidate or unique_candidate in seen:
            continue

        seen.add(unique_candidate)

        suggestions.append({
            "value": unique_candidate,
            "reason": reason,
            "status": "NEW_VALUE_REVIEW_REQUIRED"
        })

        if len(suggestions) >= max_suggestions:
            break

    proposed_codes.update(seen)

    return suggestions


def suggest_new_values_for_missing_rows(
    df: pd.DataFrame,
    target_column: str,
    source_column: str | None = None,
    max_rows: int = 50,
    sample_rows: bool = False,
    random_seed: int = 42,
    max_suggestions: int = MAX_SUGGESTIONS_PER_ROW
):
    context = build_prediction_context(df, target_column)

    if "error" in context:
        return context

    selected_source_column = get_source_column(context, source_column)

    if selected_source_column is None:
        return {
            "error": "Could not find a usable source column for code suggestions.",
            "available_helper_columns": [col["column"] for col in context["helper_columns"]]
        }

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

    code_profile = infer_code_profile(completed_rows, target_column)
    proposed_codes = set()
    results = []

    for row_index, row in selected_missing_rows.iterrows():
        source_value = row[selected_source_column]
        suggestions = generate_code_candidates(
            source_value,
            code_profile,
            proposed_codes,
            max_suggestions
        )

        results.append({
            "row_index": int(row_index),
            "source_column": selected_source_column,
            "source_value": response_value(source_value),
            "status": "NEW_VALUE_REVIEW_REQUIRED" if suggestions else "NO_SUGGESTION",
            "suggestions": suggestions
        })

    return {
        "target_column": target_column,
        "source_column_used": selected_source_column,
        "completed_row_count": int(len(completed_rows)),
        "missing_row_count": int(len(missing_rows)),
        "returned_row_count": int(len(results)),
        "sample_rows": sample_rows,
        "random_seed": random_seed if sample_rows else None,
        "code_profile": {
            "most_common_length": code_profile["most_common_length"],
            "known_code_count": code_profile["known_code_count"],
            "unique_known_code_count": code_profile["unique_known_code_count"],
            "alpha_ratio": code_profile["alpha_ratio"],
            "alphanumeric_ratio": code_profile["alphanumeric_ratio"],
            "top_lengths": code_profile["top_lengths"]
        },
        "suggestion_rows": results
    }
