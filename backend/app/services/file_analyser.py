import pandas as pd


def analyse_dataframe(df: pd.DataFrame):

    missing_counts = (
        df.isna()
        .sum()
        .sort_values(ascending=False)
    )

    missing_columns = []

    for column, count in missing_counts.items():

        if count > 0:
            missing_columns.append({
                "column": column,
                "missing_count": int(count)
            })

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_columns": missing_columns
    }