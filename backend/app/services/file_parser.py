import pandas as pd
from io import BytesIO, StringIO


def parse_uploaded_file(filename: str, content: bytes):
    lower_filename = filename.lower()

    if lower_filename.endswith(".xlsx"):
        df = pd.read_excel(BytesIO(content))
        return df, "excel"

    if lower_filename.endswith(".csv"):
        df = pd.read_csv(BytesIO(content))
        return df, "csv"

    if lower_filename.endswith(".tsv"):
        text = content.decode("utf-8", errors="replace")
        df = pd.read_csv(StringIO(text), sep="\t")
        return df, "tab-separated"

    if lower_filename.endswith(".txt"):
        text = content.decode("utf-8", errors="replace")

        delimiter_attempts = [
            ("\t", "tab-separated"),
            ("|", "pipe-separated"),
            (",", "comma-separated"),
            (";", "semicolon-separated"),
        ]

        for delimiter, detected_format in delimiter_attempts:
            try:
                df = pd.read_csv(StringIO(text), sep=delimiter)

                if len(df.columns) > 1:
                    return df, detected_format

            except Exception:
                continue

        df = pd.read_csv(StringIO(text), sep=None, engine="python")
        return df, "auto-detected text"

    raise ValueError("Unsupported file type")