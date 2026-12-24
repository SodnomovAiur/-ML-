import pandas as pd


def load_and_clean(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df = df.dropna()
    return df[(df["age"] >= 0) & (df["age"] <= 120)].reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["income_per_age"] = df["income"] / (df["age"] + 1)
    return df


