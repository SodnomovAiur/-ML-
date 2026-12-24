import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train_and_evaluate(df: pd.DataFrame, target_col: str) -> tuple[Pipeline, float]:
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), ["age", "income", "income_per_age"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"]),
    ])

    model = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(random_state=42)),
    ])

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    score = f1_score(y_test, y_pred)

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    plt.savefig("confusion_matrix.png")
    plt.close()

    return model, score


