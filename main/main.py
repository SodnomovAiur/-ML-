import pandas as pd
from data_prep import add_features, load_and_clean
from ml_core import train_and_evaluate


def main():
    sample = pd.DataFrame({
        "age":,
        "income":,
        "city": ["Moscow", "SPb", "Moscow", "Kazan", "SPb", "Moscow", "Kazan", "SPb", "Moscow", "Kazan"],
        "target":,
    })
    sample.to_csv("data.csv", index=False)

    df = load_and_clean("data.csv")
    df = add_features(df)
    assert "income_per_age" in df.columns, "Ошибка генерации признаков"

    model, score = train_and_evaluate(df, target_col="target")
    print(f"F1-score: {score:.2f}")
    assert score >= 0.80, "Точность модели ниже порога!"

    new_client = add_features(pd.DataFrame({"age":, "income":, "city": ["Moscow"]}))
    print("Прогноз:", model.predict(new_client)[0])


if __name__ == "__main__":
    main()


