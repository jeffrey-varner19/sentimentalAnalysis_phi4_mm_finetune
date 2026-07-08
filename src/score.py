import pandas as pd
from sklearn.metrics import classification_report, f1_score

from config import LABELS

def score(predictions_csv: str) -> None:
    df = pd.read_csv(predictions_csv)
    gold = df["Sentiment"]
    pred = df["predicted"]

    agree = 0

    #Raw percentage score
    agree = (gold == pred).sum()
    print(f"%Agreed: {agree}/{len(df)} --> %{((agree/len(df)*100)):.1f}")

    num_unknown = (df["predicted"] != "unknown").sum()
    df[df["predicted"] != "unknown"]

    print(classification_report(gold, pred))
    print("macro-F1:", f1_score(gold, pred, average="macro"))

if __name__ == "__main__":
    score("/home/jvarn/sentiment-phi4-baseline/data/predictions/dev_baseline.csv")

