import pandas as pd
from pathlib import Path

from config import PREDICTIONS_DIR
from src.classify import classify_one
from concurrent.futures import ThreadPoolExecutor

def run_baseline(csv_path: str) -> None:
    df = pd.read_csv(csv_path)
    #df = df.head(20) #Run on only 20 files

    agree = 0 ### Agreed sentiments

    predictions = []
    utterances = df["Utterance"].tolist()

    with ThreadPoolExecutor(max_workers=8) as pool:
        predictions = list(pool.map(classify_one, utterances))

    df["predicted"] = predictions

    unknown_count = predictions.count("unknown")

    out_path = PREDICTIONS_DIR / "dev_baseline.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} predictions to {out_path}")
    print(f"unknown: {unknown_count}/{len(predictions)}")






if __name__ == "__main__":
    run_baseline("/home/jvarn/sentiment-phi4-baseline/data/MELD.Raw/dev_sent_emo.csv")