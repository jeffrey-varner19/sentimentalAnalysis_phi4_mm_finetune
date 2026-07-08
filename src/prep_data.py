import json
import pandas as pd
from pathlib import Path

from config import DATA_DIR
from src.classify import SENTIMENT_INSTRUCTION

def prep(csv_path: str, output_path: str) -> None:
    df = pd.read_csv(csv_path)

    examples = []
    for utterance, gold in zip(df['Utterance'], df['Sentiment']):
        if not str(utterance).strip() or not str(gold).strip():
            continue

        examples.append({
            "messages": [
                {"role": "system", "content": SENTIMENT_INSTRUCTION},
                {"role": "user", "content": str(utterance)},
                {"role": "assistant", "content": str(gold)}
            ]
        })

    output_path = Path(output_path)
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')

    print(f"Prepared {len(examples)} examples and saved to {output_path}")


if __name__ == "__main__":
    csv_path = DATA_DIR / "MELD.Raw/train_sent_emo.csv"
    output_path = DATA_DIR / "MELD.Processed/train_meld_train.jsonl"
    prep(csv_path, output_path)
