from config import LABELS
from src.client import ask

SENTIMENT_INSTRUCTION = (
    "You are a sentiment analysis classifier. Given the following input, "
    "judge the sentiment with only the words 'positive', 'negative', or "
    "'neutral.' Positive is cheerful, happy, or excited. Negative is sad, "
    "angry, or fearful. Neutral is ambiguous, calm, and non-commital. "
    "Do not explain. If a sentence has multiple sentiments, just choose "
    "the most dominant one."
)

# baseline still builds its single-string prompt from it:
SENTIMENT_PROMPT = SENTIMENT_INSTRUCTION + "\n\nInput: {text}"

def classify_one(transcript: str) -> str:
    prompt = SENTIMENT_PROMPT.format(text=transcript)
    reply = ask(prompt).lower()
    #print(reply)

    #Fancy schmancy programming code I didn't know about
    found = [label for label in LABELS if label in reply]

    #Pluck first label
    if len(found) == 1:
        return found[0]

    #If model returns nothing somehow, return this
    return "unknown"


#Main
if __name__ == "__main__":
    classify_one("I'm happy, I'm sad")   # expect negative
