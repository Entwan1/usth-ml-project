from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pandas as pd
import re

tokenizer = RegexpTokenizer(r"[a-z]+(?:'[a-z]+)?")
lemmatizer = WordNetLemmatizer()
stop_words = [word for word in stopwords.words('english') if word not in ["my","haven't","aren't","can","no", "why", "through", "herself", "she", "he", "himself", "you", "you're", "myself", "not", "here", "some", "do", "does", "did", "will", "don't", "doesn't", "didn't", "won't", "should", "should've", "couldn't", "mightn't", "mustn't", "shouldn't", "hadn't", "wasn't", "wouldn't"]]
DATA_PATH = "./data/bbc-text.csv"

def preprocess_text(text):
    lower_case = text.lower().strip().replace("\n", " ").replace("\r", " ")
    alphabetic = re.sub(r"[^a-z']", " ", lower_case)
    tokens = tokenizer.tokenize(alphabetic)

    short_word = []
    for t in tokens:
        if t not in stop_words and len(t.replace("'", "")) >=2:
            short_word.append(t)
            
    return " ".join(lemmatizer.lemmatize(word) for word in short_word)

def prepare(text):
    text = text.fillna("")
    return text.apply(preprocess_text)

def load_data():
    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    return df["category"], df['text']