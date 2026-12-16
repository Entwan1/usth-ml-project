import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer

# Words removed from NLTK's stop-word list (kept in the text), as in the original script
KEEP_WORDS = {
    "my", "haven't", "aren't", "can", "no", "why", "through", "herself", "she", "he", "himself",
    "you", "you're", "myself", "not", "here", "some", "do", "does", "did", "will", "don't",
    "doesn't", "didn't", "won't", "should", "should've", "couldn't", "mightn't", "mustn't",
    "shouldn't", "hadn't", "wasn't", "wouldn't",
}


def download_nltk_data():
    for corpus in ["stopwords", "wordnet", "omw-1.4"]:
        if not nltk.download(corpus, quiet=True):
            raise RuntimeError(f"Could not download the NLTK corpus '{corpus}'")


def make_cleaner(normalizer="lemma", remove_stopwords=True):
    """Return a function that cleans one article.

    normalizer: "lemma" (WordNet lemmatizer), "stem" (Snowball stemmer) or "none".
    """
    stop_words = set(stopwords.words("english")) - KEEP_WORDS if remove_stopwords else set()
    lemmatizer = WordNetLemmatizer()
    stemmer = SnowballStemmer("english")

    def normalize(word):
        if normalizer == "lemma":
            return lemmatizer.lemmatize(word)
        if normalizer == "stem":
            return stemmer.stem(word)
        return word

    def clean(text):
        text = text.lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)        # links
        words = re.findall(r"[a-z]+(?:'[a-z]+)?", text)       # words, "don't" kept whole
        words = [w for w in words if w not in stop_words]
        words = [w.replace("'", "") for w in words]
        words = [normalize(w) for w in words if len(w) >= 2]
        return " ".join(words)

    return clean
