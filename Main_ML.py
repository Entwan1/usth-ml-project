import re
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

DATA_PATH = "./data/bbc-text.csv"
SEED = 42
TEST_SIZE = 0.25

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

df = pd.read_csv(DATA_PATH, encoding="utf-8")

print(df["category"].value_counts())
print(f"Duplicated texts: {df['text'].duplicated().sum()} (removed in data v2, not here)")

df["text"] = df["text"].fillna("")
print("Missing values per column:\n", df.isna().sum())

stop_words = [word for word in stopwords.words('english') if word not in ["my","haven't","aren't","can","no", "why", "through", "herself", "she", "he", "himself", "you", "you're", "myself", "not", "here", "some", "do", "does", "did", "will", "don't", "doesn't", "didn't", "won't", "should", "should've", "couldn't", "mightn't", "mustn't", "shouldn't", "hadn't", "wasn't", "wouldn't"]]

tokenizer = RegexpTokenizer(r"[a-z]+(?:'[a-z]+)?")
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    lower_case = text.lower().strip().replace("\n", " ").replace("\r", " ")
    alphabetic = re.sub(r"[^a-z']", " ", lower_case)  # drops non-ASCII characters
    tokens = tokenizer.tokenize(alphabetic)

    short_word = []
    for t in tokens:
        if t not in stop_words and len(t.replace("'", "")) >=2:
            short_word.append(t)
            
    return " ".join(lemmatizer.lemmatize(word) for word in short_word)


df["Text"] = df["text"].apply(preprocess_text)

x_train, x_test, y_train, y_test = train_test_split(df["Text"], df["category"], test_size=TEST_SIZE, random_state=SEED, stratify=df["category"])
count_vect = CountVectorizer(ngram_range=(1, 2))
transformer = TfidfTransformer(norm="l2", sublinear_tf=True)
x_train_counts = count_vect.fit_transform(x_train)  # fitted on the training set only
x_train_tfidf = transformer.fit_transform(x_train_counts)

x_test_counts = count_vect.transform(x_test)
x_test_tfidf = transformer.transform(x_test_counts)

print(x_train_tfidf.shape, x_test_tfidf.shape, y_train.shape, y_test.shape)

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)

def cross_validate(model):
    pipeline = make_pipeline(
        CountVectorizer(ngram_range=(1, 2)),
        TfidfTransformer(norm="l2", sublinear_tf=True),
        model,
    )
    scores = cross_val_score(pipeline, x_train, y_train, cv=cv, scoring="accuracy")
    print(f"Cross-validated accuracy (10 folds, train set): {scores.mean():.4f} +/- {scores.std():.4f}")
    print("Fold scores:", scores.round(4))


def report(name, y_pred):
    print(f"\n=== {name} ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Macro F1: {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(classification_report(y_test, y_pred, digits=4))


lr = LogisticRegression(C=2, max_iter=1000, random_state=SEED)
lr.fit(x_train_tfidf, y_train)
y_pred1 = lr.predict(x_test_tfidf)
report("Logistic Regression", y_pred1)

demo_text_1 = "howard hits back at mongrel jibe michael howard has said a claim by peter hain that the tory leader is acting like an attack mongrel shows labour is rattled by the opposition. in an upbeat speech to his party s spring conference in brighton he said labour s campaigning tactics proved the tories were hitting home. mr hain made the claim about tory tactics in the anti-terror bill debate. something tells me that someone somewhere out there is just a little bit rattled mr howard said. mr hain leader of the commons told bbc radio four s today programme that mr howard s stance on the government s anti-terrorism legislation was putting the country at risk. he then accused the tory leader of behaving like an attack mongrel and playing opposition for opposition sake . mr howard told his party that labour would do anything say anything claim anything to cling on to office at all costs . so far this year they have compared me to fagin to shylock and to a flying pig. this morning peter hain even called me a mongrel. i don t know about you but something tells me that someone somewhere out there is just a little bit rattled. environment secretary margaret beckett rejected mr howard s comment telling radio 4 s pm programme that labour was not rattled . we have a very real duty to try to get people to focus on michael howard s record what the proposals are that he is trying to put forward to the country and also the many examples we are seeing now of what we believe is really poor judgement on his behalf. mr howard said tory policies on schools taxes immigration and crime were striking a chord with voters. since the beginning of this year - election year - we ve been making the political weather he told the party conference. mr howard denied he had been playing politics by raising the case of margaret dixon whose operation had been cancelled seven times which grabbed headlines for the party two weeks ago. and he hit back at labour claims he had used mrs dixon as a human shield . she s not a human shield mr blair she s a human being. mr howard said his party plans for immigration quotas which have also been the focus of much media coverage were not racist - just common sense . he pledged cleaner hospitals and better school discipline with a promise to get rid of political correctness in the national curriculum and give everyone to the same chance of a decent state education as he had. i come from an ordinary family. if the teenage michael howard were applying to cambridge today gordon brown would love me. and he stressed his party s commitment to cut taxes and red tape and increase the basic state pension in line with earnings. he finished with a personal appeal to party activists to go out and win the next election. one day you will be able to tell your children and grandchildren as i will tell mine i was there. i did my bit. i played my part. i helped to win that famous election - the election that transformed our country for the better . labour election co-ordinator alan milburn said: michael howard s speech today confirms what we have always said - that his only strategy is opportunism but he has no forward vision for the country. in reference to the appearance of mr howard s family on the conference stage with him mr milburn said: michael howard is perfectly entitled to pose with his family today. but it is the hard working families across britain that will be damaged by his plan to cut £35bn from public spending."

mc = count_vect.transform([preprocess_text(demo_text_1)])
m = transformer.transform(mc)
y_pred = lr.predict(m)
print("Demo prediction:", y_pred)

cross_validate(LogisticRegression(C=2, max_iter=1000, random_state=SEED))

# Naive Bayes
mnb = MultinomialNB()
mnb.fit(x_train_tfidf, y_train)
y_pred2 = mnb.predict(x_test_tfidf)
report("Multinomial Naive Bayes", y_pred2)

demo_text_2 = "One of the biggest challenges facing politicians today is the growing divide between the rich and poor. The concentration of wealth in the hands of a few individuals is a major threat to our democracy, as it allows a small group of people to exert an outsized influence on our political system."
mc = count_vect.transform([preprocess_text(demo_text_2)])  # FIX: same preprocessing as training
m = transformer.transform(mc)
y_pred = mnb.predict(m)
print("Demo prediction:", y_pred)

cross_validate(MultinomialNB())