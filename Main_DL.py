import numpy as np
import pandas as pd
import nltk
import tensorflow as tf
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import pickle
import joblib
from collections import Counter
from textblob import Word 
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.model_selection import KFold 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, f1_score, recall_score
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from tensorflow.keras.preprocessing.text import Tokenizer
from keras.models import Sequential, load_model
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from keras.utils import pad_sequences, to_categorical, set_random_seed

# from tensorflow.keras_preprocessing.sequence import pad_sequences
from keras.layers import Dense, Input, Embedding, LSTM, SpatialDropout1D, Dropout, Flatten, GRU, Conv1D, MaxPooling1D, Bidirectional
from wordcloud import WordCloud,ImageColorGenerator
from PIL import Image
import urllib
import requests
import re

# import ktrain
# from ktrain import text

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('gutenberg')
nltk.download('brown')
nltk.download("reuters")
nltk.download('words')

DATA_PATH = "./data/bbc-text.csv"
SEED = 42
TEST_SIZE = 0.25
VAL_SIZE = 0.1 

vocabulary_size = 15000
max_text_len = 300
epochs = 25
emb_dim = 256
batch_size = 50
lstm_units = 64

df=pd.read_csv("./data/bbc-text.csv", engine='python', encoding='UTF-8')
df['category'].value_counts()

df.to_csv("bbc-text.csv", index=False)

df['category'].value_counts()

stemmer = SnowballStemmer('english')
stop_words = [word for word in stopwords.words('english') if word not in ["my","haven't","aren't","can","no", "why", "through", "herself", "she", "he", "himself", "you", "you're", "myself", "not", "here", "some", "do", "does", "did", "will", "don't", "doesn't", "didn't", "won't", "should", "should've", "couldn't", "mightn't", "mustn't", "shouldn't", "hadn't", "wasn't", "wouldn't"]]

set_random_seed(SEED)

def preprocess_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.lower().split()
    words = [stemmer.stem(word) for word in words if not word in stop_words]
    cleaned_text = ' '.join(words)
    return cleaned_text

df['cleaned_text'] = df['text'].apply(preprocess_text)

label_map = {"sport": 0, "business": 1, "politics": 2, "tech": 3, "entertainment": 4}
df["LABEL"] = df["category"].str.strip().str.lower().map(label_map)
labels = to_categorical(df['LABEL'], num_classes=5)

X_train_text, X_test_text, y_train_int, y_test_int = train_test_split(
    df["cleaned_text"].to_numpy(), df["LABEL"].to_numpy(),
    test_size=TEST_SIZE, random_state=SEED, stratify=df["LABEL"].to_numpy(),
)

X_train_text, X_val_text, y_train_int, y_val_int = train_test_split(
    X_train_text, y_train_int, test_size=VAL_SIZE, random_state=SEED, stratify=y_train_int,
)

tokenizer = Tokenizer(num_words=vocabulary_size)
tokenizer.fit_on_texts(X_train_text)

def pad(texts):
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(sequences, maxlen=max_text_len, truncating="post")

XX_train, XX_val, XX_test = pad(X_train_text), pad(X_val_text), pad(X_test_text)
y_train = to_categorical(y_train_int, num_classes=5)
y_val = to_categorical(y_val_int, num_classes=5)
y_test = to_categorical(y_test_int, num_classes=5)
     
model_lstm1 = Sequential()
model_lstm1.add(Input(shape=(max_text_len,)))
model_lstm1.add(Embedding(vocabulary_size, emb_dim))
model_lstm1.add(SpatialDropout1D(0.8))                                             
model_lstm1.add(Bidirectional(LSTM(lstm_units, dropout=0.5, recurrent_dropout=0.5)))                 
model_lstm1.add(Dropout(0.5))
model_lstm1.add(Flatten())
model_lstm1.add(Dense(64, activation='relu'))
model_lstm1.add(Dropout(0.5))
model_lstm1.add(Dense(5, activation='softmax'))
model_lstm1.compile(optimizer=tf.optimizers.Adam(),loss='categorical_crossentropy', metrics=['acc']) 

model_lstm1.summary()

checkpoint_callback = ModelCheckpoint(filepath="lstm-1-layer-best_model.h5", save_best_only=True, monitor="val_acc", mode="max", verbose=1)

early_stopping_callback = EarlyStopping(monitor="val_acc", mode="max", patience=10, verbose=1, restore_best_weights=True)

reduce_lr_callback = ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=5, verbose=1, mode="min", min_delta=0.0001, cooldown=0, min_lr=0)

callbacks=[checkpoint_callback, early_stopping_callback, reduce_lr_callback]

history_lstm1 = model_lstm1.fit(XX_train, y_train, epochs = epochs, batch_size = batch_size, validation_data = (XX_val, y_val), callbacks = callbacks)

results_1 = model_lstm1.evaluate(XX_test, y_test, verbose=False)
print(f'Test results - Loss: {results_1[0]} - Accuracy: {100*results_1[1]}%')

acc = history_lstm1.history['acc']                        
val_acc = history_lstm1.history['val_acc']
loss = history_lstm1.history['loss']
val_loss = history_lstm1.history['val_loss']

plt.plot( acc, 'go', label='Train accuracy')
plt.plot( val_acc, 'g', label='Validate accuracy')
plt.title('Train and validate accuracy')
plt.legend()                                           
plt.savefig("lstm_accuracy.png")  # FIX: saved to a file instead of plt.show()

plt.figure()
plt.plot( loss, 'go', label='Train loss')
plt.plot( val_loss, 'g', label='Validate loss')
plt.title('Train and validate loss')
plt.legend()
plt.savefig("lstm_loss.png", dpi=120)
