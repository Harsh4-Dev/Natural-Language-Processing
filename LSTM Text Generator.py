
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
import pandas as pd, numpy as np, string

# 1️⃣ Load and clean text
data = pd.read_csv(f"{file_path}ArticlesApril2017.csv")
corpus = [h for h in data.headline if h != "Unknown"]

def clean(text):
    text = "".join(ch for ch in text if ch not in string.punctuation).lower()
    return text.encode("utf8").decode("ascii", "ignore")

corpus = [clean(x) for x in corpus]

# 2️⃣ Tokenize and create input sequences
tokenizer = Tokenizer()
tokenizer.fit_on_texts(corpus)
total_words = len(tokenizer.word_index) + 1

sequences = []
for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(token_list)):
        sequences.append(token_list[:i+1])

# 3️⃣ Pad sequences and create predictors/labels
max_len = max(len(x) for x in sequences)
sequences = np.array(pad_sequences(sequences, maxlen=max_len, padding='pre'))
X, y = sequences[:, :-1], to_categorical(sequences[:, -1], num_classes=total_words)

# 4️⃣ Build model
model = Sequential([
    Embedding(total_words, 10, input_length=max_len-1),
    LSTM(100),
    Dropout(0.2),
    Dense(total_words, activation='softmax')
])
model.compile(loss='categorical_crossentropy', optimizer='adam')
model.fit(X, y, epochs=20, verbose=1)

# 5️⃣ Text generation
def generate_text(seed, next_words=5):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed])[0]
        token_list = pad_sequences([token_list], maxlen=max_len-1, padding='pre')
        predicted = np.argmax(model.predict(token_list), axis=1)[0]
        word = next((w for w, i in tokenizer.word_index.items() if i == predicted), "")
        seed += " " + word
    return seed.title()

# 6️⃣ Try it out
print(generate_text("united states"))
print(generate_text("donald trump"))
print(generate_text("science and technology"))
