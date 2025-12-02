
import tensorflow as tf, pandas as pd, numpy as np

# 1️⃣ Load Data
df = pd.read_csv(f"{file_path}MT Eng Tam Dataset.txt", sep='\t', header=None, names=['en', 'ta'])
src, tgt = df['en'].astype(str).tolist(), df['ta'].astype(str).tolist()

# 2️⃣ Build Vocabulary
src_chars = sorted(set(' '.join(src)))
tgt_chars = sorted(set(' '.join(tgt)))
src2i = {c:i for i,c in enumerate(src_chars)}
tgt2i = {c:i for i,c in enumerate(tgt_chars)}
i2tgt = {i:c for c,i in tgt2i.items()}

# 3️⃣ Convert sequences
src_seq = [[src2i.get(c,0) for c in s] for s in src]
tgt_seq = [[tgt2i.get(c,0) for c in s] for s in tgt]

# ✅ Use one common maxlen
maxlen = max(max(len(s) for s in src_seq), max(len(t) for t in tgt_seq))

# 4️⃣ Pad + One-hot encode
X = tf.keras.preprocessing.sequence.pad_sequences(src_seq, maxlen=maxlen, padding='post')
Y = tf.keras.preprocessing.sequence.pad_sequences(tgt_seq, maxlen=maxlen, padding='post')
Y_oh = np.array([tf.keras.utils.to_categorical(y, num_classes=len(tgt_chars)) for y in Y])

# 5️⃣ Build and train model
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(len(src_chars), 64, input_length=maxlen),
    tf.keras.layers.SimpleRNN(128, return_sequences=True),
    tf.keras.layers.Dense(len(tgt_chars), activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy')
model.fit(X, Y_oh, epochs=300, verbose=1)

# 6️⃣ Predict
inp = "She smiled."
seq = tf.keras.preprocessing.sequence.pad_sequences([[src2i.get(c,0) for c in inp]], maxlen=maxlen, padding='post')
pred = model.predict(seq, verbose=0)[0]
out = ''.join(i2tgt[np.argmax(p)] for p in pred)
print(f"\nInput: {inp}\nPredicted Tamil: {out}")
