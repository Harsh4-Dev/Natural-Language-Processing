
#Implement word2vec model to explore the semantic similarity between the words.
import gensim
from gensim.models import Word2Vec
import nltk

nltk.download('punkt_tab')
from nltk.tokenize import word_tokenize
sentences = ['I love programming', 'Python is great', 'I enjoy machine learning',
             'TensorFlow is a powerful tool', 'AI is the future']

tokenized_sentences = [word_tokenize(sentence.lower()) for sentence in sentences]


model_w2v = Word2Vec(sentences=tokenized_sentences, vector_size=100, window=5, min_count=1, workers=4)

#  word vectors (semantic similarity)
word = 'programming'
similar_words = model_w2v.wv.most_similar(word, topn=5)
print(f"Words most similar to '{word}':")
for sim_word, sim_score in similar_words:
    print(f"{sim_word}: {sim_score:.4f}")
model_w2v.save("word2vec_model.bin")
# loaded_model = Word2Vec.load("word2vec_model.bin")