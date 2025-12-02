
import math
import pandas as pd
from nltk import word_tokenize, bigrams

# Load the CSV file
df = pd.read_csv(f'{file_path}Attachment ambiguity WITH.csv', encoding='latin-1')

# Combine all text into one string
corpus = ' '.join(df.iloc[:, 0].astype(str))   # uses the first text column automatically

# Tokenize and create bigrams
tokens = word_tokenize(corpus.lower())
bi_grams = list(bigrams(tokens))

# Count unigrams and bigrams
from collections import Counter
word_counts = Counter(tokens)
bigram_counts = Counter(bi_grams)

# Take user input
noun = input("Enter the Noun: ").lower()
verb = input("Enter the Verb: ").lower()
prep = input("Enter the Preposition: ").lower()

# Compute probabilities
p_v = bigram_counts[(prep, verb)] / (word_counts[verb] + 1e-9)
p_n = bigram_counts[(prep, noun)] / (word_counts[noun] + 1e-9)

# Compute lambda
_lambda = math.log((p_v * (1 - p_n)) / (p_n + 1e-9), 2) if p_n > 0 else float('-inf')

# Output result
if _lambda > 0:
    print("Preposition is attached with Verb.")
elif _lambda < 0:
    print("Preposition is attached with Noun.")
else:
    print("Preposition attachment cannot be determined.")
