
import pandas as pd

# Load dataset
df = pd.read_excel(f"{file_path}Bank.xlsx")[['Sentences for Training ', 'Sense of the word "Bank"']]
df.columns = ['Sentence', 'Label']
df.dropna(inplace=True)

# Replace text labels with short codes
df['Label'] = df['Label'].replace({'Financial Institution': 'f', 'River Border': 'r'})

# Vocabulary and label counts
V = len(set(' '.join(df['Sentence']).split()))
label_counts = df['Label'].value_counts().to_dict()

# Prior probabilities (Laplace smoothing)
P_F = (label_counts.get('f', 0) + 1) / (sum(label_counts.values()) + V)
P_R = (label_counts.get('r', 0) + 1) / (sum(label_counts.values()) + V)

# Input sentence
test = input("Enter a sentence: ").lower().split()

# Calculate conditional probabilities
def word_prob(word, label):
    count = sum(word in s.lower().split() for s, l in zip(df['Sentence'], df['Label']) if l == label)
    return (count + 1) / (label_counts[label] + V)

prob_f = P_F * (pd.Series(test).apply(lambda w: word_prob(w, 'f')).prod())
prob_r = P_R * (pd.Series(test).apply(lambda w: word_prob(w, 'r')).prod())

# Result
print(f"\nP(f): {prob_f}, P(r): {prob_r}")
print("Sentence belongs to:", "Financial Institution (f)" if prob_f > prob_r else "River Border (r)")
