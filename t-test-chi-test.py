import pandas as pd
import nltk, math, re, string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('stopwords')

# Load data
file_path = '/content/drive/MyDrive/datasets/'
df = pd.read_excel(f"{file_path}SASTRA University.xlsx")
text = " ".join(df[df.columns[0]].astype(str)).lower()

# Clean and tokenize
text = re.sub(f"[{string.punctuation}]", "", text)
tokens = [w for w in word_tokenize(text) if w not in stopwords.words('english')]
N = len(tokens)
print(f"Total words: {N}")

critical = float(input("Enter critical value: "))

# --- t-test function ---
def t_test(c1, c2, c12):
    p1, p2 = c1 / N, c2 / N
    expected = p1 * p2
    observed = c12 / N
    var = math.sqrt(observed / N) if observed else 1
    return (observed - expected) / var

# --- chi-square test function ---
def chi_square(c1, c2, c12):
    a, b = c12, c1 - c12
    c, d = c2 - c12, N - c1 - c2 + c12
    expected = lambda r, c: (r * c) / N
    ew1, ew2, ew3, ew4 = expected(a+b, a+c), expected(a+b, b+d), expected(c+d, a+c), expected(c+d, b+d)
    return ((a-ew1)**2)/ew1 + ((b-ew2)**2)/ew2 + ((c-ew3)**2)/ew3 + ((d-ew4)**2)/ew4

# --- Tests ---
for i in range(N - 1):
    w1, w2 = tokens[i], tokens[i+1]
    c1, c2 = tokens.count(w1), tokens.count(w2)
    c12 = sum(tokens[j]==w1 and tokens[j+1]==w2 for j in range(N-1))

    t_val = round(t_test(c1, c2, c12), 2)
    chi_val = round(chi_square(c1, c2, c12), 2)

    print(f"{w1} {w2} → t={t_val}, chi={chi_val}",
          "| collocated" if t_val > critical or chi_val > critical else "| not collocated")