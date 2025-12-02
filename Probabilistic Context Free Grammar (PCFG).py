
import nltk
from nltk import PCFG, ViterbiParser
from nltk.parse import InsideChartParser
import math

# Download NLTK resources
nltk.download('punkt', quiet=True)

# ----------------- PART 1: PCFG + VITERBI PARSER -----------------
print("=== VITERBI PARSER (PCFG) ===")

# Define a probabilistic context-free grammar
grammar = PCFG.fromstring("""
S -> NP VP [1.0]
VP -> V NP [0.7] | VP PP [0.3]
NP -> Det N [0.5] | NP PP [0.2] | 'John' [0.3]
PP -> P NP [1.0]
V -> 'saw' [0.2] | 'ate' [0.8]
Det -> 'the' [0.6] | 'a' [0.4]
N -> 'man' [0.5] | 'telescope' [0.5]
P -> 'with' [0.4] | 'in' [0.6]
""")

# Create a Viterbi parser
viterbi_parser = ViterbiParser(grammar)

# Parse a sentence
sentence = "John saw a man with a telescope".split()

# Print the most likely parse tree
for tree in viterbi_parser.parse(sentence):
    print(tree)

#custom cyk algo
# Define a Probabilistic Context-Free Grammar (PCFG)
pcfg = PCFG.fromstring("""
S -> NP VP [0.9] | VP [0.1]
VP -> V NP [0.5] | V [0.5]
NP -> Det N [0.3] | N [0.7]
N -> 'cat' [0.2] | 'book' [0.2] | 'bird' [0.2] | 'dog' [0.4]
V -> 'read' [0.1] | 'chased' [0.6] | 'ate' [0.3]
Det -> 'the' [0.5] | 'a' [0.5]
""")

# Create CYK-like parser (InsideChartParser implements probabilistic CYK)
parser = InsideChartParser(pcfg)

# Sentences to check
sentences = [
    "the cat chased the dog",
    "the dog chased the cat",
    "the dog chased the bird",
    "cat the read",
]

# Evaluate grammaticality and probability
for sent in sentences:
    tokens = sent.lower().split()
    parses = list(parser.parse(tokens))  # generate all possible parses

    if parses:
        # Take the most probable parse
        best_tree = max(parses, key=lambda t: t.prob())
        prob = best_tree.prob()
        print(f'The sentence "{sent}" is grammatically correct with probability {prob}')
        best_tree.pretty_print()
    else:
        print(f'The sentence "{sent}" is NOT grammatically correct.')
