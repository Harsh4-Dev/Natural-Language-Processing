
import numpy as np

# --- Input Section ---
n = int(input("Enter number of states: "))
states = [input(f"Name of state {i}: ") for i in range(n)]
start_prob = np.array([float(input(f"Initial P({s}): ")) for s in states])

emissions = input("Enter emission symbols: ").split()
emit_prob = {(s, e): float(input(f"P({e}|{s}): ")) for s in states for e in emissions}

print("\nEnter transition probabilities:")
trans_prob = {(s1, s2): float(input(f"P({s2}|{s1}): ")) for s1 in states for s2 in states}

obs_seq = input("\nEnter output sequence: ").split()
print("Observations:", obs_seq)

alpha = [start_prob]        # forward probabilities at t=0
beta = [np.ones(n)]
# --- Helper functions ---
def forward(alpha_prev, obs):
    return np.array([
        sum(alpha_prev[j] * trans_prob[(states[j], s)] for j in range(n)) * emit_prob[(s, obs)]
        for s in states
    ])

def backward(beta_next, obs):
    return np.array([
        sum(beta_next[j] * trans_prob[(s, states[j])] * emit_prob[(states[j], obs)] for j in range(n))
        for s in states
    ])

# --- Forward & Backward ---

for obs in obs_seq: alpha.append(forward(alpha[-1], obs))
for obs in reversed(obs_seq): beta.insert(0, backward(beta[0], obs))

# --- Compute Gamma (state probabilities) ---
gamma = [a * b / np.sum(a * b) for a, b in zip(alpha, beta)]
seq_idx = [int(np.argmax(g)) for g in gamma]
seq = [states[i] for i in seq_idx]

# --- Output ---
print("\nMost Likely Hidden State Sequence:", seq)
print("Alpha:", np.round(alpha, 3))
print("Beta:", np.round(beta, 3))
print("Gamma:", np.round(gamma, 3))
