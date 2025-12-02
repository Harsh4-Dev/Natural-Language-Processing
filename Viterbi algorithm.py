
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
psi = []  # to store the j that gives max for each state
# --- Helper functions ---
def forward(alpha_prev, obs):
    alpha_curr = []

    for s in states:
        vals = np.array([alpha_prev[j] * trans_prob[(states[j], s)] for j in range(n)])
        j_max = np.argmax(vals)
        alpha_curr.append(vals[j_max] * emit_prob[(s, obs)])
        psi.append(j_max)
    return np.array(alpha_curr)

# --- Forward & Backward ---

for obs in obs_seq: alpha.append(forward(alpha[-1], obs))

# --- Output ---
print(psi)
print("Alpha:", np.round(alpha, 3))

