import numpy as np

class Agent:
    def __init__(self, k, epsilon, alpha=None):
        self.k = k
        self.epsilon = epsilon
        self.alpha = alpha
        self.reset()

    def select_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.randint(self.k)
        else:
            return np.argmax(self.q_estimates)

    def update_q(self, action, reward):
        self.action_counts[action] += 1
        # Incremental mean: Q <- Q + (1/N)(R - Q)
        if self.alpha is None:
            alpha = 1 / self.action_counts[action]
        else:
            alpha = self.alpha
        self.q_estimates[action] += alpha * (reward - self.q_estimates[action])

    def reset(self):
        self.q_estimates = np.zeros(self.k)  # Q(a)
        self.action_counts = np.zeros(self.k)  # N(a)