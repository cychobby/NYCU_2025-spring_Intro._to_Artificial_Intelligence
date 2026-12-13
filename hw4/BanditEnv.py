import numpy as np

class BanditEnv:
    def __init__(self, k, stationary=True):
        self.k = k
        self.stationary = stationary
        self.reset()

    def reset(self):
        self.q_true = np.random.normal(loc=0.0, scale=1.0, size=self.k)
        self.actions = []
        self.rewards = []

    def step(self, action):
        # get reward from action
        reward = np.random.normal(loc=self.q_true[action], scale=1.0)
        self.actions.append(action)
        self.rewards.append(reward)
        if not self.stationary:
            self.q_true += np.random.normal(0, 0.01, size=self.k)

        return reward

    def export_history(self):
        return self.actions, self.rewards