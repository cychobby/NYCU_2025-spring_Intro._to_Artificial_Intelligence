from BanditEnv import BanditEnv
from Agent import Agent
import random
import matplotlib.pyplot as plt
import numpy as np

epsilons = [0, 0.01, 0.1]
k = 10
steps = 10000
runs = 2000

def part3_experiment(epsilon, k, steps, runs):  # part2~3
    all_rewards = np.zeros((runs, steps))
    all_optimal = np.zeros((runs, steps))

    for run in range(runs):
        env = BanditEnv(k)
        agent = Agent(k, epsilon)
        optimal_action = np.argmax(env.q_true)

        for t in range(steps):
            action = agent.select_action()
            reward = env.step(action)
            agent.update_q(action, reward)
            all_rewards[run, t] = reward
            all_optimal[run, t] = 1 if action == optimal_action else 0

    avg_rewards = np.mean(all_rewards, axis=0)
    optimal_action_perc = np.mean(all_optimal, axis=0) * 100
    return avg_rewards, optimal_action_perc

def part5_nonstationary_experiment(epsilon, k, steps, runs):  # part4~5
    all_rewards = np.zeros((runs, steps))
    all_optimal = np.zeros((runs, steps))

    for run in range(runs):
        env = BanditEnv(k, stationary=False)
        agent = Agent(k, epsilon)
        optimal_action = np.argmax(env.q_true)
        
        for t in range(steps):
            action = agent.select_action()
            reward = env.step(action)
            agent.update_q(action, reward)
            all_rewards[run, t] = reward
            all_optimal[run, t] = 1 if action == optimal_action else 0

    avg_rewards = np.mean(all_rewards, axis=0)
    optimal_action_perc = np.mean(all_optimal, axis=0) * 100
    return avg_rewards, optimal_action_perc

def part7_nonstationary_alpha_experiment(epsilon, alpha, k, steps, runs):  # part6~7
    all_rewards = np.zeros((runs, steps))
    all_optimal = np.zeros((runs, steps))

    for run in range(runs):
        env = BanditEnv(k, stationary=False)
        agent = Agent(k, epsilon, alpha)

        for t in range(steps):
            action = agent.select_action()
            reward = env.step(action)
            agent.update_q(action, reward)
            all_rewards[run, t] = reward
            optimal_action = np.argmax(env.q_true)
            all_optimal[run, t] = 1 if action == optimal_action else 0

    avg_rewards = np.mean(all_rewards, axis=0)
    optimal_action_perc = np.mean(all_optimal, axis=0) * 100
    return avg_rewards, optimal_action_perc

def plot_results(results):
    plt.figure(figsize=(12, 5))

    # Average Reward
    plt.subplot(1, 2, 1)
    for eps, (avg_rewards, _) in results.items():
        plt.plot(avg_rewards, label=f"ε = {eps}")
    plt.title("Average Reward")
    plt.xlabel("Steps")
    plt.ylabel("Average Reward")
    plt.legend()

    # Optimal Action rate
    plt.subplot(1, 2, 2)
    for eps, (_, optimal_percent) in results.items():
        plt.plot(optimal_percent, label=f"ε = {eps}")
    plt.title("Optimal Action rate")
    plt.xlabel("Steps")
    plt.ylabel("Optimal Action (%)")
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    results = {}

    k = 10
    epsilon = 0.1

    env = BanditEnv(k, stationary=False)
    agent = Agent(k, epsilon)

    print("processing part 3")
    for eps in epsilons:
        print(f"Running ε = {eps} ...")
        rewards, optimal = part3_experiment(eps, k, 1000, runs)
        results[eps] = (rewards, optimal)
    plot_results(results)

    print("processing part 5")
    for eps in epsilons:
        print(f"Running ε = {eps} ...")
        rewards, optimal = part5_nonstationary_experiment(eps, k, steps, runs)
        results[eps] = (rewards, optimal)
    plot_results(results)

    print("processing part 7")
    for eps in epsilons:
        print(f"Running ε = {eps} ...")
        rewards, optimal = part7_nonstationary_alpha_experiment(eps, 0.1, k, steps, runs)
        results[eps] = (rewards, optimal)
    plot_results(results)