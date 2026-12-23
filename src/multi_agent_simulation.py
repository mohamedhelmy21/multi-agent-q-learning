from q_learning import Agent, Environment
import numpy as np
import csv
import json
import pandas as pd
import matplotlib.pyplot as plt

# Multi-Agent Simulation
def run_multi_agent_simulation(episodes, grid_size=10, num_agents=4, shared_q_table=False):
    environment = Environment(grid_size)

    # Initialize agents
    if shared_q_table:
        shared_table = np.zeros((grid_size**2, 4))
        agents = [Agent(state_space=grid_size**2, action_space=4) for _ in range(num_agents)]
        for agent in agents:
            agent.q_table = shared_table  # All agents share the same Q-table
    else:
        agents = [Agent(state_space=grid_size**2, action_space=4) for _ in range(num_agents)]

    total_rewards_per_agent = [[] for _ in range(num_agents)]  # To track rewards per agent across episodes
    cumulative_rewards_per_agent = [[0] for _ in range(num_agents)]  # To track cumulative rewards per agent
    total_steps_per_episode = []  # To track steps per episode

    csv_data = []  # To save simulation data

    for episode in range(episodes):
        states = [environment.reset() for _ in range(num_agents)]
        state_indices = [s[0] * grid_size + s[1] for s in states]
        total_rewards = [0 for _ in range(num_agents)]
        steps = 0

        while any(state != environment.goal_state for state in states):
            steps += 1
            for i, agent in enumerate(agents):
                if states[i] == environment.goal_state:
                    continue

                action = agent.select_action(state_indices[i])
                next_state = environment.calculate_next_state(states[i], action)
                next_state_index = next_state[0] * grid_size + next_state[1]

                reward = agent.calculate_reward(states[i], action, next_state, environment.goal_state)
                agent.update_q_value(state_indices[i], action, reward, next_state_index)

                states[i] = next_state
                state_indices[i] = next_state_index
                total_rewards[i] += reward

        # Record total rewards and steps
        for i in range(num_agents):
            total_rewards_per_agent[i].append(total_rewards[i])
            cumulative_rewards_per_agent[i].append(cumulative_rewards_per_agent[i][-1] + total_rewards[i])
        total_steps_per_episode.append(steps)

        # Store episode data
        episode_data = [episode + 1, steps]
        for i in range(num_agents):
            episode_data.extend([states[i], total_rewards[i], list(agents[i].q_table.flatten())])
        csv_data.append(episode_data)

        print(f"Episode {episode + 1}: Steps = {steps}, Total Rewards = {total_rewards}")

    # Save results to CSV
    headers = ["Episode", "Steps"]
    for i in range(num_agents):
        headers += [f"Agent {i + 1} Position", f"Agent {i + 1} Reward", f"Agent {i + 1} Q-Values"]

    csv_filename = f'multi_agent_simulation_results_{episodes}_episodes_shared_q_table.csv' if shared_q_table else f'multi_agent_simulation_results_{episodes}_episodes_independent_q_table.csv'
    with open(csv_filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        for row in csv_data:
            formatted_row = []
            for item in row:
                if isinstance(item, np.ndarray):  # Check if the item is a numpy array
                    q_values_serializable = {str(index): float(value) for index, value in enumerate(item.flatten())}
                    formatted_row.append(json.dumps(q_values_serializable))  # Convert to JSON string
                else:
                    formatted_row.append(item)
            writer.writerow(formatted_row)

     # Save Q-tables to CSV
    for i, agent in enumerate(agents):
        q_table_filename = f'q_table_agent_{i + 1}_{episodes}_episodes_shared.csv' if shared_q_table else f'q_table_agent_{i + 1}_{episodes}_episodes_independent.csv'
        with open(q_table_filename, 'w', newline='') as q_file:
            q_writer = csv.writer(q_file)
            q_writer.writerow(["State"] + [f"Action {a}" for a in range(agent.action_space)])
            for state in range(agent.q_table.shape[0]):
                q_writer.writerow([state] + list(agent.q_table[state]))

    # Visualize total rewards over episodes for each agent
    plt.figure(figsize=(12, 6))
    for i in range(num_agents):
        plt.plot(range(1, episodes + 1), total_rewards_per_agent[i], label=f'Agent {i + 1}')
    plt.title(f'Total Rewards per Episode (Multi-Agent Simulation, {"Shared" if shared_q_table else "Independent"} Q-table, {episodes} Episodes)')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid()
    #plt.savefig(f'multi_agent_rewards_plot_{episodes}_episodes_{"shared" if shared_q_table else "independent"}.png')
    plt.show()

    # Visualize total steps per episode
    plt.figure(figsize=(12, 6))
    plt.plot(range(1, episodes + 1), total_steps_per_episode, label='Steps per Episode', color='orange')
    plt.title(f'Total Steps per Episode (Multi-Agent Simulation, {"Shared" if shared_q_table else "Independent"} Q-table, {episodes} Episodes)')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    plt.legend()
    plt.grid()
    #plt.savefig(f'multi_agent_steps_plot_{episodes}_episodes_{"shared" if shared_q_table else "independent"}.png')
    plt.show()

    # Visualize cumulative rewards over episodes for each agent
    plt.figure(figsize=(12, 6))
    for i in range(num_agents):
        plt.plot(range(0, episodes + 1), cumulative_rewards_per_agent[i], label=f'Agent {i + 1}')
    plt.title(f'Cumulative Rewards per Episode (Multi-Agent Simulation, {"Shared" if shared_q_table else "Independent"} Q-table, {episodes} Episodes)')
    plt.xlabel('Episode')
    plt.ylabel('Cumulative Reward')
    plt.legend()
    plt.grid()
    #plt.savefig(f'multi_agent_cumulative_rewards_plot_{episodes}_episodes_{"shared" if shared_q_table else "independent"}.png')
    plt.show()

# Run simulations for 200, 800, and 1000 episodes with shared and independent Q-tables
scenarios = [(200, True), (200, False), (800, True), (800, False), (1000, True), (1000, False)]
for episodes, shared in scenarios:
    print(f"Running simulation for {episodes} episodes with {'shared' if shared else 'independent'} Q-tables...")
    run_multi_agent_simulation(episodes, grid_size=10, num_agents=4, shared_q_table=shared)
