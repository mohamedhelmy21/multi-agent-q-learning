from q_learning import Agent, Environment
import csv
import pandas as pd
import matplotlib.pyplot as plt



# Single-Agent Simulation
def run_simulation(episodes, grid_size=10):
    environment = Environment(grid_size)
    agent = Agent(state_space=grid_size**2, action_space=4)

    results = []  # To store episode length and total rewards

    for episode in range(episodes):
        state = environment.reset()
        state_index = state[0] * grid_size + state[1]
        total_reward = 0
        steps = 0

        while state != environment.goal_state:
            action = agent.select_action(state_index)
            next_state = environment.calculate_next_state(state, action)
            next_state_index = next_state[0] * grid_size + next_state[1]

            reward = agent.calculate_reward(state, action, next_state, environment.goal_state)

            agent.update_q_value(state_index, action, reward, next_state_index)

            state = next_state
            state_index = next_state_index

            total_reward += reward
            steps += 1

        results.append((episode + 1, steps, total_reward))
        print(f"Episode {episode + 1}: Steps = {steps}, Total Reward = {total_reward}")

    # Save results to CSV
    filename = f'single_agent_results_fixed_params_episodes_{episodes}_trial.csv'
    with open(filename, 'w', newline='') as csvfile:
        csv_writer = csv.writer(csvfile)
        csv_writer.writerow(['Episode', 'Steps', 'Total Reward'])
        csv_writer.writerows(results)

    # Plot results
    plot_results(results, episodes)

# Plot results
def plot_results(results, episodes):
    df = pd.DataFrame(results, columns=['Episode', 'Steps', 'Total Reward'])

    # Plot total rewards
    plt.figure(figsize=(10, 5))
    plt.plot(df['Episode'], df['Total Reward'], label='Total Reward')
    plt.title(f'Total Reward per Episode (Fixed Parameters, Episodes={episodes})')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.legend()
    plt.grid()
    plt.show()

    # Plot steps
    plt.figure(figsize=(10, 5))
    plt.plot(df['Episode'], df['Steps'], label='Steps', color='orange')
    plt.title(f'Steps per Episode (Fixed Parameters, Episodes={episodes})')
    plt.xlabel('Episode')
    plt.ylabel('Steps')
    plt.legend()
    plt.grid()
    plt.show()

    # Moving average of total rewards
    df['Reward_MA'] = df['Total Reward'].rolling(window=50).mean()
    plt.figure(figsize=(10, 5))
    plt.plot(df['Episode'], df['Reward_MA'], label='Moving Average of Total Reward', color='green')
    plt.title(f'Moving Average of Total Reward (Fixed Parameters, Episodes={episodes})')
    plt.xlabel('Episode')
    plt.ylabel('Moving Average of Total Reward')
    plt.legend()
    plt.grid()
    plt.show()

# Run simulations for 200, 800, and 1000 episodes
episode_counts = [200, 800, 1000]
for episodes in episode_counts:
    run_simulation(episodes, grid_size=10)

# Single-Agent Simulation trying different values of epsilon
# def run_simulation_ex(episodes, grid_size=10, epsilon=0.1):
#     environment = Environment(grid_size)
#     agent = Agent(state_space=grid_size**2, action_space=4, epsilon=epsilon)

#     results = []  # To store episode length and total rewards

#     for episode in range(episodes):
#         state = environment.reset()
#         state_index = state[0] * grid_size + state[1]
#         total_reward = 0
#         steps = 0

#         while state != environment.goal_state:
#             action = agent.select_action(state_index)
#             next_state = environment.calculate_next_state(state, action)
#             next_state_index = next_state[0] * grid_size + next_state[1]

#             reward = agent.calculate_reward(state, action, next_state, environment.goal_state)

#             agent.update_q_value(state_index, action, reward, next_state_index)

#             state = next_state
#             state_index = next_state_index

#             total_reward += reward
#             steps += 1

#         results.append((episode + 1, steps, total_reward))
#         print(f"Episode {episode + 1}: Steps = {steps}, Total Reward = {total_reward}")

#     # Save results to CSV
#     filename = f'single_agent_results_epsilon_{epsilon}_episodes_{episodes}.csv'
#     with open(filename, 'w', newline='') as csvfile:
#         csv_writer = csv.writer(csvfile)
#         csv_writer.writerow(['Episode', 'Steps', 'Total Reward'])
#         csv_writer.writerows(results)

#     # Plot results
#     plot_results(results, epsilon, episodes)

# # Plot results
# def plot_results(results, epsilon, episodes):
#     df = pd.DataFrame(results, columns=['Episode', 'Steps', 'Total Reward'])

#     # Plot total rewards
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Total Reward'], label='Total Reward')
#     plt.title(f'Total Reward per Episode (Epsilon={epsilon}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()

#     # Plot steps
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Steps'], label='Steps', color='orange')
#     plt.title(f'Steps per Episode (Epsilon={epsilon}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Steps')
#     plt.legend()
#     plt.grid()
#     plt.show()

#     # Moving average of total rewards
#     df['Reward_MA'] = df['Total Reward'].rolling(window=50).mean()
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Reward_MA'], label='Moving Average of Total Reward', color='green')
#     plt.title(f'Moving Average of Total Reward (Epsilon={epsilon}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Moving Average of Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()


# # Combine results and compare epsilons
# def plot_combined_results(all_results, epsilon_values):
#     combined_df = pd.concat(all_results, keys=epsilon_values, names=['Epsilon', 'Index']).reset_index(level=0)

#     plt.figure(figsize=(12, 6))
#     for epsilon in epsilon_values:
#         subset = combined_df[combined_df['Epsilon'] == epsilon]
#         plt.plot(subset['Episode'], subset['Total Reward'], label=f'Epsilon={epsilon}')

#     plt.title('Comparison of Total Reward Trends for Different Epsilon Values')
#     plt.xlabel('Episode')
#     plt.ylabel('Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()

# # Analyze results to determine the best epsilon value
# def analyze_results(all_results, epsilon_values):
#     combined_df = pd.concat(all_results, keys=epsilon_values, names=['Epsilon', 'Index']).reset_index(level=0)

#     analysis = []
#     for epsilon in epsilon_values:
#         subset = combined_df[combined_df['Epsilon'] == epsilon]
#         avg_reward = subset['Total Reward'].mean()
#         avg_steps = subset['Steps'].mean()
#         reward_variance = subset['Total Reward'].var()
#         analysis.append((epsilon, avg_reward, avg_steps, reward_variance))

#     analysis_df = pd.DataFrame(analysis, columns=['Epsilon', 'Avg Reward', 'Avg Steps', 'Reward Variance'])
#     print("Analysis of Epsilon Values:")
#     print(analysis_df)

#     # Plot bar charts
#     analysis_df.plot(x='Epsilon', y='Avg Reward', kind='bar', title='Average Rewards by Epsilon')
#     plt.ylabel('Average Reward')
#     plt.grid()
#     plt.show()

#     analysis_df.plot(x='Epsilon', y='Avg Steps', kind='bar', title='Average Steps by Epsilon', color='orange')
#     plt.ylabel('Average Steps')
#     plt.grid()
#     plt.show()

#     analysis_df.plot(x='Epsilon', y='Reward Variance', kind='bar', title='Reward Variance by Epsilon', color='purple')
#     plt.ylabel('Reward Variance')
#     plt.grid()
#     plt.show()

#     return analysis_df

# #Run the simulation with different epsilon values and episode counts
# epsilon_values = [0.1, 0.2, 0.5]
# episode_counts = [200, 800, 1000]
# all_results = []

# for episodes in episode_counts:
#     for epsilon in epsilon_values:
#         run_simulation_ex(episodes, grid_size=10, epsilon=epsilon)
#         results_file = f'single_agent_results_epsilon_{epsilon}_episodes_{episodes}.csv'
#         all_results.append(pd.read_csv(results_file))

# plot_combined_results(all_results, epsilon_values)
# analysis_df = analyze_results(all_results, epsilon_values)

# # Determine the best epsilon value
# best_epsilon = analysis_df.loc[analysis_df['Avg Reward'].idxmax()]
# print(f"Best Epsilon Value Based on Average Reward: {best_epsilon['Epsilon']}")

# # Single-Agent Simulation trying different values of alpha
# def run_simulation_lr(episodes, grid_size=10, alpha=0.1):
#     environment = Environment(grid_size)
#     agent = Agent(state_space=grid_size**2, action_space=4, alpha=alpha)

#     results = []  # To store episode length and total rewards

#     for episode in range(episodes):
#         state = environment.reset()
#         state_index = state[0] * grid_size + state[1]
#         total_reward = 0
#         steps = 0

#         while state != environment.goal_state:
#             action = agent.select_action(state_index)
#             next_state = environment.calculate_next_state(state, action)
#             next_state_index = next_state[0] * grid_size + next_state[1]

#             reward = agent.calculate_reward(state, action, next_state, environment.goal_state)

#             agent.update_q_value(state_index, action, reward, next_state_index)

#             state = next_state
#             state_index = next_state_index

#             total_reward += reward
#             steps += 1

#         results.append((episode + 1, steps, total_reward))
#         print(f"Episode {episode + 1}: Steps = {steps}, Total Reward = {total_reward}")

#     # Save results to CSV
#     filename = f'single_agent_results_alpha_{alpha}_episodes_{episodes}.csv'
#     with open(filename, 'w', newline='') as csvfile:
#         csv_writer = csv.writer(csvfile)
#         csv_writer.writerow(['Episode', 'Steps', 'Total Reward'])
#         csv_writer.writerows(results)

#     # Plot results
#     plot_results(results, alpha, episodes)

# # Plot results
# def plot_results(results, alpha, episodes):
#     df = pd.DataFrame(results, columns=['Episode', 'Steps', 'Total Reward'])

#     # Plot total rewards
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Total Reward'], label='Total Reward')
#     plt.title(f'Total Reward per Episode (Alpha={alpha}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()

#     # Plot steps
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Steps'], label='Steps', color='orange')
#     plt.title(f'Steps per Episode (Alpha={alpha}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Steps')
#     plt.legend()
#     plt.grid()
#     plt.show()

#     # Moving average of total rewards
#     df['Reward_MA'] = df['Total Reward'].rolling(window=50).mean()
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Reward_MA'], label='Moving Average of Total Reward', color='green')
#     plt.title(f'Moving Average of Total Reward (Alpha={alpha}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Moving Average of Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()

# # Combine results and compare learning rates
# def plot_combined_results(all_results, alpha_values):
#     combined_df = pd.concat(all_results, keys=alpha_values, names=['Alpha', 'Index']).reset_index(level=0)

#     plt.figure(figsize=(12, 6))
#     for alpha in alpha_values:
#         subset = combined_df[combined_df['Alpha'] == alpha]
#         plt.plot(subset['Episode'], subset['Total Reward'], label=f'Alpha={alpha}')

#     plt.title('Comparison of Total Reward Trends for Different Alpha Values')
#     plt.xlabel('Episode')
#     plt.ylabel('Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()

# # Analyze results to determine the best learning rate
# def analyze_results(all_results, alpha_values):
#     combined_df = pd.concat(all_results, keys=alpha_values, names=['Alpha', 'Index']).reset_index(level=0)

#     analysis = []
#     for alpha in alpha_values:
#         subset = combined_df[combined_df['Alpha'] == alpha]
#         avg_reward = subset['Total Reward'].mean()
#         avg_steps = subset['Steps'].mean()
#         reward_variance = subset['Total Reward'].var()
#         analysis.append((alpha, avg_reward, avg_steps, reward_variance))

#     analysis_df = pd.DataFrame(analysis, columns=['Alpha', 'Avg Reward', 'Avg Steps', 'Reward Variance'])
#     print("Analysis of Learning Rates:")
#     print(analysis_df)

#     # Plot bar charts
#     analysis_df.plot(x='Alpha', y='Avg Reward', kind='bar', title='Average Rewards by Learning Rate')
#     plt.ylabel('Average Reward')
#     plt.grid()
#     plt.show()

#     analysis_df.plot(x='Alpha', y='Avg Steps', kind='bar', title='Average Steps by Learning Rate', color='orange')
#     plt.ylabel('Average Steps')
#     plt.grid()
#     plt.show()

#     analysis_df.plot(x='Alpha', y='Reward Variance', kind='bar', title='Reward Variance by Learning Rate', color='purple')
#     plt.ylabel('Reward Variance')
#     plt.grid()
#     plt.show()

#     return analysis_df

# # Run the simulation with different learning rates and episode counts
# alpha_values = [0.05, 0.1, 0.3]
# episode_counts = [200, 800, 1000]
# all_results = []

# for episodes in episode_counts:
#     for alpha in alpha_values:
#         run_simulation_lr(episodes, grid_size=10, alpha=alpha)
#         results_file = f'single_agent_results_alpha_{alpha}_episodes_{episodes}.csv'
#         all_results.append(pd.read_csv(results_file))

# plot_combined_results(all_results, alpha_values)
# analysis_df = analyze_results(all_results, alpha_values)

# # Determine the best learning rate
# best_alpha = analysis_df.loc[analysis_df['Avg Reward'].idxmax()]
# print(f"Best Learning Rate Based on Average Reward: {best_alpha['Alpha']}")

# # Single-Agent Simulation trying different values of gamma
# def run_simulation_df(episodes, grid_size=10, gamma=0.9):
#     environment = Environment(grid_size)
#     agent = Agent(state_space=grid_size**2, action_space=4, gamma=gamma)

#     results = []  # To store episode length and total rewards

#     for episode in range(episodes):
#         state = environment.reset()
#         state_index = state[0] * grid_size + state[1]
#         total_reward = 0
#         steps = 0

#         while state != environment.goal_state:
#             action = agent.select_action(state_index)
#             next_state = environment.calculate_next_state(state, action)
#             next_state_index = next_state[0] * grid_size + next_state[1]

#             reward = agent.calculate_reward(state, action, next_state, environment.goal_state)

#             agent.update_q_value(state_index, action, reward, next_state_index)

#             state = next_state
#             state_index = next_state_index

#             total_reward += reward
#             steps += 1

#         results.append((episode + 1, steps, total_reward))
#         print(f"Episode {episode + 1}: Steps = {steps}, Total Reward = {total_reward}")

#     # Save results to CSV
#     filename = f'single_agent_results_gamma_{gamma}_episodes_{episodes}.csv'
#     with open(filename, 'w', newline='') as csvfile:
#         csv_writer = csv.writer(csvfile)
#         csv_writer.writerow(['Episode', 'Steps', 'Total Reward'])
#         csv_writer.writerows(results)

#     # Plot results
#     plot_results(results, gamma, episodes)

# # Plot results
# def plot_results(results, gamma, episodes):
#     df = pd.DataFrame(results, columns=['Episode', 'Steps', 'Total Reward'])

#     # Plot total rewards
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Total Reward'], label='Total Reward')
#     plt.title(f'Total Reward per Episode (Gamma={gamma}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()

#     # Plot steps
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Steps'], label='Steps', color='orange')
#     plt.title(f'Steps per Episode (Gamma={gamma}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Steps')
#     plt.legend()
#     plt.grid()
#     plt.show()

#     # Moving average of total rewards
#     df['Reward_MA'] = df['Total Reward'].rolling(window=50).mean()
#     plt.figure(figsize=(10, 5))
#     plt.plot(df['Episode'], df['Reward_MA'], label='Moving Average of Total Reward', color='green')
#     plt.title(f'Moving Average of Total Reward (Gamma={gamma}, Episodes={episodes})')
#     plt.xlabel('Episode')
#     plt.ylabel('Moving Average of Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()


# # Combine results and compare discount factors
# def plot_combined_results(all_results, gamma_values):
#     combined_df = pd.concat(all_results, keys=gamma_values, names=['Gamma', 'Index']).reset_index(level=0)

#     plt.figure(figsize=(12, 6))
#     for gamma in gamma_values:
#         subset = combined_df[combined_df['Gamma'] == gamma]
#         plt.plot(subset['Episode'], subset['Total Reward'], label=f'Gamma={gamma}')

#     plt.title('Comparison of Total Reward Trends for Different Gamma Values')
#     plt.xlabel('Episode')
#     plt.ylabel('Total Reward')
#     plt.legend()
#     plt.grid()
#     plt.show()

# # Analyze results to determine the best discount factor
# def analyze_results(all_results, gamma_values):
#     combined_df = pd.concat(all_results, keys=gamma_values, names=['Gamma', 'Index']).reset_index(level=0)

#     analysis = []
#     for gamma in gamma_values:
#         subset = combined_df[combined_df['Gamma'] == gamma]
#         avg_reward = subset['Total Reward'].mean()
#         avg_steps = subset['Steps'].mean()
#         reward_variance = subset['Total Reward'].var()
#         analysis.append((gamma, avg_reward, avg_steps, reward_variance))

#     analysis_df = pd.DataFrame(analysis, columns=['Gamma', 'Avg Reward', 'Avg Steps', 'Reward Variance'])
#     print("Analysis of Discount Factors:")
#     print(analysis_df)

#     # Plot bar charts
#     analysis_df.plot(x='Gamma', y='Avg Reward', kind='bar', title='Average Rewards by Discount Factor')
#     plt.ylabel('Average Reward')
#     plt.grid()
#     plt.show()

#     analysis_df.plot(x='Gamma', y='Avg Steps', kind='bar', title='Average Steps by Discount Factor', color='orange')
#     plt.ylabel('Average Steps')
#     plt.grid()
#     plt.show()

#     analysis_df.plot(x='Gamma', y='Reward Variance', kind='bar', title='Reward Variance by Discount Factor', color='purple')
#     plt.ylabel('Reward Variance')
#     plt.grid()
#     plt.show()

#     return analysis_df

# # Run the simulation with different discount factors and episode counts
# gamma_values = [0.5, 0.7, 0.9]
# episode_counts = [200, 800, 1000]
# all_results = []

# for episodes in episode_counts:
#     for gamma in gamma_values:
#         run_simulation_df(episodes, grid_size=10, gamma=gamma)
#         results_file = f'single_agent_results_gamma_{gamma}_episodes_{episodes}.csv'
#         all_results.append(pd.read_csv(results_file))

# plot_combined_results(all_results, gamma_values)
# analysis_df = analyze_results(all_results, gamma_values)

# # Determine the best discount factor
# best_gamma = analysis_df.loc[analysis_df['Avg Reward'].idxmax()]
# print(f"Best Discount Factor Based on Average Reward: {best_gamma['Gamma']}")
