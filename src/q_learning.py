import numpy as np
import random


class Agent:
    def __init__(self, state_space, action_space, alpha = 0.3, gamma = 0.9, epsilon = 0.2):
        self.state_space = state_space
        self.action_space = action_space
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon 
        self.q_table = np.zeros((state_space, action_space))

    def select_action(self, state):
        if random.uniform(0, 1) < self.epsilon: #Explore
            action = random.randint(0, self.action_space - 1)
        else: #Exploit
            action = np.argmax(self.q_table[state]) 
        return action
        
    def update_q_value(self, state, action, reward, next_state):
        max_future_q = np.max(self.q_table[next_state])
        current_q = self.q_table[state, action]
        self.q_table[state, action] = current_q + self.alpha * (reward + self.gamma * max_future_q - current_q)

    def calculate_reward(self, current_state, action, next_state, goal_state):
        if next_state == goal_state:
            return 20
        else:
            return -1

class Environment:
    def __init__(self, grid_size = 10, goal_state = (9,9), obstacles = None):
        self.grid_size = grid_size
        self.goal_state = goal_state
        #Default obstacles 
        self.obstacles = obstacles if obstacles else [(3, 3), (4, 4), (5, 5), (6, 6)]
        self.actions = [0, 1, 2, 3]  # 'up', 'down', 'left', 'right'

    def valid_move(self, next_state):
        row, col = next_state
        return (0 <= row < self.grid_size and
                0 <= col < self.grid_size and
                next_state not in self.obstacles)

    def calculate_next_state(self, current_state, action):
        row, col = current_state

        if action == 0:  # 'up'
            next_state = (row - 1, col)
        elif action == 1:  # 'down'
            next_state = (row + 1, col)
        elif action == 2:  # 'left'
            next_state = (row, col - 1)
        elif action == 3:  # 'right'
            next_state = (row, col + 1)
        else:
            raise ValueError(f"Invalid action: {action}")
        
        if not self.valid_move(next_state):
            return current_state
        return next_state
        
    def reset(self):
        while True:
            start_state = (random.randint(0, self.grid_size - 1), random.randint(0, self.grid_size - 1))
            if start_state != self.goal_state and start_state not in self.obstacles:
                print(f"Environment reset. Starting position: {start_state}")
                return start_state
