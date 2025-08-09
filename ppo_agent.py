import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical


class PPONetwork(nn.Module):
    def __init__(self, input_dim=9, num_actions=4, hidden_dim=64):
        super().__init__()
        
        # Shared layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # Actor head
        self.actor = nn.Linear(hidden_dim, num_actions)
        
        # Critic head
        self.critic = nn.Linear(hidden_dim, 1)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        action_logits = self.actor(x)
        value = self.critic(x)
        
        return action_logits, value


class PPOAgent:
    def __init__(self, input_dim=9, num_actions=4, lr=0.003):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.network = PPONetwork(input_dim, num_actions).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        
        # PPO parameters
        self.gamma = 0.99
        self.clip_epsilon = 0.2
        self.value_coef = 0.5
        self.entropy_coef = 0.05
    
    def get_action(self, obs):
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0).to(self.device)
            action_logits, _ = self.network(obs_tensor)
            dist = Categorical(logits=action_logits)
            action = dist.sample()
            return action.item(), dist.log_prob(action).item()
    
    def compute_returns(self, rewards):
        returns = []
        G = 0
        for reward in reversed(rewards):
            G = reward + self.gamma * G
            returns.insert(0, G)
        return returns
    
    def update(self, states, actions, old_log_probs, rewards):
        # Compute returns
        returns = self.compute_returns(rewards)
        
        # Convert to tensors
        states_tensor = torch.tensor(np.array(states), dtype=torch.float32).to(self.device)
        actions_tensor = torch.tensor(actions, dtype=torch.long).to(self.device)
        old_log_probs_tensor = torch.tensor(old_log_probs, dtype=torch.float32).to(self.device)
        returns_tensor = torch.tensor(returns, dtype=torch.float32).to(self.device)
        
        # Forward pass
        action_logits, values = self.network(states_tensor)
        dist = Categorical(logits=action_logits)
        new_log_probs = dist.log_prob(actions_tensor)
        
        # Compute advantages
        advantages = returns_tensor - values.squeeze()
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO loss
        ratio = torch.exp(new_log_probs - old_log_probs_tensor)
        clipped_ratio = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
        policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
        
        # Value loss
        value_loss = F.mse_loss(values.squeeze(), returns_tensor)
        
        # Entropy loss
        entropy_loss = -dist.entropy().mean()
        
        # Total loss
        total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
        
        # Update
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()
    
    def save(self, path):
        torch.save(self.network.state_dict(), path)
    
    def load(self, path):
        self.network.load_state_dict(torch.load(path, map_location=self.device))