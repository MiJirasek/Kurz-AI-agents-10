# Pacman Reinforcement Learning with PPO

A simplified Pacman game environment for reinforcement learning using Proximal Policy Optimization (PPO).

## Overview

This project implements:
- **Custom Pacman Environment**: A simplified 12x12 grid Pacman game built with Gymnasium
- **PPO Agent**: Proximal Policy Optimization algorithm for training the agent
- **Training Pipeline**: Complete training and testing workflow

### Game Mechanics
- **Objective**: Collect all dots while avoiding two intelligent ghosts
- **Grid**: 12x12 game board with barriers
- **Actions**: UP (0), DOWN (1), LEFT (2), RIGHT (3)  
- **Forced Movement**: Pacman must always move (cannot stay stationary)
- **Rewards** (Enhanced for Active Play):
  - +10.0+ for collecting a dot (with increasing progress bonus)
  - +0.6 proximity reward for moving toward dots (0.6/distance formula)
  - +0.5 exploration bonus for visiting new areas
  - +100.0 bonus for collecting all dots (win)
  - -20.0 penalty for being caught by either ghost (lose)
  - +0.1 movement bonus per step
  - Enhanced ghost avoidance penalties based on closest ghost

## Project Structure

```
├── main.py           # Training and testing script
├── pacman_env.py     # Pacman environment implementation
├── ppo_agent.py      # PPO agent implementation
├── pyproject.toml    # Dependencies
└── README.md         # This file
```

## Setup

1. **Install dependencies**:
   ```bash
   uv sync
   # OR with pip:
   pip install torch gymnasium numpy matplotlib
   ```

2. **Activate virtual environment** (if using uv):
   ```bash
   source venv/bin/activate  # Linux/Mac
   # OR
   venv\Scripts\activate     # Windows
   ```

## Usage

### Training

Train the PPO agent:
```bash
python main.py
```

This will:
- Train for 300 episodes
- Show progress every 50 episodes
- Save the best model as `best_model.pth`
- Ask if you want to test after training

### Testing

Test a trained model:
```bash
python main.py test
```

This will:
- Load the trained model
- Run 3 test episodes with visualization
- Show the agent's gameplay step by step

## Implementation Details

### Environment (`pacman_env.py`)

The `PacmanEnv` class implements a Gymnasium environment with:

- **Observation Space**: 9-dimensional vector `[pacman_x, pacman_y, ghost1_x, ghost1_y, ghost2_x, ghost2_y, dots_remaining, min_ghost_distance, safe_directions]`
- **Action Space**: Discrete(4) for four directional movements
- **Reward Function**: Balanced to encourage dot collection and ghost avoidance

### PPO Agent (`ppo_agent.py`)

The `PPOAgent` implements:

- **Network Architecture**: 
  - Input: 9-dimensional observation
  - Hidden layers: 64 neurons each with ReLU activation
  - Outputs: Action logits and state value

- **PPO Algorithm**:
  - Clipped surrogate objective
  - Value function loss
  - Entropy regularization
  - Discount factor (γ=0.99)

### Training Process (`main.py`)

The training loop:

1. **Episode Collection**: Gather states, actions, rewards for full episodes
2. **Return Calculation**: Compute discounted returns
3. **PPO Update**: Update policy using PPO loss
4. **Model Saving**: Save best performing models

## Key Features

### Enhanced Design
- **Compact state space**: 9D observation vector instead of visual input
- **Forced movement system**: Pacman cannot stay stationary, must always move
- **Dual ghost challenge**: Two independent intelligent ghosts with different behaviors
- **Advanced reward structure**: Strong incentives for dot collection, exploration, and ghost avoidance
- **Challenging grid**: 12x12 size with barriers for complex navigation
- **Smart ghost AI**: Both ghosts use advanced chase/exploration behavior with anti-oscillation

### PPO Implementation
- **Actor-Critic architecture**: Combined policy and value networks
- **Clipped objective**: Prevents large policy updates
- **Advantage estimation**: Uses discounted returns minus baseline
- **Entropy regularization**: Encourages exploration

## Performance

Expected training results:
- **Episode 0-75**: Random exploration, learning forced movement
- **Episode 75-200**: Learning basic movement and dot collection with dual ghost avoidance
- **Episode 200-300**: Developing strategies for two-ghost scenarios

Successful agents typically achieve:
- **Average reward > 5**: Consistently collecting most dots
- **Win rate > 50%**: Regularly completing episodes successfully
- **Efficient play**: Minimal unnecessary movements

## Hyperparameters

Key parameters in the implementation:

```python
# Environment  
GRID_SIZE = 12
MAX_STEPS = 200

# PPO Agent  
LEARNING_RATE = 0.003
GAMMA = 0.99           # Discount factor
CLIP_EPSILON = 0.2     # PPO clip ratio
VALUE_COEF = 0.5       # Value loss coefficient
ENTROPY_COEF = 0.05    # Entropy bonus coefficient

# Training
NUM_EPISODES = 300
LOG_INTERVAL = 50
```

## Customization

### Environment Modifications
```python
# In pacman_env.py
self.grid_size = 15     # Even larger grid
self.max_steps = 400    # Longer episodes

# The environment now features:
# - Enhanced reward system with proximity incentives
# - Barriers for navigation complexity  
# - Anti-stationary penalties for active play
```

### Agent Modifications
```python
# In ppo_agent.py  
hidden_dim=128          # Larger network
lr=0.001               # Different learning rate
self.gamma = 0.95      # Different discount factor
```

### Training Modifications
```python
# In main.py
for episode in range(500):  # More episodes if needed
if episode % 25 == 0:        # More frequent logging
```

## Troubleshooting

### Common Issues

1. **"No module named torch"**:
   ```bash
   pip install torch
   ```

2. **Training not improving**:
   - Try lower learning rate (0.001)
   - Increase training episodes (1000+)
   - Check reward function balance

3. **Agent gets stuck**:
   - Increase entropy coefficient (0.02)
   - Add exploration noise
   - Verify environment reset logic

4. **CUDA errors**:
   - The code automatically uses CPU if CUDA unavailable
   - Force CPU: `device = torch.device("cpu")`

## Algorithm Details

### PPO Loss Function

The PPO loss combines three components:

1. **Clipped Surrogate Loss**:
   ```
   L_CLIP = min(r_t * A_t, clip(r_t, 1-ε, 1+ε) * A_t)
   ```

2. **Value Function Loss**:
   ```
   L_VF = (V_θ(s_t) - V_target)²
   ```

3. **Entropy Bonus**:
   ```
   L_ENT = -β * H(π_θ(s_t))
   ```

### Advantage Estimation

Uses simple discounted returns:
```
A_t = G_t - V(s_t)
where G_t = Σ γ^k * r_{t+k}
```

## References

- [Proximal Policy Optimization](https://arxiv.org/abs/1707.06347)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [PyTorch Deep RL Tutorial](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html)