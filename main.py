import numpy as np
import torch
import time
from pacman_env import make_env
from ppo_agent import PPOAgent


def train():
    """Train PPO agent on Pacman"""
    env = make_env()
    agent = PPOAgent()
    
    print(f"Training on device: {agent.device}")
    
    episode_rewards = []
    best_reward = -float('inf')
    
    for episode in range(300):
        obs, _ = env.reset()
        
        states = []
        actions = []
        log_probs = []
        rewards = []
        
        done = False
        episode_reward = 0
        
        while not done:
            # Get action
            action, log_prob = agent.get_action(obs)
            
            # Store experience
            states.append(obs.copy())
            actions.append(action)
            log_probs.append(log_prob)
            
            # Take step
            obs, reward, done, _, info = env.step(action)
            rewards.append(reward)
            episode_reward += reward
        
        # Update policy
        if len(states) > 0:
            agent.update(states, actions, log_probs, rewards)
        
        episode_rewards.append(episode_reward)
        
        # Log progress
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"Episode {episode:3d} | Avg Reward: {avg_reward:6.2f} | Steps: {len(states):3d}")
        
        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save("best_model.pth")
    
    print(f"\nTraining completed! Best reward: {best_reward:.2f}")
    return agent


def test(model_path="best_model.pth", episodes=3):
    """Test trained agent"""
    env = make_env()
    env.render_mode = "human"
    
    agent = PPOAgent()
    
    try:
        agent.load(model_path)
        print(f"Loaded model from {model_path}")
    except:
        print("No trained model found. Using random agent.")
    
    for episode in range(episodes):
        obs, _ = env.reset()
        total_reward = 0
        done = False
        
        print(f"\n=== Episode {episode + 1} ===")
        env.render()
        
        while not done:
            # Get best action (no randomness)
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                action_logits, _ = agent.network(obs_tensor.to(agent.device))
                action = torch.argmax(action_logits).item()
            
            obs, reward, done, _, info = env.step(action)
            total_reward += reward
            env.render()
            
            time.sleep(0.5)  # Slow down for viewing
        
        print(f"Episode reward: {total_reward:.2f}, Final score: {info['score']}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test()
    else:
        train()
        
        # Ask to test
        if input("\nTest the trained agent? (y/n): ").lower().startswith('y'):
            test()