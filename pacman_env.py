import gymnasium as gym
from gymnasium import spaces
import numpy as np


class PacmanEnv(gym.Env):
    """Simple Pacman environment for reinforcement learning"""
    
    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.grid_size = 12
        
        # Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT
        self.action_space = spaces.Discrete(4)
        
        # Enhanced observation: [pacman_x, pacman_y, ghost1_x, ghost1_y, ghost2_x, ghost2_y, dots_remaining, min_ghost_distance, safe_directions]
        self.observation_space = spaces.Box(
            low=0, 
            high=max(self.grid_size-1, 24),  # Max distance is ~24 for 12x12 grid
            shape=(9,), 
            dtype=np.float32
        )
        
        self.max_steps = 200
        
        # Ghost AI memory and exploration state (for both ghosts)
        self.ghost1_previous_positions = []
        self.ghost1_stuck_counter = 0
        self.ghost1_exploration_target = None
        self.ghost1_mode = "chase"  # "chase" or "explore"
        
        self.ghost2_previous_positions = []
        self.ghost2_stuck_counter = 0
        self.ghost2_exploration_target = None
        self.ghost2_mode = "chase"  # "chase" or "explore"
        
        self.reset()
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.step_count = 0
        self.score = 0
        self.previous_pos = None
        
        # Reset ghost AI state for both ghosts
        self.ghost1_previous_positions = []
        self.ghost1_stuck_counter = 0
        self.ghost1_exploration_target = None
        self.ghost1_mode = "chase"
        
        self.ghost2_previous_positions = []
        self.ghost2_stuck_counter = 0
        self.ghost2_exploration_target = None
        self.ghost2_mode = "chase"
        
        # Initialize barriers first
        self.barriers_grid = np.zeros((self.grid_size, self.grid_size))
        self._place_barriers()
        
        # Place Pacman at random valid position
        while True:
            self.pacman_pos = np.array([
                np.random.randint(0, self.grid_size),
                np.random.randint(0, self.grid_size)
            ])
            if self._is_valid_position(self.pacman_pos):
                break
        
        # Place ghost1 away from Pacman at valid position
        while True:
            self.ghost1_pos = np.array([
                np.random.randint(0, self.grid_size),
                np.random.randint(0, self.grid_size)
            ])
            if (self._is_valid_position(self.ghost1_pos) and 
                np.linalg.norm(self.ghost1_pos - self.pacman_pos) > 2):
                break
        
        # Place ghost2 away from Pacman and ghost1 at valid position
        while True:
            self.ghost2_pos = np.array([
                np.random.randint(0, self.grid_size),
                np.random.randint(0, self.grid_size)
            ])
            if (self._is_valid_position(self.ghost2_pos) and 
                np.linalg.norm(self.ghost2_pos - self.pacman_pos) > 2 and
                np.linalg.norm(self.ghost2_pos - self.ghost1_pos) > 1):
                break
        
        # Initialize dots on grid (except where entities start and barriers are)
        self.dots_grid = np.ones((self.grid_size, self.grid_size))
        self.dots_grid[self.pacman_pos[0], self.pacman_pos[1]] = 0
        self.dots_grid[self.ghost1_pos[0], self.ghost1_pos[1]] = 0
        self.dots_grid[self.ghost2_pos[0], self.ghost2_pos[1]] = 0
        self.dots_grid[self.barriers_grid == 1] = 0  # Remove dots where barriers are
        self.total_dots = np.sum(self.dots_grid)
        
        # Track visited positions for exploration bonus
        self.visited_positions = set()
        self.visited_positions.add(tuple(self.pacman_pos))
        
        return self._get_obs(), {}
    
    def _place_barriers(self):
        """Place barriers strategically around the grid"""
        # Add some walls to make the environment more interesting
        barriers = [
            # Outer walls (partial)
            (2, 2), (2, 3), (2, 4),
            (3, 9), (4, 9), (5, 9),
            (9, 2), (9, 3), (9, 4),
            (6, 2), (7, 2), (8, 2),
            # Central barriers
            (5, 5), (5, 6), (6, 5), (6, 6),
            (3, 7), (4, 7),
            (8, 4), (8, 5),
            (1, 8), (2, 8),
            (9, 7), (10, 7)
        ]
        
        for x, y in barriers:
            if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
                self.barriers_grid[x, y] = 1
    
    def _is_valid_position(self, pos):
        """Check if position is valid (within bounds and not a barrier)"""
        x, y = pos
        return (0 <= x < self.grid_size and 
                0 <= y < self.grid_size and 
                self.barriers_grid[x, y] == 0)
    
    def _move_ghost1(self):
        """Advanced ghost1 AI with exploration and anti-oscillation behavior"""
        # Track previous positions to detect oscillation
        self.ghost1_previous_positions.append(tuple(self.ghost1_pos))
        if len(self.ghost1_previous_positions) > 6:  # Keep last 6 positions
            self.ghost1_previous_positions.pop(0)
        
        # Detect if ghost is stuck (oscillating between positions)
        if len(self.ghost1_previous_positions) >= 4:
            # Check for 2-position oscillation
            recent_positions = set(self.ghost1_previous_positions[-4:])
            if len(recent_positions) <= 2:
                self.ghost1_stuck_counter += 1
            else:
                self.ghost1_stuck_counter = 0
        
        # Switch to exploration mode if stuck or rarely
        if self.ghost1_stuck_counter > 5 or (self.step_count % 100 == 0 and np.random.random() < 0.1):
            self.ghost1_mode = "explore"
            self.ghost1_stuck_counter = 0
            # Set a random exploration target
            self._set_exploration_target1()
        elif self.ghost1_mode == "explore" and self.ghost1_exploration_target is not None:
            # Check if we reached the exploration target
            if np.array_equal(self.ghost1_pos, self.ghost1_exploration_target):
                self.ghost1_mode = "chase"
                self.ghost1_exploration_target = None
        
        # Get possible moves
        possible_moves = []
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:  # right, left, down, up
            new_pos = self.ghost1_pos + np.array([dx, dy])
            if self._is_valid_position(new_pos):
                possible_moves.append((new_pos, dx, dy))
        
        if not possible_moves:
            return  # Ghost is trapped
        
        # Choose move based on current mode
        if self.ghost1_mode == "explore" and self.ghost1_exploration_target is not None:
            chosen_move = self._choose_exploration_move1(possible_moves)
        else:
            chosen_move = self._choose_chase_move1(possible_moves)
        
        if chosen_move is not None:
            self.ghost1_pos = chosen_move
    
    def _set_exploration_target1(self):
        """Set a random valid exploration target for ghost1"""
        valid_positions = []
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                pos = np.array([x, y])
                if self._is_valid_position(pos):
                    valid_positions.append(pos)
        
        if valid_positions:
            # Choose a target that's reasonably far from current position
            far_positions = [pos for pos in valid_positions 
                           if np.linalg.norm(pos - self.ghost1_pos) > 3]
            if far_positions:
                self.ghost1_exploration_target = far_positions[np.random.randint(len(far_positions))]
            else:
                self.ghost1_exploration_target = valid_positions[np.random.randint(len(valid_positions))]
    
    def _choose_exploration_move1(self, possible_moves):
        """Choose move that heads toward exploration target for ghost1"""
        if self.ghost1_exploration_target is None:
            return self._choose_chase_move1(possible_moves)
        
        best_move = None
        best_distance = float('inf')
        
        for new_pos, dx, dy in possible_moves:
            # Avoid recent positions to prevent getting stuck
            if tuple(new_pos) in self.ghost1_previous_positions[-3:]:
                continue
            
            distance = np.linalg.norm(new_pos - self.ghost1_exploration_target)
            if distance < best_distance:
                best_distance = distance
                best_move = new_pos
        
        # If all moves lead to recent positions, choose randomly
        if best_move is None and possible_moves:
            best_move = possible_moves[np.random.randint(len(possible_moves))][0]
        
        return best_move
    
    def _choose_chase_move1(self, possible_moves):
        """Choose move that heads toward Pacman with anti-oscillation for ghost1"""
        moves_with_scores = []
        
        for new_pos, dx, dy in possible_moves:
            # Calculate distance to Pacman
            distance_to_pacman = abs(new_pos[0] - self.pacman_pos[0]) + abs(new_pos[1] - self.pacman_pos[1])
            
            # Penalty for recently visited positions
            position_penalty = 0
            if tuple(new_pos) in self.ghost1_previous_positions:
                # More recent positions get higher penalty
                for i, prev_pos in enumerate(reversed(self.ghost1_previous_positions)):
                    if prev_pos == tuple(new_pos):
                        position_penalty = (len(self.ghost1_previous_positions) - i) * 2
                        break
            
            # Score = negative distance (so smaller distance = higher score) minus penalty
            score = -distance_to_pacman - position_penalty
            moves_with_scores.append((new_pos, score, distance_to_pacman))
        
        if not moves_with_scores:
            return None
        
        # Sort by score (higher is better)
        moves_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Choose from top moves with some randomness to break ties
        top_score = moves_with_scores[0][1]
        top_moves = [move for move in moves_with_scores if move[1] >= top_score - 1]
        
        # Add randomness when there are multiple good moves
        if len(top_moves) > 1:
            chosen = top_moves[np.random.randint(len(top_moves))]
        else:
            chosen = top_moves[0]
        
        return chosen[0]
    
    # Ghost2 methods - similar to ghost1 but separate
    def _move_ghost2(self):
        """Advanced ghost2 AI with exploration and anti-oscillation behavior"""
        # Track previous positions to detect oscillation
        self.ghost2_previous_positions.append(tuple(self.ghost2_pos))
        if len(self.ghost2_previous_positions) > 6:  # Keep last 6 positions
            self.ghost2_previous_positions.pop(0)
        
        # Detect if ghost is stuck (oscillating between positions)
        if len(self.ghost2_previous_positions) >= 4:
            # Check for 2-position oscillation
            recent_positions = set(self.ghost2_previous_positions[-4:])
            if len(recent_positions) <= 2:
                self.ghost2_stuck_counter += 1
            else:
                self.ghost2_stuck_counter = 0
        
        # Switch to exploration mode if stuck or rarely  
        if self.ghost2_stuck_counter > 5 or (self.step_count % 120 == 0 and np.random.random() < 0.1):  # Different timing
            self.ghost2_mode = "explore"
            self.ghost2_stuck_counter = 0
            # Set a random exploration target
            self._set_exploration_target2()
        elif self.ghost2_mode == "explore" and self.ghost2_exploration_target is not None:
            # Check if we reached the exploration target
            if np.array_equal(self.ghost2_pos, self.ghost2_exploration_target):
                self.ghost2_mode = "chase"
                self.ghost2_exploration_target = None
        
        # Get possible moves
        possible_moves = []
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:  # right, left, down, up
            new_pos = self.ghost2_pos + np.array([dx, dy])
            if self._is_valid_position(new_pos):
                possible_moves.append((new_pos, dx, dy))
        
        if not possible_moves:
            return  # Ghost is trapped
        
        # Choose move based on current mode
        if self.ghost2_mode == "explore" and self.ghost2_exploration_target is not None:
            chosen_move = self._choose_exploration_move2(possible_moves)
        else:
            chosen_move = self._choose_chase_move2(possible_moves)
        
        if chosen_move is not None:
            self.ghost2_pos = chosen_move
    
    def _set_exploration_target2(self):
        """Set a random valid exploration target for ghost2"""
        valid_positions = []
        for x in range(self.grid_size):
            for y in range(self.grid_size):
                pos = np.array([x, y])
                if self._is_valid_position(pos):
                    valid_positions.append(pos)
        
        if valid_positions:
            # Choose a target that's reasonably far from current position
            far_positions = [pos for pos in valid_positions 
                           if np.linalg.norm(pos - self.ghost2_pos) > 3]
            if far_positions:
                self.ghost2_exploration_target = far_positions[np.random.randint(len(far_positions))]
            else:
                self.ghost2_exploration_target = valid_positions[np.random.randint(len(valid_positions))]
    
    def _choose_exploration_move2(self, possible_moves):
        """Choose move that heads toward exploration target for ghost2"""
        if self.ghost2_exploration_target is None:
            return self._choose_chase_move2(possible_moves)
        
        best_move = None
        best_distance = float('inf')
        
        for new_pos, dx, dy in possible_moves:
            # Avoid recent positions to prevent getting stuck
            if tuple(new_pos) in self.ghost2_previous_positions[-3:]:
                continue
            
            distance = np.linalg.norm(new_pos - self.ghost2_exploration_target)
            if distance < best_distance:
                best_distance = distance
                best_move = new_pos
        
        # If all moves lead to recent positions, choose randomly
        if best_move is None and possible_moves:
            best_move = possible_moves[np.random.randint(len(possible_moves))][0]
        
        return best_move
    
    def _choose_chase_move2(self, possible_moves):
        """Choose move that heads toward Pacman with anti-oscillation for ghost2"""
        moves_with_scores = []
        
        for new_pos, dx, dy in possible_moves:
            # Calculate distance to Pacman
            distance_to_pacman = abs(new_pos[0] - self.pacman_pos[0]) + abs(new_pos[1] - self.pacman_pos[1])
            
            # Penalty for recently visited positions
            position_penalty = 0
            if tuple(new_pos) in self.ghost2_previous_positions:
                # More recent positions get higher penalty
                for i, prev_pos in enumerate(reversed(self.ghost2_previous_positions)):
                    if prev_pos == tuple(new_pos):
                        position_penalty = (len(self.ghost2_previous_positions) - i) * 2
                        break
            
            # Score = negative distance (so smaller distance = higher score) minus penalty
            score = -distance_to_pacman - position_penalty
            moves_with_scores.append((new_pos, score, distance_to_pacman))
        
        if not moves_with_scores:
            return None
        
        # Sort by score (higher is better)
        moves_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Choose from top moves with some randomness to break ties
        top_score = moves_with_scores[0][1]
        top_moves = [move for move in moves_with_scores if move[1] >= top_score - 1]
        
        # Add randomness when there are multiple good moves
        if len(top_moves) > 1:
            chosen = top_moves[np.random.randint(len(top_moves))]
        else:
            chosen = top_moves[0]
        
        return chosen[0]
    
    def _calculate_proximity_reward(self):
        """Calculate reward based on proximity to nearest dots"""
        if np.sum(self.dots_grid) == 0:
            return 0.0
        
        # Find all dot positions
        dot_positions = np.argwhere(self.dots_grid == 1)
        
        if len(dot_positions) == 0:
            return 0.0
        
        # Calculate distance to nearest dot
        min_distance = float('inf')
        for dot_pos in dot_positions:
            distance = abs(self.pacman_pos[0] - dot_pos[0]) + abs(self.pacman_pos[1] - dot_pos[1])
            min_distance = min(min_distance, distance)
        
        # Give stronger reward for being close to dots
        if min_distance > 0:
            proximity_reward = 2.0 / min_distance  # Increased base reward
        else:
            proximity_reward = 5.0  # Higher reward when on top of dot
        
        # Scale the reward to encourage active dot seeking
        return proximity_reward * 0.15
    
    def _calculate_ghost_avoidance_reward(self):
        """Calculate rewards/penalties based on ghost proximity for survival"""
        # Calculate distance to both ghosts
        ghost1_distance = abs(self.pacman_pos[0] - self.ghost1_pos[0]) + abs(self.pacman_pos[1] - self.ghost1_pos[1])
        ghost2_distance = abs(self.pacman_pos[0] - self.ghost2_pos[0]) + abs(self.pacman_pos[1] - self.ghost2_pos[1])
        
        # Use the minimum distance for danger assessment (closest ghost)
        min_ghost_distance = min(ghost1_distance, ghost2_distance)
        
        # Critical danger zones with escalating penalties
        if min_ghost_distance == 1:
            return -3.0  # Immediate danger! Very close to a ghost (increased penalty)
        elif min_ghost_distance == 2:
            return -1.0  # Getting dangerous (increased penalty)
        elif min_ghost_distance == 3:
            return -0.2  # Warning zone
        elif min_ghost_distance >= 4:
            return 0.1   # Safe distance bonus (reduced since harder to avoid 2 ghosts)
        
        return 0.0
    
    def step(self, action):
        self.step_count += 1
        
        # Force Pacman to always move to a valid position
        # First try the requested action
        new_pos = self.pacman_pos.copy()
        if action == 0:  # UP
            new_pos[0] -= 1
        elif action == 1:  # DOWN
            new_pos[0] += 1
        elif action == 2:  # LEFT
            new_pos[1] -= 1
        elif action == 3:  # RIGHT
            new_pos[1] += 1
        
        # If requested move is valid, use it
        if self._is_valid_position(new_pos):
            self.pacman_pos = new_pos
        else:
            # Find all valid moves and force one
            valid_moves = []
            for i, (dx, dy) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):  # UP, DOWN, LEFT, RIGHT
                test_pos = self.pacman_pos + np.array([dx, dy])
                if self._is_valid_position(test_pos):
                    valid_moves.append((i, test_pos))
            
            # Force a valid move (prefer the requested direction if possible, otherwise pick first valid)
            if valid_moves:
                # Try to find a move that's similar to the requested one, otherwise use first valid
                chosen_move = valid_moves[0][1]  # Default to first valid move
                self.pacman_pos = chosen_move
        
        # Move both ghosts with improved AI
        self._move_ghost1()
        self._move_ghost2()
        
        # Calculate rewards with enhanced dot collection incentives
        reward = 0.0  # No step penalty - encourage exploration
        terminated = False
        
        # Store previous dot count for progress tracking
        current_dots = np.sum(self.dots_grid)
        
        # Collect dot - BIG reward for dot collection!
        if self.dots_grid[self.pacman_pos[0], self.pacman_pos[1]] == 1:
            self.dots_grid[self.pacman_pos[0], self.pacman_pos[1]] = 0
            reward += 10.0  # Much higher dot reward
            self.score += 1
            
            # Bonus rewards for collection progress
            remaining_dots = np.sum(self.dots_grid)
            progress_bonus = (self.total_dots - remaining_dots) * 0.5  # Increasing bonus
            reward += progress_bonus
        
        # Enhanced reward for getting closer to dots - encourage active seeking
        reward += self._calculate_proximity_reward() * 2.0  # Double proximity rewards
        
        # CRITICAL: Ghost avoidance rewards/penalties
        reward += self._calculate_ghost_avoidance_reward()
        
        # Survival time bonus - reward for staying alive longer
        survival_bonus = 0.01  # Small bonus per step survived
        reward += survival_bonus
        
        # Since Pacman is now forced to always move, focus on movement quality
        reward += 0.1  # Base bonus for any movement (since movement is now guaranteed)
        
        # Exploration bonus for visiting new positions
        current_pos_tuple = tuple(self.pacman_pos)
        if current_pos_tuple not in self.visited_positions:
            reward += 0.5  # Substantial bonus for exploring new areas
            self.visited_positions.add(current_pos_tuple)
        else:
            reward += 0.02  # Small bonus for revisiting
        
        # Store current position for next step
        self.previous_pos = self.pacman_pos.copy()
        
        # Check game end conditions - collision with either ghost
        if (np.array_equal(self.pacman_pos, self.ghost1_pos) or 
            np.array_equal(self.pacman_pos, self.ghost2_pos)):
            reward += -20.0  # Add penalty instead of overwriting
            terminated = True
        elif np.sum(self.dots_grid) == 0:
            reward += 100.0  # HUGE bonus for winning!
            terminated = True
        elif self.step_count >= self.max_steps:
            terminated = True
        
        return self._get_obs(), reward, terminated, False, {'score': self.score}
    
    def _get_obs(self):
        # Calculate distances to both ghosts
        ghost1_distance = abs(self.pacman_pos[0] - self.ghost1_pos[0]) + abs(self.pacman_pos[1] - self.ghost1_pos[1])
        ghost2_distance = abs(self.pacman_pos[0] - self.ghost2_pos[0]) + abs(self.pacman_pos[1] - self.ghost2_pos[1])
        min_ghost_distance = min(ghost1_distance, ghost2_distance)
        
        # Calculate number of safe directions (not leading toward either ghost)
        safe_directions = 0
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:  # UP, DOWN, LEFT, RIGHT
            new_pos = self.pacman_pos + np.array([dx, dy])
            if self._is_valid_position(new_pos):
                # Check if this direction moves away from or doesn't get closer to both ghosts
                new_ghost1_distance = abs(new_pos[0] - self.ghost1_pos[0]) + abs(new_pos[1] - self.ghost1_pos[1])
                new_ghost2_distance = abs(new_pos[0] - self.ghost2_pos[0]) + abs(new_pos[1] - self.ghost2_pos[1])
                
                # Safe if not getting closer to either ghost
                if new_ghost1_distance >= ghost1_distance and new_ghost2_distance >= ghost2_distance:
                    safe_directions += 1
        
        return np.array([
            self.pacman_pos[0],
            self.pacman_pos[1],
            self.ghost1_pos[0], 
            self.ghost1_pos[1],
            self.ghost2_pos[0], 
            self.ghost2_pos[1],
            np.sum(self.dots_grid),
            min_ghost_distance,
            safe_directions
        ], dtype=np.float32)
    
    def render(self):
        if self.render_mode == "human":
            grid = [[" " for _ in range(self.grid_size)] for _ in range(self.grid_size)]
            
            # Place barriers
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if self.barriers_grid[i, j] == 1:
                        grid[i][j] = "█"
            
            # Place dots
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    if self.dots_grid[i, j] == 1:
                        grid[i][j] = "·"
            
            # Place entities
            grid[self.pacman_pos[0]][self.pacman_pos[1]] = "P"
            grid[self.ghost1_pos[0]][self.ghost1_pos[1]] = "1"  # Ghost 1
            grid[self.ghost2_pos[0]][self.ghost2_pos[1]] = "2"  # Ghost 2
            
            ghost1_dist = abs(self.pacman_pos[0] - self.ghost1_pos[0]) + abs(self.pacman_pos[1] - self.ghost1_pos[1])
            ghost2_dist = abs(self.pacman_pos[0] - self.ghost2_pos[0]) + abs(self.pacman_pos[1] - self.ghost2_pos[1])
            print(f"\nStep {self.step_count} | Score: {self.score} | Dots: {int(np.sum(self.dots_grid))}")
            print(f"Pacman: {self.pacman_pos} | Ghost1: {self.ghost1_pos} (dist: {ghost1_dist}) | Ghost2: {self.ghost2_pos} (dist: {ghost2_dist})")
            for row in grid:
                print(" ".join(row))
            print()


def make_env():
    """Create Pacman environment"""
    return PacmanEnv()