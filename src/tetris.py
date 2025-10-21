"""
Tetris game environment for the AI agent.
Implements core game logic without pygame for simulation speed.
"""

import random
import numpy as np
from typing import Tuple, List, Optional
from .config import (
    BOARD_WIDTH, BOARD_HEIGHT, TETROMINOES, 
    NUM_ACTIONS, REWARD_BLOCK_PLACED, REWARD_LINE_1, REWARD_LINE_2, REWARD_LINE_3, REWARD_LINE_4,
    REWARD_TIME_STEP, REWARD_LOSE, REWARD_HOLE, REWARD_EXCESS_MOVE
)
from .heuristic import TetrisHeuristic


class TetrisEnv:
    """Tetris game environment for training RL agent."""
    
    def __init__(self):
        self.board = np.zeros((BOARD_HEIGHT, BOARD_WIDTH), dtype=np.int32)
        self.current_piece = None
        self.current_piece_pos = None
        self.current_piece_rotation = 0
        self.next_piece = None
        self.lines_cleared = 0
        self.score = 0
        self.game_over = False
        self.steps = 0
        self.moves = 0
        
        # Spawn first piece
        self._spawn_piece()
    
    def _spawn_piece(self):
        """Spawn a new Tetromino at the top center of the board."""
        if self.next_piece is None:
            piece_type = random.choice(list(TETROMINOES.keys()))
        else:
            piece_type = self.next_piece
        
        self.current_piece = piece_type
        self.current_piece_rotation = 0
        self.current_piece_pos = (BOARD_WIDTH // 2 - 1, 0)
        self.next_piece = random.choice(list(TETROMINOES.keys()))
        self.moves = 0
        
        if not self._is_valid_placement():
            self.game_over = True
            return False
        return True
    
    def _get_piece_blocks(self) -> List[Tuple[int, int]]:
        """Get absolute coordinates of current piece blocks."""
        piece_shape = TETROMINOES[self.current_piece][self.current_piece_rotation]
        px, py = self.current_piece_pos
        return [(px + bx, py + by) for bx, by in piece_shape]
    
    def _is_valid_placement(self) -> bool:
        """Check if current piece placement is valid."""
        for x, y in self._get_piece_blocks():
            if x < 0 or x >= BOARD_WIDTH or y < 0 or y >= BOARD_HEIGHT:
                return False
            if self.board[y, x] != 0:
                return False
        return True
    
    def _lock_piece(self) -> int:
        """Lock the current piece to the board. Returns lines cleared."""
        for x, y in self._get_piece_blocks():
            if 0 <= y < BOARD_HEIGHT:
                self.board[y, x] = 1
        
        # Clear completed lines
        lines_cleared = 0
        rows_to_remove = []
        for y in range(BOARD_HEIGHT):
            if np.all(self.board[y, :] == 1):
                rows_to_remove.append(y)
                lines_cleared += 1
        
        # Remove completed lines and add new empty lines at top
        for y in sorted(rows_to_remove, reverse=True):
            self.board = np.delete(self.board, y, axis=0)
            self.board = np.vstack([np.zeros((1, BOARD_WIDTH), dtype=np.int32), self.board])
        
        return lines_cleared
    
    def move(self, dx: int) -> bool:
        """Move piece left (dx=-1) or right (dx=1). Returns success."""
        if self.game_over:
            return False
        
        old_pos = self.current_piece_pos
        self.current_piece_pos = (old_pos[0] + dx, old_pos[1])
        
        if not self._is_valid_placement():
            self.current_piece_pos = old_pos
            return False
        self.moves += 1
        return True
    
    def rotate(self) -> bool:
        """Rotate piece clockwise. Returns success."""
        if self.game_over:
            return False
        
        max_rotations = len(TETROMINOES[self.current_piece])
        old_rotation = self.current_piece_rotation
        self.current_piece_rotation = (old_rotation + 1) % max_rotations
        
        if not self._is_valid_placement():
            self.current_piece_rotation = old_rotation
            return False
        self.moves += 1
        return True
    
    def drop(self) -> Tuple[int, bool]:
        """
        Drop piece one row. Returns (reward, is_locked).
        Piece is locked when it hits the bottom or another piece.
        """
        if self.game_over:
            return 0.0, False
        
        old_pos = self.current_piece_pos
        self.current_piece_pos = (old_pos[0], old_pos[1] + 1)
        
        if not self._is_valid_placement():
            # Revert and lock piece
            self.current_piece_pos = old_pos
            
            # Calculate holes before locking
            holes_before = TetrisHeuristic.evaluate_board(self.board)['holes']
            
            lines_cleared = self._lock_piece()
            self.lines_cleared += lines_cleared
            
            # Calculate holes after locking
            holes_after = TetrisHeuristic.evaluate_board(self.board)['holes']
            
            # Calculate reward
            reward = REWARD_BLOCK_PLACED  # Base reward for placing block (usually 0)
            
            # Reward for clearing lines
            if lines_cleared == 1:
                reward += REWARD_LINE_1
            elif lines_cleared == 2:
                reward += REWARD_LINE_2
            elif lines_cleared == 3:
                reward += REWARD_LINE_3
            elif lines_cleared == 4:
                reward += REWARD_LINE_4
            
            # Penalty for creating holes (only penalize NEW holes created)
            hole_increase = max(0, holes_after - holes_before)
            reward += hole_increase * REWARD_HOLE
            
            # Bonus for reducing holes when clearing lines
            if lines_cleared > 0 and holes_after < holes_before:
                reward += (holes_before - holes_after) * 0.05  # Small bonus for hole reduction
            
            self.score += reward
            
            # Spawn new piece
            if not self._spawn_piece():
                reward += REWARD_LOSE
                self.game_over = True
            
            return reward, True
        
        return REWARD_TIME_STEP, False
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool]:
        """
        Execute action: 0=left, 1=right, 2=rotate, 3=drop_one_row
        Returns (state, reward, done)
        """
        if self.game_over:
            return self.get_state(), 0.0, True
        
        reward = 0.0
        
        # Movement/rotation actions
        if action == 0:  # move_left
            self.move(-1)
        elif action == 1:  # move_right
            self.move(1)
        elif action == 2:  # rotate
            self.rotate()
        elif action == 3:  # drop one row
            drop_reward, is_locked = self.drop()
            reward = drop_reward  # Only get reward from line clears
            self.steps += 1
            return self.get_state(), reward, self.game_over
        
        # Auto gravity after any movement
        drop_reward, is_locked = self.drop()
        reward = drop_reward  # Only reward from line clears
        self.steps += 1
        
        return self.get_state(), reward, self.game_over
    
    def get_state(self) -> np.ndarray:
        """
        Get current game state with BOTH individual AND aggregate features.
        Aggregate features help agent understand overall board state.
        """
        # Column heights (CRITICAL for Tetris strategy)
        col_heights = np.zeros(BOARD_WIDTH, dtype=np.float32)
        for x in range(BOARD_WIDTH):
            for y in range(BOARD_HEIGHT):
                if self.board[y, x] != 0:
                    col_heights[x] = BOARD_HEIGHT - y
                    break
        
        # Normalize heights to [0, 1]
        col_heights = col_heights / BOARD_HEIGHT
        
        # Holes (empty cells with blocks above) - VERY important for strategy
        holes = np.zeros(BOARD_WIDTH, dtype=np.float32)
        for x in range(BOARD_WIDTH):
            found_block = False
            hole_count = 0
            for y in range(BOARD_HEIGHT):
                if self.board[y, x] != 0:
                    found_block = True
                elif found_block:
                    hole_count += 1
            holes[x] = hole_count / BOARD_HEIGHT
        
        # Bumpiness (height differences) - affects how pieces fit
        bumpiness = np.zeros(BOARD_WIDTH - 1, dtype=np.float32)
        for x in range(BOARD_WIDTH - 1):
            bumpiness[x] = abs(col_heights[x] - col_heights[x + 1])
        
        # ===== AGGREGATE FEATURES (NEW) =====
        # These give the agent high-level understanding of board state
        max_height = np.array([np.max(col_heights)], dtype=np.float32)
        avg_height = np.array([np.mean(col_heights)], dtype=np.float32)
        total_holes = np.array([np.sum(holes) / BOARD_WIDTH], dtype=np.float32)  # Normalized
        total_bumpiness = np.array([np.sum(bumpiness) / (BOARD_WIDTH - 1)], dtype=np.float32)  # Normalized
        
        # Current piece info
        piece_types = list(TETROMINOES.keys())
        piece_id = np.array([piece_types.index(self.current_piece) / 7.0], dtype=np.float32)
        
        # Next piece info (helps agent plan)
        next_piece_types = list(TETROMINOES.keys())
        next_piece_id = np.array([next_piece_types.index(self.next_piece) / 7.0], dtype=np.float32)
        
        # Current piece position and rotation
        piece_x = np.array([self.current_piece_pos[0] / BOARD_WIDTH], dtype=np.float32)
        piece_y = np.array([self.current_piece_pos[1] / BOARD_HEIGHT], dtype=np.float32)
        max_rotations = len(TETROMINOES[self.current_piece])
        piece_rotation = np.array([self.current_piece_rotation / max_rotations], dtype=np.float32)
        
        # Top 2 rows status (indicator of danger)
        top_rows = self.board[:2].flatten().astype(np.float32) / 1.0
        
        # State composition:
        # Individual features: col_heights(7) + holes(7) + bumpiness(6) = 20
        # Aggregate features: max_h(1) + avg_h(1) + total_holes(1) + total_bump(1) = 4
        # Piece info: piece_id(1) + next_piece(1) + pos(3) + rotation(1) = 6
        # Danger: top_rows(20) = 20
        # TOTAL = 50 features
        state = np.concatenate([
            col_heights,        # 7
            holes,              # 7
            bumpiness,          # 6
            max_height,         # 1 (NEW)
            avg_height,         # 1 (NEW)
            total_holes,        # 1 (NEW)
            total_bumpiness,    # 1 (NEW)
            piece_id,           # 1
            next_piece_id,      # 1
            piece_x,            # 1
            piece_y,            # 1
            piece_rotation,     # 1
            top_rows            # 20
        ])
        
        return state
    
    def reset(self) -> np.ndarray:
        """Reset the environment and return initial state."""
        self.board = np.zeros((BOARD_HEIGHT, BOARD_WIDTH), dtype=np.int32)
        self.current_piece = None
        self.current_piece_pos = None
        self.current_piece_rotation = 0
        self.next_piece = None
        self.lines_cleared = 0
        self.score = 0
        self.game_over = False
        self.steps = 0
        self.moves = 0
        
        self._spawn_piece()
        return self.get_state()
    
    def render(self) -> Optional[np.ndarray]:
        """Return board as numpy array (H, W, 3) for visualization."""
        display = np.zeros((BOARD_HEIGHT, BOARD_WIDTH, 3), dtype=np.uint8)
        
        # Fill board
        for y in range(BOARD_HEIGHT):
            for x in range(BOARD_WIDTH):
                if self.board[y, x] != 0:
                    display[y, x] = (100, 100, 100)  # Gray
        
        # Draw current piece
        if self.current_piece and not self.game_over:
            piece_color = np.array([200, 200, 200])  # Light gray
            for x, y in self._get_piece_blocks():
                if 0 <= x < BOARD_WIDTH and 0 <= y < BOARD_HEIGHT:
                    display[y, x] = piece_color
        
        return display
