"""
Heuristic-based Tetris player to guide the DQN agent.
Uses classic Tetris AI rules to evaluate board state.
"""

import numpy as np
from .config import BOARD_WIDTH, BOARD_HEIGHT


class TetrisHeuristic:
    """Heuristic evaluator for Tetris moves."""
    
    @staticmethod
    def evaluate_board(board: np.ndarray) -> dict:
        """
        Evaluate board state using classic Tetris heuristics.
        Lower score = better state.
        """
        # Column heights
        col_heights = np.zeros(BOARD_WIDTH)
        for x in range(BOARD_WIDTH):
            for y in range(BOARD_HEIGHT):
                if board[y, x] != 0:
                    col_heights[x] = BOARD_HEIGHT - y
                    break
        
        # Height metrics
        max_height = np.max(col_heights)
        avg_height = np.mean(col_heights)
        
        # Bumpiness (variation in heights)
        bumpiness = sum(abs(col_heights[i] - col_heights[i+1]) 
                       for i in range(BOARD_WIDTH - 1))
        
        # Holes (empty cells with blocks above)
        holes = 0
        for x in range(BOARD_WIDTH):
            for y in range(BOARD_HEIGHT):
                if board[y, x] == 0:
                    # Check if there's a block above
                    if any(board[yy, x] != 0 for yy in range(y)):
                        holes += 1
        
        return {
            'height': max_height,
            'avg_height': avg_height,
            'bumpiness': bumpiness,
            'holes': holes,
            'score': max_height + bumpiness * 0.5 + holes * 2  # Holes are worst
        }
    
    @staticmethod
    def action_reward_bonus(board_before: np.ndarray, 
                           board_after: np.ndarray,
                           lines_cleared: int) -> float:
        """
        Give extra reward for moves that improve board state.
        """
        if lines_cleared > 0:
            return 10.0 * lines_cleared  # Bonus for clearing lines
        
        before = TetrisHeuristic.evaluate_board(board_before)
        after = TetrisHeuristic.evaluate_board(board_after)
        
        # Reward if board gets better (lower score)
        improvement = before['score'] - after['score']
        
        # But penalize height increase
        height_increase = after['height'] - before['height']
        
        return max(0, improvement - height_increase * 0.5)
