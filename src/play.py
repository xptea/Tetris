"""
Interactive Tetris game - Play yourself!
Controls: A/D or Left/Right arrows to move, W or Up to rotate, Space to drop
Run: uv run python src/play.py
"""

import pygame
import sys
sys.path.insert(0, '..')
from src.tetris import TetrisEnv
from src.config import BOARD_WIDTH, BOARD_HEIGHT, CELL_SIZE, TETROMINO_COLORS

pygame.init()

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (50, 50, 50)
LIGHT_GRAY = (100, 100, 100)

# Screen setup
WINDOW_WIDTH = BOARD_WIDTH * CELL_SIZE + 200
WINDOW_HEIGHT = BOARD_HEIGHT * CELL_SIZE + 100
screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
pygame.display.set_caption("Tetris - Play!")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)
small_font = pygame.font.Font(None, 24)

def draw_board(env):
    """Draw the Tetris board."""
    screen.fill(BLACK)
    
    # Draw grid
    board_rect = pygame.Rect(50, 50, BOARD_WIDTH * CELL_SIZE, BOARD_HEIGHT * CELL_SIZE)
    pygame.draw.rect(screen, GRAY, board_rect, 2)
    
    # Draw board cells
    for y in range(BOARD_HEIGHT):
        for x in range(BOARD_WIDTH):
            cell_rect = pygame.Rect(
                50 + x * CELL_SIZE,
                50 + y * CELL_SIZE,
                CELL_SIZE,
                CELL_SIZE
            )
            pygame.draw.rect(screen, GRAY, cell_rect, 1)
            
            if env.board[y, x] != 0:
                pygame.draw.rect(screen, LIGHT_GRAY, cell_rect)
    
    # Draw current piece
    if env.current_piece and not env.game_over:
        for px, py in env._get_piece_blocks():
            if 0 <= px < BOARD_WIDTH and 0 <= py < BOARD_HEIGHT:
                cell_rect = pygame.Rect(
                    50 + px * CELL_SIZE,
                    50 + py * CELL_SIZE,
                    CELL_SIZE,
                    CELL_SIZE
                )
                color = TETROMINO_COLORS.get(env.current_piece, WHITE)
                pygame.draw.rect(screen, color, cell_rect)
    
    # Draw stats
    stats_x = 50 + BOARD_WIDTH * CELL_SIZE + 30
    lines_text = font.render(f"Lines: {env.lines_cleared}", True, WHITE)
    score_text = font.render(f"Score: {int(env.score)}", True, WHITE)
    steps_text = small_font.render(f"Steps: {env.steps}", True, WHITE)
    
    screen.blit(lines_text, (stats_x, 100))
    screen.blit(score_text, (stats_x, 150))
    screen.blit(steps_text, (stats_x, 200))
    
    if env.game_over:
        game_over_text = font.render("GAME OVER!", True, (255, 0, 0))
        restart_text = small_font.render("Press SPACE to restart", True, WHITE)
        screen.blit(game_over_text, (stats_x - 20, 250))
        screen.blit(restart_text, (stats_x - 50, 300))
    
    # Controls
    controls = [
        "CONTROLS:",
        "A/← : Left",
        "D/→ : Right",
        "W/↑ : Rotate",
        "SPACE: Drop",
        "R : Restart",
        "Q : Quit"
    ]
    y_offset = 400
    for control in controls:
        text = small_font.render(control, True, WHITE)
        screen.blit(text, (stats_x, y_offset))
        y_offset += 30
    
    pygame.display.flip()

def main():
    """Main game loop."""
    env = TetrisEnv()
    running = True
    game_over_printed = False
    
    print("🎮 Tetris - Play!")
    print("Controls:")
    print("  A or ← : Move left")
    print("  D or → : Move right")
    print("  W or ↑ : Rotate")
    print("  SPACE  : Drop")
    print("  R      : Restart")
    print("  Q      : Quit")
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    running = False
                
                if event.key == pygame.K_r:
                    env.reset()
                    game_over_printed = False
                    print(f"\n🔄 Game restarted!")
                
                if not env.game_over:
                    if event.key in (pygame.K_a, pygame.K_LEFT):
                        env.move(-1)
                        print(f"← Move left | Lines: {env.lines_cleared}")
                    
                    elif event.key in (pygame.K_d, pygame.K_RIGHT):
                        env.move(1)
                        print(f"→ Move right | Lines: {env.lines_cleared}")
                    
                    elif event.key in (pygame.K_w, pygame.K_UP):
                        if env.rotate():
                            print(f"↻ Rotated | Lines: {env.lines_cleared}")
                    
                    elif event.key == pygame.K_SPACE:
                        drop_reward, is_locked = env.drop()
                        if is_locked:
                            print(f"⬇️  Piece locked | Lines: {env.lines_cleared} | Score: {env.score}")
                        else:
                            print(f"↓ Dropping | Lines: {env.lines_cleared}")
        
        # Only auto-drop if game is not over
        if not env.game_over:
            env.drop()
        
        # Draw
        draw_board(env)
        clock.tick(10)  # 10 FPS for playable speed
        
        # Print game over message only once
        if env.game_over and not game_over_printed:
            print(f"\n❌ GAME OVER! Final Lines: {env.lines_cleared}, Score: {env.score}")
            print("Press R to restart or Q to quit")
            game_over_printed = True
    
    pygame.quit()
    print("👋 Thanks for playing!")
    sys.exit()

if __name__ == "__main__":
    main()
