import torch
import numpy as np
from pathlib import Path
import argparse
import sys
sys.path.insert(0, '..')

from src.tetris import TetrisEnv
from src.model import DQNAgent
from src.utils import ReplayBuffer, TrainingMonitor
from src.config import (
    NUM_EPISODES, MAX_STEPS_PER_EPISODE, BATCH_SIZE,
    REPLAY_BUFFER_SIZE, EPSILON_START, EPSILON_END, EPSILON_DECAY,
    TARGET_UPDATE_FREQ, UPDATE_FREQ, GAMMA, DEVICE, RENDER, RENDER_FREQ, N_STEP
)

if not torch.cuda.is_available() and DEVICE == "cuda":
    print("⚠️  CUDA not available, falling back to CPU")
    DEVICE = "cpu"


def train():
    print("🎮 Initializing Tetris Environment...")
    env = TetrisEnv()
    state_dim = len(env.get_state())
    
    print(f"📊 State dimension: {state_dim}")
    print(f"🤖 Initializing DQN Agent on {DEVICE}...")
    agent = DQNAgent(state_dim=state_dim, device=DEVICE)
    
    replay_buffer = ReplayBuffer(max_size=REPLAY_BUFFER_SIZE, n_step=N_STEP)
    monitor = TrainingMonitor(window_size=100)
    
    print(f"\n🚀 Starting training with {N_STEP}-step returns...")
    
    epsilon = EPSILON_START
    global_step = 0
    episode = 0
    best_score = float('-inf')
    
    try:
        while True:
            episode += 1
            
            state = env.reset()
            episode_reward = 0.0
            episode_length = 0
            
            for step in range(MAX_STEPS_PER_EPISODE):
                if env.game_over:
                    break
                
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
                
                # Get Q-values for current state
                with torch.no_grad():
                    q_vals = agent.q_network(state_tensor)
                    max_q = q_vals.max().item()
                    monitor.record_q_values(max_q)
                
                action = agent.select_action(state_tensor, epsilon)
                next_state, reward, done = env.step(action)
                
                replay_buffer.push(state, action, reward, next_state, done)
                
                episode_reward += reward
                episode_length += 1
                global_step += 1
                
                if len(replay_buffer) >= BATCH_SIZE and global_step % UPDATE_FREQ == 0:
                    batch = replay_buffer.sample(BATCH_SIZE)
                    loss = agent.update(batch, GAMMA)
                    monitor.record_loss(loss)
                
                if global_step % TARGET_UPDATE_FREQ == 0:
                    agent.update_target_network()
                    if episode % (RENDER_FREQ * 5) == 0:
                        print(f"  ✓ Target network updated at step {global_step}")
                
                state = next_state
            
            monitor.record_episode(episode_reward, env.lines_cleared, episode_length)
            
            if episode_reward > best_score:
                best_score = episode_reward
                model_path = Path("models") / f"tetris_agent_best_{episode_reward:.0f}_{episode}.pt"
                agent.save(str(model_path))
                print(f"  🏆 NEW BEST SCORE: {episode_reward:.2f} | Saved: {model_path}")
            
            epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)
            
            if episode % RENDER_FREQ == 0:
                monitor.print_stats(episode)
                print(f"  ε: {epsilon:.4f} | Buffer: {len(replay_buffer)}/{REPLAY_BUFFER_SIZE}")
                
                plot_path = Path("models") / "training_progress_live.png"
                monitor.plot(save_path=str(plot_path))
                print(f"  📈 Live plot updated: {plot_path}")
            
            if episode % (RENDER_FREQ * 10) == 0:
                model_path = Path("models") / f"tetris_agent_ep{episode}.pt"
                agent.save(str(model_path))
                print(f"  💾 Checkpoint saved: {model_path}")
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted!")
        emergency_path = Path("models") / "tetris_agent_emergency.pt"
        agent.save(str(emergency_path))
        print(f"💾 Emergency checkpoint saved: {emergency_path}")
        
        final_plot_path = Path("models") / "training_progress_final.png"
        monitor.plot(save_path=str(final_plot_path))
        print(f"📈 Final plot saved: {final_plot_path}")
        raise


def evaluate(model_path: str, num_episodes: int = 10):
    print(f"🎮 Loading model from {model_path}...")
    env = TetrisEnv()
    state_dim = len(env.get_state())
    
    agent = DQNAgent(state_dim=state_dim, device=DEVICE)
    agent.load(model_path)
    agent.q_network.eval()
    
    print(f"🔍 Evaluating for {num_episodes} episodes (greedy policy)...\n")
    
    total_lines = []
    total_rewards = []
    
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0.0
        
        while not env.game_over:
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                q_values = agent.q_network(state_tensor)
                action = q_values.argmax(dim=1).item()
            
            next_state, reward, done = env.step(action)
            episode_reward += reward
            state = next_state
        
        total_lines.append(env.lines_cleared)
        total_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Lines = {env.lines_cleared}, Reward = {episode_reward:.2f}")
    
    print(f"\n📊 Evaluation Results:")
    print(f"  Average Lines: {np.mean(total_lines):.2f}")
    print(f"  Max Lines: {max(total_lines):.0f}")
    print(f"  Average Reward: {np.mean(total_rewards):.2f}")


def evaluate_visual(model_path: str, num_episodes: int = 5):
    import pygame
    from config import BOARD_WIDTH, BOARD_HEIGHT, CELL_SIZE, TETROMINO_COLORS
    
    pygame.init()
    screen = pygame.display.set_mode((BOARD_WIDTH * CELL_SIZE + 300, BOARD_HEIGHT * CELL_SIZE + 100))
    pygame.display.set_caption("Tetris AI - Evaluation")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 36)
    small_font = pygame.font.Font(None, 24)
    
    print(f"🎮 Loading model from {model_path}...")
    env = TetrisEnv()
    state_dim = len(env.get_state())
    
    agent = DQNAgent(state_dim=state_dim, device=DEVICE)
    agent.load(model_path)
    agent.q_network.eval()
    
    print(f"🔍 Evaluating with visual display for {num_episodes} episodes...\n")
    
    def draw_board(env, episode, total_lines, total_reward):
        screen.fill((0, 0, 0))
        
        board_rect = pygame.Rect(50, 50, BOARD_WIDTH * CELL_SIZE, BOARD_HEIGHT * CELL_SIZE)
        pygame.draw.rect(screen, (50, 50, 50), board_rect, 2)
        
        for y in range(BOARD_HEIGHT):
            for x in range(BOARD_WIDTH):
                cell_rect = pygame.Rect(
                    50 + x * CELL_SIZE,
                    50 + y * CELL_SIZE,
                    CELL_SIZE,
                    CELL_SIZE
                )
                pygame.draw.rect(screen, (30, 30, 30), cell_rect, 1)
                
                if env.board[y, x] != 0:
                    pygame.draw.rect(screen, (100, 100, 100), cell_rect)
        
        if env.current_piece and not env.game_over:
            for px, py in env._get_piece_blocks():
                if 0 <= px < BOARD_WIDTH and 0 <= py < BOARD_HEIGHT:
                    cell_rect = pygame.Rect(
                        50 + px * CELL_SIZE,
                        50 + py * CELL_SIZE,
                        CELL_SIZE,
                        CELL_SIZE
                    )
                    color = TETROMINO_COLORS.get(env.current_piece, (255, 255, 255))
                    pygame.draw.rect(screen, color, cell_rect)
        
        stats_x = 50 + BOARD_WIDTH * CELL_SIZE + 30
        texts = [
            f"Episode: {episode}",
            f"Lines: {env.lines_cleared}",
            f"Score: {int(env.score)}",
            f"Total Lines: {total_lines}",
            f"Total Reward: {total_reward:.1f}",
            "",
            "AI is playing...",
            "Press Q to quit"
        ]
        
        y_offset = 100
        for text in texts:
            color = (255, 0, 0) if "AI is playing" in text else (255, 255, 255)
            rendered = font.render(text, True, color) if len(text) < 20 else small_font.render(text, True, color)
            screen.blit(rendered, (stats_x, y_offset))
            y_offset += 40
        
        pygame.display.flip()
    
    total_lines = 0
    total_reward = 0.0
    
    for episode in range(1, num_episodes + 1):
        state = env.reset()
        episode_reward = 0.0
        episode_lines = 0
        
        print(f"Episode {episode} starting...")
        
        while not env.game_over:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                    pygame.quit()
                    return
            
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                q_values = agent.q_network(state_tensor)
                action = q_values.argmax(dim=1).item()
            
            next_state, reward, done = env.step(action)
            episode_reward += reward
            state = next_state
            
            draw_board(env, episode, total_lines + env.lines_cleared, total_reward + episode_reward)
            
            clock.tick(5)
        
        episode_lines = env.lines_cleared
        total_lines += episode_lines
        total_reward += episode_reward
        
        print(f"Episode {episode}: Lines = {episode_lines}, Reward = {episode_reward:.2f}")
        
        pygame.time.wait(2000)
    
    print(f"\n📊 Evaluation Results:")
    print(f"  Average Lines: {total_lines / num_episodes:.2f}")
    print(f"  Total Lines: {total_lines}")
    print(f"  Average Reward: {total_reward / num_episodes:.2f}")
    
    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                waiting = False
    
    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tetris AI Agent Training")
    parser.add_argument("--mode", choices=["train", "eval", "visual"], default="train",
                        help="Training, evaluation, or visual evaluation mode")
    parser.add_argument("--model", type=str, help="Model path for evaluation")
    parser.add_argument("--eval-episodes", type=int, default=10,
                        help="Number of evaluation episodes")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train()
    elif args.mode == "eval":
        if not args.model:
            print("❌ Model path required for evaluation (--model)")
        else:
            evaluate(args.model, args.eval_episodes)
    elif args.mode == "visual":
        if not args.model:
            print("❌ Model path required for visual evaluation (--model)")
        else:
            evaluate_visual(args.model, args.eval_episodes)
