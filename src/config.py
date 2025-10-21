BOARD_WIDTH = 6
BOARD_HEIGHT = 10
CELL_SIZE = 30

TETROMINOES = {
    'I': [
        [(0, 0), (1, 0), (2, 0), (3, 0)],
        [(0, 0), (0, 1), (0, 2), (0, 3)],
    ],
    'O': [
        [(0, 0), (1, 0), (0, 1), (1, 1)],
    ],
    'T': [
        [(0, 0), (1, 0), (2, 0), (1, 1)],
        [(0, 0), (0, 1), (1, 1), (0, 2)],
        [(1, 0), (0, 1), (1, 1), (2, 1)],
        [(0, 0), (1, 0), (1, 1), (1, 2)],
    ],
    'S': [
        [(0, 1), (1, 1), (1, 0), (2, 0)],
        [(0, 0), (0, 1), (1, 1), (1, 2)],
    ],
    'Z': [
        [(0, 0), (1, 0), (1, 1), (2, 1)],
        [(1, 0), (0, 1), (1, 1), (0, 2)],
    ],
    'J': [
        [(0, 0), (0, 1), (1, 1), (2, 1)],
        [(0, 0), (1, 0), (1, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (2, 0)],
        [(0, 0), (0, 1), (0, 2), (1, 2)],
    ],
    'L': [
        [(2, 0), (0, 1), (1, 1), (2, 1)],
        [(0, 0), (1, 0), (1, 1), (1, 2)],
        [(0, 1), (1, 1), (2, 1), (0, 0)],
        [(0, 0), (0, 1), (0, 2), (1, 0)],
    ],
}

TETROMINO_COLORS = {
    'I': (0, 255, 255),
    'O': (255, 255, 0),
    'T': (128, 0, 128),
    'S': (0, 255, 0),
    'Z': (255, 0, 0),
    'J': (0, 0, 255),
    'L': (255, 165, 0),
}

LEARNING_RATE = 1e-5
BATCH_SIZE = 32
REPLAY_BUFFER_SIZE = 100000 
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_END = 0.05 
EPSILON_DECAY = 0.999 

TARGET_UPDATE_FREQ = 1000
UPDATE_FREQ = 1
N_STEP = 3 

NUM_EPISODES = 2500
MAX_STEPS_PER_EPISODE = 2000

HIDDEN_DIM = 128
NUM_ACTIONS = 4

REWARD_BLOCK_PLACED = 0.5
REWARD_LINE_1 = 5.0
REWARD_LINE_2 = 15.0
REWARD_LINE_3 = 35.0
REWARD_LINE_4 = 80.0
REWARD_TIME_STEP = 0.0
REWARD_LOSE = -1
REWARD_HOLE = -1
REWARD_EXCESS_MOVE = 0.0

DEVICE = "cuda"

RENDER = False
RENDER_FREQ = 100
WINDOW_WIDTH = BOARD_WIDTH * CELL_SIZE
WINDOW_HEIGHT = BOARD_HEIGHT * CELL_SIZE
