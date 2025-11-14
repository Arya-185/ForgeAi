# config.py

# 1. GAME & ENVIRONMENT
GAME_WINDOW_TITLE = "Hill Climb Racing"
RETRY_BUTTON_IMAGE = 'retry_button.png'

# 2. OCR & SETUP
OCR_CONFIG_FILE = 'ocr_config.json'
TEMPLATES_DIR = 'templates'
SETUP_KEY = 'c'
FAIL_KEY = 'r'

# 3. AGENT & MODEL
MODEL_NAME = 'HillClimbBot_DuelingDQN_PER'
STATE_SHAPE = (84, 84, 4)
VECTOR_STATE_SHAPE = (4,)  # fuel, distance_to_fuel, car_angle, car_angular_velocity
ACTION_SIZE = 3  # 0: Gas, 1: Brake, 2: No Action
LEARNING_RATE = 0.00025
REPLAY_MEMORY_SIZE = 50_000
MIN_REPLAY_MEMORY_SIZE = 1_000
MINIBATCH_SIZE = 32
DISCOUNT = 0.99
UPDATE_TARGET_EVERY = 5
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.99975

# Prioritized Experience Replay
PER_ALPHA = 0.6
PER_BETA = 0.4
PER_EPSILON = 1e-6

# 4. TRAINING
EPISODES = 5000

# 5. CONTROLS
GAS_KEY = 'right'
BRAKE_KEY = 'left'
