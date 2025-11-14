# main.py
import json
import os
import pickle
import random
import time
from collections import deque

import cv2
import keyboard
import mss
import numpy as np
import pyautogui
import pydirectinput
import pygetwindow as gw
import tensorflow as tf
from tensorflow.keras import layers, Model

from ocr import load_config, load_ocr_templates, read_text, OCR_CONFIG_FILE, TEMPLATES_DIR

# --- Globals for interactive setup ---
ref_point = []
drawing = False

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
GAME_WINDOW_TITLE = "Hill Climb Racing"
SETUP_KEY = 'c'
FAIL_KEY = 'r'
GAS_KEY = 'right'
BRAKE_KEY = 'left'
MODEL_NAME = 'HillClimbBot_MultiInput'
RETRY_BUTTON_IMAGE = 'retry_button.png'
EPISODES = 2000

# HYPERPARAMETERS
STATE_SHAPE = (84, 84, 4)
VECTOR_STATE_SHAPE = (2,)
ACTION_SIZE = 2
LEARNING_RATE = 0.0007
REPLAY_MEMORY_SIZE = 10_000
MIN_REPLAY_MEMORY_SIZE = 1_000
MINIBATCH_SIZE = 32
DISCOUNT = 0.99
UPDATE_TARGET_EVERY = 5
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.9995


# ==============================================================================
# 2. SETUP & VALIDATION
# ==============================================================================
def are_all_setup_files_present():
    if not os.path.exists(OCR_CONFIG_FILE): return False
    if not os.path.exists(RETRY_BUTTON_IMAGE): return False
    if not os.path.exists(TEMPLATES_DIR): return False
    for i in range(10):
        if not os.path.exists(os.path.join(TEMPLATES_DIR, f"{i}.png")): return False
    if not os.path.exists(os.path.join(TEMPLATES_DIR, "m.png")): return False
    return True


def roi_selector_callback(event, x, y, flags, param):
    global ref_point, drawing
    image = param
    if event == cv2.EVENT_LBUTTONDOWN:
        ref_point = [(x, y)];
        drawing = True
    elif event == cv2.EVENT_LBUTTONUP:
        ref_point.append((x, y));
        drawing = False
        cv2.rectangle(image, ref_point[0], ref_point[1], (0, 255, 0), 2)
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        overlay = image.copy()
        cv2.rectangle(overlay, ref_point[0], (x, y), (0, 255, 0), 2)
        cv2.imshow("Draw Rectangle - Press ENTER to Confirm", overlay)


def interactive_setup():
    config = {}
    print("--- Interactive UI Setup ---")
    with mss.mss() as sct:
        sct_img = sct.grab(sct.monitors[1])
        screenshot = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)

    def get_roi_from_user(prompt):
        global ref_point
        while True:
            ref_point = []
            clone = screenshot.copy()
            cv2.namedWindow("Draw Rectangle - Press ENTER to Confirm")
            cv2.setMouseCallback("Draw Rectangle - Press ENTER to Confirm", roi_selector_callback, clone)
            print(prompt)
            cv2.imshow("Draw Rectangle - Press ENTER to Confirm", clone)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            if len(ref_point) == 2:
                width = abs(ref_point[0][0] - ref_point[1][0])
                height = abs(ref_point[0][1] - ref_point[1][1])
                if width > 5 and height > 5:
                    l = min(ref_point[0][0], ref_point[1][0])
                    t = min(ref_point[0][1], ref_point[1][1])
                    r = max(ref_point[0][0], ref_point[1][0])
                    b = max(ref_point[0][1], ref_point[1][1])
                    return (l, t, r, b)
            print("\n--- Invalid Selection ---");
            time.sleep(2)

    config['main_meter_region'] = get_roi_from_user(
        "\n[STEP 1/4] Draw a box around the MAIN DISTANCE METER (incl. 'm'), then press ENTER.")
    config['fuel_bar_region'] = get_roi_from_user(
        "\n[STEP 2/4] Draw a box around the entire FUEL BAR, then press ENTER.")
    config['coin_counter_region'] = get_roi_from_user(
        "\n[STEP 3/4] Draw a box around the COIN COUNTER, then press ENTER.")

    print(f"\n[STEP 4/4] Capture Character Templates (0-9 and 'm').")
    if not os.path.exists(TEMPLATES_DIR): os.makedirs(TEMPLATES_DIR)
    for i in list(range(10)) + ['m']:
        print(f"--> Show character '{i}', move mouse over it, and press '{SETUP_KEY}'.")
        keyboard.wait(SETUP_KEY);
        mx, my = pyautogui.position()
        region = {'top': my - 15, 'left': mx - 10, 'width': 20, 'height': 30}
        with mss.mss() as sct: cv2.imwrite(os.path.join(TEMPLATES_DIR, f"{i}.png"), np.array(sct.grab(region)))
        print(f"Character '{i}' captured.")

    print(f"\nLast step: Capture the 'Retry' Button.")
    keyboard.wait(SETUP_KEY);
    mx, my = pyautogui.position()
    region = {'top': my - 20, 'left': mx - 40, 'width': 80, 'height': 40}
    with mss.mss() as sct:
        cv2.imwrite(RETRY_BUTTON_IMAGE, np.array(sct.grab(region)))

    with open(OCR_CONFIG_FILE, 'w') as f:
        json.dump(config, f)
    print("\nSetup complete! The bot will now start.");
    time.sleep(3)
    return config


# ==============================================================================
# 3. GAME ENVIRONMENT CLASS
# ==============================================================================
class GameEnvironment:
    def __init__(self, monitor_region, ocr_config, ocr_templates):
        self.sct = mss.mss()
        self.monitor = monitor_region
        self.ocr_config = ocr_config
        self.ocr_templates = ocr_templates
        self.previous_distance = 0
        self.previous_fuel_level = 1.0
        self.previous_coin_count = 0
        self.current_image_stack = deque(maxlen=4)
        self.retry_template = cv2.imread(RETRY_BUTTON_IMAGE, 0)

    def _is_retry_button_visible(self, screen_frame):
        gray_frame = cv2.cvtColor(np.array(screen_frame), cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray_frame, self.retry_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return max_val > 0.8

    def get_fuel_level(self):
        l, t, r, b = self.ocr_config['fuel_bar_region']
        region = {'top': int(t), 'left': int(l), 'width': int(r - l), 'height': int(b - t)}
        if region['width'] <= 0 or region['height'] <= 0: return self.previous_fuel_level
        bar_img = np.array(self.sct.grab(region))
        hsv_img = cv2.cvtColor(bar_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv_img, np.array([0, 100, 100]), np.array([90, 255, 255]))
        fuel_pixels = np.where(mask > 0)
        if len(fuel_pixels[1]) == 0: return 0.0
        return np.max(fuel_pixels[1]) / region['width']

    def get_distance(self, region_key):
        l, t, r, b = self.ocr_config[region_key]
        region = {'top': int(t), 'left': int(l), 'width': int(r - l), 'height': int(b - t)}
        if region['width'] <= 0 or region['height'] <= 0: return 0
        img = cv2.cvtColor(np.array(self.sct.grab(region)), cv2.COLOR_BGRA2BGR)
        return read_text(img, self.ocr_templates)

    def _get_current_state(self):
        raw_screen = np.array(self.sct.grab(self.monitor))
        processed = cv2.resize(cv2.cvtColor(raw_screen, cv2.COLOR_BGR2GRAY), (84, 84))
        if not self.current_image_stack:
            for _ in range(4): self.current_image_stack.append(processed)
        else:
            self.current_image_stack.append(processed)
        image_state = np.stack(self.current_image_stack, axis=-1)
        fuel_level = self.get_fuel_level()
        fuel_can_dist = self.get_distance('fuel_bar_region') / 500.0
        vector_state = np.array([fuel_level, fuel_can_dist])
        return (image_state, vector_state), raw_screen

    def reset(self):
        print("Resetting episode...")
        pydirectinput.keyUp(GAS_KEY);
        pydirectinput.keyUp(BRAKE_KEY);
        time.sleep(0.5)
        pydirectinput.press('enter');
        time.sleep(2);
        pydirectinput.press('enter')

        print("Confirming game has started...")
        while True:
            raw_screen_check = np.array(self.sct.grab(self.monitor))
            if not self._is_retry_button_visible(raw_screen_check):
                print("Game started successfully!")
                break
            time.sleep(0.1)

        self.previous_distance = self.get_distance('main_meter_region')
        self.previous_coin_count = self.get_distance('coin_counter_region')
        self.previous_fuel_level = 1.0
        self.current_image_stack.clear()
        state, _ = self._get_current_state()
        print(f"Episode starting state: Distance={self.previous_distance}, Coins={self.previous_coin_count}")
        return state

    def step(self, action):
        if action == 0:
            pydirectinput.keyDown(GAS_KEY);
            pydirectinput.keyUp(BRAKE_KEY)
        else:
            pydirectinput.keyDown(BRAKE_KEY);
            pydirectinput.keyUp(GAS_KEY)
        time.sleep(0.1)
        (next_state_img, next_state_vec), raw_screen = self._get_current_state()
        done = self._is_retry_button_visible(raw_screen) or keyboard.is_pressed(FAIL_KEY)
        reward = 0;
        reward += 0.1
        main_dist = self.get_distance('main_meter_region')
        progress = main_dist - self.previous_distance
        if progress > 0:
            reward += progress
        elif progress < 0:
            reward -= 2
        else:
            reward -= 0.5
        current_fuel = next_state_vec[0]
        if current_fuel > self.previous_fuel_level + 0.2: reward += 125
        coin_count = self.get_distance('coin_counter_region')
        coins_collected = coin_count - self.previous_coin_count
        if coins_collected > 0: reward += coins_collected * 10
        if done: reward = -100
        self.previous_distance = main_dist;
        self.previous_fuel_level = current_fuel;
        self.previous_coin_count = coin_count
        return (next_state_img, next_state_vec), reward, done


# ==============================================================================
# 4. DQN AGENT CLASS
# ==============================================================================
class DQNAgent:
    def __init__(self):
        self.replay_memory = deque(maxlen=REPLAY_MEMORY_SIZE)
        self.epsilon = EPSILON_START
        self.model = self._create_multi_input_model()
        self.target_model = self._create_multi_input_model()
        self.target_model.set_weights(self.model.get_weights())

    def save_state(self, model_path, state_path):
        self.model.save(model_path)
        with open(state_path, 'wb') as f: pickle.dump({'replay_memory': self.replay_memory, 'epsilon': self.epsilon}, f)
        print(f"Agent state saved.")

    def load_state(self, model_path, state_path):
        print(f"Loading model from: {model_path}")
        self.model.load_weights(model_path)
        self.target_model.set_weights(self.model.get_weights())
        if os.path.exists(state_path):
            with open(state_path, 'rb') as f:
                data = pickle.load(f)
                self.replay_memory = data['replay_memory']
                self.epsilon = data['epsilon']
            print(
                f"Replay memory and epsilon loaded. Resuming with {len(self.replay_memory)} experiences and epsilon={self.epsilon:.4f}")
        else:
            print("No replay memory file found. Starting a new one.")

    def _create_multi_input_model(self):
        image_input = layers.Input(shape=STATE_SHAPE, name='image_input')
        cnn = layers.Conv2D(32, (8, 8), strides=4, activation='relu')(image_input)
        cnn = layers.Conv2D(64, (4, 4), strides=2, activation='relu')(cnn)
        cnn = layers.Conv2D(64, (3, 3), strides=1, activation='relu')(cnn)
        cnn_flattened = layers.Flatten()(cnn)
        vector_input = layers.Input(shape=VECTOR_STATE_SHAPE, name='vector_input')
        dense = layers.Dense(16, activation='relu')(vector_input)
        combined = layers.Concatenate()([cnn_flattened, dense])
        final_dense = layers.Dense(512, activation='relu')(combined)
        output = layers.Dense(ACTION_SIZE, activation='linear')(final_dense)
        model = Model(inputs=[image_input, vector_input], outputs=output)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='mse')
        return model

    def update_replay_memory(self, experience):
        self.replay_memory.append(experience)

    def get_action(self, state):
        if random.random() > self.epsilon:
            image_state, vector_state = state
            q_values = self.model.predict({'image_input': np.expand_dims(image_state, axis=0),
                                           'vector_input': np.expand_dims(vector_state, axis=0)}, verbose=0)
            return np.argmax(q_values[0])
        return random.randrange(ACTION_SIZE)

    def train(self):
        if len(self.replay_memory) < MIN_REPLAY_MEMORY_SIZE: return
        minibatch = random.sample(self.replay_memory, MINIBATCH_SIZE)
        current_states_img = np.array([exp[0][0] for exp in minibatch])
        current_states_vec = np.array([exp[0][1] for exp in minibatch])
        next_states_img = np.array([exp[3][0] for exp in minibatch])
        next_states_vec = np.array([exp[3][1] for exp in minibatch])
        current_q_values = self.model.predict({'image_input': current_states_img, 'vector_input': current_states_vec},
                                              verbose=0, batch_size=MINIBATCH_SIZE)
        future_q_values = self.target_model.predict({'image_input': next_states_img, 'vector_input': next_states_vec},
                                                    verbose=0, batch_size=MINIBATCH_SIZE)
        for index, (state, action, reward, next_state, done) in enumerate(minibatch):
            if not done:
                new_q = reward + DISCOUNT * np.max(future_q_values[index])
            else:
                new_q = reward
            current_q_values[index][action] = new_q
        self.model.fit({'image_input': current_states_img, 'vector_input': current_states_vec}, current_q_values,
                       batch_size=MINIBATCH_SIZE, verbose=0, shuffle=False)
        if self.epsilon > EPSILON_END: self.epsilon *= EPSILON_DECAY

    def update_target_model(self):
        self.target_model.set_weights(self.model.get_weights())


# ==============================================================================
# 5. MAIN EXECUTION LOOP
# ==============================================================================
if __name__ == '__main__':
    if not are_all_setup_files_present():
        ocr_config = interactive_setup()
    else:
        print("All setup files found. Loading configuration.")
        ocr_config = load_config()

    ocr_templates = load_ocr_templates()
    if not ocr_templates or len(ocr_templates) < 11:
        print("Error: Not all OCR templates could be loaded. Please delete setup files and run again.");
        exit()

    try:
        game_window = gw.getWindowsWithTitle(GAME_WINDOW_TITLE)[0]
    except IndexError:
        print(f"ERROR: Could not find game window with title '{GAME_WINDOW_TITLE}'.");
        exit()

    MONITOR_REGION = {"top": game_window.top, "left": game_window.left, "width": game_window.width,
                      "height": game_window.height}
    print(f"Game window found: {MONITOR_REGION}")
    pyautogui.click(MONITOR_REGION['left'] + 50, MONITOR_REGION['top'] + 50);
    time.sleep(1)

    model_path = f'{MODEL_NAME}.keras'
    state_path = f'{MODEL_NAME}_state.pkl'
    episode_tracker_path = f'{MODEL_NAME}_episode.json'

    agent = DQNAgent()
    env = GameEnvironment(MONITOR_REGION, ocr_config, ocr_templates)
    start_episode = 1

    if os.path.exists(model_path):
        agent.load_state(model_path, state_path)
        if os.path.exists(episode_tracker_path):
            with open(episode_tracker_path, 'r') as f:
                start_episode = json.load(f)['last_episode'] + 1
            print(f"Resuming training from Episode {start_episode}")

    for episode in range(start_episode, EPISODES + 1):
        try:
            state = env.reset()
            done = False
            episode_reward = 0
            step_count = 1
            while not done:
                action = agent.get_action(state)
                next_state, reward, done = env.step(action)
                episode_reward += reward

                # print(f"  Step: {step_count} | Reward: {reward:+.2f} | Episode Total: {episode_reward:.2f}")

                agent.update_replay_memory((state, action, reward, next_state, done))
                agent.train()
                state = next_state
                step_count += 1

            # if done:
            #     print(f"--- CRASH DETECTED ---")

            print(f"Episode: {episode}, Final Score: {episode_reward:.2f}, Epsilon: {agent.epsilon:.4f}")
            if episode % UPDATE_TARGET_EVERY == 0:
                agent.update_target_model()
                agent.save_state(model_path, state_path)
                with open(episode_tracker_path, 'w') as f: json.dump({'last_episode': episode}, f)

        except KeyboardInterrupt:
            print("\nTraining stopped by user. Saving final state...")
            agent.save_state(model_path, state_path)
            with open(episode_tracker_path, 'w') as f:
                json.dump({'last_episode': episode}, f)
            exit()
