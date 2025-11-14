# train.py
import json
import os
import time

import cv2
import numpy as np
import pyautogui
import pygetwindow as gw
from tensorflow.keras.models import load_model

from agent import DQNAgent
from config import (EPISODES, GAME_WINDOW_TITLE, MODEL_NAME,
                    UPDATE_TARGET_EVERY)
from environment import GameEnvironment
from ocr import load_config, load_ocr_templates
from utils import interactive_setup, are_all_setup_files_present

if __name__ == '__main__':
    if not are_all_setup_files_present():
        ocr_config = interactive_setup()
    else:
        print("All setup files found. Loading configuration.")
        ocr_config = load_config()

    ocr_templates = load_ocr_templates()
    if not ocr_templates or len(ocr_templates) < 11:
        print("Error: OCR templates not loaded. Please run setup again.")
        exit()

    try:
        game_window = gw.getWindowsWithTitle(GAME_WINDOW_TITLE)[0]
    except IndexError:
        print(f"ERROR: Game window '{GAME_WINDOW_TITLE}' not found.")
        exit()

    monitor_region = {
        "top": game_window.top, "left": game_window.left,
        "width": game_window.width, "height": game_window.height
    }
    print(f"Game window found: {monitor_region}")
    pyautogui.click(monitor_region['left'] + 50, monitor_region['top'] + 50)
    time.sleep(1)

    model_path = f'{MODEL_NAME}.h5'
    replay_path = f'{MODEL_NAME}_replay.pkl'
    episode_tracker_path = f'{MODEL_NAME}_episode.json'

    agent = DQNAgent(MODEL_NAME)
    env = GameEnvironment(monitor_region, ocr_config, ocr_templates)
    start_episode = 1

    if os.path.exists(model_path):
        agent.load_state(model_path, replay_path)
        if os.path.exists(episode_tracker_path):
            with open(episode_tracker_path, 'r') as f:
                start_episode = json.load(f).get('last_episode', 1) + 1
            print(f"Resuming training from Episode {start_episode}")

    try:
        for episode in range(start_episode, EPISODES + 1):
            state = env.reset()
            done = False
            episode_reward = 0

            while not done:
                action = agent.get_action(state)
                next_state, reward, done = env.step(action)
                episode_reward += reward

                agent.update_replay_memory((state, action, reward, next_state, done))
                agent.train()

                state = next_state

            print(f"Episode: {episode}, Score: {episode_reward:.2f}, Epsilon: {agent.epsilon:.4f}")

            if episode % UPDATE_TARGET_EVERY == 0:
                agent.update_target_model()
                agent.save_state(model_path, replay_path)
                with open(episode_tracker_path, 'w') as f:
                    json.dump({'last_episode': episode}, f)

    except KeyboardInterrupt:
        print("Training interrupted. Saving state...")
        agent.save_state(model_path, replay_path)
        with open(episode_tracker_path, 'w') as f:
            json.dump({'last_episode': episode}, f)
    finally:
        print("Training finished.")
