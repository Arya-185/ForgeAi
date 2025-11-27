# train.py
import json
import os
import time
import threading
import tkinter as tk
from tkinter import messagebox

import cv2
import numpy as np
import pygetwindow as gw
import pyautogui

from agent import DRQNAgent
from config import (
    EPISODES, GAME_WINDOW_TITLE, MODEL_NAME, UPDATE_TARGET_EVERY,
    STUCK_THRESHOLD, MAX_STEPS_PER_EPISODE
)
from environment import GameEnvironment

# Global flag to pause training if focus is lost or stuck
TRAINING_PAUSED = False

def show_popup(title, message):
    root = tk.Tk()
    root.withdraw()  # Hide main window
    root.attributes("-topmost", True)
    messagebox.showinfo(title, message)
    root.destroy()

def check_focus_and_stuck(env):
    global TRAINING_PAUSED
    while True:
        try:
            active_window = gw.getActiveWindow()
            if active_window is None or active_window.title != GAME_WINDOW_TITLE:
                if not TRAINING_PAUSED:
                    print("Focus lost. Pausing...")
                    TRAINING_PAUSED = True
                    # Stop any key presses
                    pyautogui.keyUp('right')
                    pyautogui.keyUp('left')
                    show_popup("Focus Lost", "The game window is not in focus. Resuming when refocused.")
            else:
                if TRAINING_PAUSED:
                    print("Focus regained. Resuming...")
                    TRAINING_PAUSED = False
        except Exception as e:
            print(f"Error in monitor thread: {e}")

        time.sleep(1)

if __name__ == '__main__':
    # 1. Setup Window
    try:
        game_window = gw.getWindowsWithTitle(GAME_WINDOW_TITLE)[0]
        game_window.activate()
    except IndexError:
        print(f"ERROR: Game window '{GAME_WINDOW_TITLE}' not found.")
        exit()

    monitor_region = {
        "top": game_window.top, "left": game_window.left,
        "width": game_window.width, "height": game_window.height
    }
    print(f"Game window found: {monitor_region}")

    # 2. Init Agent & Env
    env = GameEnvironment(monitor_region)
    agent = DRQNAgent(MODEL_NAME)
    agent.load_model()

    # 3. Start Monitor Thread
    monitor_thread = threading.Thread(target=check_focus_and_stuck, args=(env,), daemon=True)
    monitor_thread.start()

    # 4. Training Loop
    episode_tracker_path = f'{MODEL_NAME}_episode.json'
    start_episode = 1

    if os.path.exists(episode_tracker_path):
        with open(episode_tracker_path, 'r') as f:
            start_episode = json.load(f).get('last_episode', 1) + 1

    try:
        step_counter = 0
        for episode in range(start_episode, EPISODES + 1):

            # Wait if paused
            while TRAINING_PAUSED:
                time.sleep(1)

            state = env.reset()
            # Check if reset was successful (motion detected).
            # If reset() returns and we are still static, it implies we might be stuck in a menu
            # that 'Enter' didn't fix, or the game is broken.
            # But environment.py logic is: reset() tries to wait for motion.

            done = False
            episode_reward = 0
            steps = 0
            consecutive_static_resets = 0

            while not done and steps < MAX_STEPS_PER_EPISODE:
                while TRAINING_PAUSED:
                    time.sleep(1)

                action = agent.get_action(state)
                next_state, reward, done = env.step(action)

                # Check for "Stuck" condition
                # If we finish the episode immediately (low steps) and no score?
                # Rely on env.check_if_truly_stuck() which currently returns False
                # to prioritize auto-retry.
                # If we want to implement the "Stuck" popup logic:
                # We could track if we are stuck in a loop of resetting and dying immediately.

                episode_reward += reward
                agent.update_replay_memory((state, action, reward, next_state, done))

                agent.train()

                state = next_state
                steps += 1
                step_counter += 1

                if step_counter % UPDATE_TARGET_EVERY == 0:
                    agent.update_target_model()
                    agent.save_model()

            print(f"Episode: {episode}, Score: {episode_reward:.2f}, Epsilon: {agent.epsilon:.4f}")

            # Heuristic for "Stuck in a place" requiring user help:
            # If the episode lasted very few steps (e.g. < 10) AND reward is very low/negative
            # AND it happened multiple times in a row...
            # For now, we trust the 'Focus Lost' popup handles the main interruption case.
            # And 'Driver Down' handles the 'Static' case.

            # Periodic Save
            if episode % 10 == 0:
                agent.save_model()
                with open(episode_tracker_path, 'w') as f:
                    json.dump({'last_episode': episode}, f)

    except KeyboardInterrupt:
        print("Training interrupted.")
        agent.save_model()
    finally:
        print("Done.")
