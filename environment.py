# environment.py
import time
from collections import deque

import cv2
import keyboard
import mss
import numpy as np
import pydirectinput

from config import (BRAKE_KEY, FAIL_KEY, GAS_KEY, RETRY_BUTTON_IMAGE,
                    STATE_SHAPE)
from ocr import read_text


class GameEnvironment:
    def __init__(self, monitor_region, ocr_config, ocr_templates):
        self.sct = mss.mss()
        self.monitor = monitor_region
        self.ocr_config = ocr_config
        self.ocr_templates = ocr_templates
        self.retry_template = cv2.imread(RETRY_BUTTON_IMAGE, 0)

        # State tracking
        self.previous_distance = 0
        self.previous_fuel_level = 1.0
        self.previous_coin_count = 0
        self.previous_car_angle = 0
        self.previous_airtime_reward = 0
        self.air_time_start = None

        self.image_stack = deque(maxlen=STATE_SHAPE[2])

    def _is_retry_button_visible(self, screen_frame):
        gray_frame = cv2.cvtColor(np.array(screen_frame), cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(gray_frame, self.retry_template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        return max_val > 0.8

    def _get_fuel_level(self):
        l, t, r, b = self.ocr_config['fuel_bar_region']
        region = {'top': int(t), 'left': int(l), 'width': int(r - l), 'height': int(b - t)}
        if region['width'] <= 0 or region['height'] <= 0: return self.previous_fuel_level

        bar_img = np.array(self.sct.grab(region))
        hsv_img = cv2.cvtColor(bar_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv_img, np.array([0, 100, 100]), np.array([90, 255, 255]))
        fuel_pixels = np.where(mask > 0)
        if len(fuel_pixels[1]) == 0: return 0.0
        return np.max(fuel_pixels[1]) / region['width']

    def _get_distance(self, region_key):
        l, t, r, b = self.ocr_config[region_key]
        region = {'top': int(t), 'left': int(l), 'width': int(r - l), 'height': int(b - t)}
        if region['width'] <= 0 or region['height'] <= 0: return 0
        img = cv2.cvtColor(np.array(self.sct.grab(region)), cv2.COLOR_BGRA2BGR)
        return read_text(img, self.ocr_templates)

    def _get_car_angle(self, screen_frame):
        # More robust method using feature detection (ORB)
        gray = cv2.cvtColor(screen_frame, cv2.COLOR_BGR2GRAY)

        # It's assumed the car is in the center of the screen; adjust if necessary
        h, w = gray.shape
        car_region = gray[h//2:, w//4:3*w//4]

        orb = cv2.ORB_create()
        keypoints, _ = orb.detectAndCompute(car_region, None)

        if keypoints:
            # Get angles of keypoints relative to the center of the car region
            angles = [np.arctan2(kp.pt[1] - car_region.shape[0]/2, kp.pt[0] - car_region.shape[1]/2) for kp in keypoints]

            # A more robust approach might involve PCA on the keypoint locations
            # For now, we'll use the average angle of the detected keypoints
            avg_angle = np.rad2deg(np.mean(angles))

            # Normalize the angle so that a flat car is at 0 degrees
            # This will need tuning based on the specific game's graphics
            return avg_angle - 90

        return self.previous_car_angle

    def _get_current_state(self):
        raw_screen = np.array(self.sct.grab(self.monitor))
        processed = cv2.resize(cv2.cvtColor(raw_screen, cv2.COLOR_BGR2GRAY), (STATE_SHAPE[0], STATE_SHAPE[1]))

        if not self.image_stack:
            for _ in range(STATE_SHAPE[2]): self.image_stack.append(processed)
        else:
            self.image_stack.append(processed)

        image_state = np.stack(self.image_stack, axis=-1)

        fuel_level = self._get_fuel_level()
        dist_to_fuel = self._get_distance('fuel_bar_region') / 500.0  # Normalize
        car_angle = self._get_car_angle(raw_screen)
        angular_velocity = car_angle - self.previous_car_angle

        vector_state = np.array([fuel_level, dist_to_fuel, car_angle, angular_velocity])

        return (image_state, vector_state), raw_screen, car_angle

    def reset(self):
        print("Resetting episode...")
        pydirectinput.keyUp(GAS_KEY)
        pydirectinput.keyUp(BRAKE_KEY)
        time.sleep(0.5)
        pydirectinput.press('enter')
        time.sleep(2)
        pydirectinput.press('enter')

        while True:
            raw_screen_check = np.array(self.sct.grab(self.monitor))
            if not self._is_retry_button_visible(raw_screen_check):
                print("Game started.")
                break
            time.sleep(0.1)

        self.previous_distance = self._get_distance('main_meter_region')
        self.previous_coin_count = self._get_distance('coin_counter_region')
        self.previous_fuel_level = 1.0
        self.previous_car_angle = 0
        self.air_time_start = None
        self.image_stack.clear()

        state, _, _ = self._get_current_state()
        return state

    def step(self, action):
        if action == 0:  # Gas
            pydirectinput.keyDown(GAS_KEY)
            pydirectinput.keyUp(BRAKE_KEY)
        elif action == 1:  # Brake
            pydirectinput.keyDown(BRAKE_KEY)
            pydirectinput.keyUp(GAS_KEY)
        else:  # No action
            pydirectinput.keyUp(GAS_KEY)
            pydirectinput.keyUp(BRAKE_KEY)

        time.sleep(0.1)

        (next_state_img, next_state_vec), raw_screen, car_angle = self._get_current_state()

        done = self._is_retry_button_visible(raw_screen) or keyboard.is_pressed(FAIL_KEY)

        # --- Reward Calculation ---
        reward = 0

        # 1. Distance Progress
        main_dist = self._get_distance('main_meter_region')
        progress = main_dist - self.previous_distance
        reward += progress * 2.0  # Increased reward for making progress

        # 2. Speed Maintenance
        if progress > 2: # Reward for maintaining a good speed
            reward += 1.0
        elif progress < 1:
             reward -= 0.5 # Penalty for being slow or still

        # 3. Fuel Management
        current_fuel = next_state_vec[0]
        if current_fuel > self.previous_fuel_level + 0.2:
            reward += 200  # Big reward for collecting fuel

        # 4. Coin Collection
        coin_count = self._get_distance('coin_counter_region')
        coins_collected = coin_count - self.previous_coin_count
        reward += coins_collected * 20

        # 5. Airtime & Flips
        if abs(car_angle) > 25: # Simplified check for being in the air
            if self.air_time_start is None:
                self.air_time_start = time.time()
            air_time = time.time() - self.air_time_start
            reward += air_time * 2.5 # Reward for being in the air

            # Flip detection
            if abs(car_angle - self.previous_car_angle) > 270:
                reward += 300 # Large reward for flips
        else:
            self.air_time_start = None

        # 6. Penalties
        if progress < -1:
            reward -= 10  # Penalty for going backwards
        if action == 2:
            reward -= 0.2 # Small penalty for inaction
        if done:
            reward = -250 # Large penalty for crashing

        # Update state trackers
        self.previous_distance = main_dist
        self.previous_fuel_level = current_fuel
        self.previous_coin_count = coin_count
        self.previous_car_angle = car_angle

        return (next_state_img, next_state_vec), reward, done
