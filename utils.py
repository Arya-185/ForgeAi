# utils.py
import json
import os
import time

import cv2
import keyboard
import mss
import numpy as np
import pyautogui

from config import (OCR_CONFIG_FILE, RETRY_BUTTON_IMAGE, SETUP_KEY,
                    TEMPLATES_DIR)


def are_all_setup_files_present():
    if not os.path.exists(OCR_CONFIG_FILE): return False
    if not os.path.exists(RETRY_BUTTON_IMAGE): return False
    if not os.path.exists(TEMPLATES_DIR): return False
    for i in range(10):
        if not os.path.exists(os.path.join(TEMPLATES_DIR, f"{i}.png")): return False
    if not os.path.exists(os.path.join(TEMPLATES_DIR, "m.png")): return False
    return True


ref_point = []
drawing = False


def roi_selector_callback(event, x, y, flags, param):
    global ref_point, drawing
    image = param
    if event == cv2.EVENT_LBUTTONDOWN:
        ref_point = [(x, y)]
        drawing = True
    elif event == cv2.EVENT_LBUTTONUP:
        ref_point.append((x, y))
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
            print("--- Invalid Selection ---")
            time.sleep(2)

    config['main_meter_region'] = get_roi_from_user(
        "[1/4] Draw a box around the MAIN DISTANCE METER (incl. 'm'), then press ENTER.")
    config['fuel_bar_region'] = get_roi_from_user(
        "[2/4] Draw a box around the entire FUEL BAR, then press ENTER.")
    config['coin_counter_region'] = get_roi_from_user(
        "[3/4] Draw a box around the COIN COUNTER, then press ENTER.")

    if not os.path.exists(TEMPLATES_DIR): os.makedirs(TEMPLATES_DIR)
    for i in list(range(10)) + ['m']:
        print(f"--> Show character '{i}', move mouse over it, and press '{SETUP_KEY}'.")
        keyboard.wait(SETUP_KEY)
        mx, my = pyautogui.position()
        region = {'top': my - 15, 'left': mx - 10, 'width': 20, 'height': 30}
        with mss.mss() as sct:
            cv2.imwrite(os.path.join(TEMPLATES_DIR, f"{i}.png"), np.array(sct.grab(region)))
        print(f"Character '{i}' captured.")

    print(f"Last step: Capture the 'Retry' Button. Press '{SETUP_key}'.")
    keyboard.wait(SETUP_KEY)
    mx, my = pyautogui.position()
    region = {'top': my - 20, 'left': mx - 40, 'width': 80, 'height': 40}
    with mss.mss() as sct:
        cv2.imwrite(RETRY_BUTTON_IMAGE, np.array(sct.grab(region)))

    with open(OCR_CONFIG_FILE, 'w') as f:
        json.dump(config, f)
    print("Setup complete! Starting the bot...");
    time.sleep(3)
    return config
