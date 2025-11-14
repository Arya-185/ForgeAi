# ocr.py
import json
import os

import cv2
import numpy as np

OCR_CONFIG_FILE = 'ocr_config.json'
TEMPLATES_DIR = 'templates'


def load_config():
    if not os.path.exists(OCR_CONFIG_FILE): return None
    with open(OCR_CONFIG_FILE, 'r') as f: return json.load(f)


def load_ocr_templates():
    if not os.path.exists(TEMPLATES_DIR): return None
    templates = {}
    for char_name in list(map(str, range(10))) + ['m']:
        filepath = os.path.join(TEMPLATES_DIR, f"{char_name}.png")
        if os.path.exists(filepath):
            templates[char_name] = cv2.imread(filepath, 0)
    return templates


# MODIFIED: Now accepts a scale_factor to resize templates
def read_text(image, templates, scale_factor=1.0):
    if not templates or image is None or image.size == 0: return 0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found_chars = []

    for char, template in templates.items():
        if template is None: continue

        # NEW: Resize template dynamically
        h, w = template.shape
        new_w = int(w * scale_factor)
        new_h = int(h * scale_factor)
        if new_w <= 0 or new_h <= 0 or new_h > gray.shape[0] or new_w > gray.shape[1]:
            continue
        resized_template = cv2.resize(template, (new_w, new_h))

        res = cv2.matchTemplate(gray, resized_template, cv2.TM_CCOEFF_NORMED)
        threshold = 0.85
        loc = np.where(res >= threshold)
        for pt in zip(*loc[::-1]):
            found_chars.append((pt[0], char))

    if not found_chars: return 0
    found_chars.sort(key=lambda c: c[0])

    filtered_chars = []
    last_x = -100
    for x, char in found_chars:
        if x > last_x + (5 * scale_factor):  # Scale the filtering distance as well
            filtered_chars.append(char)
            last_x = x

    full_string = "".join(filtered_chars)
    numeric_string = full_string.replace('m', '')

    try:
        return int(numeric_string)
    except (ValueError, TypeError):
        return 0
