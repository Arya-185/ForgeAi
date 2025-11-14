# debug_ocr.py
import time

import cv2
import mss
import numpy as np

# Import the functions from your existing ocr.py file
from ocr import load_config, load_ocr_templates, read_text

print("--- OCR Debugging Tool ---")

# 1. Load existing configuration and templates
config = load_config()
templates = load_ocr_templates()

if config is None or templates is None:
    print("ERROR: 'ocr_config.json' or 'templates' folder not found.")
    print("Please run the setup in main.py first.")
    exit()

# 2. Select which region to debug
regions = {
    '1': 'main_meter_region',
    '2': 'coin_counter_region'
}
choice = input("Which region do you want to debug?\n 1: Main Distance Meter\n 2: Coin Counter\nEnter choice (1 or 2): ")
region_key = regions.get(choice)

if not region_key:
    print("Invalid choice. Exiting.")
    exit()

print(f"Now debugging '{region_key}'. Press 'q' in the popup window to quit.")
time.sleep(2)

# 3. Start the live debugging loop
with mss.mss() as sct:
    while True:
        # Get the region coordinates from the config file
        l, t, r, b = config[region_key]
        monitor = {'top': int(t), 'left': int(l), 'width': int(r - l), 'height': int(b - t)}

        if monitor['width'] <= 0 or monitor['height'] <= 0:
            print("ERROR: The region has zero or negative size. Please re-run the setup.")
            break

        # Grab the image of the region
        img = np.array(sct.grab(monitor))
        img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        # Try to read the text using the same function as the bot
        detected_number = read_text(img_bgr, templates)

        # Print the result to the console
        print(f"OCR Result: {detected_number}")

        # Display the live feed of the region in a popup window
        cv2.imshow(f"Debugging '{region_key}' (Press 'q' to quit)", img_bgr)

        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cv2.destroyAllWindows()
