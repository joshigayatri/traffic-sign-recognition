# ============================================================
# CHECK THE MODEL ON REAL TEST IMAGES FROM YOUR OWN DATASET
# Picks random images from data/Test.csv, shows the TRUE sign next to the model's PREDICTION,
# and copies the images into the folder  sample_images  so you can upload them on the web page.
# Run: python check_samples.py
# ============================================================

import os
import re
import glob
import json
import shutil

import numpy as np
import pandas as pd
from PIL import Image
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
N_SAMPLES = 10          # how many images to check
SEED = 7                # change this number to get different images
DIVIDE_255 = True       # same settings as the web page (Advanced settings)
BGR = False

# 1. Load the trained model and the sign names
candidates = []
for pattern in ("indian_traffic_sign*.keras", "indian_traffic_sign*.h5", "*.keras", "*.h5"):
    candidates += glob.glob(os.path.join(BASE_DIR, pattern))
if not candidates:
    raise FileNotFoundError("No model file found. Run train_model.py first.")
model = load_model(candidates[0])
print("Model:", os.path.basename(candidates[0]))

with open(os.path.join(BASE_DIR, "class_names.json"), encoding="utf-8") as f:
    raw = json.load(f)
names = {int(k): v for k, v in raw.items()} if isinstance(raw, dict) else dict(enumerate(raw))

# real sign names (class number -> name), if sign_names.json exists
sign_names = {}
sign_path = os.path.join(BASE_DIR, "sign_names.json")
if os.path.exists(sign_path):
    with open(sign_path, encoding="utf-8") as f:
        sign_names = {int(k): str(v) for k, v in json.load(f).items()}

def label_for(index):
    raw_label = str(names.get(index, index))
    only_a_number = re.fullmatch(r"\s*(?:class\s*)?(\d+)\s*", raw_label, flags=re.IGNORECASE)
    if not only_a_number:
        return raw_label
    class_id = int(only_a_number.group(1))
    return sign_names.get(class_id, f"Class {class_id}")

# 2. Read Test.csv (needs the true class and the image path)
test = pd.read_csv(os.path.join(DATA_DIR, "Test.csv"))
cols = {c.lower().replace(".", "").replace("_", ""): c for c in test.columns}
class_col = cols.get("classid") or cols.get("class") or cols.get("label")
path_col = cols.get("path") or cols.get("filename") or cols.get("image")
if class_col is None or path_col is None:
    raise ValueError(f"Could not find the class and path columns in Test.csv. Columns are: {list(test.columns)}")

sample = test.sample(n=min(N_SAMPLES, len(test)), random_state=SEED)

# 3. Predict each image and compare with the true sign
_, height, width, channels = model.input_shape
out_dir = os.path.join(BASE_DIR, "sample_images")
os.makedirs(out_dir, exist_ok=True)

rows = []
for _, r in sample.iterrows():
    rel = str(r[path_col]).replace("\\", "/")
    file = os.path.join(DATA_DIR, rel)
    if not os.path.exists(file):
        file = os.path.join(DATA_DIR, "Test", os.path.basename(rel))
    if not os.path.exists(file):
        print("Image not found, skipped:", rel)
        continue

    img = Image.open(file)
    arr_img = img.convert("L") if channels == 1 else img.convert("RGB")
    arr = np.asarray(arr_img.resize((width, height)), dtype="float32")
    if channels == 1:
        arr = arr[..., None]
    elif BGR:
        arr = arr[..., ::-1]
    if DIVIDE_255:
        arr = arr / 255.0
    probs = model.predict(arr[None, ...], verbose=0)[0]
    guess = int(np.argmax(probs))
    actual = int(r[class_col])

    # copy the image with the true sign in its name, e.g. 14_Stop_00012.png
    safe = re.sub(r"[^A-Za-z0-9]+", "_", sign_names.get(actual, f"class{actual}")).strip("_")
    copy_name = f"{actual}_{safe}_{os.path.basename(file)}"
    shutil.copy(file, os.path.join(out_dir, copy_name))

    rows.append({"Saved as": copy_name,
                 "Actual sign": sign_names.get(actual, f"Class {actual}"),
                 "Predicted sign": label_for(guess),
                 "Confidence %": round(float(probs[guess]) * 100, 1),
                 "Correct": "YES" if guess == actual else "no"})

result = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 45)
print("\n" + result.to_string(index=False))
print(f"\nCorrect: {(result['Correct'] == 'YES').sum()} out of {len(result)} images")
print("The images are saved in:", out_dir)
print("Upload any of them on the web page and compare with the table above.")