"""
Traffic sign web page.
Upload an image -> shows the sign NAME, its TYPE and its MEANING (what it tells the driver).
If the answer is wrong, the user can "teach" the model: the image is saved with the correct sign,
and learn_from_feedback.py then fine-tunes the model on those corrections.

Needs in the same folder: model (.keras/.h5), class_names.json, sign_names.json
Optional: data/Meta/<class number>.png  (reference pictures)
Run:  streamlit run traffic_app.py
"""
import ast
import glob
import json
import os
import time
from functools import lru_cache

import numpy as np
import streamlit as st
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FEEDBACK_DIR = os.path.join(HERE, "feedback")

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="wide")


# ---------------------------------------------------------------- loading
def find_model_file():
    candidates = []
    for pattern in ("*.keras", "*.h5"):
        candidates += glob.glob(os.path.join(HERE, pattern))
    if not candidates:
        return None
    # the model made by learn_from_feedback.py is preferred, then the newest file
    updated = [c for c in candidates if "updated" in os.path.basename(c)]
    pool = updated or candidates
    return max(pool, key=os.path.getmtime)


@st.cache_resource(show_spinner="Loading model...")
def load_model(path, stamp):
    from tensorflow import keras
    return keras.models.load_model(path)


def read_json(name):
    path = os.path.join(HERE, name)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def parse_text_dict(text):
    for loader in (json.loads, ast.literal_eval):
        try:
            value = loader(text)
            if isinstance(value, dict):
                return value
        except (ValueError, SyntaxError):
            pass
    return None


def unwrap_entry(entry):
    """Accepts a dict, or a string / nested value that holds a dict, and returns a plain dict or string."""
    for _ in range(4):
        if isinstance(entry, str) and entry.strip().startswith("{"):
            parsed = parse_text_dict(entry.strip())
            if parsed is not None:
                entry = parsed
                continue
        if isinstance(entry, dict):
            inner = entry.get("name")
            if isinstance(inner, dict):
                entry = inner
                continue
            if isinstance(inner, str) and inner.strip().startswith("{"):
                parsed = parse_text_dict(inner.strip())
                if parsed is not None:
                    entry = parsed
                    continue
        break
    return entry


@lru_cache(maxsize=1)
def image_root():
    """The folder with the most sub-folders under data/ (the same one train_model.py trains on)."""
    best, best_n = None, -1
    for path, dirs, files in os.walk(os.path.join(HERE, "data")):
        if len(dirs) > best_n:
            best, best_n = path, len(dirs)
    return best


def find_class_folder(label):
    number = clean_digits(label)
    names = [str(label)]
    if number is not None:
        names += [number, f"Class {number}", f"Class_{number}", f"class_{number}", f"class{number}"]
    roots = [image_root()] if image_root() else []
    for root in roots:
        for n in names:
            p = os.path.join(root, n)
            if os.path.isdir(p):
                return p
    return None


def clean_digits(label):
    text = str(label).replace("Class", "").replace("class", "").replace("_", "").strip()
    return text if text.isdigit() else None


def build_labels(n_outputs):
    """For every model output number: label (folder name), class number, name, type, meaning, known?"""
    class_names = read_json("class_names.json")
    sign_names = read_json("sign_names.json") or {}

    if isinstance(class_names, dict):
        class_names = [class_names[k] for k in sorted(class_names, key=lambda x: int(x))]
    if not class_names or len(class_names) != n_outputs:
        class_names = [str(i) for i in range(n_outputs)]

    table = []
    for label in class_names:
        label = str(label).strip()
        number = clean_digits(label)
        entry = unwrap_entry(sign_names.get(number)) if number is not None else None
        name = kind = meaning = ""
        meta_file = number
        if isinstance(entry, dict):
            name = str(entry.get("name", "")).strip()
            kind = str(entry.get("type", "")).strip()
            meaning = str(entry.get("meaning", "")).strip()
            if entry.get("meta_file") is not None:
                meta_file = entry.get("meta_file")
        elif isinstance(entry, str):
            name = entry.strip()
        if number is None:                       # the file already contains a real name
            name = label
        known = bool(name) and not name.lower().startswith("sign ")
        if not known:
            name = f"Sign {number}" if number is not None else label
        table.append({"label": label, "number": number, "name": name,
                      "type": kind, "meaning": meaning, "known": known,
                      "meta_file": meta_file})
    return table


def reference_image(label, number):
    """An example picture of this class: first from the training folder, else from Meta."""
    folder = find_class_folder(label)
    if folder:
        files = []
        for ext in ("png", "jpg", "jpeg", "ppm"):
            files += glob.glob(os.path.join(folder, f"*.{ext}"))
        if files:
            return Image.open(sorted(files)[len(files) // 2]).convert("RGB")
    if number is None:
        return None
    for folder in ("data/Meta", "Meta"):
        for ext in ("png", "jpg", "jpeg"):
            p = os.path.join(HERE, folder, f"{number}.{ext}")
            if os.path.exists(p):
                return Image.open(p).convert("RGB")
    return None


def prepare(image, size, divide_255, bgr):
    image = image.convert("RGB").resize(size)
    arr = np.asarray(image, dtype="float32")
    if bgr:
        arr = arr[..., ::-1]
    if divide_255:
        arr = arr / 255.0
    return np.expand_dims(arr, 0)


def count_feedback():
    return len(glob.glob(os.path.join(FEEDBACK_DIR, "*", "*.png")))


# ---------------------------------------------------------------- page
st.title("🚦 Traffic Sign Recognition")
st.write("Upload a photo of a traffic sign. The page tells you **which sign it is** and **what it means for the driver**.")

model_path = find_model_file()
if model_path is None:
    st.error("No model file (.keras or .h5) found next to traffic_app.py. Run train_model.py first.")
    st.stop()

model = load_model(model_path, os.path.getmtime(model_path))
height, width = int(model.input_shape[1]), int(model.input_shape[2])
n_outputs = int(model.output_shape[-1])
labels = build_labels(n_outputs)

with st.sidebar:
    st.header("Settings")
    st.caption(f"Model: {os.path.basename(model_path)}")
    st.caption(f"Image size used: {width} x {height}   |   Signs: {n_outputs}")
    divide_255 = st.checkbox("Divide pixel values by 255", value=True)
    bgr = st.checkbox("BGR colour order (only if you trained with OpenCV)", value=False)
    min_conf = st.slider("Warn if confidence is below (%)", 0, 100, 60)
    st.divider()
    st.caption(f"Corrections saved for learning: {count_feedback()}")

if not any(item["known"] for item in labels):
    st.warning("Sign names are not filled in yet, so the page can only show class numbers. "
               "Fill sign_names.json (see the instructions in the chat).")

source = st.radio("Image source", ["Upload a file", "Use the camera"], horizontal=True)
if source == "Upload a file":
    picture = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "webp"])
else:
    picture = st.camera_input("Take a photo of the sign")

if picture is None:
    st.info("Waiting for an image...")
    st.stop()

image = Image.open(picture).convert("RGB")
probs = model.predict(prepare(image, (width, height), divide_255, bgr), verbose=0)[0]
order = [int(i) for i in np.argsort(probs)[::-1][:3]]
best = labels[order[0]]
confidence = float(probs[order[0]]) * 100

left, middle, right = st.columns([1, 1, 1.3])

with left:
    st.subheader("Your image")
    st.image(image, width=260)

with middle:
    st.subheader("Example of this sign")
    ref = reference_image(best["label"], best["meta_file"])
    if ref is not None:
        st.image(ref, width=170, caption="A training image of the class the model chose")
    else:
        st.caption("Training images not found at data/Train, so no example can be shown.")

with right:
    st.subheader("Prediction")
    st.markdown(f"## {best['name']}")
    if not best["known"]:
        st.warning("The name and meaning of this sign are not filled in yet "
                   "(sign_names.json has no entry for it).")
    if best["type"]:
        st.markdown(f"**Type:** {best['type']}")
    if best["meaning"]:
        st.info(f"**What it means:** {best['meaning']}")
    st.metric("Confidence", f"{confidence:.1f} %")
    st.progress(min(max(confidence / 100, 0.0), 1.0))
    if confidence < min_conf:
        st.warning("Low confidence. Try a clearer, closer photo with only one sign in it.")
    st.markdown("**Top 3 guesses**")
    st.table({
        "Sign": [labels[i]["name"] for i in order],
        "Confidence %": [round(float(probs[i]) * 100, 1) for i in order],
    })

# ---------------------------------------------------------------- teach the model
st.divider()
with st.expander("❌ Wrong answer? Teach the model the correct sign"):
    st.write("Choose the correct sign and press the button. The image is saved as a learning example. "
             "The model does not change right away: run `learn_from_feedback.py` to let it learn from the saved examples.")
    options = {f"{item['name']}  (class {item['number'] if item['number'] is not None else item['label']})": idx
               for idx, item in enumerate(labels)}
    choice = st.selectbox("Correct sign", list(options.keys()))
    if st.button("Save this image as a learning example"):
        target = labels[options[choice]]
        folder = os.path.join(FEEDBACK_DIR, target["label"])
        os.makedirs(folder, exist_ok=True)
        image.save(os.path.join(folder, f"{int(time.time() * 1000)}.png"))
        st.success(f"Saved as: {target['name']}. Total saved examples: {count_feedback()}")