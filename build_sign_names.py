"""
Builds sign_names.json from your dataset's own file: data/Indian-Traffic Sign-Dataset/traffic_sign.csv
(columns: ClassId, Name). It also adds a short "meaning" where the sign name makes it clear.

Run:  python build_sign_names.py
Then restart the page:  streamlit run traffic_app.py
"""
import glob
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(HERE, "class_names.json"), "r", encoding="utf-8") as f:
    class_names = json.load(f)
if isinstance(class_names, dict):
    class_names = [class_names[k] for k in sorted(class_names, key=lambda x: int(x))]


def number_of(label):
    t = str(label).replace("Class", "").replace("class", "").replace("_", "").strip()
    return int(t) if t.isdigit() else None


numbers = [number_of(c) for c in class_names]

# ---- the dataset's own name list
found = glob.glob(os.path.join(HERE, "data", "**", "traffic_sign.csv"), recursive=True)
if not found:
    raise SystemExit("traffic_sign.csv not found inside the data folder.")
df = pd.read_csv(found[0], keep_default_na=False)
cols = list(df.columns)
id_col = next((c for c in cols if c.lower().replace("_", "") == "classid"), cols[0])
name_col = next((c for c in cols if c.lower() == "name"), cols[1])
csv_names = {int(r[id_col]): str(r[name_col]).strip() for _, r in df.iterrows()}
print("Names read from:", os.path.relpath(found[0], HERE), "-", len(csv_names), "signs")

# ---- meanings (only where the name makes it clear)
EXACT = {
    "stop": ("Priority", "Come to a complete stop and give way before moving on."),
    "give way": ("Priority", "Slow down and let traffic on the main road go first."),
    "no entry": ("Prohibitory", "Vehicles are not allowed to enter this road."),
}
CONTAINS = [
    ("no parking", ("Prohibitory", "Parking is not allowed here.")),
    ("no stopping", ("Prohibitory", "Stopping is not allowed here.")),
    ("horn", ("Prohibitory", "Do not sound the horn here.")),
    ("u turn", ("Prohibitory", "U-turns are not allowed here.")),
    ("overtaking", ("Prohibitory", "Overtaking other vehicles is not allowed here.")),
    ("pedestrian", ("Warning", "Pedestrians may cross here. Slow down and be ready to stop.")),
    ("school", ("Warning", "School nearby. Drive slowly because children may cross.")),
    ("slippery", ("Warning", "The road may be slippery. Avoid sudden braking.")),
    ("hump", ("Warning", "Speed breaker or rough road ahead. Slow down.")),
    ("rough", ("Warning", "Rough road ahead. Slow down.")),
    ("cattle", ("Warning", "Cattle may be on the road. Drive carefully.")),
    ("animal", ("Warning", "Animals may cross the road. Be alert.")),
    ("men at work", ("Warning", "Road work ahead. Slow down.")),
    ("narrow", ("Warning", "The road becomes narrow ahead.")),
    ("roundabout", ("Warning", "Roundabout ahead. Slow down and give way to traffic already in it.")),
    ("cross road", ("Warning", "A road crosses ahead. Watch for crossing traffic.")),
    ("curve", ("Warning", "A bend in the road ahead. Slow down.")),
    ("parking", ("Informatory", "A parking place is available here.")),
    ("hospital", ("Informatory", "A hospital is nearby.")),
    ("petrol", ("Informatory", "A petrol pump is nearby.")),
    ("compulsory", ("Mandatory", "Vehicles must follow the direction shown.")),
]


def describe(name):
    low = name.lower().strip()
    if low in EXACT:
        return EXACT[low]
    if "speed limit" in low:
        m = re.search(r"\d+", low)
        return ("Prohibitory", f"Maximum speed allowed is {m.group()} km/h." if m else "Do not exceed the speed shown.")
    for key, value in CONTAINS:
        if key in low:
            return value
    return ("", "")


result, missing = {}, []
for n in numbers:
    name = csv_names.get(n)
    if not name:
        result[str(n)] = {"name": f"Sign {n}", "type": "", "meaning": ""}
        missing.append(n)
        continue
    kind, meaning = describe(name)
    result[str(n)] = {"name": name, "type": kind, "meaning": meaning}

out = os.path.join(HERE, "sign_names.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)

print("\nClass | Name                              | Meaning added?")
for n in numbers:
    e = result[str(n)]
    print(f"{n:5d} | {e['name']:33s} | {'yes' if e['meaning'] else 'no'}")
if missing:
    print("\nNo name in the CSV for classes:", missing)
print("\nSaved:", out)
print("Restart the page with: streamlit run traffic_app.py")