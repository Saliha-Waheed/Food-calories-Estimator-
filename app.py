import os, json, datetime
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

APP_TITLE = "Food Calories Estimator"
BASE = os.path.dirname(os.path.abspath(__file__))
HISTORY_FILE = os.path.join(BASE, "meal_history.json")
CUSTOM = os.path.join(BASE, "food_best.pt")
MODEL_PATH = CUSTOM if os.path.exists(CUSTOM) else os.path.join(BASE, "yolov8n.pt")

# name: (grams per serving, kcal, protein, carbs, fat) ; nutrients per 100 g, approximate
FOODS = {
    "apple": (180, 52, 0.3, 14, 0.2), "banana": (118, 89, 1.1, 23, 0.3),
    "orange": (130, 47, 0.9, 12, 0.1), "sandwich": (150, 250, 11, 29, 10),
    "broccoli": (90, 34, 2.8, 7, 0.4), "carrot": (60, 41, 0.9, 10, 0.2),
    "hot dog": (100, 290, 10, 24, 17), "pizza": (107, 266, 11, 33, 10),
    "donut": (60, 420, 5, 51, 22), "cake": (80, 370, 4, 53, 16),
    # for your custom model (food_best.pt)
    "biryani": (300, 180, 8, 22, 7), "roti": (45, 297, 10, 55, 4),
    "samosa": (100, 300, 5, 32, 17), "burger": (200, 260, 13, 28, 11),
    "fries": (115, 312, 3.4, 41, 15), "egg": (50, 155, 13, 1, 11),
    "rice": (160, 130, 2.7, 28, 0.3),
}

st.set_page_config(page_title=APP_TITLE, page_icon="🍽️", layout="wide")
st.markdown("""<style>
.stApp{background:#fff8f0;color:#2b1d12}
h1,h2,h3,p,label{color:#2b1d12}
section[data-testid="stSidebar"]{background:#3b1f0f}
section[data-testid="stSidebar"] *{color:#fff1e2}
.hero{background:linear-gradient(135deg,#3b1f0f,#c2541a);border-radius:24px;padding:2.4rem;margin-bottom:1.2rem}
.hero h1,.hero p{color:#fff}
.card{background:#fff;border:1px solid #f0dfcc;border-radius:18px;padding:1rem 1.2rem;height:100%}
.card b{font-size:1.5rem;color:#c2541a}
</style>""", unsafe_allow_html=True)

def card(col, big, small):
    col.markdown(f'<div class="card"><b>{big}</b><br>{small}</div>', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    # yolov8n.pt downloads automatically if it is missing
    return YOLO(MODEL_PATH)

def load_history():
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []

def save_history(rows):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

def charts(df):
    a, b = st.columns(2)
    a.plotly_chart(px.bar(df, x="Food", y="Calories", color="Food", title="Calories by food"))
    macros = df[["Protein", "Carbs", "Fat"]].sum().reset_index()
    macros.columns = ["Macro", "Grams"]
    b.plotly_chart(px.pie(macros, names="Macro", values="Grams", hole=0.5, title="Macros (g)"))

model = load_model()
with st.sidebar:
    st.title("🍽️ Calories AI")
    st.caption(f"YOLO model: {os.path.basename(MODEL_PATH)}")
    page = st.radio("Menu", ["🏠 Home", "📷 Estimate", "📊 Dashboard"])
    goal = st.slider("Daily calorie goal", 1200, 4000, 2000, 100)
    conf = st.slider("Detection confidence", 0.10, 0.90, 0.30, 0.05)

if page == "🏠 Home":
    st.markdown('<div class="hero"><h1>Food Calories Estimator</h1><p>Take a photo of your meal and see estimated calories and macros.</p></div>', unsafe_allow_html=True)
    c = st.columns(3)
    card(c[0], "1. Upload", "Add a photo or use the camera")
    card(c[1], "2. Detect", "YOLO finds the food items")
    card(c[2], "3. Track", "Save meals and view graphs")

elif page == "📷 Estimate":
    st.header("Estimate your meal")
    t1, t2 = st.tabs(["📁 Browse file", "📷 Camera"])
    up = t1.file_uploader("Food image", type=["jpg", "jpeg", "png", "webp"])
    with t2:
        cam = st.camera_input("Take a photo") if st.toggle("Open camera") else None
    source = cam or up
    if source:
        img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
        ids = [i for i, n in model.names.items() if n.lower() in FOODS]
        if not ids:
            st.error("This model has no food class that is listed in FOODS.")
            st.stop()
        res = model.predict(img, conf=conf, classes=ids, verbose=False)[0]
        left, right = st.columns(2)
        left.image(res.plot()[:, :, ::-1], caption="Detected food")
        found = [model.names[int(c)].lower() for c in res.boxes.cls]
        with right:
            st.subheader("Adjust portions")
            extra = st.multiselect("Missed something? Add it", [f for f in FOODS if f not in found])
            rows = []
            for name in sorted(set(found)) + extra:
                grams = st.number_input(f"{name.title()} (grams)", 0, 3000,
                                        FOODS[name][0] * max(found.count(name), 1), 10,
                                        key=f"{source.file_id}_{name}")
                _, kcal, p, cb, fat = FOODS[name]
                k = grams / 100
                rows.append({"Food": name.title(), "Grams": grams, "Calories": round(kcal * k),
                             "Protein": round(p * k, 1), "Carbs": round(cb * k, 1), "Fat": round(fat * k, 1)})
        if not rows:
            st.warning("No food detected. Lower the confidence or add the food manually.")
        else:
            df = pd.DataFrame(rows)
            total = int(df["Calories"].sum())
            c = st.columns(3)
            card(c[0], f"{total} kcal", "Estimated meal total")
            card(c[1], f"{total / goal:.0%}", "of your daily goal")
            card(c[2], len(df), "Food types")
            st.dataframe(df, hide_index=True)
            charts(df)
            if st.button("💾 Save meal", type="primary"):
                now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
                save_history(load_history() + [dict(r, Date=now) for r in rows])
                st.success("Meal saved. See it in the Dashboard.")
            st.caption("Values are estimates. Portion size cannot be measured accurately from a photo.")

else:
    st.header("Dashboard")
    history = load_history()
    if not history:
        st.info("No meals saved yet.")
    else:
        df = pd.DataFrame(history)
        df["Day"] = df["Date"].str[:10]
        daily = df.groupby("Day", as_index=False)["Calories"].sum()
        today = int(df.loc[df["Day"] == str(datetime.date.today()), "Calories"].sum())
        st.progress(min(today / goal, 1.0), text=f"Today: {today} / {goal} kcal")
        fig = px.line(daily, x="Day", y="Calories", markers=True, title="Daily calories")
        fig.add_hline(y=goal, line_dash="dash", annotation_text="Goal")
        fig.update_xaxes(type="category")
        st.plotly_chart(fig)
        charts(df.groupby("Food", as_index=False)[["Calories", "Protein", "Carbs", "Fat"]].sum())
        st.dataframe(df.drop(columns="Day"), hide_index=True)
        st.download_button("⬇️ Download CSV", df.to_csv(index=False), "meal_history.csv", "text/csv")
        if st.button("🗑️ Clear history"):
            save_history([])
            st.rerun()
