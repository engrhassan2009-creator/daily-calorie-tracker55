import json
import os
import re
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st
from groq import Groq

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(page_title="Daily Calorie Tracker", page_icon="🥘", layout="centered")

MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")  # free Groq model
DATA_DIR = Path("user_data")
TZ = ZoneInfo("Asia/Karachi")

MEALS = ["Breakfast", "Lunch", "Dinner", "Snack"]
MEAL_ICONS = {"Breakfast": "🌅", "Lunch": "☀️", "Dinner": "🌙", "Snack": "🍪"}

ACTIVITY = {
    "Mostly sitting (desk job, little exercise)": 1.2,
    "Lightly active (walking, 1-3 workouts a week)": 1.375,
    "Moderately active (3-5 workouts a week)": 1.55,
    "Very active (hard exercise most days)": 1.725,
}
GOALS = ["Lose weight slowly", "Maintain my weight", "Gain weight slowly"]
GOAL_DELTA = {"Lose weight slowly": -400, "Maintain my weight": 0, "Gain weight slowly": 300}

# Approximate calories per typical serving (home-style / restaurant portions)
PAK_FOODS = {
    "Roti / chapati (1 medium)": 100,
    "Naan (1 piece)": 260,
    "Plain paratha (1)": 260,
    "Aloo paratha (1)": 300,
    "Puri (1)": 150,
    "Halwa (1 serving)": 300,
    "Plain boiled rice (1 cup)": 205,
    "Chicken biryani (1 plate)": 550,
    "Daal (1 bowl)": 180,
    "Chana masala (1 bowl)": 250,
    "Aloo gobi / sabzi (1 bowl)": 180,
    "Chicken karahi (1 serving)": 350,
    "Nihari (1 bowl)": 450,
    "Haleem (1 bowl)": 350,
    "Seekh kebab (1 piece)": 150,
    "Boiled egg (1)": 78,
    "Fried egg / omelette (1 egg)": 110,
    "Samosa (1)": 260,
    "Pakora (4 pieces)": 200,
    "Raita (1 bowl)": 70,
    "Salad (1 bowl)": 40,
    "Chai with milk & sugar (1 cup)": 90,
    "Sweet lassi (1 glass)": 250,
    "Kheer (1 bowl)": 250,
    "Gulab jamun (1)": 150,
    "Banana (1 medium)": 105,
    "Apple (1 medium)": 95,
}

# ------------------------------------------------------------------
# Styling: clean look + large buttons
# ------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {max-width: 760px; padding-top: 1.5rem; padding-bottom: 3rem;}
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stDownloadButton"] > button {
        width: 100%;
        min-height: 3.4rem;
        font-size: 1.15rem;
        font-weight: 600;
        border-radius: 16px;
    }
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #2E7D32 !important;
        border-color: #2E7D32 !important;
        color: #ffffff !important;
    }
    [data-testid="stMetric"] {
        background: rgba(46, 125, 50, 0.10);
        border-radius: 16px;
        padding: 14px 16px;
    }
    [data-testid="stMetricValue"] {font-size: 1.8rem;}
    button[data-baseweb="tab"] {font-size: 1.05rem; padding: 12px 14px;}
    div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, textarea {
        border-radius: 12px;
    }
    h1 {font-size: 2rem !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Data storage (one JSON file per profile name)
# ------------------------------------------------------------------


def safe_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]", "", raw.strip().lower().replace(" ", "_"))
    return cleaned[:30]


def data_path(user: str) -> Path:
    return DATA_DIR / f"{user}.json"


def normalize(d) -> dict:
    """Validate and clean data loaded from disk or from an uploaded backup."""
    if not isinstance(d, dict):
        d = {}
    clean = {"safety_confirmed": bool(d.get("safety_confirmed", False)), "profile": None, "log": {}}

    p = d.get("profile")
    if isinstance(p, dict):
        try:
            prof = {
                "sex": p["sex"] if p.get("sex") in ("Female", "Male") else "Female",
                "age": int(p["age"]),
                "height": int(p["height"]),
                "weight": float(p["weight"]),
                "activity": p["activity"] if p.get("activity") in ACTIVITY else list(ACTIVITY)[0],
                "goal": p["goal"] if p.get("goal") in GOALS else GOALS[1],
            }
            if 18 <= prof["age"] <= 90 and 120 <= prof["height"] <= 220 and 30 <= prof["weight"] <= 250:
                clean["profile"] = prof
        except (KeyError, TypeError, ValueError):
            pass

    log = d.get("log")
    if isinstance(log, dict):
        for day, items in log.items():
            try:
                date.fromisoformat(day)
            except (TypeError, ValueError):
                continue
            if not isinstance(items, list):
                continue
            rows = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                try:
                    kcal = int(round(float(it.get("kcal", 0))))
                except (TypeError, ValueError):
                    continue
                food = str(it.get("food", "")).strip()[:100]
                if not food or not 0 <= kcal <= 5000:
                    continue
                meal = it.get("meal") if it.get("meal") in MEALS else "Snack"
                rows.append(
                    {"id": str(it.get("id") or uuid.uuid4().hex[:8]), "meal": meal, "food": food, "kcal": kcal}
                )
            if rows:
                clean["log"][day] = rows
    return clean


def load_data(user: str) -> dict:
    path = data_path(user)
    if path.exists():
        try:
            return normalize(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            pass
    return normalize({})


def save_data(user: str, data: dict) -> None:
    try:
        DATA_DIR.mkdir(exist_ok=True)
        path = data_path(user)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        st.warning(f"Could not save your data: {e}")


# ------------------------------------------------------------------
# Calorie maths
# ------------------------------------------------------------------


def calc_target(p: dict) -> dict:
    """Mifflin-St Jeor equation with safety limits."""
    w, h, a = p["weight"], p["height"], p["age"]
    bmr = 10 * w + 6.25 * h - 5 * a + (5 if p["sex"] == "Male" else -161)
    tdee = bmr * ACTIVITY[p["activity"]]
    bmi = w / (h / 100) ** 2
    delta = GOAL_DELTA[p["goal"]]
    notes = []

    if delta < 0 and bmi < 18.5:
        delta = 0
        notes.append("Your BMI is under 18.5, so weight loss is not recommended. Your goal is set to maintenance.")
    if delta > 0 and bmi >= 25:
        delta = 0
        notes.append("Your BMI is 25 or higher, so weight gain is not recommended. Your goal is set to maintenance.")

    target = tdee + delta
    floor = 1500 if p["sex"] == "Male" else 1200
    if target < floor:
        target = floor
        notes.append(f"For safety, the daily goal is never set below {floor} kcal.")

    return {
        "bmr": round(bmr),
        "tdee": round(tdee),
        "bmi": round(bmi, 1),
        "target": int(round(target / 10) * 10),
        "notes": notes,
    }


# ------------------------------------------------------------------
# Groq: estimate calories from plain text
# ------------------------------------------------------------------


def get_secret_key() -> str:
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY", "")


def estimate_with_ai(text: str, api_key: str) -> list:
    client = Groq(api_key=api_key)
    system_prompt = (
        "You are a nutrition assistant for adults who eat Pakistani and South Asian food. "
        "The user lists what they ate. Estimate calories for each food using typical Pakistani "
        "portion sizes (for example 1 medium roti is about 100 kcal, 1 bowl of daal about 180 kcal, "
        "1 plate chicken biryani about 550 kcal). Put the portion in the food name. "
        'Reply ONLY with JSON: {"items": [{"food": "Roti (2 medium)", "calories": 200}]}. '
        'If the text is not about food, reply {"items": []}.'
    )
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text[:500]},
        ],
    )
    result = json.loads(resp.choices[0].message.content)
    items = []
    for it in result.get("items", []):
        try:
            kcal = int(round(float(it["calories"])))
            food = str(it["food"]).strip()[:100]
        except (KeyError, TypeError, ValueError):
            continue
        if food and 0 <= kcal <= 3000:
            items.append({"Food": food, "Calories": kcal})
    return items


# ------------------------------------------------------------------
# Reusable UI pieces
# ------------------------------------------------------------------


def show_disclaimer():
    st.caption(
        "⚠️ Calorie numbers are estimates and this app is not medical advice. It is for healthy adults only, "
        "not for children, pregnant or breastfeeding women. If you have diabetes, heart or kidney disease, "
        "or a history of eating disorders, please talk to a doctor or dietitian first."
    )


def profile_form(existing, button_label: str, key: str):
    ex = existing or {}
    activity_keys = list(ACTIVITY)
    with st.form(key):
        sex = st.radio(
            "Sex (used in the calorie formula)",
            ["Female", "Male"],
            index=1 if ex.get("sex") == "Male" else 0,
            horizontal=True,
        )
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", min_value=18, max_value=90, value=int(ex.get("age", 30)))
        height = c2.number_input("Height (cm)", min_value=120, max_value=220, value=int(ex.get("height", 165)))
        weight = c3.number_input(
            "Weight (kg)", min_value=30.0, max_value=250.0, value=float(ex.get("weight", 70.0)), step=0.5
        )
        activity = st.selectbox(
            "Activity level",
            activity_keys,
            index=activity_keys.index(ex["activity"]) if ex.get("activity") in ACTIVITY else 0,
        )
        goal = st.radio(
            "Your goal",
            GOALS,
            index=GOALS.index(ex["goal"]) if ex.get("goal") in GOALS else 1,
        )
        submitted = st.form_submit_button(button_label, type="primary")
    if submitted:
        return {
            "sex": sex,
            "age": int(age),
            "height": int(height),
            "weight": float(weight),
            "activity": activity,
            "goal": goal,
        }
    return None


# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.title("🥘 Daily Calorie Tracker")
st.caption("Simple calorie tracking for everyday Pakistani food · for healthy adults")

# ------------------------------------------------------------------
# Step 1: choose a profile name
# ------------------------------------------------------------------
if "user" not in st.session_state:
    st.subheader("👋 Welcome")
    st.write("Enter a profile name to begin. Your food log is saved under this name.")
    with st.form("name_form"):
        raw_name = st.text_input("Profile name", placeholder="e.g. ayesha_k")
        start = st.form_submit_button("Start", type="primary")
    if start:
        name = safe_name(raw_name)
        if len(name) < 3:
            st.error("Please use at least 3 letters or numbers.")
        else:
            st.session_state.user = name
            st.session_state.data = load_data(name)
            st.rerun()
    st.caption(
        "ℹ️ There is no password. Choose a name that is hard to guess, because anyone who types "
        "the same name can open that profile."
    )
    show_disclaimer()
    st.stop()

user = st.session_state.user
data = st.session_state.data

# ------------------------------------------------------------------
# Step 2: safety confirmation (adults only, not pregnant / breastfeeding)
# ------------------------------------------------------------------
if not data.get("safety_confirmed"):
    st.subheader("🛡️ Safety check")
    st.warning(
        "This app is **not for children, pregnant women or breastfeeding women**. "
        "Their calorie and nutrient needs are different and need a doctor or dietitian."
    )
    ok_age = st.checkbox("I am 18 years old or older")
    ok_preg = st.checkbox("I am not pregnant")
    ok_feed = st.checkbox("I am not breastfeeding")
    if st.button("Continue", type="primary", disabled=not (ok_age and ok_preg and ok_feed)):
        data["safety_confirmed"] = True
        save_data(user, data)
        st.rerun()
    st.caption("If any of these do not apply to you, please do not use this app.")
    show_disclaimer()
    st.stop()

# ------------------------------------------------------------------
# Step 3: body details and daily goal
# ------------------------------------------------------------------
if not data.get("profile"):
    st.subheader("📝 About you")
    st.write("We use this to work out your daily calorie goal.")
    new_profile = profile_form(None, "Calculate my daily goal", "onboarding_form")
    if new_profile:
        data["profile"] = new_profile
        save_data(user, data)
        st.rerun()
    show_disclaimer()
    st.stop()

# ------------------------------------------------------------------
# Main app
# ------------------------------------------------------------------
profile = data["profile"]
info = calc_target(profile)
goal = info["target"]
log = data["log"]

api_key = get_secret_key()
if not api_key:
    with st.sidebar:
        st.markdown("### Groq API key")
        api_key = st.text_input("Paste your key", type="password", help="Free key: https://console.groq.com/keys")

flash = st.session_state.pop("flash", None)
if flash:
    st.success(flash)

today = datetime.now(TZ).date()
sel_date = st.date_input("📅 Day", value=today, min_value=today - timedelta(days=90), max_value=today)
day_key = sel_date.isoformat()

tab_day, tab_add, tab_week, tab_profile = st.tabs(["🍽️ My Day", "➕ Add Food", "📊 7 Days", "⚙️ Profile"])

# ---------------- My Day ----------------
with tab_day:
    entries = log.get(day_key, [])
    eaten = sum(e["kcal"] for e in entries)
    remaining = goal - eaten

    st.subheader(sel_date.strftime("%A, %d %B %Y"))
    c1, c2, c3 = st.columns(3)
    c1.metric("🎯 Goal (kcal)", f"{goal:,}")
    c2.metric("🍛 Eaten (kcal)", f"{eaten:,}")
    if remaining >= 0:
        c3.metric("✅ Remaining (kcal)", f"{remaining:,}")
    else:
        c3.metric("⚠️ Over by (kcal)", f"{abs(remaining):,}")

    st.progress(min(eaten / goal, 1.0) if goal else 0.0)
    if remaining < 0:
        st.caption("You are over today's goal. That's okay. Just aim for balance tomorrow.")

    if not entries:
        st.info("Nothing logged yet. Open the ➕ Add Food tab to start.")
    for meal in MEALS:
        rows = [e for e in entries if e["meal"] == meal]
        if not rows:
            continue
        st.markdown(f"#### {MEAL_ICONS[meal]} {meal} · {sum(r['kcal'] for r in rows)} kcal")
        for e in rows:
            col_a, col_b = st.columns([5, 1])
            col_a.markdown(f"**{e['food']}** — {e['kcal']} kcal")
            if col_b.button("🗑️", key=f"del_{e['id']}", help="Remove this item"):
                log[day_key] = [x for x in entries if x["id"] != e["id"]]
                if not log[day_key]:
                    del log[day_key]
                save_data(user, data)
                st.rerun()

# ---------------- Add Food ----------------
with tab_add:
    st.subheader(f"Add food for {sel_date.strftime('%d %b')}")
    meal = st.radio("Which meal?", MEALS, horizontal=True, format_func=lambda m: f"{MEAL_ICONS[m]} {m}")

    def add_items(items):
        log.setdefault(day_key, [])
        for food, kcal in items:
            log[day_key].append({"id": uuid.uuid4().hex[:8], "meal": meal, "food": food, "kcal": int(kcal)})
        save_data(user, data)
        total = sum(k for _, k in items)
        st.session_state["flash"] = f"Added {len(items)} item(s), {total} kcal to {meal}."
        st.rerun()

    ai_tab, pick_tab = st.tabs(["🤖 Describe with AI", "📋 Pick from list"])

    with ai_tab:
        text = st.text_area(
            "What did you eat?",
            placeholder="e.g. 2 roti, 1 bowl chicken karahi, 1 glass sweet lassi",
            height=110,
            max_chars=500,
        )
        if st.button("✨ Estimate calories", type="primary"):
            if not api_key:
                st.error("Add your Groq API key in the sidebar (or in Streamlit secrets) to use AI.")
            elif not text.strip():
                st.error("Please describe what you ate.")
            else:
                with st.spinner("Estimating..."):
                    try:
                        items = estimate_with_ai(text.strip(), api_key)
                        if items:
                            st.session_state["pending"] = pd.DataFrame(items)
                            st.session_state["pending_id"] = st.session_state.get("pending_id", 0) + 1
                        else:
                            st.session_state.pop("pending", None)
                            st.warning("I couldn't find any food in that. Try listing foods and portions.")
                    except Exception as e:
                        st.error(f"AI request failed: {e}")

        if "pending" in st.session_state:
            st.markdown("**Check the estimate.** You can edit any value before saving.")
            edited = st.data_editor(
                st.session_state["pending"],
                num_rows="dynamic",
                hide_index=True,
                key=f"pending_editor_{st.session_state['pending_id']}",
                column_config={
                    "Food": st.column_config.TextColumn("Food & portion", required=True),
                    "Calories": st.column_config.NumberColumn(
                        "Calories (kcal)", min_value=0, max_value=3000, step=10, required=True
                    ),
                },
            )
            if st.button("✅ Save to my log"):
                items = []
                for _, row in edited.iterrows():
                    if pd.notna(row["Food"]) and pd.notna(row["Calories"]) and str(row["Food"]).strip():
                        items.append((str(row["Food"]).strip()[:100], int(round(float(row["Calories"])))))
                if items:
                    del st.session_state["pending"]
                    add_items(items)
                else:
                    st.error("There is nothing to save.")

    with pick_tab:
        food_name = st.selectbox("Food", list(PAK_FOODS))
        servings = st.number_input("How many servings?", min_value=0.5, max_value=10.0, value=1.0, step=0.5)
        kcal_total = int(round(PAK_FOODS[food_name] * servings))
        st.write(f"≈ **{kcal_total} kcal**")
        if st.button("➕ Add to my day", type="primary"):
            label = food_name if servings == 1 else f"{food_name} × {servings:g}"
            add_items([(label, kcal_total)])

# ---------------- 7 Days dashboard ----------------
with tab_week:
    st.subheader("Last 7 days")
    days = [sel_date - timedelta(days=i) for i in range(6, -1, -1)]
    rows = []
    for d in days:
        eaten_d = sum(e["kcal"] for e in log.get(d.isoformat(), []))
        rows.append(
            {
                "Day": d.strftime("%a %d"),
                "Eaten": eaten_d,
                "Goal": goal,
                "Remaining": goal - eaten_d,
            }
        )
    week = pd.DataFrame(rows)

    logged = week[week["Eaten"] > 0]
    avg = int(round(logged["Eaten"].mean())) if not logged.empty else 0
    on_target = int(((week["Eaten"] > 0) & (week["Eaten"] <= week["Goal"])).sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Average (kcal/day)", f"{avg:,}")
    m2.metric("Days within goal", f"{on_target} / 7")
    m3.metric("Total eaten (kcal)", f"{int(week['Eaten'].sum()):,}")

    if logged.empty:
        st.info("No food logged in these 7 days yet.")
    else:
        bars = (
            alt.Chart(week)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("Day:N", sort=None, title=None),
                y=alt.Y("Eaten:Q", title="Calories eaten"),
                color=alt.condition(
                    alt.datum.Eaten > alt.datum.Goal, alt.value("#E57373"), alt.value("#43A047")
                ),
                tooltip=["Day", "Eaten", "Goal", "Remaining"],
            )
        )
        goal_line = (
            alt.Chart(pd.DataFrame({"Goal": [goal]}))
            .mark_rule(strokeDash=[6, 4], size=2, color="#888888")
            .encode(y="Goal:Q")
        )
        st.altair_chart((bars + goal_line).properties(width="container", height=300))
        st.caption("Green = within goal · Red = over goal · Dashed line = your daily goal")

    st.dataframe(week, hide_index=True)

# ---------------- Profile & backup ----------------
with tab_profile:
    st.subheader(f"Hello, {user} 👋")
    st.metric("Your daily goal (kcal)", f"{goal:,}")
    for note in info["notes"]:
        st.warning(note)
    with st.expander("How is my goal calculated?"):
        st.write(
            f"Resting energy (BMR): **{info['bmr']} kcal**  \n"
            f"With your activity level: **{info['tdee']} kcal**  \n"
            f"BMI: **{info['bmi']}**  \n"
            "We use the Mifflin-St Jeor formula, then adjust gently for your goal "
            "(-400 kcal to lose, +300 kcal to gain)."
        )

    st.markdown("### Update my details")
    updated = profile_form(profile, "Save my details", "profile_form")
    if updated:
        data["profile"] = updated
        save_data(user, data)
        st.session_state["flash"] = "Details updated."
        st.rerun()

    st.markdown("### 💾 Backup")
    st.caption(
        "Your data is saved automatically. On free hosting the storage can be wiped when the app restarts, "
        "so download a backup from time to time."
    )
    st.download_button(
        "⬇️ Download my data",
        data=json.dumps(data, indent=2),
        file_name=f"calorie_data_{user}.json",
        mime="application/json",
    )
    uploaded = st.file_uploader("Restore from a backup file", type="json")
    if uploaded is not None and st.button("♻️ Restore this backup"):
        try:
            restored = normalize(json.loads(uploaded.getvalue().decode("utf-8")))
            st.session_state.data = restored
            save_data(user, restored)
            st.session_state["flash"] = "Backup restored."
            st.rerun()
        except Exception:
            st.error("That file could not be read.")

    st.markdown("### Account")
    if st.button("🔄 Switch profile"):
        for k in ("user", "data", "pending", "pending_id"):
            st.session_state.pop(k, None)
        st.rerun()
    confirm = st.checkbox("I want to permanently delete all my data")
    if st.button("🗑️ Delete my data", disabled=not confirm):
        try:
            data_path(user).unlink(missing_ok=True)
        except OSError:
            pass
        for k in ("user", "data", "pending", "pending_id"):
            st.session_state.pop(k, None)
        st.rerun()

st.divider()
show_disclaimer()
