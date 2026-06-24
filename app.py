import streamlit as st
import joblib

from worldcup_model import load_data, predict_match

st.set_page_config(page_title="World Cup Predictor", layout="centered")

st.title("World Cup Match Predictor")

@st.cache_data
def get_data():
    return load_data()

@st.cache_resource
def get_model():
    model = joblib.load("worldcup_model.pkl")
    features = joblib.load("model_features.pkl")
    return model, features

results = get_data()
model, features = get_model()

teams = sorted(set(results["home_team"]).union(set(results["away_team"])))

home_team = st.selectbox(
    "Home team",
    teams,
    index=teams.index("Switzerland") if "Switzerland" in teams else 0
)

away_team = st.selectbox(
    "Away team",
    teams,
    index=teams.index("Canada") if "Canada" in teams else 1
)

neutral = st.checkbox("Neutral venue", value=True)

def fair_american_odds(prob):
    if prob <= 0 or prob >= 1:
        return "N/A"
    if prob >= 0.5:
        return round(-100 * prob / (1 - prob))
    return round(100 * (1 - prob) / prob)

if st.button("Predict"):
    prediction = predict_match(
        model=model,
        features=features,
        df=results,
        home_team=home_team,
        away_team=away_team,
        neutral=int(neutral)
    )

    st.subheader(f"{home_team} vs {away_team}")

    for outcome, prob in prediction.items():
        st.write(f"**{outcome}:** {prob:.2%}")
        st.progress(float(prob))

    st.subheader("Fair Odds")

    for outcome, prob in prediction.items():
        st.write(f"**{outcome}:** {fair_american_odds(prob)}")