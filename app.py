import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# --- 1. PAGE CONFIG ---
st.set_page_config(page_title="IPL Predictor 2008-2025", page_icon="🏏", layout="wide")

# --- 2. DATA LOADING & MODERNIZATION ---
@st.cache_data
def load_and_clean_data():
    data = pd.read_csv("ipl.csv")
    
    # Standardize Team Names (Historical mapping)
    name_map = {
        'Royal Challengers Bangalore': 'Royal Challengers Bengaluru',
        'Kings XI Punjab': 'Punjab Kings',
        'Delhi Daredevils': 'Delhi Capitals',
        'Rising Pune Supergiants': 'Rising Pune Supergiant'
    }
    data['team1'] = data['team1'].replace(name_map)
    data['team2'] = data['team2'].replace(name_map)
    data['winner'] = data['winner'].replace(name_map)
    data['toss_winner'] = data['toss_winner'].replace(name_map)

    # Filter for the 10 active teams for the current era
    active_teams = [
        'Chennai Super Kings', 'Delhi Capitals', 'Gujarat Titans', 
        'Kolkata Knight Riders', 'Lucknow Super Giants', 'Mumbai Indians', 
        'Punjab Kings', 'Rajasthan Royals', 'Royal Challengers Bengaluru', 
        'Sunrisers Hyderabad'
    ]
    
    # Filter the data: at least one team must be active
    data = data[data['team1'].isin(active_teams) & data['team2'].isin(active_teams)]
    return data.dropna(subset=['winner', 'team1', 'team2', 'target_runs'])

data = load_and_clean_data()

# --- 3. FEATURE ENGINEERING ---
team_wins = data['winner'].value_counts().to_dict()
data['team1_win'] = data['team1'].map(team_wins)
data['team2_win'] = data['team2'].map(team_wins)
data['win_diff'] = data['team1_win'] - data['team2_win']

# Encoding
categorical_cols = ['team1', 'team2', 'toss_winner', 'toss_decision', 'venue']
encoders = {col: LabelEncoder().fit(data[col]) for col in categorical_cols}

for col, enc in encoders.items():
    data[col] = enc.transform(data[col])

# Train Model
X = data[['team1', 'team2', 'toss_winner', 'toss_decision', 'venue', 'target_runs', 'target_overs', 'team1_win', 'team2_win', 'win_diff']]
y = data['winner']
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X, y)

# --- 4. UI SIDEBAR: TIMELINE ---
st.sidebar.header("⏳ IPL History (2008-2025)")
if 'season' in data.columns:
    # Use the original team names for the timeline display
    timeline_data = pd.read_csv("ipl.csv").dropna(subset=['season', 'winner'])
    season_winners = timeline_data.sort_values('match_date').groupby('season').tail(1)
    fig = px.line(season_winners, x='season', y='winner', markers=True, title="Season Champions")
    st.sidebar.plotly_chart(fig, use_container_width=True)

# --- 5. MAIN PREDICTOR UI ---
st.title("🏏 IPL Match Winner Predictor")
st.info("Analyzing matches from 2008 to the 2025 Final.")

col1, col2 = st.columns(2)
with col1:
    t1 = st.selectbox("Home Team", encoders['team1'].classes_)
    t2 = st.selectbox("Away Team", encoders['team1'].classes_)
    venue = st.selectbox("Stadium", encoders['venue'].classes_)

with col2:
    toss_w = st.selectbox("Toss Winner", [t1, t2])
    toss_d = st.selectbox("Toss Decision", encoders['toss_decision'].classes_)
    target = st.number_input("Target Runs", 50, 300, 180)
    overs = st.slider("Overs", 5, 20, 20)

if st.button("🔥 PREDICT WINNER"):
    # Prepare input
    input_df = pd.DataFrame([{
        'team1': encoders['team1'].transform([t1])[0],
        'team2': encoders['team2'].transform([t2])[0],
        'toss_winner': encoders['toss_winner'].transform([toss_w])[0],
        'toss_decision': encoders['toss_decision'].transform([toss_d])[0],
        'venue': encoders['venue'].transform([venue])[0],
        'target_runs': target,
        'target_overs': overs,
        'team1_win': team_wins.get(t1, 0),
        'team2_win': team_wins.get(t2, 0),
        'win_diff': team_wins.get(t1, 0) - team_wins.get(t2, 0)
    }])

    # Get Relative Probabilities
    raw_probs = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    
    prob1 = raw_probs[classes.index(t1)] if t1 in classes else 0.05
    prob2 = raw_probs[classes.index(t2)] if t2 in classes else 0.05
    
    # Normalize to 100%
    sum_p = prob1 + prob2
    prob1, prob2 = prob1/sum_p, prob2/sum_p

    winner = t1 if prob1 > prob2 else t2
    st.subheader(f"🏆 Predicted Winner: {winner}")
    
    c_a, c_b = st.columns(2)
    c_a.metric(f"{t1} Win %", f"{round(prob1*100, 1)}%")
    c_a.progress(prob1)
    c_b.metric(f"{t2} Win %", f"{round(prob2*100, 1)}%")
    c_b.progress(prob2)
    st.balloons()