import pandas as pd

# Load dataset
data = pd.read_csv("ipl.csv")

data = data[['team1', 'team2', 'toss_winner', 'toss_decision', 
             'venue', 'target_runs', 'target_overs', 'winner']]

data = data.dropna()

# Feature engineering
team_wins = data['winner'].value_counts().to_dict()

data['team1_win'] = data['team1'].map(team_wins)
data['team2_win'] = data['team2'].map(team_wins)
data['win_diff'] = data['team1_win'] - data['team2_win']

data = data.fillna(0)

# Encoding
from sklearn.preprocessing import LabelEncoder

team1_encoder = LabelEncoder()
team2_encoder = LabelEncoder()
toss_encoder = LabelEncoder()
decision_encoder = LabelEncoder()
venue_encoder = LabelEncoder()
winner_encoder = LabelEncoder()

data['team1'] = team1_encoder.fit_transform(data['team1'])
data['team2'] = team2_encoder.fit_transform(data['team2'])
data['toss_winner'] = toss_encoder.fit_transform(data['toss_winner'])
data['toss_decision'] = decision_encoder.fit_transform(data['toss_decision'])
data['venue'] = venue_encoder.fit_transform(data['venue'])
data['winner'] = winner_encoder.fit_transform(data['winner'])

# Train
X = data[['team1', 'team2', 'toss_winner', 'toss_decision',
          'venue', 'target_runs', 'target_overs',
          'team1_win', 'team2_win', 'win_diff']]

y = data['winner']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Accuracy
from sklearn.metrics import accuracy_score
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))