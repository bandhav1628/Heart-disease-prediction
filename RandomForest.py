mport numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("Heart_Diseases_modified.csv")
targeted = df['target'].apply(lambda x: 0 if x == 0 else 1)
df = df.drop('target', axis=1)
df = df.replace("?", np.nan)
df['thal'] = df['thal'].astype(float)
df['thal'] = df['thal'].fillna(df['thal'].mode()[0])
df['ca'] = df['ca'].astype(float)
df['ca'].fillna(df['ca'].mean(), inplace=True)

X_train, X_test, Y_train, Y_test = train_test_split(df, targeted, test_size=0.2, stratify=targeted, random_state=42)

model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
model.fit(X_train, Y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(Y_test, y_pred))

input_data = input("Enter 13 features (comma separated): ").split(",")
values = [float(x) for x in input_data]
input_df = pd.DataFrame([values], columns=df.columns)

predicted_score = model.predict(input_df)

#if (input_df["cp"].values[0] > 1) and (input_df["chol"].values[0] > 240) and (input_df["exang"].values[0] == 1):
    #predicted_score[0] = 1

if predicted_score[0] == 0:
    print(" Happy: No Heart Disease")
else:
    print("Warning: Heart Disease - Consult the Doctor")Ran
