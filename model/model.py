# NEW MODEL ------------------------------------------------------------

import pandas as pd 
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import pickle
import joblib

# ----------------------------
# Load and clean data
# ----------------------------
def get_clean_data():
    data = pd.read_csv("data/data.csv")
    data = data.drop(['Unnamed: 32', 'id'], axis=1)
    data['diagnosis'] = data['diagnosis'].map({'M': 1, 'B': 0})
    return data

# ----------------------------
# Train and evaluate multiple models
# ----------------------------
def train_models(X_train, X_test, Y_train, Y_test):
    models = {
        "Logistic Regression": LogisticRegression(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVC": SVC(probability=True, random_state=42)
    }

    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, Y_train)
        Y_pred = model.predict(X_test)
        acc = accuracy_score(Y_test, Y_pred)
        print(f"\n=== {name} ===")
        print(f"Accuracy: {acc*100:.2f}%")
        print("Classification Report:\n", classification_report(Y_test, Y_pred))
        trained_models[name] = model

    return trained_models
        


# ----------------------------
# Main function
# ----------------------------
def main():
    data = get_clean_data()
    X = data.drop(['diagnosis'], axis=1)
    Y = data['diagnosis']

    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split the dataset
    X_train, X_test, Y_train, Y_test = train_test_split(
        X_scaled, Y, test_size=0.2, random_state=42
    )

    # Train multiple models
    trained_models = train_models(X_train, X_test, Y_train, Y_test)

    # Save the **best model** and scaler (example: Logistic Regression)
    best_model = trained_models["Logistic Regression"]
    with open('model/model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    with open('model/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("\nBest model (Logistic Regression) and scaler saved successfully!")

# Run script
if __name__ == "__main__":
    main()

