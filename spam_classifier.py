
import pandas as pd
import urllib.request
import zipfile
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

# =====================================
# STEP 1: DATASET LOADING
# =====================================

url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

dataset_file = Path("SMSSpamCollection")

if not dataset_file.exists():
    print("Downloading dataset...")
    urllib.request.urlretrieve(url, "dataset.zip")

    with zipfile.ZipFile("dataset.zip", "r") as zip_file:
        zip_file.extract("SMSSpamCollection", ".")

print("Dataset loaded successfully!")

# =====================================
# STEP 2: DATA INSPECTION
# =====================================

df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

print("\nDataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

print("\nClass Distribution:")
print(df["label"].value_counts())

# =====================================
# STEP 3: FEATURES AND TARGET
# =====================================

X = df["message"]

y = df["label"].map({
    "ham": 0,
    "spam": 1
})

# =====================================
# STEP 4: TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# =====================================
# STEP 5: BUILD NEURAL NETWORK
# =====================================

model = Pipeline([

    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )),

    ("neural_network", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=30,
        early_stopping=True,
        random_state=42
    ))

])

print("\nNeural Network Created!")

# =====================================
# STEP 6: MODEL TRAINING
# =====================================

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# =====================================
# STEP 7: MODEL EVALUATION
# =====================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Spam", "Spam"]
))

# =====================================
# STEP 8: SAVE MODEL
# =====================================

joblib.dump(model, "spam_model.pkl")

print("\nModel Saved Successfully!")

# =====================================
# STEP 9: TEST NEW MESSAGES
# =====================================

print("\n===== SPAM DETECTION SYSTEM =====")

while True:

    message = input("\nEnter your message (or exit): ")

    if message.lower() == "exit":
        print("Program Closed!")
        break

    prediction = model.predict([message])[0]

    probabilities = model.predict_proba([message])[0]

    confidence = max(probabilities) * 100

    if prediction == 1:
        print("Result: SPAM")
    else:
        print("Result: NOT SPAM")

    print(f"Confidence: {confidence:.2f}%")