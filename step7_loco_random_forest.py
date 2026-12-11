
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)



df = pd.read_csv("fake reviews dataset.csv")

print("Dataset Shape:", df.shape)

categories = df["category"].unique()

all_y_true = []
all_y_pred = []

results = []



for category in categories:

    print("\n" + "=" * 55)
    print("Testing Category:", category)
    print("=" * 55)

    test_df = df[df["category"] == category].copy()
    train_df = df[df["category"] != category].copy()


    test_texts = set(test_df["text_"])

    before_removal = len(train_df)

    train_df = train_df[
        ~train_df["text_"].isin(test_texts)
    ].copy()

    removed_rows = before_removal - len(train_df)

    print("Training Samples:", len(train_df))
    print("Testing Samples:", len(test_df))
    print("Removed Duplicate Texts:", removed_rows)

    X_train = train_df["text_"]
    y_train = train_df["label"]

    X_test = test_df["text_"]
    y_test = test_df["label"]



    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2)
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)



    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)



    all_y_true.extend(y_test.tolist())
    all_y_pred.extend(y_pred.tolist())

    accuracy = accuracy_score(y_test, y_pred)

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    print("\nAccuracy:", accuracy)
    print("Macro F1:", macro_f1)

    results.append({
        "Category": category,
        "Training Samples": len(train_df),
        "Testing Samples": len(test_df),
        "Removed Duplicates": removed_rows,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })




results_df = pd.DataFrame(results)

print("\n========== CATEGORY RESULTS ==========")

print(results_df.to_string(index=False))

print("\nAverage Category Accuracy:")
print(results_df["Accuracy"].mean())

print("\nAverage Category Macro F1:")
print(results_df["Macro F1"].mean())




print("\n========== OVERALL RESULTS ==========")

overall_accuracy = accuracy_score(
    all_y_true,
    all_y_pred
)

overall_macro_f1 = f1_score(
    all_y_true,
    all_y_pred,
    average="macro"
)

print("Overall Accuracy:", overall_accuracy)
print("Overall Macro F1:", overall_macro_f1)

print("\nOverall Classification Report:")

print(
    classification_report(
        all_y_true,
        all_y_pred
    )
)




results_df.to_csv(
    "loco_random_forest_results.csv",
    index=False
)

print("\nResults saved successfully!")
