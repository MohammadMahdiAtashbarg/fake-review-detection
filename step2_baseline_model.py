
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)



df = pd.read_csv("fake reviews dataset.csv")

X = df["text_"]
y = df["label"]

print("Dataset Shape:", df.shape)



splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups=df["text_"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))



train_texts = set(X_train)
test_texts = set(X_test)

common_texts = train_texts.intersection(test_texts)

print("\nDuplicate texts across train and test:")
print(len(common_texts))




vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)




model = LogisticRegression(
    max_iter=1000
)

model.fit(X_train_tfidf, y_train)




y_pred = model.predict(X_test_tfidf)



accuracy = accuracy_score(y_test, y_pred)

macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\n========== RESULTS ==========")

print("\nAccuracy:")
print(accuracy)

print("\nMacro F1:")
print(macro_f1)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))




print("\nTraining Label Distribution:")
print(y_train.value_counts())

print("\nTesting Label Distribution:")
print(y_test.value_counts())
