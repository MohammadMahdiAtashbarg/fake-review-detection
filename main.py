
import pandas as pd


file_path = "fake reviews dataset.csv"


df = pd.read_csv(file_path)


print("Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())



print("\nLabel Distribution:")
print(df["label"].value_counts())


print("\nCategory Distribution:")
print(df["category"].value_counts())


print("\nRating Distribution:")
print(df["rating"].value_counts().sort_index())


print("\nDuplicate Reviews:")
print(df["text_"].duplicated().sum())


print("\nSample Reviews by Label:")
for label in df["label"].unique():
    print(f"\nLabel: {label}")
    print(df[df["label"] == label]["text_"].head(2).to_string(index=False))


    print("\nCategory vs Label:")
    print(pd.crosstab(df["category"], df["label"]))


    print("\nExact Duplicate Text Count:")
    print(df["text_"].duplicated().sum())


    print("\nDuplicate Text Samples:")
    duplicates = df[df["text_"].duplicated(keep=False)]
    print(duplicates[["label", "category", "text_"]].head(10).to_string(index=False))


    print("\nRandom Samples:")
    for label in df["label"].unique():
        print(f"\nLabel: {label}")
        print(df[df["label"] == label]["text_"].sample(5, random_state=42).to_string(index=False))


        label_counts = df.groupby("text_")["label"].nunique()

        conflicting_texts = label_counts[label_counts > 1]

        print("\nTexts appearing in both labels:")
        print(len(conflicting_texts))

        if len(conflicting_texts) > 0:
            print("\nExamples:")
            print(
                df[df["text_"].isin(conflicting_texts.index)]
                [["label", "category", "text_"]]
                .head(10)
                .to_string(index=False)
            )


