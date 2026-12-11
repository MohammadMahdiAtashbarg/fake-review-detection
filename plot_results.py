from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "charts"
OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_FILES = {
    "Logistic Regression\n(Word TF-IDF)": "leave_one_category_out_results.csv",
    "Linear SVM\n(Word TF-IDF)": "loco_linear_svm_results.csv",
    "Random Forest\n(Word TF-IDF)": "loco_random_forest_results.csv",
    "Proposed: Linear SVM\n(Word + Character TF-IDF)": "loco_word_char_svm_results.csv",
}


def load_results(file_name):
    """Load one LOCO result file and check its required columns."""
    path = BASE_DIR / file_name

    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {file_name}\n"
            "Run the corresponding experiment script first and make sure "
            "its CSV output is in the same folder as plot_results.py."
        )

    data = pd.read_csv(path)

    required_columns = {"Category", "Macro F1"}
    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"{file_name} is missing required columns: {sorted(missing)}"
        )

    return data



results = {
    model_name: load_results(file_name)
    for model_name, file_name in RESULT_FILES.items()
}


model_names = list(results.keys())
mean_f1_scores = [
    results[name]["Macro F1"].mean()
    for name in model_names
]

summary = pd.DataFrame({
    "Model": [
        "Logistic Regression (Word TF-IDF)",
        "Linear SVM (Word TF-IDF)",
        "Random Forest (Word TF-IDF)",
        "Proposed Linear SVM (Word + Character TF-IDF)",
    ],
    "Mean Category Macro F1": mean_f1_scores,
})

summary.to_csv(
    OUTPUT_DIR / "model_comparison_mean_category_macro_f1.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(range(len(model_names)), mean_f1_scores)

ax.set_title("Model Comparison Based on Mean Category Macro F1")
ax.set_ylabel("Mean Category Macro F1")
ax.set_xlabel("Classification Model")
ax.set_xticks(range(len(model_names)))
ax.set_xticklabels(model_names, rotation=0, ha="center")
ax.set_ylim(0, 1)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

for bar, score in zip(bars, mean_f1_scores):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.008,
        f"{score:.4f}",
        ha="center",
        va="bottom",
        fontsize=9
    )

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "figure_1_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


hybrid = results[
    "Proposed: Linear SVM\n(Word + Character TF-IDF)"
].sort_values("Macro F1", ascending=True)

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(
    hybrid["Category"],
    hybrid["Macro F1"]
)

ax.set_title("Proposed Model Performance Across Product Categories")
ax.set_xlabel("Macro F1")
ax.set_ylabel("Product Category")


ax.set_xlim(0, 1.08)

ax.grid(axis="x", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)


for bar, score in zip(bars, hybrid["Macro F1"]):
    ax.text(
        score + 0.006,
        bar.get_y() + bar.get_height() / 2,
        f"{score:.4f}",
        va="center",
        ha="left",
        fontsize=9,
        clip_on=False
    )

ax.margins(y=0.05)
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "figure_2_proposed_model_by_category.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


word_svm = results["Linear SVM\n(Word TF-IDF)"][["Category", "Macro F1"]].copy()
hybrid_svm = results[
    "Proposed: Linear SVM\n(Word + Character TF-IDF)"
][["Category", "Macro F1"]].copy()

comparison = word_svm.merge(
    hybrid_svm,
    on="Category",
    how="inner",
    suffixes=("_Word", "_Hybrid")
)

if len(comparison) != len(word_svm) or len(comparison) != len(hybrid_svm):
    raise ValueError(
        "The category names in the Word-only and Hybrid result files do not match."
    )

comparison = comparison.sort_values("Category")

x = np.arange(len(comparison))
width = 0.38

fig, ax = plt.subplots(figsize=(13, 7))
bars_word = ax.bar(
    x - width / 2,
    comparison["Macro F1_Word"],
    width,
    label="Word TF-IDF"
)
bars_hybrid = ax.bar(
    x + width / 2,
    comparison["Macro F1_Hybrid"],
    width,
    label="Word + Character TF-IDF"
)

ax.set_title("Category-Level Comparison: Word-only vs. Hybrid Features")
ax.set_ylabel("Macro F1")
ax.set_xlabel("Product Category")
ax.set_xticks(x)
ax.set_xticklabels(comparison["Category"], rotation=45, ha="right")
ax.set_ylim(0, 1)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

fig.tight_layout()
fig.savefig(
    OUTPUT_DIR / "figure_3_word_vs_hybrid_by_category.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)

print("\nAll charts were created successfully.")
print(f"Output folder: {OUTPUT_DIR}")
print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.iterdir()):
    print("-", path.name)

print("\nMean category Macro F1:")
print(summary.to_string(index=False))
