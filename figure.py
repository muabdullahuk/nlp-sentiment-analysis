"""Render the published aggregates with Matplotlib 3.10.8."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
results = json.loads((root / "results.json").read_text())
plt.rcParams.update({
    "svg.fonttype": "none", "svg.hashsalt": "reference",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": "#b5c4ce",
    "axes.labelcolor": "#233950", "text.color": "#162d45",
    "xtick.color": "#364f63", "ytick.color": "#364f63",
    "font.size": 11, "axes.titleweight": "bold",
})
teal, blue, grey = "#00766d", "#3357ac", "#617585"

fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
for ax, key, title in zip(axes, ("count", "tfidf"), ("Term counts", "TF-IDF")):
    matrix = results[key]["matrix"]
    ax.imshow(matrix, vmin=0, vmax=30, cmap="Blues")
    for row in range(2):
        for col in range(2):
            n = matrix[row][col]
            ax.text(col, row, str(n), ha="center", va="center", fontsize=20,
                    color="white" if n >= 17 else "#132d45")
    ax.set_xticks([0, 1], ["Negative", "Positive"])
    ax.set_yticks([0, 1], ["Negative", "Positive"])
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")

fig.suptitle("Out-of-fold predictions for 60 reviews", fontsize=16, fontweight="bold")
fig.tight_layout(pad=1.5)
fig.savefig(root / "figure.svg", metadata={"Date": None})
