import pandas as pd
import matplotlib.pyplot as plt

data = {
    "seed": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    "avg_neuron_entropy": [0.173, 0.173, 0.173, 0.077, 0.173, 0.173, 0, 0.555, 0.077, 0.173,
                           0.077, 0.173, 0.555, 0.137, 0.077, 0.297, 0.256, 0.077, 0.173, 0.256],
    "avg_pattern_entropy": [0, 0, 0, 0, 0, 0, 0, 0.001, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

df = pd.DataFrame(data)

mean_neuron_entropy = df["avg_neuron_entropy"].mean()

plt.figure(figsize=(10, 6), constrained_layout=True)
plt.plot(df["seed"], df["avg_pattern_entropy"], label="Avg. Pattern Entropy", marker="o")
plt.plot(df["seed"], df["avg_neuron_entropy"], label="Avg. Neuron Entropy", marker="s")

plt.axhline(y=mean_neuron_entropy, color="red", linestyle="--", linewidth=1.5, label=f"Mean of Avg. Neuron Entropy ({mean_neuron_entropy:.3f})")

plt.xlabel("Random Seed")
plt.ylabel("Entropy")
plt.title("Avg. Pattern Entropy vs Avg. Neuron Entropy")
plt.legend()
plt.grid(True)

plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=2,   # number of columns for compact layout
    frameon=False
)
plt.xticks(range(1, 21))

# Detailed grid (both major and minor)
plt.grid(which="both", linestyle="--", linewidth=0.6, alpha=0.7)

plt.show()
