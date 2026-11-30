def main():
    in_domain_results = {
        "Trained on dixon inphase": {
            "Baseline": {
                "vertebra":0.91,
                "disc":0.89,
                "canal":0.93,
            },
            "Ours": {
                "vertebra":0.90,
                "disc":0.88,
                "canal":0.92,
            }
        },
        "Trained on CT": {
            "Baseline": {
                "vertebra":0.95,
                "disc":0.90,
                "canal":0.88,
            },
            "Ours": {
                "vertebra":0.94,
                "disc":0.89,
                "canal":0.88,
            }
        }
    }
    out_of_domain_results = {
        "Trained on dixon inphase": {
            "Baseline": {
                "vertebra":0.64,
                "disc":0.56,
                "canal":0.55,
            },
            "Ours": {
                "vertebra":0.86,
                "disc":0.79,
                "canal":0.86,
            }
        },
        "Trained on CT": {
            "Baseline": {
                "vertebra":0.18,
                "disc":0.12,
                "canal":0.15,
            },
            "Ours": {
                "vertebra":0.73,
                "disc":0.70,
                "canal":0.84,
            }
        }
    }
    plot_results(in_domain_results, out_of_domain_results)


def plot_results(in_domain, out_of_domain):
    import matplotlib.pyplot as plt
    import numpy as np

    classes = ["vertebra", "disc", "canal"]
    methods = ["Baseline", "Ours"]
    trainings = ["Trained on dixon inphase", "Trained on CT"]
    domains = [("In-domain", in_domain), ("Out-of-domain", out_of_domain)]

    colors = {"Baseline": "#9ca3af", "Ours": "#2563eb"}
    bar_w = 0.38
    x = np.arange(len(classes))

    fig, axes = plt.subplots(
        2, 2, figsize=(11, 7), sharey=True, constrained_layout=True
    )

    for row, (domain_name, data) in enumerate(domains):
        for col, training in enumerate(trainings):
            ax = axes[row, col]
            for i, method in enumerate(methods):
                vals = [data[training][method][c] for c in classes]
                offset = (i - 0.5) * bar_w
                bars = ax.bar(
                    x + offset,
                    vals,
                    bar_w,
                    label=method if (row == 0 and col == 0) else None,
                    color=colors[method],
                    edgecolor="white",
                    linewidth=1.5,
                )
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + 0.01,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )

            ax.set_xticks(x)
            ax.set_xticklabels(classes)
            ax.set_ylim(0, 1.05)
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if col == 0:
                ax.set_ylabel(f"{domain_name}\nDice score", fontsize=11)
            if row == 0:
                ax.set_title(training, fontsize=11)

    fig.legend(
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.06),
        frameon=False,
        fontsize=11,
    )
    fig.suptitle("Baseline vs Ours — segmentation performance", fontsize=13)
    plt.savefig("bar_plot.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()