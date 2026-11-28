"""Génération des figures d'entraînement et d'évaluation pour le rapport LaTeX."""

from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "rapport" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

BLUE = "#0B3D6B"
CYAN = "#0E7490"
ORANGE = "#D97706"
RED = "#DC2626"
GREEN = "#059669"
SLATE = "#475569"


def load_json(rel_path: str) -> dict:
    return json.loads((MODELS_DIR / rel_path).read_text(encoding="utf-8"))


def plot_training_curves(json_rel: str, title: str, out_name: str) -> None:
    data = load_json(json_rel)
    hist = data["history"]
    epochs = [h["epoch"] for h in hist]
    tr_loss = [h["train_loss"] for h in hist]
    va_loss = [h["val_loss"] for h in hist]
    tr_acc = [h["train_acc"] * 100.0 for h in hist]
    va_acc = [h["val_acc"] * 100.0 for h in hist]

    best_idx = int(np.argmin(va_loss))
    best_ep = epochs[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Loss
    ax = axes[0]
    ax.plot(epochs, tr_loss, marker="o", color=BLUE, linewidth=2, label="Perte entraînement")
    ax.plot(epochs, va_loss, marker="s", color=ORANGE, linewidth=2, label="Perte validation")
    ax.axvline(best_ep, color=GREEN, linestyle="--", linewidth=1.4, label=f"Meilleur epoch ({best_ep})")
    ax.scatter([best_ep], [va_loss[best_idx]], color=GREEN, s=75, zorder=5)
    ax.set_title("Évolution de la perte (BCE)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Perte")
    ax.set_xticks(epochs)
    ax.legend(loc="best", frameon=True)

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, tr_acc, marker="o", color=BLUE, linewidth=2, label="Exactitude entraînement")
    ax.plot(epochs, va_acc, marker="s", color=CYAN, linewidth=2, label="Exactitude validation")
    ax.axvline(best_ep, color=GREEN, linestyle="--", linewidth=1.4, label=f"Epoch retenu ({best_ep} : {va_acc[best_idx]:.2f} %)")
    ax.scatter([best_ep], [va_acc[best_idx]], color=GREEN, s=75, zorder=5)
    ax.set_title("Évolution de l'exactitude")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Exactitude (%)")
    ax.set_xticks(epochs)
    y_min = max(0, min(min(tr_acc), min(va_acc)) - 5)
    ax.set_ylim(y_min, 101.5)
    ax.legend(loc="best", frameon=True)

    dur_min = data["training_duration_sec"] / 60.0
    fig.suptitle(f"{title} (durée : {dur_min:.1f} min, GPU)", fontsize=12, fontweight="bold", color=BLUE, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / out_name, bbox_inches="tight")
    plt.close(fig)


def draw_cm(ax, cm_dict: dict, title: str, subtitle: str) -> None:
    mat = np.array([
        [cm_dict["tn"], cm_dict["fp"]],
        [cm_dict["fn"], cm_dict["tp"]],
    ])
    total = mat.sum()
    ax.imshow(mat, cmap="Blues", aspect="equal")
    ax.grid(False)
    labels = ["Réel", "Faux"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(f"{title}\n{subtitle}", fontsize=10)

    vmax = mat.max() if mat.max() > 0 else 1
    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            pct = 100.0 * val / total if total else 0.0
            color = "white" if val > 0.55 * vmax else "#0F172A"
            ax.text(j, i, f"{val}\n({pct:.1f} %)", ha="center", va="center", color=color, fontsize=9.5, fontweight="bold")


def plot_confusion_matrices() -> None:
    img_eff = load_json("image/evaluation_metrics.json")
    img_res = load_json("image_resnet50/evaluation_metrics.json")
    vid_eff = load_json("video/evaluation_metrics.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))
    draw_cm(axes[0], img_eff["confusion_matrix"], "Image — EfficientNet-B0", f"n = {img_eff['test_samples']} | Acc. {img_eff['accuracy']*100:.2f} %")
    draw_cm(axes[1], img_res["confusion_matrix"], "Image — ResNet-50", f"n = {img_res['test_samples']} | Acc. {img_res['accuracy']*100:.2f} %")
    draw_cm(axes[2], vid_eff["confusion_matrix"], "Vidéo — EfficientNet-B0", f"n = {vid_eff['test_samples']} images | Acc. {vid_eff['accuracy']*100:.2f} %")
    fig.suptitle("Matrices de confusion sur les jeux de test — Modalités visuelles", fontsize=12, fontweight="bold", color=BLUE, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cm_visuel.png", bbox_inches="tight")
    plt.close(fig)

    aud_val = load_json("audio/eval_val_check.json")
    aud_test = load_json("audio/evaluation_metrics.json")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0))
    draw_cm(axes[0], aud_val["confusion_matrix"], "Audio (SpecCNN-2D) — Validation", f"n = {aud_val['test_samples']} | Acc. {aud_val['accuracy']*100:.2f} %")
    draw_cm(axes[1], aud_test["confusion_matrix"], "Audio (SpecCNN-2D) — Test", f"n = {aud_test['test_samples']} | Acc. {aud_test['accuracy']*100:.2f} %")
    fig.suptitle("Matrices de confusion Audio : effondrement entre validation et test", fontsize=12, fontweight="bold", color=BLUE, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cm_audio.png", bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves() -> None:
    # 1. Image ROC
    img_eff = load_json("image/evaluation_metrics.json")
    img_res = load_json("image_resnet50/evaluation_metrics.json")

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    fpr1 = [p["fpr"] for p in img_eff["roc_curve"]]
    tpr1 = [p["tpr"] for p in img_eff["roc_curve"]]
    fpr2 = [p["fpr"] for p in img_res["roc_curve"]]
    tpr2 = [p["tpr"] for p in img_res["roc_curve"]]

    ax.plot(fpr1, tpr1, color=CYAN, linewidth=2, label=f"EfficientNet-B0 (AUC = {img_eff['roc_auc']:.4f})")
    ax.plot(fpr2, tpr2, color=BLUE, linewidth=2, label=f"ResNet-50 (AUC = {img_res['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1.2, label="Aléatoire (AUC = 0,5000)")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title("Courbes ROC — Détection d'images faciales (n = 8 000)")
    ax.legend(loc="lower right", frameon=True)

    axins = inset_axes(ax, width="42%", height="42%", loc="center right")
    axins.plot(fpr1, tpr1, color=CYAN, linewidth=1.8)
    axins.plot(fpr2, tpr2, color=BLUE, linewidth=1.8)
    axins.set_xlim(0.0, 0.06)
    axins.set_ylim(0.94, 1.002)
    axins.set_title("Zoom coin supérieur gauche", fontsize=8)
    axins.tick_params(labelsize=7.5)

    fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.12)
    fig.savefig(FIG_DIR / "fig_roc_image.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Video ROC
    vid = load_json("video/evaluation_metrics.json")
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    fpr = [p["fpr"] for p in vid["roc_curve"]]
    tpr = [p["tpr"] for p in vid["roc_curve"]]
    ax.plot(fpr, tpr, color=BLUE, linewidth=2.2, label=f"EfficientNet-B0 (AUC = {vid['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1.2, label="Aléatoire (AUC = 0,5000)")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title("Courbe ROC — Détection vidéo par image (n = 1 678)")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_roc_video.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Audio ROC
    aud = load_json("audio/evaluation_metrics.json")
    aud_c = load_json("audio_C/evaluation_metrics.json")
    aud_d = load_json("audio_D/evaluation_metrics.json")
    aud_v = load_json("audio/eval_val_check.json")

    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.plot([p["fpr"] for p in aud_v["roc_curve"]], [p["tpr"] for p in aud_v["roc_curve"]],
            color=GREEN, linestyle="-.", linewidth=1.8, label=f"SpecCNN-2D Validation (AUC = {aud_v['roc_auc']:.4f})")
    ax.plot([p["fpr"] for p in aud["roc_curve"]], [p["tpr"] for p in aud["roc_curve"]],
            color=BLUE, linewidth=2.2, label=f"SpecCNN-2D Test complet (AUC = {aud['roc_auc']:.4f})")
    ax.plot([p["fpr"] for p in aud_d["roc_curve"]], [p["tpr"] for p in aud_d["roc_curve"]],
            color=ORANGE, linewidth=1.8, label=f"AudioResNet-1D Test sans MP3 (AUC = {aud_d['roc_auc']:.4f})")
    ax.plot([p["fpr"] for p in aud_c["roc_curve"]], [p["tpr"] for p in aud_c["roc_curve"]],
            color=RED, linewidth=1.8, label=f"SpecCNN-2D Test sans MP3 (AUC = {aud_c['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=1.2, label="Aléatoire (AUC = 0,5000)")
    ax.set_xlabel("Taux de faux positifs (FPR)")
    ax.set_ylabel("Taux de vrais positifs (TPR)")
    ax.set_title("Courbes ROC — Détection audio (validation vs jeux de test)")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_roc_audio.png", bbox_inches="tight")
    plt.close(fig)


def plot_audio_val_vs_test() -> None:
    aud_v = load_json("audio/eval_val_check.json")
    aud_t = load_json("audio/evaluation_metrics.json")

    labels = ["Exactitude", "Précision", "Rappel", "Score F1", "ROC-AUC"]
    val_vals = [
        aud_v["accuracy"] * 100.0,
        aud_v["precision"] * 100.0,
        aud_v["recall"] * 100.0,
        aud_v["f1_score"] * 100.0,
        aud_v["roc_auc"] * 100.0,
    ]
    test_vals = [
        aud_t["accuracy"] * 100.0,
        aud_t["precision"] * 100.0,
        aud_t["recall"] * 100.0,
        aud_t["f1_score"] * 100.0,
        aud_t["roc_auc"] * 100.0,
    ]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    b1 = ax.bar(x - w / 2, val_vals, width=w, color=GREEN, label="Validation (n = 2 000)")
    b2 = ax.bar(x + w / 2, test_vals, width=w, color=RED, label="Test (n = 1 088)")

    ax.axhline(50.0, color=SLATE, linestyle="--", linewidth=1.1, label="Niveau aléatoire (50 %)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)")
    ax.set_title("Audio (SpecCNN-2D) : comparaison Validation contre Test (même script d'évaluation)", pad=32)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=True)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f} %",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_audio_val_vs_test.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    plot_training_curves("image/training_metrics.json", "Image — EfficientNet-B0", "fig_train_image_effnet.png")
    plot_training_curves("image_resnet50/training_metrics.json", "Image — ResNet-50", "fig_train_image_resnet50.png")
    plot_training_curves("video/training_metrics.json", "Vidéo — EfficientNet-B0", "fig_train_video.png")
    plot_training_curves("audio/training_metrics.json", "Audio — SpecCNN-2D", "fig_train_audio.png")
    plot_confusion_matrices()
    plot_roc_curves()
    plot_audio_val_vs_test()
    print("Figures générées avec succès dans", FIG_DIR)


if __name__ == "__main__":
    main()
