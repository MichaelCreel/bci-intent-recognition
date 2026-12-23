################################################################################
# Evaluate the performance of all models using full LOSO
################################################################################

import os
import sys
import shutil
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import mne
import json
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score as ras

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from models.csp_lda import CSP_LDA_Model
from models.eegnet import EEGNet_Model
from models.biot import BIOT_Model
from models.axon import AXON_Model

figures = []
subject_cache = {}
DATASET = BNCI2014_001()
PARADIGM = MotorImagery(
    n_classes = 2,
    events = ["left_hand", "right_hand"],
    fmin = 8,
    fmax = 30,
)
MONTAGE = mne.channels.make_standard_montage("standard_1020")

def build_epochs_for_subject(subject_id):
    cache_idx = subject_id - 1
    if cache_idx in subject_cache:
        return subject_cache[cache_idx]

    X, y, meta = PARADIGM.get_data(DATASET, subjects = [subject_id])
    classes, y_int = np.unique(y, return_inverse=True)
    n_channels = X.shape[1]

    channel_names = MONTAGE.ch_names[:n_channels]
    info = mne.create_info(ch_names=channel_names, sfreq=250, ch_types="eeg")
    info.set_montage(MONTAGE)

    epochs = mne.EpochsArray(X, info, verbose=False)
    print(f"Subject {subject_id} distribution:")
    left_count = np.sum(y_int == 0)
    right_count = np.sum(y_int == 1)
    print(f"    - Left Hand (0): {left_count}")
    print(f"    - Right Hand (1): {right_count}")

    # Add subject to cache
    subject_cache[cache_idx] = (epochs, y_int)

    return epochs, y_int

def collect_probs_and_labels(model, epochs_test, y_test):
    probs, labels = [], []
    unscaled_probs = []
    all_data = epochs_test.get_data()
    for i in range(len(epochs_test)):
        print(f"\r    - Epoch {i}/{len(epochs_test)}", end="")
        epoch_data = all_data[i]
        prob_right, unscaled_prob_right = model.predict_proba(epoch_data, return_unscaled=True)
        probs.append(prob_right)
        unscaled_probs.append(unscaled_prob_right)
        labels.append(y_test[i])
    return np.array(probs), np.array(labels), np.array(unscaled_probs)

# Compute ECE with equal-count bins
def compute_ece(probs, labels, n_bins = 10):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
    preds = (probs >= 0.5).astype(int)
    accuracies = (preds == labels).astype(float)

    # equal-count bins
    sorted_indices = np.argsort(confidences)
    ece = 0.0
    n_samples = len(labels)

    for i in range(n_bins):
        start_idx = i * n_samples // n_bins
        end_idx = (i + 1) * n_samples // n_bins
        idx = sorted_indices[start_idx:end_idx]

        if len(idx) == 0:
            continue

        bin_conf = np.mean(confidences[idx])
        bin_acc = np.mean(accuracies[idx])

        ece += (len(idx) / n_samples) * np.abs(bin_acc - bin_conf)

    return float(ece)

# Compute ECE with fixed-size bins
def compute_ece_fixed(probs, labels, n_bins = 10):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
    preds = (probs >= 0.5).astype(int)
    accuracies = (preds == labels).astype(float)

    # 0.5 = uncertain, 1.0 = confident
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    n_samples = len(labels)

    for i in range(n_bins):
        start, end = bins[i], bins[i + 1]
        if i == n_bins - 1:
            idx = np.where((confidences >= start) & (confidences <= end))[0]
        else:
            idx = np.where((confidences >= start) & (confidences < end))[0]

        if len(idx) == 0:
            continue

        bin_conf = np.mean(confidences[idx])
        bin_acc = np.mean(accuracies[idx])

        ece += (len(idx) / n_samples) * np.abs(bin_acc - bin_conf)

    return float(ece)

# Compute MCE with equal-count bins
def compute_mce(probs, labels, n_bins = 10):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
    preds = (probs >= 0.5).astype(int)
    accuracies = (preds == labels).astype(float)

    sorted_indices = np.argsort(confidences)
    errors = []
    n_samples = len(labels)

    for i in range(n_bins):
        start_idx = i * n_samples // n_bins
        end_idx = (i + 1) * n_samples // n_bins
        idx = sorted_indices[start_idx:end_idx]

        if len(idx) == 0:
            continue

        bin_conf = np.mean(confidences[idx])
        bin_acc = np.mean(accuracies[idx])

        errors.append(np.abs(bin_acc - bin_conf))

    return float(np.max(errors)) if len(errors) > 0 else 0.0    

# Compute MCE with fixed-size bins
def compute_mce_fixed(probs, labels, n_bins = 10):
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    confidences = np.where(probs >= 0.5, probs, 1.0 - probs)
    preds = (probs >= 0.5).astype(int)
    accuracies = (preds == labels).astype(float)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    errors = []

    for i in range(n_bins):
        start, end = bins[i], bins[i + 1]
        if i == n_bins - 1:
            idx = np.where((confidences >= start) & (confidences <= end))[0]
        else:
            idx = np.where((confidences >= start) & (confidences < end))[0]

        if len(idx) == 0:
            continue

        bin_conf = np.mean(confidences[idx])
        bin_acc = np.mean(accuracies[idx])

        errors.append(np.abs(bin_acc - bin_conf))

    return float(np.max(errors)) if len(errors) > 0 else 0.0

def compute_split_conformal(probs, labels, calib_probs, calib_labels, alpha = 0.1, random_state = 50):
    np.random.seed(random_state)

    test_probs = np.asarray(probs)
    test_labels = np.asarray(labels)
    calib_probs = np.asarray(calib_probs)
    calib_labels = np.asarray(calib_labels)

    n = len(calib_probs)
    if n == 0 or len(test_labels) == 0:
        return np.nan, np.nan, np.nan

    calib_true_probs = np.where(calib_labels == 1, calib_probs, 1 - calib_probs)
    calib_scores = 1 - calib_true_probs

    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    q_hat = np.quantile(calib_scores, q_level, method = "higher")

    in_set_0 = test_probs <= q_hat
    in_set_1 = (1.0 - test_probs) <= q_hat

    covered = np.where(test_labels == 1, in_set_1, in_set_0)
    empirical_coverage = float(np.mean(covered))
    avg_set_size = float(np.mean(in_set_0.astype(int) + in_set_1.astype(int)))

    mask = in_set_0 ^ in_set_1
    singleton_accuracy = float(np.mean(covered[mask])) if np.any(mask) else np.nan
    singleton_rate = float(np.sum(mask) / len(mask)) if len(mask) > 0 else np.nan
    
    return empirical_coverage, avg_set_size, singleton_accuracy, singleton_rate

def plot_risk_coverage(pooled_results, eval_dir, title="Risk-Coverage Curve", colors=None):
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 8,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black"
    }):
        plt.figure(figsize=(6, 5))

        for idx, (name, data) in enumerate(pooled_results.items()):
            probs = np.array(data["probs"])
            labels = np.array(data["labels"])

            confidences = np.maximum(probs, 1 - probs)
            preds = (probs > 0.5).astype(int)
            errors = (preds != labels).astype(int)

            sort_idx = np.argsort(confidences)[::-1]
            errors_sorted = errors[sort_idx]

            coverages = []
            risks = []
            n_samples = len(labels)

            for i in range(1, n_samples + 1):
                coverages.append(i / n_samples)
                risks.append(np.mean(errors_sorted[:i]))
            color = colors[idx % len(colors)] if colors is not None else "gray"
            plt.plot(coverages, risks, label = name, linewidth = 2, color=color)
        plt.xlabel("Coverage (Fraction of Accepted Predictions)")
        plt.ylabel("Risk (Error Rate)")
        plt.title(title)
        plt.legend()
        plt.grid(True, linestyle="--", alpha = 0.7)
        title_safe = title.replace(" ", "_")
        file_name = f"{title_safe}.png"
        plt.savefig(os.path.join(eval_dir, file_name))
        figures.append(file_name)
        plt.close()

def symmetric_accuracy_diagram(probs, labels, eval_dir, n_bins = 10, title = "Symmetric Accuracy", color = "gray"):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    preds = (probs > 0.5).astype(int)
    bin_probs, bin_accs, bin_counts = [], [], []

    for i in range(n_bins):
        start, end = bins[i], bins[i + 1]
        idx = np.where((probs >= start) & (probs < end))[0]
        if len(idx) == 0: continue
        bin_probs.append(np.mean(probs[idx]))
        bin_accs.append(np.mean(labels[idx] == preds[idx]))
        bin_counts.append(len(idx))

    plt.figure(figsize=(7, 5))
    perfect_x = np.linspace(0.0, 1.0, 100)
    perfect_y = np.maximum(perfect_x, 1 - perfect_x)
    plt.plot(perfect_x, perfect_y, color = "gray", label = "Perfect Calibration")

    plt.plot(bin_probs, bin_accs, marker = "o", label = "Model", color = color)

    for x, y, n in zip(bin_probs, bin_accs, bin_counts):
        plt.text(x, y + 0.02, f"{n}", fontsize = 11, ha = "center", va = "bottom", color = "black", path_effects = [pe.withStroke(linewidth = 2.5, foreground = "white")])

    plt.xticks(
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0],
        labels = ["1.0", "0.75", "0.5", "0.75", "1.0"]
    )

    plt.xlabel(r"$\leftarrow$ Left Hand | Right Hand $\rightarrow$" + "\nPredicted Probability Per Hand")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    title_safe = title.replace(" ", "_")
    file_name = f"{title_safe}.png"
    plt.savefig(os.path.join(eval_dir, file_name), bbox_inches="tight")
    figures.append(file_name)
    plt.close()

def confidence_calibration_diagram(probs, labels, eval_dir, n_bins = 10, title = "Confidence Calibration", color = "gray"):
    confidences = np.maximum(probs, 1 - probs)
    preds = (probs > 0.5).astype(int)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    bin_confs, bin_accs, bin_counts = [], [], []

    for i in range(n_bins):
        start, end = bins[i], bins[i + 1]
        idx = np.where((confidences >= start) & (confidences < end))[0]
        if len(idx) == 0: continue
        bin_confs.append(np.mean(confidences[idx]))
        bin_accs.append(np.mean(labels[idx] == preds[idx]))
        bin_counts.append(len(idx))
    
    plt.figure(figsize=(7, 5))
    plt.plot([0.5, 1.0], [0.5, 1.0], color = "gray", label = "Perfect Calibration")

    plt.plot(bin_confs, bin_accs, marker = "o", label = "Model", color = color)

    for x, y, n in zip(bin_confs, bin_accs, bin_counts):
        plt.text(x, y + 0.04, f"{n}", fontsize = 11, ha = "center", va = "bottom", color = "black", path_effects = [pe.withStroke(linewidth = 2.5, foreground = "white")])

    plt.xticks(
        ticks = [0.5, 0.75, 1.0],
    )

    plt.xlabel("Confidence Max")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    title_safe = title.replace(" ", "_")
    file_name = f"{title_safe}.png"
    plt.savefig(os.path.join(eval_dir, file_name), bbox_inches="tight")
    figures.append(file_name)
    plt.close()

# Plots each models' confidence calibration diagrams on one figure using equal-count binning
def combined_confidence_calibration_diagram(probs_list, labels_list, models_list, colors_list, eval_dir, n_bins = 10, title = "Combined Confidence Calibration", bin_q_list = None):
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 8,
        "text.color": "black",
        "axes.labelcolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.edgecolor": "black"
    }):
        plt.figure(figsize=(6, 5))
        plt.plot([0.5, 1.0], [0.5, 1.0], color = "gray", label = "Perfect Calibration")

        for probs, labels, model, color in zip(probs_list, labels_list, models_list, colors_list):
            confidences = np.maximum(probs, 1 - probs)
            preds = (probs > 0.5).astype(int)

            # Create equal-count bins
            sorted_indices = np.argsort(confidences)
            bin_size = len(sorted_indices) // n_bins
            bin_confs = []
            bin_accs = []
            bin_counts = []

            for i in range(n_bins):
                start = i * bin_size
                end = start + bin_size if i < n_bins - 1 else len(sorted_indices)
                idx = sorted_indices[start:end]
                bin_confs.append(np.mean(confidences[idx]))
                bin_accs.append(np.mean(labels[idx] == preds[idx]))
                bin_counts.append(len(idx))

            if bin_q_list is not None:
                bin_q_list.append(bin_counts)

            plt.plot(bin_confs, bin_accs, marker = "o", label = model, color = color, lw = 2)

        plt.xlabel("Confidence Max")
        plt.ylabel("Accuracy")
        plt.title(title)
        plt.legend()
        plt.grid(True)

        title_safe = title.replace(" ", "_")
        file_name = f"{title_safe}.png"
        plt.savefig(os.path.join(eval_dir, file_name), bbox_inches="tight")
        figures.append(file_name)
        plt.close()

# Plots each models' confidence calibration diagrams on one figure using a set bin size
def combined_confidence_calibration_diagram_fixed(probs_list, labels_list, models_list, colors_list, eval_dir, n_bins = 10, title = "Fixed Confidence Calibration"):
    plt.figure(figsize=(7, 5))
    plt.plot([0.5, 1.0], [0.5, 1.0], color = "gray", label = "Perfect Calibration")

    for probs, labels, model, color in zip(probs_list, labels_list, models_list, colors_list):
        confidences = np.maximum(probs, 1 - probs)
        preds = (probs > 0.5).astype(int)

        # Create equal-width bins
        bin_edges = np.linspace(0.5, 1.0, n_bins + 1)
        bin_confs = []
        bin_accs = []
        bin_counts = []

        for i in range(n_bins):
            in_bin = (confidences >= bin_edges[i]) & (confidences < bin_edges[i+1])
            if i == n_bins - 1:
                in_bin = (confidences >= bin_edges[i]) & (confidences <= bin_edges[i+1])
            idx = np.where(in_bin)[0]
            bin_confs.append(np.mean(confidences[idx]))
            bin_accs.append(np.mean(labels[idx] == preds[idx]))
            bin_counts.append(len(idx))

        plt.plot(bin_confs, bin_accs, marker = "o", label = model, color = color, lw = 2)

    plt.xlabel("Confidence Max")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    title_safe = title.replace(" ", "_")
    file_name = f"{title_safe}.png"
    plt.savefig(os.path.join(eval_dir, file_name), bbox_inches="tight")
    figures.append(file_name)
    plt.close()

def confidence_histograms(probs, labels, eval_dir, title_prefix = "Model", color = "gray"):
    preds = (probs > 0.5).astype(int)
    wrong = probs[labels != preds]
    title_prefix_safe = title_prefix.replace(" ", "_")

    plt.figure(figsize=(7, 5))
    plt.hist(probs, bins = 20, label = "All Predictions", color = color)
    plt.xticks(
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0],
        labels = ["1.0", "0.75", "0.5", "0.75", "1.0"]
    )

    plt.xlabel(r"$\leftarrow$ Left Hand | Right Hand $\rightarrow$" + "\nConfidence Per Hand")
    plt.ylabel("Count")
    plt.title(f"{title_prefix} Confidence")
    plt.grid(True)
    file_name_1 = f"{title_prefix_safe}_Confidence_Histogram.png"
    plt.savefig(os.path.join(eval_dir, file_name_1), bbox_inches="tight")
    figures.append(file_name_1)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.hist(wrong, bins = 20, color = color, label = "Wrong Predictions")
    plt.xticks(
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0],
        labels = ["1.0", "0.75", "0.5", "0.75", "1.0"]
    )

    plt.xlabel(r"$\leftarrow$ Left Hand | Right Hand $\rightarrow$" + "\nConfidence Per Hand")
    plt.ylabel("Count")
    plt.title(f"{title_prefix} Wrong Predictions")
    plt.grid(True)
    file_name_2 = f"{title_prefix_safe}_Wrong_Predictions_Confidence_Histogram.png"
    plt.savefig(os.path.join(eval_dir, file_name_2), bbox_inches="tight")
    figures.append(file_name_2)
    plt.close()

    wrong_mask = (labels != preds)
    wrong = probs[wrong_mask]

        # 20 bins
    bins = np.linspace(0.0, 1.0, 21)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    # Accuracy per bin
    bin_accs = []
    for i in range(len(bins) - 1):
        if i == len(bins) - 2:
            in_bin = (probs >= bins[i]) & (probs <= bins[i+1])
        else:
            in_bin = (probs >= bins[i]) & (probs < bins[i+1])

        count = np.sum(in_bin)
        if count > 0:
            acc = np.mean(labels[in_bin] == preds[in_bin])
            bin_accs.append(acc)
        else:
            bin_accs.append(np.nan)

    plt.figure(figsize=(7, 5))

    # Total Predictions
    plt.hist(
        probs,
        bins = bins,
        label = "Predictions",
        color = color,
        alpha = 0.5,
        edgecolor = "none",
        rwidth = 0.95
    )

    # Wrong Predictions
    plt.hist(
        wrong,
        bins = bins,
        edgecolor = "none",
        rwidth = 0.95,
        label = "Wrong Predictions",
        color = color,
    )

    plt.xticks(
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0],
        labels = ["1.0", "0.75", "0.5", "0.75", "1.0"]
    )

    plt.xlabel(r"$\leftarrow$ Left Hand | Right Hand $\rightarrow$" + "\nConfidence Per Hand")
    plt.ylabel("Count")
    plt.title(f"{title_prefix} Confidence & Error Distribution")
    plt.grid(True)
    plt.legend()

    file_name_1 = f"{title_prefix_safe}_Confidence_and_Error_Distribution.png"
    plt.savefig(os.path.join(eval_dir, file_name_1), bbox_inches="tight")
    figures.append(file_name_1)
    plt.close()

    # Plot Accuracy per Bin
    plt.figure(figsize=(7, 5))

    perfect_acc = np.abs(bin_centers - 0.5) + 0.5

    plt.step(
        bin_centers,
        perfect_acc,
        where = "mid",
        color = "gray",
        label = "Perfect Calibration",
        zorder = 1
    )

    plt.bar(
        bin_centers,
        bin_accs,
        width = (1.0 / len(bin_centers) * 0.95),
        color = color,
        edgecolor = "none",
        label = "Bin Accuracy",
        zorder = 2
    )

    plt.xticks(
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0],
        labels = ["1.0", "0.75", "0.5", "0.75", "1.0"]
    )
    plt.xlabel(r"$\leftarrow$ Left Hand | Right Hand $\rightarrow$" + "\nConfidence Per Hand")
    plt.ylabel("Accuracy")
    plt.title(f"{title_prefix} Accuracy per Bin")
    plt.grid(True)
    plt.legend()

    file_name_2 = f"{title_prefix_safe}_Accuracy_per_Bin.png"
    plt.savefig(os.path.join(eval_dir, file_name_2), bbox_inches="tight")
    figures.append(file_name_2)
    plt.close()

def metrics_table(eval_dir, headers, table_data, table_name = "Metrics Table"):
    for row in table_data:
        if row[0] == "BIOT (Pre-Trained, RS)":
            row[0] = "BIOT (PT)"

    num_rows = len(table_data)
    num_cols = len(headers)

    fig, ax = plt.subplots(figsize=(max(12, num_cols * 1.6), num_rows * 0.8 + 1.8))
    ax.axis("tight")
    ax.axis("off")

    table = ax.table(cellText = table_data, colLabels = headers, loc = "center", cellLoc = "center")

    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.8)

    for key, cell in table.get_celld().items():
        row, col = key
        if row == 0:
            cell.set_facecolor("#2C3E50")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif row % 2 == 1:
            cell.set_facecolor("#ECF0F1")

    plt.tight_layout()
    safe_name = table_name.replace(" ", "_")
    file_name = f"{safe_name}.png"
    plt.savefig(os.path.join(eval_dir, file_name), bbox_inches="tight")
    figures.append(file_name)
    plt.close()

def main():
    eval_dir = os.path.join(PROJECT_ROOT, "figs", "eval")
    os.makedirs(eval_dir, exist_ok=True)
    previous_dir = os.path.join(eval_dir, "previous")
    os.makedirs(previous_dir, exist_ok=True)
    moved_figures = 0
    data_save_folder = os.path.join(PROJECT_ROOT, "data", "full_loso")
    data_save_path = os.path.join(data_save_folder, "results.json")

    # Move figure files from figs/eval to figs/eval/previous
    for file in os.listdir(eval_dir):
        src = os.path.join(eval_dir, file)

        if src == previous_dir:
            continue

        dst = os.path.join(previous_dir, file)
        if os.path.exists(dst):
            # Remove files and directories
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            else:
                os.remove(dst)
        shutil.move(src, dst)
        moved_figures += 1

    if moved_figures > 0:
        print(f"Moved {moved_figures} files from figs/eval to figs/eval/previous.")
    
    subjects = list(range(1, 10))
    model_names = ["CSP + LDA", "EEGNet", "BIOT", "BIOT (RS)", "BIOT (Pre-Trained, RS)", "AXON"]
    model_colors = ["tab:purple", "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:brown"]
    
    # Store per-subject metrics for averaging later
    subject_metrics = {name: [] for name in model_names}
    
    # Store pooled outputs across all subjects for plot generation
    pooled_results = {name: {"probs": [], "labels": []} for name in model_names}

    # Find objects for json file
    def find_json_objects(obj):
        if isinstance(obj, dict):
            return {k: find_json_objects(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [find_json_objects(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return find_json_objects(obj.tolist())
        elif isinstance(obj, (np.floating, float)):
            val = float(obj)
            return None if np.isnan(val) else val
        elif isinstance(obj, (np.integer, int)):
            val = int(obj)
            return val
        return obj

    # Threshold for accepted predictions (confidence greater than threshold)
    threshold = 0.75

    # Run full evaluation if not recreating graphs
    if "--recreate-graphs" not in sys.argv:
        # Move result files from data/full_loso to data/full_loso/previous
        os.makedirs(os.path.join(data_save_folder, "previous"), exist_ok=True)
        moved_results = 0
        for file in os.listdir(data_save_folder):
            src = os.path.join(data_save_folder, file)

            if src == os.path.join(data_save_folder, "previous"):
                continue

            if os.path.isfile(src):
                dst = os.path.join(data_save_folder, "previous", file)
                if os.path.exists(dst):
                    os.remove(dst)
                shutil.move(src, dst)
                moved_results += 1
        if moved_results > 0:
            print(f"Moved {moved_results} result files from data/full_loso to data/full_loso/previous.")

        for test_subj in subjects:
            print(f"\nRunning Test Subject {test_subj}")
            training_subjects = [s for s in subjects if s != test_subj]

            train_epochs_list, train_labels_list = [], []
            for subj in training_subjects:
                epochs, labels = build_epochs_for_subject(subj)
                train_epochs_list.append(epochs)
                train_labels_list.append(labels)

            epochs_train = mne.concatenate_epochs(train_epochs_list)
            y_train = np.concatenate(train_labels_list)
            X_train = epochs_train.get_data()
            
            n_chans = X_train.shape[1]
            n_times = X_train.shape[2]

            sfreq = epochs_train.info["sfreq"]
            ch_names = epochs_train.info["ch_names"]

            epochs_test, y_test = build_epochs_for_subject(test_subj)

            print("Training CSP+LDA model...")
            csp_lda_model = CSP_LDA_Model(n_components = 4)
            csp_lda_model.fit(X_train, y_train)
            
            print("Training EEGNet model...")
            eegnet_model = EEGNet_Model(n_chans = n_chans, n_times = n_times)
            eegnet_model.fit(X_train, y_train, save_dir = f"{PROJECT_ROOT}/models/training_metrics/full_loso/eegnet", name = f"EEGNet Leave {test_subj}")
            
            print("Training BIOT model...")
            biot_model = BIOT_Model(ch_names = ch_names, n_chans = n_chans, n_times = n_times, n_classes = 2, frequency = sfreq, resample = False)
            biot_model.fit(X_train, y_train, save_dir = f"{PROJECT_ROOT}/models/training_metrics/full_loso/biot", name = f"BIOT Leave {test_subj}")

            print("Training BIOT (RS) model...")
            biot_rs_model = BIOT_Model(ch_names = ch_names, n_chans = n_chans, n_times = n_times, n_classes = 2, frequency = sfreq, resample = True)
            biot_rs_model.fit(X_train, y_train, save_dir = f"{PROJECT_ROOT}/models/training_metrics/full_loso/biot_rs", name = f"BIOT (RS) Leave {test_subj}")

            print("Training BIOT (Pre-Trained, RS) model...")
            biot_pretrained_model = BIOT_Model(ch_names = ch_names, n_chans = n_chans, n_times = n_times, n_classes = 2, frequency = sfreq, version = "pretrained-finetuned", resample = True)
            biot_pretrained_model.fit(X_train, y_train, save_dir = f"{PROJECT_ROOT}/models/training_metrics/full_loso/biot_pretrained_rs", name = f"BIOT (Pre-Trained, RS) Leave {test_subj}")

            print("Training AXON model...")
            axon_model = AXON_Model(ch_names = ch_names, n_chans = n_chans, n_times = n_times, n_classes = 2, frequency = sfreq, version = "pretrained-finetuned", resample = True)
            axon_model.fit(X_train, y_train, save_dir = f"{PROJECT_ROOT}/models/training_metrics/full_loso/axon", name = f"AXON Leave {test_subj}")

            for name, model in [
                    ("CSP + LDA", csp_lda_model),
                    ("EEGNet", eegnet_model),
                    ("BIOT", biot_model),
                    ("BIOT (RS)", biot_rs_model),
                    ("BIOT (Pre-Trained, RS)", biot_pretrained_model),
                    ("AXON", axon_model)
                ]:
                print(f"\nEvaluating model {name}...")

                probs, labels, unscaled_probs = collect_probs_and_labels(model, epochs_test, y_test)
                
                # Save raw data for pooled figures
                pooled_results[name]["probs"].extend(probs)
                pooled_results[name]["labels"].extend(labels)

                confidences = np.maximum(probs, 1 - probs)

                print(f"\n    Collected {len(probs)} predictions.\n    Collecting metrics...")

                # Compute subject-level evaluation metrics
                preds = (probs > 0.5).astype(int)
                acc = accuracy_score(labels, preds)
                m_conf = np.mean(confidences)
                s_conf = np.std(confidences)
                ece = compute_ece(probs, labels)
                mce = compute_mce(probs, labels)
                if len(np.unique(labels)) > 1:
                    auroc = ras(labels, probs)
                else:
                    auroc = np.nan
                unscaled_ece = compute_ece(unscaled_probs, labels)
                unscaled_mce = compute_mce(unscaled_probs, labels)

                accepted = confidences >= threshold
                accept_rate = float(np.mean(accepted))
                reject_rate = float(1.0 - accept_rate)
                acc_above = float(np.mean(labels[accepted] == preds[accepted])) if np.sum(accepted) > 0 else np.nan

                print("    Collecting calibration data...")
                calib_probs, calib_labels, _ = collect_probs_and_labels(model, epochs_train, y_train)

                emp_coverage, avg_set_size, singleton_accuracy, singleton_rate = compute_split_conformal(probs, labels, calib_probs, calib_labels, 0.1)

                subject_metrics[name].append({
                    "accuracy": acc,
                    "mean_conf": m_conf,
                    "std_conf": s_conf,
                    "ece": ece,
                    "mce": mce,
                    "accept_rate": accept_rate,
                    "reject_rate": reject_rate,
                    "acc_above": acc_above,
                    "auroc": auroc,
                    "unscaled_ece": unscaled_ece,
                    "unscaled_mce": unscaled_mce,
                    "emp_coverage": emp_coverage,
                    "avg_set_size": avg_set_size,
                    "singleton_accuracy": singleton_accuracy,
                    "singleton_rate": singleton_rate
                    
                })

        # Save the results to Full LOSO data
        os.makedirs(data_save_folder, exist_ok=True)
        payload = {
            "subject_metrics": find_json_objects(subject_metrics),
            "pooled_results": find_json_objects(pooled_results)
        }
        with open(data_save_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent = 2)
    # Recreate graphs if flagged
    else:
        print("Skipped re-evaluation. Creating graphs...")
        try:
            with open(data_save_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as e:
            print(f"Failed to load evaluation data: {e}")
            raise e

        subject_metrics = {
            model_name: [
                {k: (np.nan if v is None else v) for k, v in subj_dict.items()} for subj_dict in folds
            ]
            for model_name, folds in payload["subject_metrics"].items()
        }
        pooled_results = payload["pooled_results"]


    # Generate pooled diagrams using full-dataset distribution
    probs_list = []
    labels_list = []

    biot_probs_list = []
    biot_labels_list = []
    non_biot_probs_list = []
    non_biot_labels_list = []

    for i, name in enumerate(model_names):
        all_probs = np.array(pooled_results[name]["probs"])
        all_labels = np.array(pooled_results[name]["labels"])
        probs_list.append(all_probs)
        labels_list.append(all_labels)
        if "biot" in name.lower():
            biot_probs_list.append(all_probs)
            biot_labels_list.append(all_labels)
        else:
            non_biot_probs_list.append(all_probs)
            non_biot_labels_list.append(all_labels)
        symmetric_accuracy_diagram(all_probs, all_labels, eval_dir, n_bins=10, title=f"{name} Symmetric Accuracy Diagram", color = model_colors[i % len(model_colors)])
        confidence_calibration_diagram(all_probs, all_labels, eval_dir, n_bins=10, title=f"{name} Confidence Calibration", color = model_colors[i % len(model_colors)])
        confidence_histograms(all_probs, all_labels, eval_dir, title_prefix=name, color = model_colors[i % len(model_colors)])

    main_save_dir = os.path.join(eval_dir, "main")
    os.makedirs(main_save_dir, exist_ok=True)
    bin_q_list = []
    combined_confidence_calibration_diagram(probs_list, labels_list, models_list = model_names, colors_list=model_colors, eval_dir = main_save_dir, n_bins=10, title="Combined Confidence Calibration", bin_q_list=bin_q_list)
    combined_confidence_calibration_diagram_fixed(probs_list, labels_list, models_list = model_names, colors_list=model_colors, eval_dir = eval_dir, n_bins=10, title="Fixed Confidence Calibration")

    if len(bin_q_list) > 0:
        print("Bin Sizes: ", bin_q_list)
        print("\nAverage Bin Size: ", np.mean(bin_q_list))
        print("Minimum Bin Size: ", np.min(bin_q_list))
        print("Maximum Bin Size: ", np.max(bin_q_list))
        print("Standard Deviation of Bin Sizes: ", np.std(bin_q_list))

    # Plot biot models only
    biot_names_list = [name for name in model_names if "biot" in name.lower()]
    non_biot_names_list = [name for name in model_names if "biot" not in name.lower()]

    # Find BIOT colors
    biot_colors = [model_colors[i % len(model_colors)] for i, name in enumerate(model_names) if "biot" in name.lower()]
    non_biot_colors = [model_colors[i % len(model_colors)] for i, name in enumerate(model_names) if "biot" not in name.lower()]

    combined_confidence_calibration_diagram(biot_probs_list, biot_labels_list, models_list = biot_names_list, colors_list=biot_colors, eval_dir = main_save_dir, n_bins=10, title="BIOT Models Confidence Calibration")
    combined_confidence_calibration_diagram(non_biot_probs_list, non_biot_labels_list, models_list = non_biot_names_list, colors_list=non_biot_colors, eval_dir = main_save_dir, n_bins=10, title="Other Models Confidence Calibration")

    plot_risk_coverage(pooled_results, main_save_dir, title="Risk Coverage Curve", colors=model_colors)

    print("\n==================== Evaluation Summary ====================\n")

    conformal_alpha = 0.1
    table_data = [] # Store all values for table
    main_table_data = [] # Store values for main information table
    threshold_table_data = [] # Store values for threshold information table

    for name in model_names:
        metrics_list = subject_metrics[name]

        all_probs = np.array(pooled_results[name]["probs"])
        all_labels = np.array(pooled_results[name]["labels"])

        def mean_and_std(query):
            if query not in metrics_list[0]:
                return None, None
            values = [m[query] for m in metrics_list]
            if len(values) == 0:
                return None, None
            values_filtered = [v for v in values if not np.isnan(v)]
            return float(np.mean(values_filtered)), float(np.std(values_filtered))
        
        avg_acc, std_acc = mean_and_std("accuracy")
        avg_m_conf, std_m_conf = mean_and_std("mean_conf")
        avg_s_conf, std_s_conf = mean_and_std("std_conf")
        avg_ece, std_ece = mean_and_std("ece")
        avg_mce, std_mce = mean_and_std("mce")
        avg_accept, std_accept = mean_and_std("accept_rate")
        avg_reject, std_reject = mean_and_std("reject_rate")
        avg_auroc, std_auroc = mean_and_std("auroc")
        avg_unscaled_ece, std_unscaled_ece = mean_and_std("unscaled_ece")
        avg_unscaled_mce, std_unscaled_mce = mean_and_std("unscaled_mce")
        avg_emp_cov, std_emp_cov = mean_and_std("emp_coverage")
        avg_set_size, std_set_size = mean_and_std("avg_set_size")
        avg_singleton_acc, std_singleton_acc = mean_and_std("singleton_accuracy")
        avg_singleton_rate, std_singleton_rate = mean_and_std("singleton_rate")
        avg_acc_above, std_acc_above = mean_and_std("acc_above")

        def create_metric_string(avg, std):
            met_str = ""
            if avg is not None:
                met_str += f"{avg:.4f}"
            else:
                met_str += "N/A"
            if std is not None:
                met_str += f" \u00B1 {std:.4f}"
            else:
                met_str += " \u00B1 N/A"
            return met_str

        print(f"=== {name} ===")
        print(f"Accuracy: {create_metric_string(avg_acc, std_acc)}")
        print(f"Mean Confidence: {create_metric_string(avg_m_conf, std_m_conf)}")
        print(f"Std Confidence: {create_metric_string(avg_s_conf, std_s_conf)}")
        print(f"Expected Calibration Error (ECE): {create_metric_string(avg_ece, std_ece)}")
        print(f"Maximum Calibration Error (MCE): {create_metric_string(avg_mce, std_mce)}")
        print(f"AUROC: {create_metric_string(avg_auroc, std_auroc)}")
        print(f"Accuracy Above Threshold: {create_metric_string(avg_acc_above, std_acc_above)}")
        print(f"Acceptance Rate: {create_metric_string(avg_accept, std_accept)}")
        print(f"Reject Rate: {create_metric_string(avg_reject, std_reject)}")
        print(f"Empirical Coverage: {create_metric_string(avg_emp_cov, std_emp_cov)}")
        print(f"Average Set Size: {create_metric_string(avg_set_size, std_set_size)}")
        print(f"Singleton Accuracy: {create_metric_string(avg_singleton_acc, std_singleton_acc)}")
        print(f"Singleton Rate: {create_metric_string(avg_singleton_rate, std_singleton_rate)}")
        print(f"Unscaled ECE: {create_metric_string(avg_unscaled_ece, std_unscaled_ece)}")
        print(f"Unscaled MCE: {create_metric_string(avg_unscaled_mce, std_unscaled_mce)}")
        print()

        row = [
            name,
            rf"{create_metric_string(avg_acc, std_acc)}",
            rf"{create_metric_string(avg_m_conf, std_m_conf)}",
            rf"{create_metric_string(avg_s_conf, std_s_conf)}",
            rf"{create_metric_string(avg_ece, std_ece)}",
            rf"{create_metric_string(avg_mce, std_mce)}",
            rf"{create_metric_string(avg_auroc, std_auroc)}",
            rf"{create_metric_string(avg_acc_above, std_acc_above)}",
            rf"{create_metric_string(avg_accept, std_accept)}", # Acceptance rate is threshold coverage
            rf"{create_metric_string(avg_reject, std_reject)}", # Reject rate is lost coverage from threshold
            rf"{create_metric_string(avg_emp_cov, std_emp_cov)}",
            rf"{create_metric_string(avg_singleton_acc, std_singleton_acc)}",
            rf"{create_metric_string(avg_singleton_rate, std_singleton_rate)}",
            rf"{create_metric_string(avg_set_size, std_set_size)}",
            rf"{create_metric_string(avg_unscaled_ece, std_unscaled_ece)}",
            rf"{create_metric_string(avg_unscaled_mce, std_unscaled_mce)}"
        ]
        table_data.append(row)

        main_row = [
            name,
            rf"{create_metric_string(avg_acc, std_acc)}",
            rf"{create_metric_string(avg_m_conf, std_m_conf)}",
            rf"{create_metric_string(avg_s_conf, std_s_conf)}",
            rf"{create_metric_string(avg_unscaled_ece, std_unscaled_ece)}",
            rf"{create_metric_string(avg_ece, std_ece)}",
            rf"{create_metric_string(avg_mce, std_mce)}",
            rf"{create_metric_string(avg_auroc, std_auroc)}",
        ]
        main_table_data.append(main_row)

        threshold_row = [
            name,
            rf"{create_metric_string(avg_acc_above, std_acc_above)}",
            rf"{create_metric_string(avg_accept, std_accept)}",
            rf"{create_metric_string(avg_reject, std_reject)}",
            rf"{create_metric_string(avg_emp_cov, std_emp_cov)}",
            rf"{create_metric_string(avg_singleton_acc, std_singleton_acc)}",
            rf"{create_metric_string(avg_singleton_rate, std_singleton_rate)}",
            rf"{create_metric_string(avg_set_size, std_set_size)}",
        ]
        threshold_table_data.append(threshold_row)

    headers = [
        "Model", "Accuracy", "Mean Conf.", "Std. Conf.", "ECE", "MCE", "AUROC",
        f"Acc. Abv. {threshold:.2f}", "Thres. Cov.", "Reject Rate", "Empirical Cov.", "Singleton Accuracy", "Singleton Rate", "Set Size",
        "Unscaled ECE", "Unscaled MCE"
    ]
    metrics_table(headers = headers, table_data = table_data, eval_dir = eval_dir)

    # Table of main values
    main_headers = [
        "Model", "Mean Acc.", "Mean Conf.", "St. Dev. Conf.", "No Temp ECE", "ECE", "MCE", "AUROC"
    ]
    metrics_table(headers = main_headers, table_data = main_table_data, eval_dir = eval_dir, table_name = "Main Metrics Table")

    # Table of threshold values
    threshold_headers = [
        "Model", "Acc. Ab. Thres", "Thres. Cov.", "Reject Rate", "Epiric. Cov.", "Singlet. Acc.", "Singlet Rate", "Mean Set Size"
    ]
    metrics_table(headers = threshold_headers, table_data = threshold_table_data, eval_dir = eval_dir, table_name = "Threshold Metrics Table")

    # Save table values
    with open(os.path.join(data_save_folder, "table_values.tsv"), "w") as f:
        f.write("TAB-SEPARATED TABLE VALUES\n\n")
        # Tab-separated main metric table
        f.write("\t".join(main_headers) + "\n")
        for row in main_table_data:
            f.write("\t".join(str(item) for item in row) + "\n")

        f.write("\n")

        # Tab-separated threshold metric table
        f.write("\t".join(threshold_headers) + "\n")
        for row in threshold_table_data:
            f.write("\t".join(str(item) for item in row) + "\n")

        f.write("\n")

        f.write("LATEX TABLE VALUES\n\n")
        # LaTeX formatted main metric tabular
        f.write("\\hline\n")
        f.write(" & ".join(main_headers) + " \\\\\n\\hline\n")
        for row in main_table_data:
            f.write(" & ".join(str(item) for item in row) + " \\\\\n\\hline\n")
        f.write("\n")

        # LaTeX formatted threshold metric tabular
        f.write("\\hline\n")
        f.write(" & ".join(threshold_headers) + " \\\\\n\\hline\n")
        for row in threshold_table_data:
            f.write(" & ".join(str(item) for item in row) + " \\\\\n\\hline\n")

    figures_path = os.path.join(eval_dir, "generated_figs.txt")
    with open(figures_path, "w") as f:
        for fig in figures:
            f.write(f"{fig}\n")

if __name__ == "__main__":
    main()