"""Save exploratory plots without a display server; amplitudes are microvolts."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import seaborn as sns

from p300_speller.data.loader import Recording


def save_exploration_plots(recording: Recording, epochs: mne.Epochs, output_dir: str | Path) -> list[Path]:
    """Plot actual continuous EEG, single epochs, ERPs, counts and amplitudes."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    paths = []
    title = f"BNCI 2014-008 · A{recording.participant:02d} · recorded EEG"

    def save(fig, name):
        path = output_dir / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    sfreq = recording.raw.info["sfreq"]
    start = max(0, int(recording.events["sample"].iloc[0]) - int(sfreq))
    stop = min(recording.raw.n_times, start + int(10 * sfreq))
    raw_uv = recording.raw.get_data(start=start, stop=stop) * 1e6
    times = np.arange(start, stop) / sfreq
    fig, axes = plt.subplots(8, 1, figsize=(11, 10), sharex=True)
    for channel, ax, signal in zip(recording.raw.ch_names, axes, raw_uv):
        ax.plot(times, signal, linewidth=0.6)
        ax.set_ylabel(f"{channel}\nµV")
    axes[0].set_title(title + "\nContinuous EEG as distributed (no additional filtering)")
    axes[-1].set_xlabel("Recording time (s)")
    save(fig, "raw_eeg.png")

    X = epochs.get_data(copy=False) * 1e6
    epoch_times = epochs.times * 1000
    labels = epochs.metadata["y"].to_numpy()
    picks = [epochs.ch_names.index(ch) for ch in ("Fz", "Cz", "Pz", "Oz") if ch in epochs.ch_names]
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 9), sharex=True, squeeze=False)
    for pick, ax in zip(picks, axes[:, 0]):
        for code, name, color in [(1, "NonTarget", "#1e5c94"), (2, "Target", "#d45128")]:
            mean = X[labels == code, pick].mean(axis=0)
            ax.plot(epoch_times, mean, label=f"{name} (n={np.sum(labels == code)})", color=color)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.axvspan(250, 600, color="gray", alpha=0.1)
        ax.set_ylabel(f"{epochs.ch_names[pick]} (µV)")
    axes[0, 0].set_title(title + "\nAverage ERP; shaded interval 250–600 ms (descriptive)")
    axes[0, 0].legend()
    axes[-1, 0].set_xlabel("Time from flash onset (ms)")
    save(fig, "target_vs_nontarget_erp.png")

    pz = epochs.ch_names.index("Pz") if "Pz" in epochs.ch_names else 0
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for code, name, ax in zip([1, 2], ["NonTarget", "Target"], axes):
        selected = X[labels == code, pz][:20]
        for signal in selected:
            ax.plot(epoch_times, signal, alpha=0.2, linewidth=0.7, color="#1e5c94")
        ax.plot(epoch_times, selected.mean(axis=0), color="#d45128", linewidth=2, label="Displayed mean")
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_title(f"{name}: first {len(selected)} retained epochs at {epochs.ch_names[pz]}")
        ax.set_xlabel("Time from flash onset (ms)")
    axes[0].set_ylabel("Amplitude (µV)")
    axes[1].legend()
    fig.suptitle(title)
    save(fig, "stimulus_epochs.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    before = recording.events["y"].value_counts()
    after = epochs.metadata["y"].value_counts()
    x = np.arange(2)
    ax.bar(x - 0.2, [before.get(c, 0) for c in [1, 2]], width=0.4, label="All flash onsets")
    ax.bar(x + 0.2, [after.get(c, 0) for c in [1, 2]], width=0.4, label="Retained epochs")
    ax.set_xticks(x, ["NonTarget", "Target"])
    ax.set_ylabel("Count")
    ax.set_title(title + "\nClass distribution")
    ax.legend()
    save(fig, "class_distribution.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    # One RMS value per epoch/channel; no label-dependent transformations.
    rms = np.sqrt(np.mean(X ** 2, axis=2))
    sns.boxplot(data=rms, ax=ax, showfliers=False)
    ax.set_xticks(np.arange(len(epochs.ch_names)), epochs.ch_names)
    ax.set_ylabel("Epoch RMS amplitude (µV)")
    ax.set_title(title + "\nFiltered, baseline-corrected amplitudes across channels")
    save(fig, "channel_amplitudes.png")
    return paths
