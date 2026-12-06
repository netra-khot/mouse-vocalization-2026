"""Compare lead-in cutoffs using the cached test-set ridge tracks."""
import csv
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PREP = HERE.parent
sys.path.insert(0, str(DATA_PREP))

from utils import find_audio_file, ridge_spectrogram, track_ridge_tfridge_like, drop_short_pieces
from jump_analysis.remove_jumps import remove_jumps_track

THRESHOLD_HZ = 10_000
FIXED_MS = 10
# Approximate onsets reviewed against the spectrograms.
EXAMPLES = {
    "DBA_3171_1405": 10, "DBA_3243_571": 9, "DBA_3172_20": 6,
    "DBA_3171_1543": 8, "DBA_3168_672": 12, "DBA_3245_451": 6,
}
EARLY = {"DBA_3168_473": 7, "DBA_3170_1073": 5, "DBA_9857_223": 0,
         "DBA_9857_179": 3, "DBA_3245_142": 4}
NO_JUMP = {"DBA_3070_107": 0, "DBA_3070_137": 3, "DBA_3070_175": 1,
           "DBA_3070_205": 2, "DBA_3070_377": 6}


def mask_prefix(times_ms, frequency, onset_ms):
    return np.where(times_ms >= onset_ms, frequency, np.nan)


def dejump(frequency):
    return remove_jumps_track(frequency, THRESHOLD_HZ, anchor="first")


def retrack(magnitude, frequencies, active, keep):
    frequency, amplitude = track_ridge_tfridge_like(
        magnitude[:, keep], frequencies, active[keep], top_k=12,
        jump_penalty=2, max_jump_hz=None, min_snr_db=15,
    )
    frequency, _ = drop_short_pieces(frequency, amplitude, min_frames=3)
    aligned = np.full(len(keep), np.nan)
    aligned[keep] = frequency
    return aligned


def write_rows(name, rows):
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(key, group, method, onset, times_ms, raw, baseline_good):
    clean, jumps = dejump(raw)
    good = np.flatnonzero(np.isfinite(raw))
    final = good[-1] if len(good) else None
    before_jumps = good[np.searchsorted(good, jumps) - 1]
    return clean, jumps, dict(
        call=key, group=group, method=method, onset_ms=onset, jumps=len(jumps),
        jump_times_ms=" ".join(f"{value:.3f}" for value in times_ms[jumps]),
        jump_gaps_ms=" ".join(f"{value:.3f}" for value in times_ms[jumps] - times_ms[before_jumps]),
        finite_frames=len(good), baseline_frames=baseline_good.sum(),
        baseline_frames_before_cut=(baseline_good & (times_ms < onset)).sum(),
        tail_offset_khz=round((clean[final] - raw[final]) / 1000, 3) if final is not None else "",
    )


def trusted_jump_indices(times, raw, jumps):
    good = np.flatnonzero(np.isfinite(raw))
    if not len(jumps):
        return set()
    positions = np.searchsorted(good, jumps)
    edges = np.r_[0, positions, len(good)]
    typical_gap = np.median(np.diff(times[good]))
    return {
        int(jump) for jump, position, before, after in zip(
            jumps, positions, edges[:-2], edges[2:]
        )
        if min(position - before, after - position) >= 15
        and times[jump] - times[good[position - 1]] <= 1.5 * typical_gap
    }


def main():
    with (DATA_PREP / "pkl-files/test_tracks_main.pkl").open("rb") as handle:
        tracks = pickle.load(handle)

    with (DATA_PREP.parent / "jump_analysis/excluded_41khz_calls.csv").open() as handle:
        excluded = {row["file"] for row in csv.DictReader(handle)}

    rows = []
    for key, track in tracks.items():
        times = track["time_s"] * 1000
        raw = track["frequency_hz"]
        baseline_jumps = dejump(raw)[1]
        has_jump = bool(len(baseline_jumps))
        # The notebook uses timestamps in seconds for the continuity check.
        trusted = set() if key in excluded else trusted_jump_indices(
            track["time_s"], raw, baseline_jumps
        )
        group = "baseline jump" if has_jump else "baseline no jump"
        for onset in (0, 5, FIXED_MS, 15):
            cut = onset if has_jump else 0
            masked = mask_prefix(times, raw, cut)
            _, jumps, row = summarize(
                key, group, f"{onset} ms policy", cut, times, masked, np.isfinite(raw),
            )
            still_trusted = trusted_jump_indices(track["time_s"], masked, jumps) if trusted else set()
            row.update(
                excluded_41khz=key in excluded,
                baseline_trusted=len(trusted),
                baseline_trusted_still_detected=len(trusted.intersection(jumps)),
                baseline_trusted_still_meets_rules=len(trusted & still_trusted),
            )
            rows.append(row)
    write_rows("test_set_fixed_trim.csv", rows)

    rows = []
    for group, examples in (("annotated noise", EXAMPLES), ("early jump candidate", EARLY),
                            ("no jump control", NO_JUMP)):
        fig, axes = plt.subplots(len(examples), 4, figsize=(13, 2.45 * len(examples)),
                                 squeeze=False, constrained_layout=True)
        for axes_row, (key, onset) in zip(axes, examples.items()):
            track = tracks[key]
            raw = track["frequency_hz"]
            times = track["time_s"] * 1000
            spec_times, frequencies, magnitude, active = ridge_spectrogram(find_audio_file(key + ".WAV"))
            np.testing.assert_allclose(spec_times * 1000, times, atol=1e-8)
            power_db = 20 * np.log10(np.maximum(magnitude, 1e-12))
            vmax = np.percentile(power_db, 99.5)
            methods = [
                ("Baseline", 0, raw),
                ("Fixed 10 ms", FIXED_MS, mask_prefix(times, raw, FIXED_MS)),
                ("Marked onset", onset, mask_prefix(times, raw, onset)),
                ("Retrack from onset", onset, retrack(magnitude, frequencies, active, times >= onset)),
            ]
            for ax, (method, cut, frequency) in zip(axes_row, methods):
                clean, jumps, row = summarize(key, group, method, cut, times, frequency, np.isfinite(raw))
                rows.append(row)
                ax.pcolormesh(times, frequencies / 1000, power_db, cmap="magma", shading="auto",
                              vmin=vmax - 45, vmax=vmax, rasterized=True)
                ax.plot(times, frequency / 1000, color="cyan", lw=1, label="Raw ridge")
                ax.plot(times, clean / 1000, color="white", ls="--", lw=1, label="De-jumped")
                if cut:
                    ax.axvline(cut, color="lime", lw=0.9, label="Cutoff")
                ax.scatter(times[jumps], frequency[jumps] / 1000, color="red", s=18, label="Jump")
                ax.set(xlim=(0, times[-1]), ylim=(25, 100), title=f"{method} ({len(jumps)} jumps)")
            axes_row[0].set_ylabel(f"{key}\nFrequency (kHz)")
        for ax in axes[-1]:
            ax.set_xlabel("Time (ms)")
        handles, labels = axes[0, 2].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=4,
                   facecolor="#535353", labelcolor="white", framealpha=1)
        fig.savefig(HERE / (group.replace(" ", "_") + ".png"), dpi=140)
        plt.close(fig)
    write_rows("reviewed_calls.csv", rows)


if __name__ == "__main__":
    main()
