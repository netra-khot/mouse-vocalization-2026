import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, median_filter
import pandas as pd
import pickle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT)) # adds if it isnt already in sys.path

from config import DATA_PATH

TRAIN_PATH = Path(DATA_PATH) / "train"
TEST_PATH = Path(DATA_PATH) / "test"


def find_audio_file(filename): # check if the file exists

    for root in [TRAIN_PATH, TEST_PATH]:
        path = root / filename
        if path.exists():
            return path

    raise FileNotFoundError(f"Could not find {filename}") # same as throw in Java

def load_audio(wav_path, target_sr=None):
    audio, sr = sf.read(wav_path)

    if audio.ndim > 1: # need to check whether the file has multiple audio channels
        audio = audio.mean(axis=1)

    if target_sr is not None and sr != target_sr: # we only resample when a different target rate is put as param
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=target_sr)
        sr = target_sr # update sample rate of the file

    return audio.astype(np.float32), sr # return it as a float32 array

def bandpass_filter(audio, sr, low_hz=2500, high_hz=100000, order=3):
    nyq = sr / 2 # this is the highest frequency that can be seen in the audio file but high_hz can't be higher than this
    high_hz = min(high_hz, nyq * 0.98)
    low_hz = min(low_hz, high_hz * 0.5)

    sos = butter(order, [low_hz, high_hz], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, audio)

def get_spectrogram(
    audio_path,
    n_fft=2048,
    hop_length=None,
    target_sr=240000,
    apply_bandpass=True,
    low_hz=2500,
    high_hz=100000,
):
    if hop_length is None:
        hop_length = n_fft  # 0% overlap

    audio, sr = load_audio(audio_path, target_sr=target_sr) # load and resample

    if apply_bandpass:
        audio = bandpass_filter(audio, sr, low_hz=low_hz, high_hz=high_hz) # bandpass filter the audio to remove noise (only selected freq range)

    return _spectrogram_axes(audio, sr, n_fft, hop_length)


def _spectrogram_axes(audio, sr, n_fft, hop_length):
    magnitude = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, window="hamming"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(magnitude.shape[1]), sr=sr, hop_length=hop_length)
    return times, freqs, magnitude


def quick_spectrogram(sig, sr, n_fft=1024, hop_length=128):
    times, freqs, magnitude = _spectrogram_axes(sig, sr, n_fft, hop_length)
    return librosa.amplitude_to_db(magnitude, ref=np.max), freqs, times


def _spectral_background_db(magnitude_db, freqs, window_hz):
    bin_hz = float(np.median(np.diff(freqs))) if len(freqs) > 1 else 1.0
    size = max(3, int(round(window_hz / bin_hz)) | 1)  # odd number of bins
    return median_filter(magnitude_db, size=(size, 1), mode="nearest")


def background_snr_db(magnitude, freqs, window_hz=20000):
    magnitude_db = 20 * np.log10(magnitude + 1e-12)
    return magnitude_db - _spectral_background_db(magnitude_db, freqs, window_hz)


def call_amplitude_trace(times, freqs, magnitude, active):
    """Sum noise-corrected linear magnitudes over the USV band at each STFT frame.

    Use the per-bin 95th percentile in the pre-call segment as the threshold.
    If fewer than five unpadded pre-call frames are available, use a threshold
    10 dB above the local spectral median (20 kHz neighborhood) in each frame.
    Values are relative STFT magnitudes, suitable for within-call comparisons.
    """
    if len(freqs) < 2 or not len(times):
        return np.zeros(len(times), dtype=float)

    active_indices = np.flatnonzero(active)
    onset = times[active_indices[0]] if active_indices.size else np.inf
    half_window_s = 0.5 / np.median(np.diff(freqs))
    pre_call = (times >= half_window_s) & (times + half_window_s <= onset)

    if np.count_nonzero(pre_call) >= 5:
        threshold = np.percentile(magnitude[:, pre_call], 95, axis=1, keepdims=True)
    else:
        magnitude_db = 20 * np.log10(magnitude + 1e-12)
        background_db = _spectral_background_db(magnitude_db, freqs, window_hz=20000)
        threshold = 10 ** ((background_db + 10) / 20)

    return np.maximum(magnitude - threshold, 0).sum(axis=0)


def track_ridge_tfridge_like(
    magnitude,
    freqs,
    active_bins,
    top_k=12,
    jump_penalty=0.03,
    max_jump_hz=None,
    min_snr_db=None,
):

    n_times = magnitude.shape[1]

    freq_traj = np.full(n_times, np.nan, dtype=float)
    amplitude_traj = np.full(n_times, np.nan, dtype=float)  # Magnitude at the selected ridge bin.

    snr = None
    if min_snr_db is not None:
        snr = background_snr_db(magnitude, freqs)
        inner = (freqs > freqs[0] + 1000) & (freqs < freqs[-1] - 1000)
        has_peak = np.zeros(n_times, dtype=bool)
        for t in np.flatnonzero(active_bins):
            p, _ = find_peaks(magnitude[:, t])
            p = p[inner[p]]
            has_peak[t] = len(p) > 0 and snr[p, t].max() >= min_snr_db
        active_bins = np.asarray(active_bins, dtype=bool) & has_peak
        active_bins = binary_opening(active_bins, structure=np.ones(3, dtype=bool))

    active_indices = np.flatnonzero(active_bins)

    if len(active_indices) == 0:
        return freq_traj, amplitude_traj

    split_locations = np.where(np.diff(active_indices) > 1)[0] + 1
    active_segments = np.split(active_indices, split_locations)

    for segment_times in active_segments:

        if len(segment_times) == 0:
            continue

        candidate_bins = []
        emission_scores = []

        segment_max_amplitude = np.max(
            magnitude[:, segment_times]
        )

        segment_max_db = 20 * np.log10(
            segment_max_amplitude + 1e-12
        )

        for t in segment_times:

            spectrum = magnitude[:, t]

            peaks, _ = find_peaks(spectrum)

            if snr is not None:
                peaks = peaks[(freqs[peaks] > freqs[0] + 1000) & (freqs[peaks] < freqs[-1] - 1000)]

            # if no local peak exists --> use strongest bin
            if len(peaks) == 0:
                peaks = np.array([np.argmax(spectrum if snr is None else snr[:, t])])

            peak_amplitudes = spectrum[peaks]

            strongest_order = np.argsort(peak_amplitudes)[::-1][:top_k]
            peaks = peaks[strongest_order]
            peak_amplitudes = peak_amplitudes[strongest_order]

            candidate_bins.append(peaks)

            candidate_db = (
                20 * np.log10(peak_amplitudes + 1e-12)
                - segment_max_db
            )

            candidate_score = np.clip(
                candidate_db,
                -60.0,
                0.0,
            )

            emission_scores.append(candidate_score)

        _write_ridge_path(
            segment_times, candidate_bins, emission_scores, freqs, magnitude,
            jump_penalty, max_jump_hz, freq_traj, amplitude_traj,
        )

    return freq_traj, amplitude_traj

def get_main_freq_traj(
    audio_path,
    freq_min=20000,
    freq_max=125000,
    n_fft=1024,
    hop_length=128,
    entropy_threshold=0.85,
    min_active_bins=2,
    silence_value=0.0,
):

    if hop_length is None:
        hop_length = n_fft  # 0% overlap, matching Håkansson-style extraction

    times, freqs, magnitude = get_spectrogram(
        audio_path,
        n_fft=n_fft,
        hop_length=hop_length,
    )

    freq_mask = (freqs >= freq_min) & (freqs <= freq_max)
    freqs_usv = freqs[freq_mask]
    mag_usv = magnitude[freq_mask, :]

    if mag_usv.size == 0:
        freq_traj = np.full_like(times, silence_value)
        amplitude_traj = np.zeros_like(times)
        active_bins = np.zeros_like(times, dtype=bool)
        return times, freq_traj, amplitude_traj, active_bins

    active_bins = _entropy_activity(mag_usv, entropy_threshold, min_active_bins)

    freq_traj = np.full(mag_usv.shape[1], silence_value, dtype=float)
    amplitude_traj = np.full(mag_usv.shape[1], silence_value, dtype=float)

    if np.any(active_bins):
        freq_traj, amplitude_traj = track_ridge_tfridge_like(
            magnitude=mag_usv,
            freqs=freqs_usv,
            active_bins=active_bins,
            top_k=12,
            jump_penalty=0.03,
            max_jump_hz=None,
        )

    jump_indices = np.where(np.abs(np.diff(freq_traj)) > 10000)[0] + 1

    freq_traj[jump_indices] = np.nan
    amplitude_traj[jump_indices] = np.nan
    active_bins[jump_indices] = False

    return times, freq_traj, amplitude_traj, active_bins

def _track_ridge_branch(
    magnitude,
    freqs,
    active_bins,
    branch,
    bottom_freq_traj=None,
    top_k=12,
    jump_penalty=0.03,
    max_jump_hz=None,
    threshold_above_noise_db=12,
    noise_percentile=20,
    branch_preference_db=8,
    min_separation_hz=2000,
    max_drop_db=None,
    pick_extreme=None,
    min_snr_db=None,
    edge_margin_hz=0,
    harmonic_tol=None,
):
    if max_drop_db is None:
        max_drop_db = 20 if branch == "top" else 12
    if pick_extreme is None:
        pick_extreme = branch == "bottom"

    n_times = magnitude.shape[1]

    freq_traj = np.full(n_times, np.nan)
    amplitude_traj = np.full(n_times, np.nan)

    snr = background_snr_db(magnitude, freqs) if min_snr_db is not None else None
    inner = (freqs > freqs[0] + edge_margin_hz) & (freqs < freqs[-1] - edge_margin_hz)

    magnitude_db = librosa.amplitude_to_db(
        magnitude,
        ref=np.max,
    )

    # estimate background at each frequency
    noise_floor_db = np.percentile(
        magnitude_db,
        noise_percentile,
        axis=1,
    )

    candidate_bins_by_time = []
    candidate_scores_by_time = []

    frequency_position = (
        (freqs - freqs.min())
        / (freqs.max() - freqs.min() + 1e-12)
    )

    for t in range(n_times):
        if not active_bins[t]:
            candidate_bins_by_time.append(np.array([], dtype=int))
            candidate_scores_by_time.append(np.array([]))
            continue

        peaks, _ = find_peaks(magnitude[:, t])
        if edge_margin_hz:
            peaks = peaks[inner[peaks]]
        if snr is not None:
            peaks = peaks[snr[peaks, t] >= min_snr_db]
        if harmonic_tol is not None and len(peaks) > 1:
            ratio = freqs[peaks][:, None] / freqs[peaks][None, :]
            weaker = magnitude[peaks, t][:, None] < magnitude[peaks, t][None, :]
            is_harmonic = (((np.abs(ratio / 2 - 1) <= harmonic_tol) | (np.abs(ratio / 3 - 1) <= harmonic_tol)) & weaker).any(axis=1)
            peaks = peaks[~is_harmonic]

        if len(peaks) == 0:
            candidate_bins_by_time.append(np.array([], dtype=int))
            candidate_scores_by_time.append(np.array([]))
            continue

        db_above_noise = (
            magnitude_db[peaks, t]
            - noise_floor_db[peaks]
        )

        # Only retain peaks above background noise theshold
        keep = db_above_noise >= threshold_above_noise_db
        peaks = peaks[keep]
        db_above_noise = db_above_noise[keep]

        # Remove peaks much weaker than the strongest peak in this frame
        if len(peaks) > 0:
            strongest_peak_db = np.max(magnitude_db[peaks, t])


            strong_enough = (
                magnitude_db[peaks, t]
                >= strongest_peak_db - max_drop_db
            )

            peaks = peaks[strong_enough]
            db_above_noise = db_above_noise[strong_enough]

        if pick_extreme and len(peaks) > 0:
            pick = np.argmin(freqs[peaks]) if branch == "bottom" else np.argmax(freqs[peaks])

            peaks = peaks[[pick]]
            db_above_noise = db_above_noise[[pick]]

        # so this is making sure the top ridge must be above the detected bottom ridge
        if (
            branch == "top"
            and bottom_freq_traj is not None
            and np.isfinite(bottom_freq_traj[t])
        ):
            keep = (
                freqs[peaks]
                >= bottom_freq_traj[t] + min_separation_hz
            )

            peaks = peaks[keep]
            db_above_noise = db_above_noise[keep]

        if len(peaks) == 0:
            candidate_bins_by_time.append(np.array([], dtype=int))
            candidate_scores_by_time.append(np.array([]))
            continue

        # Keep the strongest qualifying peaks
        order = np.argsort(db_above_noise)[::-1][:top_k]
        peaks = peaks[order]
        db_above_noise = db_above_noise[order]

        # Favor lower frequencies for bottom and higher ones for top
        if branch == "bottom":
            branch_score = (
                branch_preference_db
                * (1 - frequency_position[peaks])
            )
        else:
            branch_score = (
                branch_preference_db
                * frequency_position[peaks]
            )

        candidate_bins_by_time.append(peaks)
        candidate_scores_by_time.append(
            db_above_noise + branch_score
        )

    # Frames without qualifying peaks become gaps
    usable_bins = active_bins & np.array([
        len(peaks) > 0 for peaks in candidate_bins_by_time
    ])

    usable_indices = np.flatnonzero(usable_bins)

    if len(usable_indices) == 0:
        return freq_traj, amplitude_traj

    split_locations = (
        np.where(np.diff(usable_indices) > 1)[0] + 1
    )

    segments = np.split(usable_indices, split_locations)

    for segment_times in segments:
        _write_ridge_path(
            segment_times,
            [candidate_bins_by_time[t] for t in segment_times],
            [candidate_scores_by_time[t] for t in segment_times],
            freqs, magnitude, jump_penalty, max_jump_hz, freq_traj, amplitude_traj,
        )
    return freq_traj, amplitude_traj


def _write_ridge_path(
    times, candidates, scores, freqs, magnitude, jump_penalty, max_jump_hz,
    freq_traj, amplitude_traj,
):
    best_scores = scores[0]
    backpointers = []
    for previous, current, emissions in zip(candidates, candidates[1:], scores[1:]):
        changes = np.abs(freqs[previous][:, None] - freqs[current])
        transitions = best_scores[:, None] - jump_penalty * (changes / 1000.0)
        if max_jump_hz is not None:
            transitions[changes > max_jump_hz] = -np.inf
        best_previous = np.argmax(transitions, axis=0)
        previous_scores = transitions[best_previous, np.arange(len(current))]
        reachable = np.isfinite(previous_scores)
        best_scores = np.full(len(current), -np.inf)
        best_scores[reachable] = previous_scores[reachable] + emissions[reachable]
        backpointers.append(np.where(reachable, best_previous, -1))

    selected = np.argmax(best_scores)
    if not np.isfinite(best_scores[selected]):
        return

    for i in range(len(times) - 1, -1, -1):
        t = times[i]
        bin_index = candidates[i][selected]
        freq_traj[t] = freqs[bin_index]
        amplitude_traj[t] = magnitude[bin_index, t]
        if i:
            selected = backpointers[i - 1][selected]
            if selected < 0:
                break


def track_bottom_ridge_tfridge_like(
    magnitude,
    freqs,
    active_bins,
    **kwargs,
):
    return _track_ridge_branch(
        magnitude=magnitude,
        freqs=freqs,
        active_bins=active_bins,
        branch="bottom",
        **kwargs,
    )

def track_top_ridge_tfridge_like(
    magnitude,
    freqs,
    active_bins,
    bottom_freq_traj,
    **kwargs,
):
    return _track_ridge_branch(
        magnitude=magnitude,
        freqs=freqs,
        active_bins=active_bins,
        branch="top",
        bottom_freq_traj=bottom_freq_traj,
        **kwargs,
    )

def drop_short_pieces(freq_traj, amplitude_traj, max_step_hz=5000, min_frames=3):
    freq_traj, amplitude_traj = freq_traj.copy(), amplitude_traj.copy()
    finite = np.isfinite(freq_traj)
    breaks = ~finite[1:] | ~finite[:-1] | (np.abs(np.diff(freq_traj)) > max_step_hz)
    starts = np.concatenate([[0], np.flatnonzero(breaks) + 1])
    ends = np.concatenate([starts[1:], [len(freq_traj)]])
    for a, b in zip(starts, ends):
        if finite[a] and b - a < min_frames:
            freq_traj[a:b] = np.nan
            amplitude_traj[a:b] = np.nan
    return freq_traj, amplitude_traj


def ridge_spectrogram(audio_path, freq_min=20000, freq_max=100000, n_fft=1024, hop_length=128,
                      entropy_threshold=0.85):
    times, freqs, magnitude = get_spectrogram(audio_path, n_fft=n_fft, hop_length=hop_length)
    mask = (freqs >= freq_min) & (freqs <= freq_max)
    freqs, mag = freqs[mask], magnitude[mask]
    if mag.shape[0] < 2:
        return times, freqs, mag, np.zeros(len(times), dtype=bool)
    return times, freqs, mag, _entropy_activity(mag, entropy_threshold, 2)


def _entropy_activity(magnitude, threshold, min_active_bins):
    power = magnitude ** 2
    probability = power / (power.sum(axis=0, keepdims=True) + 1e-12)
    entropy = -(probability * np.log2(probability + 1e-12)).sum(axis=0) / np.log2(magnitude.shape[0])
    if len(entropy) >= 3:
        entropy = np.convolve(entropy, np.ones(3) / 3, mode="same")
    active = binary_opening(entropy < threshold, structure=np.ones(min_active_bins))
    active = binary_closing(active, structure=np.ones(2))
    return binary_dilation(active, structure=np.ones(5))


def extract_ridges(
    audio_path,
    freq_min=20000,
    freq_max=100000,
    n_fft=1024,
    hop_length=128,
    entropy_threshold=0.85,
    min_snr_db=15,
    main_jump_penalty=2,
    max_drop_db=6,
    harmonic_tol=0.04,
    min_piece_frames=3,
):
    times, freqs, mag, active = ridge_spectrogram(audio_path, freq_min, freq_max, n_fft, hop_length,
                                                  entropy_threshold)
    out = dict(times=times, freqs=freqs, mag=mag, active=active)
    if mag.shape[0] < 2:
        for name in ("main", "bottom", "top"):
            out[name], out[name + "_amp"] = np.full(len(times), np.nan), np.full(len(times), np.nan)
        return out

    out["main"], out["main_amp"] = track_ridge_tfridge_like(
        mag, freqs, active, top_k=12, jump_penalty=main_jump_penalty,
        max_jump_hz=None, min_snr_db=min_snr_db,
    )
    branch_kwargs = dict(
        max_drop_db=max_drop_db, pick_extreme=True, min_snr_db=min_snr_db,
        edge_margin_hz=1000, branch_preference_db=0,
    )
    out["bottom"], out["bottom_amp"] = track_bottom_ridge_tfridge_like(mag, freqs, active, **branch_kwargs)
    out["top"], out["top_amp"] = track_top_ridge_tfridge_like(
        mag, freqs, active, None, harmonic_tol=harmonic_tol, **branch_kwargs)
    if min_piece_frames:
        for name in ("main", "bottom", "top"):
            out[name], out[name + "_amp"] = drop_short_pieces(out[name], out[name + "_amp"], min_frames=min_piece_frames)
    return out


def frame_peaks(spectrum, snr_col, freqs, min_snr_db=15, rel_amp=0.5, min_sep_hz=3000,
                edge_margin_hz=1000, harmonic_tol=0.04):
    # tripp's rule: strongest peak plus every peak >= rel_amp x its amplitude
    peaks, _ = find_peaks(spectrum)
    peaks = peaks[(freqs[peaks] > freqs[0] + edge_margin_hz) & (freqs[peaks] < freqs[-1] - edge_margin_hz)]
    peaks = peaks[snr_col[peaks] >= min_snr_db]
    if len(peaks) == 0:
        return peaks
    peaks = peaks[spectrum[peaks] >= rel_amp * spectrum[peaks].max()]
    kept = []
    for p in peaks[np.argsort(spectrum[peaks])[::-1]]:
        if all(abs(freqs[p] - freqs[k]) >= min_sep_hz for k in kept):
            kept.append(p)
    peaks = np.array(sorted(kept), dtype=int)
    if harmonic_tol is not None and len(peaks) > 1:
        ratio = freqs[peaks][:, None] / freqs[peaks][None, :]
        weaker = spectrum[peaks][:, None] < spectrum[peaks][None, :]
        is_harmonic = (((np.abs(ratio / 2 - 1) <= harmonic_tol) | (np.abs(ratio / 3 - 1) <= harmonic_tol))
                       & weaker).any(axis=1)
        peaks = peaks[~is_harmonic]
    return peaks


def _predict_ridge_freq(ridge, t, max_slope_hz):
    f, fr = ridge["freq_hz"], ridge["frames"]
    if len(f) < 3:
        return f[-1]
    slope = np.clip((f[-1] - f[-3]) / (fr[-1] - fr[-3]), -max_slope_hz, max_slope_hz)
    return f[-1] + slope * (t - fr[-1])


def track_dual_ridges(magnitude, freqs, active, min_snr_db=15, rel_amp=0.5, min_sep_hz=3000,
                      edge_margin_hz=1000, harmonic_tol=0.04, max_step_hz=5000, max_gap=1, min_frames=3):
    from scipy.optimize import linear_sum_assignment

    snr = background_snr_db(magnitude, freqs)
    open_ridges, closed = [], []
    for t in range(magnitude.shape[1]):
        peaks = (frame_peaks(magnitude[:, t], snr[:, t], freqs, min_snr_db, rel_amp, min_sep_hz,
                             edge_margin_hz, harmonic_tol) if active[t] else np.array([], dtype=int))
        still_open = []
        for r in open_ridges:
            (still_open if t - r["frames"][-1] <= max_gap + 1 else closed).append(r)
        open_ridges = still_open

        matched = set()
        if len(peaks) and open_ridges:
            predicted = np.array([_predict_ridge_freq(r, t, max_step_hz) for r in open_ridges])
            cost = np.abs(predicted[:, None] - freqs[peaks][None, :])
            rows, cols = linear_sum_assignment(np.where(cost <= max_step_hz, cost, 1e12))
            for i, j in zip(rows, cols):
                if cost[i, j] <= max_step_hz:
                    r = open_ridges[i]
                    r["frames"].append(t); r["freq_hz"].append(freqs[peaks[j]])
                    r["amplitude"].append(magnitude[peaks[j], t])
                    matched.add(j)
        for j, p in enumerate(peaks):
            if j not in matched:
                open_ridges.append(dict(frames=[t], freq_hz=[freqs[p]], amplitude=[magnitude[p, t]]))
    closed += open_ridges

    ridges = [{k: np.asarray(v) for k, v in r.items()} for r in closed if len(r["frames"]) >= min_frames]
    return sorted(ridges, key=lambda r: r["frames"][0])


def extract_dual_ridges(audio_path, freq_min=20000, freq_max=100000, n_fft=1024, hop_length=128,
                        entropy_threshold=0.85, **tracker_kwargs):
    times, freqs, mag, active = ridge_spectrogram(audio_path, freq_min, freq_max, n_fft, hop_length,
                                                  entropy_threshold)
    ridges = track_dual_ridges(mag, freqs, active, **tracker_kwargs) if mag.shape[0] >= 2 else []
    for r in ridges:
        r["time_s"] = times[r["frames"]]
    return dict(times=times, freqs=freqs, mag=mag, active=active, ridges=ridges)


def get_dual_freq_traj(
    audio_path,
    freq_min=20000,
    freq_max=125000,
    n_fft=1024,
    hop_length=128,
    entropy_threshold=0.85,
    min_active_bins=2,
):
    times, freqs, magnitude = get_spectrogram(
        audio_path,
        n_fft=n_fft,
        hop_length=hop_length,
    )

    freq_mask = (
        (freqs >= freq_min)
        & (freqs <= freq_max)
    )

    freqs_usv = freqs[freq_mask]
    mag_usv = magnitude[freq_mask, :]

    empty = np.full(len(times), np.nan)
    inactive = np.zeros(len(times), dtype=bool)

    if mag_usv.size == 0:
        return (
            times,
            empty.copy(),
            empty.copy(),
            empty.copy(),
            empty.copy(),
            inactive.copy(),
            inactive.copy(),
        )

    detected_bins = _entropy_activity(mag_usv, entropy_threshold, min_active_bins)

    # Convert the USV spectrogram to decibels
    magnitude_db = librosa.amplitude_to_db(
        mag_usv,
        ref=np.max,
    )

    # Estimate background noise at each frequency
    noise_floor_db = np.percentile(
        magnitude_db,
        20,
        axis=1,
    )

    multiple_peak_frames = 0
    current_run = 0
    longest_run = 0

    active_frame_count = np.sum(detected_bins)

    dual_frame_mask = np.zeros(len(times), dtype=bool)

    for t in range(len(times)):
        if not detected_bins[t]:
            current_run = 0
            continue

        peaks, _ = find_peaks(mag_usv[:, t])

        if len(peaks) < 2:
            current_run = 0
            continue

        db_above_noise = (
            magnitude_db[peaks, t]
            - noise_floor_db[peaks]
        )

        # Peaks must be at least 10 dB above background
        peaks = peaks[db_above_noise >= 10]

        if len(peaks) < 2:
            current_run = 0
            continue

        # Sort peaks from strongest to weakest
        order = np.argsort(
            magnitude_db[peaks, t]
        )[::-1]

        peaks = peaks[order]
        strongest_peak = peaks[0]

        second_ridge_found = False

        for second_peak in peaks[1:]:
            separation = abs(
                freqs_usv[second_peak]
                - freqs_usv[strongest_peak]
            )

            amplitude_difference = (
                magnitude_db[strongest_peak, t]
                - magnitude_db[second_peak, t]
            )

            if (
                separation >= 10000
                and amplitude_difference <= 12
            ):
                second_ridge_found = True
                break

        if second_ridge_found:
            dual_frame_mask[t] = True
            multiple_peak_frames += 1
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0
    dual_frame_mask = binary_opening(
        dual_frame_mask,
        structure=np.ones(3),
    )

    dual_frame_mask = binary_closing(
        dual_frame_mask,
        structure=np.ones(30),
    )

    minimum_multiple_frames = max(
        6,
        int(0.20 * active_frame_count),
    )

    has_multiple_ridges = (
        multiple_peak_frames >= minimum_multiple_frames
        and longest_run >= 6
    )

    print(
        "Multiple-ridge detection:",
        has_multiple_ridges,
        "| frames:",
        multiple_peak_frames,
        "| longest run:",
        longest_run,
    )

    # Use the original MFT method for ordinary single-ridge calls
    if not has_multiple_ridges:
        main_freq, main_amplitude = track_ridge_tfridge_like(
            magnitude=mag_usv,
            freqs=freqs_usv,
            active_bins=detected_bins,
            top_k=12,
            jump_penalty=0.03,
            max_jump_hz=None,
        )

        main_active = np.isfinite(main_freq)

        top_freq = np.full(len(times), np.nan)
        top_amplitude = np.full(len(times), np.nan)
        top_active = np.zeros(len(times), dtype=bool)

        return (
            times,
            main_freq,       # Stored in the bottom/main position
            main_amplitude,
            top_freq,
            top_amplitude,
            main_active,
            top_active,
        )

    bottom_freq, bottom_amplitude = (
        track_bottom_ridge_tfridge_like(
            magnitude=mag_usv,
            freqs=freqs_usv,
            active_bins=detected_bins & dual_frame_mask,
            threshold_above_noise_db=15,
            noise_percentile=20,
            branch_preference_db=25,
            top_k=12,
            jump_penalty=0.15,
        )
    )


    top_freq, top_amplitude = (
        track_top_ridge_tfridge_like(
            magnitude=mag_usv,
            freqs=freqs_usv,
            active_bins=detected_bins,
            bottom_freq_traj=bottom_freq,
            threshold_above_noise_db=10,
            noise_percentile=20,
            branch_preference_db=0,
            min_separation_hz=2000,
            top_k=12,
            jump_penalty=0.8,
        )
    ) 
    _remove_downward_excursions(top_freq, top_amplitude, 35)

    # Connect the surrounding upper-ridge sections
    top_freq = (
        pd.Series(top_freq)
        .interpolate(limit=35, limit_area="inside")
        .to_numpy()
    )


    freq = bottom_freq.copy()
    amplitude = bottom_amplitude.copy()
    i = 1

    while i < len(freq) - 1:
        if not (
            np.isfinite(freq[i - 1])
            and np.isfinite(freq[i])
        ):
            i += 1
            continue

        baseline = freq[i - 1]

        if abs(freq[i] - baseline) <= 15000:
            i += 1
            continue

        start = i
        j = i + 1

        while (
            j < len(freq)
            and j - start <= 4
            and np.isfinite(freq[j])
            and abs(freq[j] - baseline) > 5000
        ):
            j += 1

        if (
            j < len(freq)
            and j - start <= 4
            and np.isfinite(freq[j])
            and abs(freq[j] - baseline) <= 5000
        ):
            freq[start:j] = np.nan
            amplitude[start:j] = np.nan

        i = max(j, i + 1)

    bottom_freq, bottom_amplitude = freq, amplitude

    # Remove bottom points that actually belong to the top trajectory
    bottom_is_top = (
        np.isfinite(bottom_freq)
        & np.isfinite(top_freq)
        & ((top_freq - bottom_freq) < 8000)
    )

    bottom_freq[bottom_is_top] = np.nan
    bottom_amplitude[bottom_is_top] = np.nan

    _remove_downward_excursions(bottom_freq, bottom_amplitude, 6)

    bottom_active = np.isfinite(bottom_freq)
    top_active = np.isfinite(top_freq)

    return (
        times,
        bottom_freq,
        bottom_amplitude,
        top_freq,
        top_amplitude,
        bottom_active,
        top_active,
    )

def _remove_downward_excursions(freq, amplitude, max_frames):
    changes = np.diff(freq)
    drops = np.flatnonzero(changes < -10000) + 1
    rises = np.flatnonzero(changes > 10000) + 1
    for start in drops:
        ends = rises[(rises > start) & (rises - start <= max_frames)]
        if ends.size:
            end = ends[0]
            freq[start:end] = np.nan
            amplitude[start:end] = np.nan


def _masked_contour(times, freq, amplitude, active):
    times = times[active]
    return {
        "time_s": times,
        "frequency_hz": freq[active],
        "amplitude": amplitude[active],
        "duration_s": times[-1] - times[0],
    }


def export_dual_mft_pickle(audio_files, output_file):
    contours = {}
    for audio_path in audio_files:
        (
            times,
            bottom_freq,
            bottom_amplitude,
            top_freq,
            top_amplitude,
            bottom_active,
            top_active,
        ) = get_dual_freq_traj(audio_path)

        if np.sum(bottom_active) < 2:
            continue

        has_top = np.sum(top_active) >= 2
        contours[Path(audio_path).stem] = {
            "has_multiple_ridges": has_top,
            "bottom_or_main": _masked_contour(times, bottom_freq, bottom_amplitude, bottom_active),
            "top": _masked_contour(times, top_freq, top_amplitude, top_active) if has_top else None,
        }
    Path(output_file).parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with open(output_file, "wb") as f:
        pickle.dump(contours, f)

    return output_file

def _jump_removed_contours(audio_files, threshold, tracker="main", anchor="first", frozen=False,
                           tracks=None, min_good_frames=10):

    import jump_analysis.remove_jumps as rj  
    clean_fn = rj.remove_jumps_track_frozen if frozen else rj.remove_jumps_track
    if tracks is None:
        tracks = rj.extract_tracks(audio_files, tracker=tracker, min_good_frames=min_good_frames, save_as=None)

    contours = {}
    for key, t in tracks.items():
        raw = np.asarray(t["frequency_hz"], dtype=float)
        f_clean, jump_idx = clean_fn(raw, threshold, anchor=anchor)
        keep = np.isfinite(f_clean)
        if keep.sum() < 2:
            continue
        times = np.asarray(t["time_s"])
        contours[key] = {
            "time_s": times[keep],
            "frequency_hz": f_clean[keep],
            "frequency_raw_hz": raw[keep],
            "amplitude": np.asarray(t["amplitude"])[keep],
            "duration_s": times[keep][-1] - times[keep][0],
            "jump_times_s": times[jump_idx],
            "n_jumps": len(jump_idx),
        }
        if "call_amplitude" in t:
            contours[key]["call_amplitude"] = np.asarray(t["call_amplitude"])[keep]
    return contours


#pkl version
def export_jump_removed_pickle(audio_files, output_file, threshold, **kwargs):
    contours = _jump_removed_contours(audio_files, threshold, **kwargs)
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "wb") as f:
        pickle.dump(contours, f)
    return output_file


#csv version -> one row per frame
def export_jump_removed_csv(audio_files, output_file, threshold, **kwargs):
    contours = _jump_removed_contours(audio_files, threshold, **kwargs)
    df = pd.concat(
        [pd.DataFrame({
            "file": key,
            "time_s": c["time_s"],
            "frequency_hz": c["frequency_hz"],
            "frequency_raw_hz": c["frequency_raw_hz"],
            "amplitude": c["amplitude"],
            "is_jump": np.isin(c["time_s"], c["jump_times_s"]),
            **({"call_amplitude": c["call_amplitude"]} if "call_amplitude" in c else {}),
        }) for key, c in contours.items()],
        ignore_index=True,
    )
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)
    return output_file
