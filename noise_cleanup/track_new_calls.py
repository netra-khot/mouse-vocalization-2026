import sys, time, pickle, random
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "data_prep"))
import jump_analysis.remove_jumps as rj

OUT = ROOT / "noise_cleanup" / "new_tracks"
CHUNK, SEED = 500, 0


def check():
    ref = pd.read_csv(ROOT / "jump_analysis" / "jump_removed.csv")
    names = ref.file.drop_duplicates().head(5).tolist()
    wavs = [next((ROOT / "data" / "test").glob(n + ".*")) for n in names]
    tracks = rj.extract_tracks(wavs, save_as=None)
    for n in names:
        f = np.asarray(tracks[n]["frequency_hz"], float)
        ok = np.isfinite(f)
        r = ref[ref.file == n]
        same = len(r) == ok.sum() and np.allclose(r.frequency_raw_hz.to_numpy(), f[ok])
        print(n, "matches" if same else "DIFFERENT", len(r), int(ok.sum()))


def run(n):
    OUT.mkdir(exist_ok=True)
    wavs = sorted((ROOT / "data" / "train").glob("DBA_*.WAV"))
    print(len(wavs), "DBA training files found")
    random.Random(SEED).shuffle(wavs)
    if n != "all":
        wavs = wavs[:int(n)]
    chunk_files = []
    for i in range(0, len(wavs), CHUNK):
        cf = OUT / f"chunk_{n}_{i // CHUNK:04d}.pkl"
        chunk_files.append(cf)
        if cf.exists():
            continue
        t0 = time.time()
        rj.extract_tracks(wavs[i:i + CHUNK], save_as=str(cf))
        print(f"chunk {i // CHUNK} done, {len(wavs[i:i + CHUNK])} files in {time.time() - t0:.0f} s", flush=True)
    parts = []
    for cf in chunk_files:
        for name, t in pickle.load(open(cf, "rb")).items():
            f = np.asarray(t["frequency_hz"], float)
            ok = np.isfinite(f)
            if ok.sum() >= 2:
                parts.append(pd.DataFrame({"file": name, "time_s": np.asarray(t["time_s"])[ok],
                                           "frequency_raw_hz": f[ok], "amplitude": np.asarray(t["amplitude"])[ok]}))
    out_csv = ROOT / "noise_cleanup" / f"new_tracks_raw_{n}.csv"
    pd.concat(parts, ignore_index=True).to_csv(out_csv, index=False)
    print("wrote", out_csv, "with", len(parts), "calls")


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else run(sys.argv[1])