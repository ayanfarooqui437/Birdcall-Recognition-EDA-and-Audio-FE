# %% [markdown]
# # Birdcall Recognition: EDA and Audio Feature Extraction
#
# **What this notebook does**
# 1. Looks at the spreadsheet that describes the bird recordings (this is called *EDA*, exploratory data analysis).
# 2. Turns sound into numbers and pictures (this is called *feature extraction*, or *FE*).
#
# **No data? No problem.** If the Kaggle files are not found, the notebook switches to *demo mode*:
# it makes a small fake spreadsheet and synthetic "bird" sounds, so every cell still runs.
# To use the real data, put the competition files in `data/birdsong-recognition/` (or run on Kaggle).
#
# This notebook only *prepares* data. It does not train an AI model.

# %% [markdown]
# ## 1. Setup

# %%
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import librosa
import librosa.display

try:
    import plotly.express as px
except ImportError:
    px = None  # the world map will be skipped

try:
    from IPython.display import Audio, display
except ImportError:
    Audio = None  # audio players will be skipped

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")

# %%
# Where is the data? The first folder that contains train.csv wins.
CANDIDATE_DIRS = [
    Path("/kaggle/input/birdsong-recognition"),
    Path("data/birdsong-recognition"),
    Path("../input/birdsong-recognition"),
]
DATA_DIR = next((p for p in CANDIDATE_DIRS if (p / "train.csv").exists()), None)
DEMO_MODE = DATA_DIR is None

SR = 22050  # samples per second used when loading audio

print("DEMO MODE (fake data)" if DEMO_MODE else f"Using real data in {DATA_DIR}")

# %% [markdown]
# ## 2. The spreadsheet (`train.csv`)
#
# Each row describes one recording: which bird, where, when, how long.

# %%
def make_demo_metadata(n=400, seed=7):
    """Build a small fake spreadsheet with the same column names as the real one."""
    rng = np.random.default_rng(seed)
    species = {
        "amered": "American Redstart",
        "cangoo": "Canada Goose",
        "haiwoo": "Hairy Woodpecker",
        "pingro": "Pine Grosbeak",
        "vesspa": "Vesper Sparrow",
    }
    codes = rng.choice(list(species), size=n)
    dates = pd.to_datetime("2013-01-01") + pd.to_timedelta(rng.integers(0, 365 * 6, n), unit="D")
    date_text = pd.Series(dates.strftime("%Y-%m-%d"))
    date_text[rng.choice(n, 12, replace=False)] = "0000-00-00"  # the real data has unknown dates too

    lat = pd.Series(rng.uniform(20, 60, n).round(3).astype(str))
    lon = pd.Series(rng.uniform(-125, -70, n).round(3).astype(str))
    unknown = rng.choice(n, 15, replace=False)
    lat[unknown] = "Not specified"
    lon[unknown] = "Not specified"

    return pd.DataFrame({
        "ebird_code": codes,
        "species": [species[c] for c in codes],
        "filename": [f"XC{i:06d}.mp3" for i in range(n)],
        "date": date_text,
        "duration": rng.integers(5, 700, n),
        "pitch": rng.choice(["Not specified", "level", "increasing", "decreasing"], n, p=[0.6, 0.2, 0.1, 0.1]),
        "type": rng.choice(["call", "song", "flight call", "alarm call, call", "call, song"], n),
        "elevation": rng.choice(["0 m", "5 m", "10 m", "100 m", "1000 m", "Not specified"], n),
        "bird_seen": rng.choice(["yes", "no"], n, p=[0.7, 0.3]),
        "country": rng.choice(["United States", "Canada", "Mexico", "Spain"], n, p=[0.6, 0.2, 0.15, 0.05]),
        "latitude": lat,
        "longitude": lon,
        "file_type": rng.choice(["mp3", "wav"], n, p=[0.95, 0.05]),
    })


train = make_demo_metadata() if DEMO_MODE else pd.read_csv(DATA_DIR / "train.csv")

print(f"{len(train):,} recordings, {train.shape[1]} columns, {train['species'].nunique()} species")
train.head()

# %%
def plot_counts(values, title, top=None, order=None, sort_index=False, rotate=0, figsize=(12, 4)):
    """Draw a bar chart showing how often each value appears in `values`."""
    counts = values.dropna().astype(str).value_counts()
    if sort_index:
        counts = counts.sort_index()
    if top:
        counts = counts.head(top)
    if order is not None:
        counts = counts.reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(counts.index, counts.values, color=sns.color_palette("husl", len(counts)))
    ax.bar_label(ax.containers[0], padding=2)
    ax.set_title(title, fontsize=14)
    ax.set_ylabel("Number of recordings")
    ax.tick_params(axis="x", rotation=rotate)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### 2.1 When were the recordings made?
# Dates like `0000-00-00` mean "unknown". They become empty values (`NaT`) instead of fake years.

# %%
dates = pd.to_datetime(train["date"], format="%Y-%m-%d", errors="coerce")
train["year"] = dates.dt.year.astype("Int64")
train["month"] = dates.dt.month.astype("Int64")
train["day_of_month"] = dates.dt.day.astype("Int64")

print(f"Unknown dates: {dates.isna().sum():,}")
plot_counts(train["year"], "Recordings per year", sort_index=True, rotate=90)
plot_counts(train["month"], "Recordings per month", order=[str(m) for m in range(1, 13)])

# %% [markdown]
# ### 2.2 What kind of sound is it?
# The `type` column is messy: one cell can hold several labels such as `"alarm call, call"`.
# We split them apart, clean them, then count.

# %%
plot_counts(train["pitch"], "Pitch (how high or low the tone is)", rotate=20)

song_types = (
    train["type"].dropna()
    .str.split(",").explode()
    .str.strip().str.lower()
    .replace({"calls": "call"})
)
plot_counts(song_types, "Top 15 song types", top=15, rotate=45)

# %% [markdown]
# ### 2.3 Where was the bird?

# %%
plot_counts(train["elevation"], "Top 15 elevations", top=15, rotate=45)
plot_counts(train["bird_seen"], "Was the bird seen while recording?", figsize=(6, 4))
plot_counts(train["country"], "Top 15 countries", top=15, rotate=45)

# %% [markdown]
# ### 2.4 World maps

# %%
if px is None:
    print("plotly is not installed, so the country map is skipped (pip install plotly).")
else:
    per_country = train["country"].value_counts().rename_axis("country").reset_index(name="recordings")
    fig = px.choropleth(
        per_country, locations="country", locationmode="country names",
        color="recordings", color_continuous_scale="Teal", title="Recordings per country",
    )
    fig.show()

# %%
# A simple dot map (no extra map library needed). "Not specified" becomes empty and is dropped.
coords = pd.DataFrame({
    "lat": pd.to_numeric(train["latitude"], errors="coerce"),
    "lon": pd.to_numeric(train["longitude"], errors="coerce"),
}).dropna()

fig, ax = plt.subplots(figsize=(12, 6))
ax.scatter(coords["lon"], coords["lat"], s=6, alpha=0.4)
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_title(f"Where recordings were made ({len(coords):,} with coordinates)")
plt.show()

# %% [markdown]
# ### 2.5 How long are the recordings, and what format?

# %%
duration_labels = ["<=100", "100-200", "200-300", "300-400", "400-500", ">500"]
duration_band = pd.cut(
    train["duration"], bins=[0, 100, 200, 300, 400, 500, np.inf], labels=duration_labels
)
plot_counts(duration_band, "Recording length (seconds)", order=duration_labels)
plot_counts(train["file_type"], "File types", figsize=(6, 4))

# %% [markdown]
# ## 3. The audio
#
# A computer cannot "hear". A sound is stored as a long list of numbers, one for each tiny
# moment (here 22,050 numbers per second). Everything below starts from that list, called `y`.

# %%
def normalise(x):
    """Squeeze values into the range 0 to 1 so different features can share one plot."""
    x = np.asarray(x, dtype=float)
    span = x.max() - x.min()
    return (x - x.min()) / span if span else np.zeros_like(x)


def synth_bird(code, seconds=5.0, sr=SR):
    """Make a fake 'bird': repeated pitch sweeps. Used only in demo mode."""
    # code -> (start Hz, end Hz, chirps per second)
    settings = {
        "amered": (3000, 5500, 6),
        "cangoo": (500, 900, 2),
        "haiwoo": (1500, 2500, 12),
        "pingro": (2000, 3500, 4),
        "vesspa": (4000, 2500, 8),
    }
    f_start, f_end, rate = settings[code]
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False)
    position = (t * rate) % 1.0                       # where we are inside each chirp, 0..1
    frequency = f_start + (f_end - f_start) * position
    phase = 2 * np.pi * np.cumsum(frequency) / sr
    fade = np.sin(np.pi * position) ** 2              # each chirp fades in and out
    noise = 0.01 * np.random.default_rng(0).standard_normal(t.size)
    y = 0.6 * fade * np.sin(phase) + noise
    silence = np.zeros(sr // 2)                       # half a second of silence at both ends
    return np.concatenate([silence, y, silence]).astype(np.float32)


def load_sample(code, seed=33):
    """Return (audio numbers, sample rate) for one random recording of this species."""
    if DEMO_MODE:
        return synth_bird(code), SR
    row = train[train["ebird_code"] == code].sample(1, random_state=seed).iloc[0]
    path = DATA_DIR / "train_audio" / row["ebird_code"] / row["filename"]
    return librosa.load(path, sr=SR)


NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
HOP = 512      # step between analysis windows
N_FFT = 2048   # size of each analysis window


def analyse(y, sr):
    """Compute the feature arrays (for plots) and a summary of single numbers (for tables)."""
    stft = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    spec_db = librosa.amplitude_to_db(stft, ref=np.max)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)[0]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)
    harmonic, percussive = librosa.effects.hpss(y)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr, hop_length=HOP)
    zero_crossings = int(librosa.zero_crossings(y, pad=False).sum())

    h_energy, p_energy = float(np.sum(harmonic**2)), float(np.sum(percussive**2))
    arrays = {
        "spec_db": spec_db, "mel_db": mel_db, "centroid": centroid,
        "rolloff": rolloff, "chroma": chroma, "harmonic": harmonic, "percussive": percussive,
    }
    summary = {
        "duration_s": round(len(y) / sr, 2),
        "zero_crossings": zero_crossings,
        "centroid_mean_hz": round(float(centroid.mean()), 1),
        "rolloff_mean_hz": round(float(rolloff.mean()), 1),
        "tonal_share": round(h_energy / (h_energy + p_energy + 1e-12), 3),
        "tempo_bpm": round(float(np.atleast_1d(tempo)[0]), 1),
        "strongest_note": NOTE_NAMES[int(chroma.mean(axis=1).argmax())],
    }
    return arrays, summary

# %% [markdown]
# ### 3.1 Load five sample species and trim the silence

# %%
SAMPLE_CODES = ["amered", "cangoo", "haiwoo", "pingro", "vesspa"]

samples = {}
for code in SAMPLE_CODES:
    y, sr = load_sample(code)
    y_trimmed, _ = librosa.effects.trim(y)   # cut silence at the start and end
    samples[code] = (y_trimmed, sr)
    print(f"{code}: {len(y_trimmed):,} numbers = {len(y_trimmed) / sr:.1f} seconds at {sr:,} per second")
    if Audio is not None:
        display(Audio(y_trimmed, rate=sr))

# %%
results = {code: analyse(y, sr) for code, (y, sr) in samples.items()}

# %% [markdown]
# ### 3.2 Sound waves
# Height = loudness, left to right = time.

# %%
fig, axes = plt.subplots(len(samples), 1, figsize=(12, 9), sharex=True)
for ax, (code, (y, sr)) in zip(axes, samples.items()):
    librosa.display.waveshow(y, sr=sr, ax=ax, color="#4300FF")
    ax.set_ylabel(code)
fig.suptitle("Sound waves", fontsize=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3.3 Spectrogram: a picture of sound
# Time runs left to right, pitch runs bottom to top, brightness is loudness.
# Each species draws its own pattern, a little like a fingerprint.

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()
for ax, (code, (y, sr)) in zip(axes, samples.items()):
    img = librosa.display.specshow(
        results[code][0]["spec_db"], sr=sr, hop_length=HOP,
        x_axis="time", y_axis="log", cmap="cool", ax=ax,
    )
    ax.set_title(code)
axes[-1].axis("off")
fig.colorbar(img, ax=axes.tolist(), format="%+2.0f dB")
fig.suptitle("Spectrogram", fontsize=14)
plt.show()

# %% [markdown]
# ### 3.4 Mel spectrogram
# The same picture, with the pitch axis stretched the way human ears hear it.

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.ravel()
for ax, (code, (y, sr)) in zip(axes, samples.items()):
    img = librosa.display.specshow(
        results[code][0]["mel_db"], sr=sr, hop_length=HOP,
        x_axis="time", y_axis="mel", cmap="rainbow", ax=ax,
    )
    ax.set_title(code)
axes[-1].axis("off")
fig.colorbar(img, ax=axes.tolist(), format="%+2.0f dB")
fig.suptitle("Mel spectrogram", fontsize=14)
plt.show()

# %% [markdown]
# ### 3.5 More features
# - **Spectral centroid**: is the sound mostly high or low?
# - **Spectral rolloff**: the pitch below which 85% of the energy sits.

# %%
code = "cangoo"
y, sr = samples[code]
arrays = results[code][0]
times = librosa.frames_to_time(np.arange(len(arrays["centroid"])), sr=sr, hop_length=HOP)

fig, ax = plt.subplots(figsize=(12, 4))
librosa.display.waveshow(y, sr=sr, alpha=0.4, color="#A300F9", ax=ax)
ax.plot(times, normalise(arrays["centroid"]), color="#FFB100", lw=2, label="Spectral centroid")
ax.plot(times, normalise(arrays["rolloff"]), color="#00A878", lw=2, label="Spectral rolloff")
ax.legend()
ax.set_title(f"Centroid and rolloff: {code}")
plt.show()

# %%
# Tonal (harmonic) versus noisy (percussive) parts of the sound.
code = "haiwoo"
arrays = results[code][0]

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(arrays["percussive"], color="#FFB100", alpha=0.7, label="Percussive (noisy)")
ax.plot(arrays["harmonic"], color="#A300F9", alpha=0.7, label="Harmonic (tonal)")
ax.legend()
ax.set_title(f"Harmonic and percussive parts: {code}")
plt.show()

# %%
# Chroma: how much of each of the 12 musical notes is present.
code = "vesspa"
y, sr = samples[code]

fig, ax = plt.subplots(figsize=(12, 4))
img = librosa.display.specshow(
    results[code][0]["chroma"], sr=sr, hop_length=HOP, x_axis="time", y_axis="chroma", cmap="twilight", ax=ax
)
fig.colorbar(img, ax=ax)
ax.set_title(f"Chroma: {code}")
plt.show()

# %% [markdown]
# ### 3.6 One row of numbers per recording
# This table is the real goal of feature extraction: each sound is now a short list of numbers
# that a machine learning model could learn from.

# %%
features = pd.DataFrame({code: summary for code, (_, summary) in results.items()}).T
features.index.name = "ebird_code"
features.to_csv("birdcall_features.csv")
features

# %% [markdown]
# ## 4. The extended (Xeno-canto) data
# Extra recordings uploaded by a Kaggle user. This cell counts files and compares them with the CSV.

# %%
def count_audio_files(folder):
    return sum(1 for _ in Path(folder).rglob("*.mp3"))


if DEMO_MODE:
    print("Demo mode: no extended data to check.")
else:
    root = DATA_DIR.parent
    parts = ["xeno-canto-bird-recordings-extended-a-m", "xeno-canto-bird-recordings-extended-n-z"]
    folders = [root / p for p in parts if (root / p).exists()]
    csv_path = root / parts[0] / "train_extended.csv"
    if not folders or not csv_path.exists():
        print("Extended datasets not found; add them to the notebook inputs to run this check.")
    else:
        extended = pd.read_csv(csv_path)
        files = sum(count_audio_files(f) for f in folders)
        print(f"{len(extended):,} rows in train_extended.csv and {files:,} audio files on disk")

# %% [markdown]
# ## 5. What next?
# - Features exist, but nothing is learned yet. The next step is a model that reads these
#   numbers (or the spectrogram pictures) and guesses the species.
# - The same recipe (sound, numbers, picture, features) is the starting point for the voice project.
