# here i am applying griffin lim algorithm .

import os
import librosa
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

os.makedirs("output", exist_ok = True)

# Load audio
audio, sr = librosa.load("sample.wav", sr=None)

# STFT parameters
n_fft = 1024
hop_length = 256
win_length = 1024

# calculate original STFT
D = librosa.stft(
    audio,
    n_fft = n_fft,
    hop_length = hop_length,
    win_length = win_length,
    window = "hann"
)

# Keep only magnitude
magnitude = np.abs(D)

# Reconstruct using Griffin-Lim
reconstructed = librosa.griffinlim(
    magnitude,
    n_iter= 64,
    hop_length = hop_length,
    win_length = win_length,
    n_fft = n_fft,
    window = "hann",
    length = len(audio),
    rng = 42
)

# Calculate reconstruction error
error = audio - reconstructed


rmse = np.sqrt(np.mean(error**2))

print("GRIFFIN-LIM ANALYSIS")
print("Original Audio Shape:", reconstructed.shape)
print("RMSE", rmse)

# Save reconstructed audio
sf.write(
    "output/griffin_lim_audio.wav",
    reconstructed,
    sr
)

# Plot Waveforms 
time = np.arange(len(audio))/sr
plt.figure(figsize=(12,7))
plt.subplot(2,1,1)
plt.plot(time,audio)
plt.title("Original audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(time, reconstructed)
plt.title("Griffin-Lim Reconstructed Audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid()

plt.tight_layout()

plt.savefig(
    "output/griffin_lim_comparison.png",
    dpi=300
)


plt.show()

print("Griffin-Lim reconstruction completed!")
