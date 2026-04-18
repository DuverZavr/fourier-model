
from spectral_analysis import load_and_preprocess, load_and_preprocess_new, compute_amplitudes_phases_fft, \
    compute_least_squares_params, estimate_global_shift
from spectral_analysis import compute_fft
from spectral_analysis import compute_frequencies
from spectral_analysis import cluster_peaks
from tidal_model import model
from scipy.signal import find_peaks
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


if __name__ == '__main__':
    sampling_period_days = 1 / 144  # 10 min
    t = np.arange(0, 60, sampling_period_days)  # 60 days

    true_frequencies = np.array([1.932, 2.0, 0.93])
    true_amplitudes = np.array([2.0, 0.5, 0.2])
    true_phases = np.array([1.0, -2.0, 0.5])

    signal_clean = np.zeros_like(t)

    for A, f, phi in zip(true_amplitudes, true_frequencies, true_phases):
        signal_clean += A * np.cos(2 * np.pi * f * t + phi)

    noise_level = 0.2  # try 0.1, 0.2, 0.4
    signal_noisy = signal_clean + noise_level * np.random.randn(len(t))

    X = compute_fft(signal_noisy)
    frequencies = compute_frequencies(len(signal_noisy), sampling_period_days)
    magnitudes = np.abs(X)

    mask = (frequencies > 0) & (frequencies < 5)
    frequencies_pos = frequencies[mask]
    magnitudes_pos = magnitudes[mask]

    magnitudes_pos /= np.max(magnitudes_pos)

    from scipy.signal import find_peaks

    threshold = 0.01 * np.max(magnitudes_pos)
    peaks, _ = find_peaks(magnitudes_pos, height=threshold)

    peak_freqs = frequencies_pos[peaks]
    peak_mags = magnitudes_pos[peaks]

    idx = np.argsort(peak_mags)[::-1]
    peak_freqs = peak_freqs[idx]

    K = 5
    dominant_freqs = peak_freqs[:K]

    t_series = pd.Series(t)

    amps, phases = compute_least_squares_params(
        t_series,
        signal_noisy,
        dominant_freqs
    )

    print("TRUE vs ESTIMATED\n")

    for f_true, A_true, phi_true in zip(true_frequencies, true_amplitudes, true_phases):
        print(f"True f={f_true}, A={A_true}, phi={phi_true}")

    print("\nEstimated:\n")

    for f, A, phi in zip(dominant_freqs, amps, phases):
        print(f"Est f={f:.4f}, A={A:.4f}, phi={phi:.4f}")

    reconstructed = np.zeros_like(t)

    for A, f, phi in zip(amps, dominant_freqs, phases):
        reconstructed += A * np.cos(2 * np.pi * f * t + phi)

    rmse = np.sqrt(np.mean((signal_clean - reconstructed) ** 2))
    print("Reconstruction RMSE (clean):", rmse)