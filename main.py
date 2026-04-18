# Main file
# Runs the full pipeline
# load data
# preprocess
# compute FFT
# plot spectrum
# build model
# predict water level

from spectral_analysis import load_and_preprocess, load_and_preprocess_new, compute_amplitudes_phases_fft, compute_least_squares_params
from spectral_analysis import compute_fft
from spectral_analysis import compute_frequencies
from spectral_analysis import cluster_peaks
from tidal_model import model
from scipy.signal import find_peaks
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


if __name__ == '__main__':

    filepath = "walsoorden2004-2024.csv"

    # signal, sampling_period_minutes = load_and_preprocess(filepath)

    full_df = pd.read_csv(filepath, sep=';')
    full_df['DATE TIME'] = pd.to_datetime(full_df['DATE TIME'])

    end_date = full_df['DATE TIME'].max()
    start_date_last_year = end_date - pd.DateOffset(years=1)

    signal, sampling_period_minutes, time = load_and_preprocess_new(
        filepath,
        start_date=start_date_last_year,
        end_date=end_date
    )

    # Global reference point of time
    global_t0 = pd.Timestamp("2004-01-01")

    print("Signal length:", len(signal))
    print("Sampling interval (minutes):", sampling_period_minutes)
    print("Min water level:", signal.min())
    print("Max water level:", signal.max())

    plt.plot(signal[:3000])
    plt.title("Water level signal (first 3000 samples)")
    plt.xlabel("Sample index")
    plt.ylabel("Water level (m)")
    plt.show()

    # Frequency components
    X = compute_fft(signal)

    print("FFT computed.")
    print("Number of frequency bins:", len(X))

    sampling_period_days = 1 / 144
    # t = np.arange(len(signal)) * sampling_period_days
    t = (time - global_t0).dt.total_seconds() / (24 * 3600)
    samples_amount = len(signal)
    frequencies = compute_frequencies(samples_amount, sampling_period_days)
    magnitudes = np.abs(X)

    # Only positive frequencies and frequencies less than 5 cycles a day
    restriction = (frequencies > 0) & (frequencies < 5)

    frequencies_pos = frequencies[restriction]
    magnitudes_pos = magnitudes[restriction]
    # Normalized magnitudes for easier comparison
    magnitudes_pos = magnitudes_pos / np.max(magnitudes_pos)

    # Plot the frequency vs magnitutde spectrum
    plt.figure()
    plt.plot(frequencies_pos, magnitudes_pos)
    plt.title("Frequency Spectrum")
    plt.xlabel("Frequency (cycles/day)")
    plt.ylabel("|X(f)|")
    plt.xlim(0, 5)
    plt.grid()
    plt.show()

    # Find the most dominant frequency
    k_max = np.argmax(magnitudes_pos)
    f_dominant = frequencies_pos[k_max]
    print("Dominant frequency:", f_dominant, "cycles/day")

    # Finding multiple dominant frequencies
    # removing weak frequencies from search with threshhold
    # (keeping frequencies above 5% of the most dominant one)
    # and distance
    threshold = 0.01 * np.max(magnitudes_pos)
    peaks, _ = find_peaks(magnitudes_pos, height=threshold, distance=1)
    peak_frequencies =  frequencies_pos[peaks]
    peak_magnitudes = magnitudes_pos[peaks]

    # sort by magnitude descending
    index = np.argsort(peak_magnitudes)[::-1]
    peak_frequencies = peak_frequencies[index]
    peak_magnitudes = peak_magnitudes[index]

    print("\nTop UNCLUSTERED dominant frequencies:")
    K_unclustered = min(10, len(peak_frequencies))  # show more for comparison
    for i in range(K_unclustered):
        print(f"{i + 1}: f = {peak_frequencies[i]:.6f} cycles/day, "
              f"|X| = {peak_magnitudes[i]:.2f}")

    # Selecting min(K, len(clustered_frequencies) first dominant frequencies + preventing picking 1.932 1.933 and 1.934 for instance via clustering
    # clustered_frequencies, clustered_magnitudes = cluster_peaks(peak_frequencies, peak_magnitudes, min_distance=0.03)
    # K = 10
    # K_real = min(K, len(clustered_frequencies))
    # dominant_frequencies = clustered_frequencies[:K_real]
    # dominant_magnitudes = clustered_magnitudes[:K_real]

    # No clustering
    K = 20
    K_real = min(K, len(peak_frequencies))
    dominant_frequencies = peak_frequencies[:K_real]
    dominant_magnitudes = peak_magnitudes[:K_real]

    # computing amplitudes and phases of dominant frequency components via FFT
    dominant_amplitudes_fft, dominant_phases_fft = compute_amplitudes_phases_fft(X, frequencies, dominant_frequencies)

    # computing amplitudes and phases of dominant frequency components via Least Squares
    dominant_amplitudes_ls, dominant_phases_ls = compute_least_squares_params(
        t, signal, dominant_frequencies
    )

    # print("\nTop CLUSTERED dominant frequencies:")
    # for i in range(K_real):
    #     print(f"{i + 1}: f = {dominant_frequencies[i]:.6f} cycles/day, "
    #           f"|X| = {dominant_magnitudes[i]:.2f}")

    print("\nFINAL top of dominant frequencies:")
    for i in range(K_real):
        print(f"{i + 1}: f = {dominant_frequencies[i]:.6f} cycles/day, "
              f"|X| = {dominant_magnitudes[i]:.2f}")

    print("\nAmplitudes and phases via FFT:")
    for i in range(len(dominant_frequencies)):
        print(f"{i + 1}: f = {dominant_frequencies[i]:.6f}, "
              f"A = {dominant_amplitudes_fft[i]:.4f}, "
              f"phi = {dominant_phases_fft[i]:.4f}")

    print("\nAmplitudes and phases via Least Squares:")
    for i in range(len(dominant_frequencies)):
        print(f"{i + 1}: f = {dominant_frequencies[i]:.6f}, "
              f"A = {dominant_amplitudes_ls[i]:.4f}, "
              f"phi = {dominant_phases_ls[i]:.4f}")

    # Plot with dominant frequencies highlighted
    plt.figure()
    plt.plot(frequencies_pos, magnitudes_pos, label="Spectrum")
    plt.scatter(dominant_frequencies, dominant_magnitudes,
                color='red', label="Selected Frequencies")
    plt.title("Dominant Frequencies")
    plt.xlabel("Frequency (cycles/day)")
    plt.ylabel("|X(f)|")
    plt.xlim(0, 5)
    plt.legend()
    plt.grid()
    plt.show()


    # VALIDATION

    # FOR FIRST 3000 SAMPLES

    # t = np.arange(len(signal)) * sampling_period_days
    t = (time - global_t0).dt.total_seconds() / (24 * 3600)
    model_signal = np.zeros_like(signal)
    # Using FFT parameters
    # for Amplitude, frequency, phase in zip(dominant_amplitudes_fft, dominant_frequencies, dominant_phases_fft):
    # Using Least Squares parameters
    for Amplitude, frequency, phase in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
        model_signal += Amplitude * np.cos(2 * np.pi * frequency * t + phase)

    error = signal - model_signal
    rmse = np.sqrt(np.mean(error ** 2))
    print()
    print("RMSE (Root Mean Squared Error):", rmse)
    corr = np.corrcoef(signal, model_signal)[0, 1]
    print("Correlation coefficient:", corr)
    print()

    plt.figure()
    plt.plot(signal[:3000], label="Real Water Signal")
    plt.plot(model_signal[:3000], label="Model", linestyle='--')
    plt.legend()
    plt.title("Model vs Real Signal")
    plt.show()

    N = 3 * 24 * 6  # 10min intervals for 3 days
    t_zoom = t[:N]
    plt.figure(figsize=(12, 5))
    plt.plot(t_zoom, signal[:N], label="Real signal")
    plt.plot(t_zoom, model_signal[:N], label="Model", linestyle='--')
    plt.title("Validation for first 3 days of 3000 samples")
    plt.xlabel("Time (days since start)")
    plt.ylabel("Water level (m)")
    plt.legend()
    plt.grid()

    plt.show()

    # PREDICTION

    def predict_day_max(date, start_date):
        times = np.linspace(0, 1, 300, endpoint=False)

        #20 years
        # t_base = (date - start_date).total_seconds() / (24 * 3600)

        # global
        t_base = (date - global_t0).total_seconds() / (24 * 3600)

        t_values = t_base + times

        # Using FFT parameters
        # values = model(t_values, dominant_frequencies, dominant_amplitudes_fft, dominant_phases_fft)

        # Using Least Squares parameters
        values = model(t_values, dominant_frequencies, dominant_amplitudes_ls, dominant_phases_ls)

        return np.max(values)


    df = pd.read_csv(filepath, sep=';')
    df['DATE TIME'] = pd.to_datetime(df['DATE TIME'])

    start_date = df['DATE TIME'].iloc[0]
    print(start_date)

    prediction_dates = [
        pd.Timestamp("2026-04-17"),
        pd.Timestamp("2026-04-18"),
        pd.Timestamp("2026-04-24"),
    ]

    for d in prediction_dates:
        peak = predict_day_max(d, start_date)
        print(d.date(), "-> max level:", peak, "| has time with water level above 1.5 meters:", peak >= 1.5)

    print("First date:", df['DATE TIME'].min())
    print("Last date:", df['DATE TIME'].max())



    # FOR 2 NEW MONTHS, FROM 11-04-2024 UP UNTIL 11-06-2024

    filepath2 = "20260318-1982.csv"
    df = pd.read_csv(filepath2, sep=';')
    df.columns = df.columns.str.strip()
    print(df.columns.tolist())

    df = df[['WAARNEMINGDATUM', 'WAARNEMINGTIJD', 'NUMERIEKEWAARDE']]
    df['DATETIME'] = pd.to_datetime(
        df['WAARNEMINGDATUM'] + ' ' + df['WAARNEMINGTIJD'],
        format='%d-%m-%Y %H:%M:%S'
    )

    signal_new = df['NUMERIEKEWAARDE'].astype(float)
    signal_new = signal_new / 100  # into meters
    # t_new = (df['DATETIME'] - start_date).dt.total_seconds() / (24 * 3600)
    t_new = (df['DATETIME'] - global_t0).dt.total_seconds() / (24 * 3600)


    # Fixing phase drift
    shifts = np.linspace(-1, 1, 200)  # days
    best_shift = 0
    best_rmse = np.inf

    for shift in shifts:
        model_tmp = np.zeros(len(t_new))

        for A, f, phi in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
            model_tmp += A * np.cos(2 * np.pi * f * (t_new + shift) + phi)

        rmse_tmp = np.sqrt(np.mean((signal_new - model_tmp) ** 2))

        if rmse_tmp < best_rmse:
            best_rmse = rmse_tmp
            best_shift = shift

    print("Best global shift (days):", best_shift)



    model_new = np.zeros(len(t_new))

    # Using FFT parameters
    # for A, f, phi in zip(dominant_amplitudes_fft, dominant_frequencies, dominant_phases_fft):

    # Using Least Squares parameters
    for A, f, phi in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
        # model_new += A * np.cos(2 * np.pi * f * t_new + phi)
        model_new += A * np.cos(2 * np.pi * f * (t_new + best_shift) + phi)

    # comparing now
    rmse_new = np.sqrt(np.mean((signal_new - model_new) ** 2))
    corr_new = np.corrcoef(signal_new, model_new)[0, 1]

    print("Test RMSE:", rmse_new)
    print("Test Correlation:", corr_new)


    # plotting 2 months comparison

    plt.figure(figsize=(12, 5))
    plt.plot(df['DATETIME'], signal_new, label="Real signal")
    plt.plot(df['DATETIME'], model_new, label="Model", linestyle='--')
    plt.title("Model vs Real Water Level (2 months)")
    plt.xlabel("Time")
    plt.ylabel("Water level (m)")
    plt.legend()
    plt.grid()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # plotting zoom of 3 days

    N = 3 * 24 * 6  # 10-min intervals

    time_zoom = df['DATETIME'].iloc[:N]
    plt.figure(figsize=(12, 5))
    plt.plot(time_zoom, signal_new.values[:N], label="Real signal", linewidth=1)
    plt.plot(time_zoom, model_new[:N], label="Model", linestyle='--', linewidth=1)
    plt.title("Comparison for first 3 days of new 2 months of data")
    plt.xlabel("Time")
    plt.ylabel("Water level (m)")
    plt.legend()
    plt.grid()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
