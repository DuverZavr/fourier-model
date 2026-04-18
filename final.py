
from spectral_analysis import load_and_preprocess, load_and_preprocess_new, compute_amplitudes_phases_fft, \
    compute_least_squares_params, estimate_global_shift, refine_all_frequencies, refine_frequencies, \
    load_and_preprocess_new_2
from spectral_analysis import compute_fft
from spectral_analysis import compute_frequencies
from spectral_analysis import cluster_peaks
from tidal_model import model
from scipy.signal import find_peaks
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


if __name__ == '__main__':

    # GETTING 20 YEARS OF DATA
    filepath = "walsoorden2004-2024.csv"
    signal, sampling_period_minutes = load_and_preprocess(filepath)
    df = pd.read_csv(filepath, sep=';')
    print(df.columns.tolist())
    # Global reference point of time
    global_t0 = pd.Timestamp("2004-01-01")

    print("Signal length:", len(signal))
    print("Sampling interval (minutes):", sampling_period_minutes)
    print("Min water level:", signal.min())
    print("Max water level:", signal.max())

    # WATER LEVEL VS INDEX PLOT
    plt.plot(signal[:3000])
    plt.title("Water level signal (first 3000 samples)")
    plt.xlabel("Sample index")
    plt.ylabel("Water level (m)")
    plt.show()


    # SPECTRAL ANALYSIS FOR 20 YEARS
    # GETTING FRERQUENCIES

    # Frequency components
    X = compute_fft(signal)

    print("FFT computed.")
    print("Number of frequency bins:", len(X))

    sampling_period_days = 1 / 144
    # t = np.arange(len(signal)) * sampling_period_days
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
    peak_frequencies = frequencies_pos[peaks]
    peak_magnitudes = magnitudes_pos[peaks]

    # sort by magnitude descending
    index = np.argsort(peak_magnitudes)[::-1]
    peak_frequencies = peak_frequencies[index]
    peak_magnitudes = peak_magnitudes[index]

    print("\nTop UNCLUSTERED dominant frequencies:")
    K_unclustered = min(20, len(peak_frequencies))  # show more for comparison
    for i in range(K_unclustered):
        print(f"{i + 1}: f = {peak_frequencies[i]:.6f} cycles/day, "
              f"|X| = {peak_magnitudes[i]:.2f}")

    # Selecting min(K, len(clustered_frequencies) first dominant frequencies + preventing picking 1.932 1.933 and 1.934 for instance via clustering
    # clustered_frequencies, clustered_magnitudes = cluster_peaks(peak_frequencies, peak_magnitudes, min_distance=0.005)
    # K = 20
    # K_real = min(K, len(clustered_frequencies))
    # dominant_frequencies = clustered_frequencies[:K_real]
    # dominant_magnitudes = clustered_magnitudes[:K_real]

    # No clustering
    K = 20
    K_real = min(K, len(peak_frequencies))
    dominant_frequencies = peak_frequencies[:K_real]

    dominant_magnitudes = peak_magnitudes[:K_real]


    # print("\nTop CLUSTERED dominant frequencies:")
    # for i in range(K_real):
    #     print(f"{i + 1}: f = {dominant_frequencies[i]:.6f} cycles/day, "
    #           f"|X| = {dominant_magnitudes[i]:.2f}")

    print("\nFINAL top of dominant frequencies:")
    for i in range(K_real):
        print(f"{i + 1}: f = {dominant_frequencies[i]:.6f} cycles/day, "
              f"|X| = {dominant_magnitudes[i]:.2f}")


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




    # STEP 2: ESTIMATING AMPLITUDES AND PHASES ON 2 MONTHS OF NEW DATA AFTER 20 YEARS
    # 09/04/2024 - 01/01/2026

    filepath2 = "20260401-3402.csv"

    # signal_recent, _, time_recent = load_and_preprocess_new(
    signal_recent, _, time_recent = load_and_preprocess_new_2(
        # filepath,
        filepath2,
        start_date = "2024-04-09",
        # start_date="2024-04-09",
        end_date="2025-10-01"
        # end_date="2026-01-01"
    )

    print("Min water level for recent signal:", signal_recent.min())
    print("Max water level for recent signal:", signal_recent.max())

    print(len(signal_recent), len(time_recent))

    t_recent = (time_recent - global_t0).dt.total_seconds() / (24 * 3600)

    dominant_amplitudes_ls, dominant_phases_ls = compute_least_squares_params(
        t_recent,
        signal_recent,
        dominant_frequencies
    )

    print("\nAmplitudes and phases via Least Squares:")
    for i in range(len(dominant_frequencies)):
        print(f"{i + 1}: f = {dominant_frequencies[i]:.6f}, "
              f"A = {dominant_amplitudes_ls[i]:.4f}, "
              f"phi = {dominant_phases_ls[i]:.4f}")


    # VALIDATION 20 YEARS DATA

    print("\nVALIDATION: 20 YEARS DATA (FIRST 3000 SAMPLES) ")

    # time in days (GLOBAL reference)
    t_full = (df["DATE TIME"].pipe(pd.to_datetime) - global_t0).dt.total_seconds() / (24 * 3600)

    model_signal_full = np.zeros_like(signal)

    for A, f, phi in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
        model_signal_full += A * np.cos(2 * np.pi * f * t_full + phi)

    # add mean (IMPORTANT)
    model_signal_full += np.mean(signal_recent)

    # metrics
    error = signal - model_signal_full
    rmse = np.sqrt(np.mean(error ** 2))
    corr = np.corrcoef(signal, model_signal_full)[0, 1]

    print("RMSE (20y):", rmse)
    print("Correlation (20y):", corr)

    # plot first 3000
    plt.figure()
    plt.plot(signal[:3000], label="Real")
    plt.plot(model_signal_full[:3000], '--', label="Model")
    plt.legend()
    plt.title("Dataset A_f, 20 Years Data (First 3000 Samples)")
    plt.show()

    # zoom 3 days
    N = 3 * 24 * 6  # 3 days
    plt.figure()
    plt.plot(t_full[:N], signal[:N], label="Real")
    plt.plot(t_full[:N], model_signal_full[:N], '--', label="Model")
    plt.legend()
    plt.title("Dataset A_f, 20 Years Data (First 3 Days)")
    plt.grid()
    plt.show()



    # VALIDATION 1.5 YEARS DATA

    print("\nVALIDATION: 1.5 YEARS DATA (TRAINING REGION)")

    model_signal_recent = np.zeros_like(signal_recent)

    for A, f, phi in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
        model_signal_recent += A * np.cos(2 * np.pi * f * t_recent + phi)

    model_signal_recent += np.mean(signal_recent)

    # metrics
    error_recent = signal_recent - model_signal_recent
    rmse_recent = np.sqrt(np.mean(error_recent ** 2))
    corr_recent = np.corrcoef(signal_recent, model_signal_recent)[0, 1]

    print("RMSE (1.5y):", rmse_recent)
    print("Correlation (1.5y):", corr_recent)

    # first 3000
    plt.figure()

    x = np.arange(3000)

    plt.plot(x, signal_recent[:3000], label="Real")
    plt.plot(x, model_signal_recent[:3000], '--', label="Model")

    plt.legend()
    plt.title("Dataset B_(A_k, phi_k), 1.5 Years Data (First 3000 Samples)")
    plt.xlabel("Sample index")
    plt.ylabel("Water level (m)")
    plt.grid()

    plt.show()

    # zoom 3 days
    N = 3 * 24 * 6
    plt.figure()
    plt.plot(t_recent[:N], signal_recent[:N], label="Real")
    plt.plot(t_recent[:N], model_signal_recent[:N], '--', label="Model")
    plt.legend()
    plt.title("Dataset B_(A_k, phi_k), 1.5 Years Data (First 3 Days)")
    plt.grid()
    plt.show()

    # LINEAR FITTING COMPONENT

    print("\nLINEAR TREND CHECK")

    # build model on training data (NO drift correction here)
    model_pred_recent = np.zeros(len(t_recent))

    for A, f, phi in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
        model_pred_recent += A * np.cos(2 * np.pi * f * t_recent + phi)

    # add mean
    mean_recent = np.mean(signal_recent)
    model_pred_recent += mean_recent

    # residual
    residual = signal_recent - model_pred_recent

    # fit beta (linear regression)
    beta = np.polyfit(t_recent, residual, 1)[0]

    print("Beta (trend):", beta)


    # STEP 4: ESTIMATE PHASE DRIFT FROM 2 MONTHS OF NEW DATA ( FIRST PART OF DATASET B)

    print("\nPHASE DRIFT ESTIMATION OVER NEXT 2 MONTHS")

    signal_drift, _, time_recent = load_and_preprocess_new_2(
        filepath2,
        start_date="2025-10-02",
        end_date="2026-01-01"
    )

    print(len(signal_drift))

    t_recent = (time_recent - global_t0).dt.total_seconds() / (24 * 3600)

    best_shift, best_rmse = estimate_global_shift(
        t_recent,
        signal_drift,
        dominant_frequencies,
        dominant_amplitudes_ls,
        dominant_phases_ls
    )

    duration = t_recent.iloc[-1] - t_recent.iloc[0]

    alpha = best_shift / duration

    print("Best shift:", best_shift)
    print("Alpha (drift rate):", alpha)



    # STEP 5: PREDICTION ON SECOND PART OF DATASET B

    print("\nVALIDATION/PREDICTION: 2 MONTHS OF NEW DATA")

    signal_val, _, time_val = load_and_preprocess_new_2(
        filepath2,
        start_date="2026-01-02",
        end_date="2026-03-11"
    )

    print(len(signal_val))
    t_val = (time_val - global_t0).dt.total_seconds() / (24 * 3600)
    t_ref = t_recent.iloc[0]
    t_corrected = t_val + alpha * (t_val - t_ref)
    # t_corrected = t_val

    model_pred = np.zeros(len(t_val))
    for A, f, phi in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
        model_pred += A * np.cos(2 * np.pi * f * t_corrected + phi)

    mean_level = np.mean(signal_recent)  # recent data segment
    model_pred += mean_level


    rmse = np.sqrt(np.mean((signal_val - model_pred) ** 2))
    print("Validation RMSE:", rmse)
    r = np.corrcoef(signal_val, model_pred)[0, 1]
    print("Validation Correlation:", r)

    signal_val_shuffled = signal_val.copy()
    np.random.shuffle(signal_val_shuffled)
    rmse = np.sqrt(np.mean((signal_val_shuffled - model_pred) ** 2))
    r = np.corrcoef(signal_val_shuffled, model_pred)[0, 1]
    print("Validation Shuffled RMSE:", rmse)
    print("Validation Shuffled Correlation:", r)

    # Whole new period
    plt.figure()
    plt.plot(time_val, signal_val, label="Real")
    plt.plot(time_val, model_pred, label="Prediction")
    plt.legend()
    plt.title("Dataset D_unknown, True Validation, 2 months (2026-01-02 - 2026-03-11)")
    plt.show()

    # 3 days
    mask_zoom = time_val <= (time_val.iloc[0] + pd.Timedelta(days=3))
    plt.figure()
    plt.plot(time_val[mask_zoom], signal_val[mask_zoom], label="Real")
    plt.plot(time_val[mask_zoom], model_pred[mask_zoom], label="Prediction")
    plt.legend()
    plt.title("Dataset D_unknown, True Validation, 2 months, First 3 Days: 2026-01-02-2026-01-04")
    plt.show()



    # STEP 6: PREDICTION ON ACTUAL DATES

    print("\nPREDICTION ON DATES: Friday 17th April, Saturday 18th April, Friday 24th April")

    print("\nRMSE: ~0.34 m")

    dt = 1 / 144
    dates = [
        "2026-04-17",
        "2026-04-18",
        "2026-04-24"
    ]

    rmse_model = 0.34  # from your validation

    threshold = 1.5
    upper_conf = threshold + rmse_model  # ~1.84
    lower_conf = threshold - rmse_model  # ~1.16

    for date_str in dates:
        start = pd.Timestamp(date_str)
        end = start + pd.Timedelta(days=1)

        time_grid = pd.date_range(start, end, freq="10min")

        t = (time_grid - global_t0).total_seconds() / (24 * 3600)

        # drift correction
        t_corrected = t + alpha * (t - t_ref)

        prediction = np.zeros(len(t_corrected))

        for A, f, phi in zip(dominant_amplitudes_ls, dominant_frequencies, dominant_phases_ls):
            prediction += A * np.cos(2 * np.pi * f * t_corrected + phi)

        prediction += mean_level

        mask = prediction >= threshold

        intervals = []
        current_start = None

        for i in range(len(mask)):
            if mask[i] and current_start is None:
                current_start = i
            elif not mask[i] and current_start is not None:
                intervals.append((current_start, i))
                current_start = None

        if current_start is not None:
            intervals.append((current_start, len(mask) - 1))

        print(f"\nDate: {date_str}")

        rmse = 0.34
        upper = 1.5 + rmse
        lower = 1.5 - rmse

        intervals = []
        current_start = None
        start_idx = None

        for i in range(len(mask)):
            if mask[i] and current_start is None:
                current_start = time_grid[i]
                start_idx = i

            elif not mask[i] and current_start is not None:
                end_time = time_grid[i]
                end_idx = i

                interval_values = prediction[start_idx:end_idx]

                interval_min = np.min(interval_values)
                interval_max = np.max(interval_values)
                interval_mean = np.mean(interval_values)

                # confidence separation
                if interval_min >= upper:
                    confidence = "VERY LIKELY"
                elif interval_max >= upper:
                    confidence = "LIKELY"
                elif interval_mean >= 1.5:
                    confidence = "UNCERTAIN"
                else:
                    confidence = "WEAK EXCEEDANCE"

                print(f"\nAbove 1.5m from {current_start} to {end_time}")
                print(f"  min={interval_min:.3f}, mean={interval_mean:.3f}, max={interval_max:.3f}")
                print(f"  confidence: {confidence}")

                current_start = None

        # handle last interval
        if current_start is not None:
            interval_values = prediction[start_idx:]

            interval_min = np.min(interval_values)
            interval_max = np.max(interval_values)
            interval_mean = np.mean(interval_values)

            if interval_min >= upper:
                confidence = "VERY LIKELY"
            elif interval_max >= upper:
                confidence = "LIKELY"
            elif interval_mean >= 1.5:
                confidence = "UNCERTAIN"
            else:
                confidence = "WEAK EXCEEDANCE"

            print(f"\nAbove 1.5m from {current_start} to {time_grid[-1]}")
            print(f"  min={interval_min:.3f}, mean={interval_mean:.3f}, max={interval_max:.3f}")
            print(f"  confidence: {confidence}")


        # certainty level plot
        plt.figure(figsize=(10, 4))
        x = time_grid.to_numpy()
        plt.plot(x, prediction, label="Prediction")
        plt.axhline(1.5, linestyle='--', label="Threshold 1.5m")
        plt.axhline(upper, linestyle=':', label="High confidence")
        plt.axhline(lower, linestyle=':', label="Low confidence")
        plt.fill_between(x, prediction, 1.5,
                         where=(prediction >= 1.5),
                         alpha=0.2)
        ax = plt.gca()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        ax.xaxis.set_minor_locator(mdates.MinuteLocator(interval=10))
        ax.grid(which='major', linestyle='-', linewidth=0.8)
        ax.grid(which='minor', linestyle=':', linewidth=0.5, alpha=0.7)

        plt.legend()
        plt.title(f"Prediction with Confidence Bands ({date_str})")
        plt.xticks(rotation=45)
        plt.show()