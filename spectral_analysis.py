import pandas as pd
import numpy as np


def load_and_preprocess(filepath):
    """
    Loads the CSV dataset and prepares the signal for spectral analysis.
    """

    # load CSV
    df = pd.read_csv(filepath, sep=';')

    # converting timestamp column to datetime
    df['DATE TIME'] = pd.to_datetime(df['DATE TIME'])

    # replacing faulty measurements
    df['VALUE'] = df['VALUE'].replace(999999999, np.nan)

    # interpolating missing values
    df['VALUE'] = df['VALUE'].interpolate(method='linear')

    # extracting signal vector
    water_level = (df['VALUE'] / 100).to_numpy()

    # samplinging interval (minutes)
    sampling_interval = 10

    return water_level, sampling_interval


def load_and_preprocess_new(filepath, start_date=None, end_date=None):
    df = pd.read_csv(filepath, sep=';')
    df.columns = df.columns.str.strip()

    # CASE 1
    if 'DATE TIME' in df.columns:
        df['DATE TIME'] = pd.to_datetime(df['DATE TIME'])
        df['VALUE'] = df['VALUE'].replace(999999999, np.nan)
        df['VALUE'] = df['VALUE'].interpolate(method='linear')

        time = df['DATE TIME']
        value_col = 'VALUE'

    # CASE 2
    elif 'WAARNEMINGDATUM' in df.columns:
        df['DATETIME'] = pd.to_datetime(
            df['WAARNEMINGDATUM'] + ' ' + df['WAARNEMINGTIJD'],
            format='%d-%m-%Y %H:%M:%S'
        )

        df['NUMERIEKEWAARDE'] = df['NUMERIEKEWAARDE'].replace(999999999, np.nan)
        df['NUMERIEKEWAARDE'] = df['NUMERIEKEWAARDE'].interpolate(method='linear')

        time = df['DATETIME']
        value_col = 'NUMERIEKEWAARDE'

    else:
        raise ValueError("Unknown format")

    mask = pd.Series(True, index=df.index)

    if start_date:
        mask &= time >= start_date

    if end_date:
        mask &= time <= end_date

    df = df.loc[mask]
    time = time.loc[mask]

    # now extract signal AFTER filtering
    water_level = (df[value_col] / 100).to_numpy()

    sampling_interval = 10

    return water_level, sampling_interval, time

def load_and_preprocess_new_2(filepath, start_date=None, end_date=None):
    df = pd.read_csv(filepath, sep=';')
    df.columns = df.columns.str.strip()

    # CASE 1
    if 'DATE TIME' in df.columns:
        df['DATE TIME'] = pd.to_datetime(df['DATE TIME'])
        df['VALUE'] = df['VALUE'].replace(999999999, np.nan)
        time_col = 'DATE TIME'
        value_col = 'VALUE'

    # CASE 2
    elif 'WAARNEMINGDATUM' in df.columns:
        df['DATETIME'] = pd.to_datetime(
            df['WAARNEMINGDATUM'] + ' ' + df['WAARNEMINGTIJD'],
            format='%d-%m-%Y %H:%M:%S'
        )
        df['NUMERIEKEWAARDE'] = df['NUMERIEKEWAARDE'].replace(999999999, np.nan)
        time_col = 'DATETIME'
        value_col = 'NUMERIEKEWAARDE'

    else:
        raise ValueError("Unknown format")

    # --- Convert filter bounds properly ---
    if start_date:
        start_date = pd.to_datetime(start_date)
    if end_date:
        end_date = pd.to_datetime(end_date)

    # --- Apply filtering ---
    if start_date:
        df = df[df[time_col] >= start_date]
    if end_date:
        df = df[df[time_col] <= end_date]

    # --- CRUCIAL STEP: enforce uniform sampling ---
    df = df.set_index(time_col)
    df = df.sort_index()

    df = df[[value_col]].resample('10min').mean()

    # interpolate AFTER resampling
    df[value_col] = df[value_col].interpolate(method='linear')

    # extract
    water_level = (df[value_col] / 100).to_numpy()
    time = df.index.to_series()

    sampling_interval = 10

    return water_level, sampling_interval, time



def compute_fft(signal):
    return np.fft.fft(signal)

def compute_frequencies(samples_amount, sampling_period_days):
    return np.fft.fftfreq(samples_amount, sampling_period_days)

def cluster_peaks(frequencies, magnitudes, min_distance=0.05):
    selected_frequencies = []
    selected_magnitudes = []
    for frequency, magnitude in zip(frequencies, magnitudes):
        # checking if this frequency is far enough from already selected ones
        if all(abs(frequency - selected_frequency) > min_distance for selected_frequency in selected_frequencies):
            selected_frequencies.append(frequency)
            selected_magnitudes.append(magnitude)

    return np.array(selected_frequencies), np.array(selected_magnitudes)


def compute_amplitudes_phases_fft(X, frequencies, target_frequencies):
    samples_amount = len(X)
    amplitudes = []
    phases = []
    for frequency in target_frequencies:
        # finding the closest frequency index
        k = np.argmin(np.abs(frequencies - frequency))
        Xk = X[k]
        # compute amplitude and phase
        Ampl = (2 / samples_amount) * np.abs(Xk)
        phase = np.angle(Xk)

        amplitudes.append(Ampl)
        phases.append(phase)

    return np.array(amplitudes), np.array(phases)


def compute_least_squares_params(t, signal, frequencies):
    X_matrix = []

    for f in frequencies:
        X_matrix.append(np.cos(2 * np.pi * f * t))
        X_matrix.append(np.sin(2 * np.pi * f * t))

    X_matrix = np.column_stack(X_matrix)

    coeffs, _, _, _ = np.linalg.lstsq(X_matrix, signal, rcond=None)

    amplitudes = []
    phases = []

    for i in range(len(frequencies)):
        a = coeffs[2 * i]      # cos coefficient
        b = coeffs[2 * i + 1]  # sin coefficient

        A = np.sqrt(a**2 + b**2)
        phi = np.arctan2(-b, a)

        amplitudes.append(A)
        phases.append(phi)

    return np.array(amplitudes), np.array(phases)

def estimate_global_shift(t, signal, frequencies, amplitudes, phases,
                          shift_min=-1, shift_max=1, num_steps=200):

    shifts = np.linspace(shift_min, shift_max, num_steps)

    best_shift = 0
    best_rmse = np.inf

    for shift in shifts:
        model_tmp = np.zeros(len(t))

        for A, f, phi in zip(amplitudes, frequencies, phases):
            model_tmp += A * np.cos(2 * np.pi * f * (t + shift) + phi)

        rmse_tmp = np.sqrt(np.mean((signal - model_tmp) ** 2))

        if rmse_tmp < best_rmse:
            best_rmse = rmse_tmp
            best_shift = shift

    return best_shift, best_rmse

def build_model(t, freqs, amps, phases):
    y = np.zeros(len(t))
    for A, f, phi in zip(amps, freqs, phases):
        y += A * np.cos(2 * np.pi * f * t + phi)
    return y

def refine_frequency(t, y, freqs, amps, phases, idx, search_width=0.01, steps=50):
    f0 = freqs[idx]
    candidates = np.linspace(f0 - search_width, f0 + search_width, steps)

    best_f = f0
    best_rmse = np.inf
    best_A = amps[idx]
    best_phi = phases[idx]

    for f in candidates:
        freqs_temp = freqs.copy()
        freqs_temp[idx] = f

        # recompute amplitudes & phases via LS
        A_temp, phi_temp = compute_least_squares_params(
            pd.Series(t),
            y,
            freqs_temp
        )

        y_pred = build_model(t, freqs_temp, A_temp, phi_temp)
        rmse = np.sqrt(np.mean((y - y_pred) ** 2))

        if rmse < best_rmse:
            best_rmse = rmse
            best_f = f
            best_A = A_temp[idx]
            best_phi = phi_temp[idx]

    return best_f, best_A, best_phi

def refine_all_frequencies(t, y, freqs, amps, phases, iterations=2):
    freqs = freqs.copy()
    amps = amps.copy()
    phases = phases.copy()

    for _ in range(iterations):
        for i in range(len(freqs)):
            f_new, A_new, phi_new = refine_frequency(
                t, y, freqs, amps, phases, i
            )

            freqs[i] = f_new

        # after full pass → recompute everything
        amps, phases = compute_least_squares_params(
            pd.Series(t),
            y,
            freqs
        )

    return freqs, amps, phases


def refine_frequencies(t, signal, freqs, delta=0.01, steps=30):
    refined_freqs = []

    for f0 in freqs:
        candidates = np.linspace(f0 - delta, f0 + delta, steps)

        best_f = f0
        best_error = np.inf

        for f in candidates:
            # Fit ONLY this frequency
            A, phi = compute_least_squares_params(t, signal, [f])

            # Build single-frequency model
            y_pred = A[0] * np.cos(2 * np.pi * f * t + phi[0])

            error = np.mean((signal - y_pred) ** 2)

            if error < best_error:
                best_error = error
                best_f = f

        refined_freqs.append(best_f)

    return np.array(refined_freqs)