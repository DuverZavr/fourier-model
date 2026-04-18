import numpy as np

def model(t, freqs, amps, phases):
    t = np.array(t)
    result = np.zeros_like(t, dtype=float)

    for f, A, phi in zip(freqs, amps, phases):
        result += A * np.cos(2 * np.pi * f * t + phi)

    return result

def build_model(t, freqs, amps, phases):
    y = np.zeros(len(t))
    for A, f, phi in zip(amps, freqs, phases):
        y += A * np.cos(2 * np.pi * f * t + phi)
    return y