# Tidal Water Level Prediction at Walsoorden

> A Fourier-based spectral modelling project that reconstructs and forecasts
> water level heights at **Walsoorden** (Western Scheldt, NL) using 20+ years
> of historical tidal observations.

---

## Overview

Tides are one of the most elegant real-world signals: highly periodic, driven
by well-understood astronomical forcings, yet contaminated by noise, weather,
storm surges and long-term drift. This project treats the water level at
**Walsoorden** as a superposition of harmonic components and reconstructs the
signal from its dominant Fourier modes.

The pipeline does three things:

1. **Spectral decomposition** &mdash; identifies the dominant tidal frequencies
   from 20 years of 10-minute resolution measurements using the FFT.
2. **Parameter estimation** &mdash; fits amplitudes and phases for those
   frequencies on a recent 1.5-year window via least squares.
3. **Drift-corrected forecasting** &mdash; estimates a global phase drift
   from 2 months of held-out data and predicts water levels on unseen dates,
   flagging intervals that exceed the **1.5 m** alert threshold with a
   confidence label.

All logic lives in [`final.py`](final.py). Earlier experimental scripts
(`main.py`, `synthetic_signal.py`, `tidal_model.py`) are kept for reference
but are **not** part of the final pipeline.

---

## The Model

The water level `h(t)` is modelled as a sum of `K` cosine harmonics with a
global phase-drift correction:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?\bg{white}\Large&space;\hat{h}(t)&space;=&space;\bar{h}&space;&plus;&space;\sum_{k=1}^{K}A_k\cos\!\left(2\pi&space;f_k\,\tilde{t}&space;&plus;&space;\varphi_k\right)" alt="harmonic model">
</p>

with the drift-corrected time

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?\bg{white}\Large&space;\tilde{t}&space;=&space;t&space;&plus;&space;\alpha\,(t&space;-&space;t_{\text{ref}})" alt="drift-corrected time">
</p>

where

- **`f_k`** &mdash; the `K` most dominant frequencies extracted from the FFT spectrum,
- **`A_k`, `φ_k`** &mdash; amplitudes and phases fitted by least squares,
- **`h̄`** &mdash; mean water level of the training window,
- **`α`** &mdash; a global linear phase-drift coefficient estimated on a
  held-out segment by minimising the RMSE over candidate time shifts,
- **`t_ref`** &mdash; reference time (start of the drift-estimation segment).

---

## Results

### 1. Validation on 20 years of historical data (Dataset A)

The dominant frequencies `f_k` are extracted from the FFT of the full
20-year record. Amplitudes `A_k` and phases `φ_k` are then refitted by
least squares on the recent 1.5-year window, and the resulting harmonic
model is evaluated against every single measurement from 2004 onward.

<p align="center">
  <img src="figures/validation20years3000.jpg" alt="20 years, first 3000 samples" width="85%">
</p>

**Figure 1 &mdash; 20-year reconstruction, first 3000 samples (~21 days).**
The solid line is the real Walsoorden gauge signal, the dashed line is the
harmonic reconstruction. The model tracks the spring-neap envelope and the
alternating high/low tides with only a small offset. The x-axis is the
sample index (1 sample = 10 minutes); the y-axis is water level in meters.

<p align="center">
  <img src="figures/validation20years3days.jpg" alt="20 years, 3 days zoom" width="85%">
</p>

**Figure 2 &mdash; 20-year reconstruction, zoomed to the first 3 days.** At
this scale the semi-diurnal structure of the North Sea tide (two highs and
two lows per day) becomes clearly visible, along with the diurnal inequality
(successive highs of different amplitude). The model captures both.

---

### 2. Validation on the 1.5-year training window (Dataset B)

Here we evaluate the same model on the very data used to fit
`A_k` and `φ_k` &mdash; a sanity check that confirms the chosen frequency
basis is rich enough to represent the Walsoorden regime.

<p align="center">
  <img src="figures/validation1-5years3000.jpg" alt="1.5 years, first 3000 samples" width="85%">
</p>

**Figure 3 &mdash; Training-window reconstruction, first 3000 samples.**
Real vs. model on the beginning of the training window. The match is nearly
pixel-perfect: the least-squares fit recovers the amplitudes and phases that
best explain this segment.

<p align="center">
  <img src="figures/validation1-5years3days.jpg" alt="1.5 years, 3 days zoom" width="85%">
</p>

**Figure 4 &mdash; Training-window reconstruction, first 3 days.** The x-axis
is time in days since 2004-01-01 (the global reference `t_0`). The
semi-diurnal oscillation and its modulation are reproduced very closely by
the 20-harmonic model.

---

### 3. True out-of-sample forecast (Dataset D)

The most honest test of the pipeline. The parameters `A_k` and `φ_k` are
frozen at their training-window values, the phase-drift coefficient `α`
is estimated on **2025-10-02 &rarr; 2026-01-01**, and the model is then used
to predict a completely unseen 2-month window:
**2026-01-02 &rarr; 2026-03-11**.

<p align="center">
  <img src="figures/true-validation2months.jpg" alt="True out-of-sample, 2 months" width="85%">
</p>

**Figure 5 &mdash; Out-of-sample prediction over 2 months.** Real water
level vs. model forecast across the full unseen window. The spring-neap
envelope is forecast correctly and the two curves stay in phase across the
entire horizon, showing that the estimated drift `α` keeps the
long-horizon prediction aligned.

<p align="center">
  <img src="figures/true-validation2months3days.jpg" alt="True out-of-sample, 3 days" width="85%">
</p>

**Figure 6 &mdash; Out-of-sample prediction, first 3 days (2026-01-02 &rarr;
2026-01-04).** Zoomed view of the forecast at tidal resolution. Peaks and
troughs line up at the correct times of day; the residual is dominated by
meteorological surge effects that this purely astronomical model does not
attempt to capture.

The resulting out-of-sample **RMSE is approximately 0.34 m**, with a strong
positive correlation between prediction and observation &mdash; well above
what a shuffled-signal baseline achieves (which gives near-zero correlation
and a much larger RMSE).

---

## Threshold Forecasting

For the dates **17 April**, **18 April** and **24 April 2026**, the model
produces per-minute predictions and flags every interval where the water
level is expected to exceed **1.5 m**. Each interval is assigned a
qualitative confidence level based on how far the prediction lies above the
threshold relative to the model's RMSE:

| Confidence | Condition |
|---|---|
| **VERY LIKELY** | entire interval minimum &ge; `1.5 + RMSE` |
| **LIKELY** | interval maximum &ge; `1.5 + RMSE` |
| **UNCERTAIN** | interval mean &ge; `1.5` |
| **WEAK EXCEEDANCE** | otherwise |

---

## Repository Structure

```
project/
├── final.py                  # main pipeline (spectral analysis + prediction)
├── spectral_analysis.py      # FFT, peak picking, LS fitting, drift estimation
├── tidal_model.py            # harmonic reconstruction helper
├── figures/                  # generated plots (shown above)
├── walsoorden2004-2024.csv   # 20 years of 10-min water level data
├── 20260318-1982.csv
├── 20260318-1983.csv
└── 20260401-3402.csv         # recent window used for fitting & validation
```

---

## Running the Pipeline

```bash
pip install numpy pandas scipy matplotlib
python final.py
```

The script will:
1. Load and preprocess the 20-year dataset.
2. Compute the FFT and extract the top `K = 20` dominant frequencies.
3. Fit amplitudes and phases on the recent 1.5-year window.
4. Validate on 20 years, on the training region, and on 2 unseen months.
5. Estimate the phase-drift coefficient `α`.
6. Produce threshold-exceedance forecasts for 17, 18 and 24 April 2026,
   with confidence-banded plots.

---

## Data

The tidal record comes from the Walsoorden gauge on the Western Scheldt,
sampled every 10 minutes (144 samples/day) from **2004** to **2024**, plus
a more recent high-resolution segment used for fitting and out-of-sample
validation through early 2026.
