# SCIP Layer 1 — storm-aware SGP4 error model with calibrated intervals

Layer 1 answers: *"If I propagate this TLE h days ahead, where could the object
really be, with a guaranteed coverage level, even in a geomagnetic storm?"*
Its output (bias μ and per-axis RTN half-widths) feeds Layer 2 (Pc + alert thresholds).

## Pipeline
1. **Data** (`scripts/fetch_data.py`, run on your machine)
   - CelesTrak `SW-All.csv` (ap/Kp 3-hourly, F10.7)
   - Space-Track `gp_history` TLEs for chosen LEO objects (needs a free account)
2. **Pairs** (`scip_core/dataset.py`): for TLE *i* and later TLE *j* (0.1–7 days),
   error = SGP4(TLE_i → t_j) − SGP4(TLE_j at t_j), in RTN. Features use only what's known
   at epoch_i.
3. **Error model** (`scip_core/model.py`): LightGBM bias μ_c and log-scale s_c for each
   RTN axis; scale trained on out-of-fold residuals.
4. **Calibration**: joint score max_c |e_c−μ_c|/s_c →
   split / Mondrian / ACI (online, with delayed label reveal) / **SCIP** (Kp-forecast
   feature + Mondrian per forecast storm class, pooled from out-of-fold train scores and
   calibration scores).
5. **Evaluation** (`scip_core/evaluate.py`): coverage + width by the storm that actually
   happened during the propagation window. Time split: train < 2024-03-01, calib Mar–Apr
   2024, test ≥ 2024-05-01 (May 2024, Oct 2024, Nov 2025 storms).

## Fixes for the audited problems in the old code
| Audit item | Layer 1 handling |
|---|---|
| Circular ML / target leakage | Targets come from independent later TLEs; features are causal (tests enforce this); no centred-81-day F10.7; F10.7 lagged 1 day; time-blocked splits; pairs crossing a split boundary are dropped |
| CEI ≠ probability | Layer 1 outputs calibrated position intervals; Pc is Layer 2 |
| Unjustified weights | No hand weights. Everything is learned or calibrated, and ablations are reported |

## Run
```bash
pip install -r requirements-layer1.txt
python scripts/run_layer1.py --synthetic            # pipeline test (~3 min)
python scripts/fetch_data.py --sw
python scripts/fetch_data.py --swpc --start 2023-01-01 --end 2025-12-31
SPACETRACK_USER=.. SPACETRACK_PASS=.. python scripts/fetch_data.py --tle --norad <ids>
python scripts/run_layer1.py --sw data/SW-All.csv --tle data/tle_history.txt --forecast data/swpc_kp_forecast.csv
python -m pytest -q tests
```

## Synthetic-run result (pipeline check only: NOT paper numbers)
Target coverage 95%, test period with storms:

| Method | Quiet cov. | G1–G2 cov. | G3–G5 cov. | Quiet T half-width |
|---|---|---|---|---|
| ML no-SW + split | 0.96 | 0.56 | 0.37 | 16.5 km |
| ML +SW + ACI (γ=0.005) | 0.95 | 0.57 | 0.36 | 20.5 km |
| **SCIP: Kp-forecast + Mondrian (OOF pool)** | 0.93 | **0.82** | **0.72** | 14.1 km |
| Empirical by horizon (classic) | 0.99 | 0.92 | 0.89 | 550 km |

Takeaways (to confirm on real data):
- Storms after the TLE epoch break every causal method. ACI can't react because labels
  arrive days later.
- The classic empirical method gets coverage only through ~40× wider intervals, which
  would mean far more false alerts.
- Conditioning on a Kp **forecast** plus storm-class calibration recovers most of the
  storm coverage at quiet-time widths. The remaining misses are storms the forecaster
  missed (20% in the emulation).

## Open items before paper results
- [x] Real NOAA SWPC 3-day Kp forecasts: `fetch_data.py --swpc` downloads the NCEI
      archive (available from March 2022) and `scip_core/swpc.py` parses it into
      `data/swpc_kp_forecast.csv`.
      Run with `--forecast data/swpc_kp_forecast.csv`.
- [ ] Real TLE set: ~50–200 LEO objects, 2023–2025.
- [ ] Coverage guarantee under forecast misses: add a "forecast-miss" fallback class or a
      conservative inflation for horizons crossing forecast uncertainty.
- [x] Maneuver filter (`scip_core/maneuvers.py`): uses only signatures drag can't
      produce (orbit raise, inclination jump), so storm-driven errors are never removed.
- [ ] Per-object-type stratification (Starlink vs debris vs cubesats).
