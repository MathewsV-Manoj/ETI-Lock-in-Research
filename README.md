# Continuous Electrode–Tissue Impedance Tracking in Ear-EEG

**Author:** Mathews V Manoj  
**Department:** Electronics and Communication Engineering  
**Institution:** Muthoot Institute of Technology and Science, Kerala

## Overview

This undergraduate research project studies continuous electrode–tissue interface (ETI) impedance tracking in ear-EEG using in-phase/quadrature (I/Q) lock-in amplification.

The work uses a representative Randles-type equivalent circuit and synthetic EEG. It evaluates the lock-in estimator and several mitigation modules through numerical simulations.

## Methods covered

- Randles-type electrode–tissue impedance model
- I/Q lock-in demodulation
- Monte Carlo noise and integration-time analysis
- Probe-current and dynamic-range trade-offs
- Comb-locked integration and interference rejection
- Coherent probe subtraction
- Two-frequency impedance parameter fitting
- Adaptive phasor/Kalman tracking

## Repository contents

- `simulation/eti_sim.py` — simulation source code
- `simulation/sim_output.txt` — recorded simulation output
- `references.bib` — bibliography from the Overleaf source export
- `source-export-before-final-pdf-revisions/main.tex` — original LaTeX source export

## Important source-status note

The uploaded Overleaf ZIP contains the LaTeX source and figure assets as exported on 4 December 2026. That source snapshot predates several corrections present in the subsequently uploaded five-page PDF. It is deliberately stored under `source-export-before-final-pdf-revisions/` and is **not represented as the final corrected LaTeX source**.

The latest PDF, `Mathews V Manoj Submission.pdf`, and the five PNG figure assets have not yet been committed to this repository because the connected GitHub file operations available in this session support text files but do not provide a direct binary-file upload from the conversation attachments. They must be added using Git locally (instructions below).

## Reproducibility

The simulation script and its saved output are included. A fresh run requires Python with NumPy, SciPy, and Matplotlib installed. The paper's results are simulation-based; no hardware, clinical, or electrical-safety validation is claimed.

## Add the remaining binary assets locally

After cloning this repository, copy the five original PNG files from the Overleaf ZIP into `source-export-before-final-pdf-revisions/` and copy the latest PDF into the repository root. Then run:

```bash
git add .
git commit -m "Add final PDF and original figure assets"
git push
```

Do not describe the original LaTeX export as matching the corrected PDF until the LaTeX corrections have been applied and the source has been recompiled and checked.

## License

No open-source license has been specified. All rights remain with the author unless a license is added.
