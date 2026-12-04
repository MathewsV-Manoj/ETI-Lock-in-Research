# Continuous Electrode–Tissue Impedance Tracking in Ear-EEG

**Author:** Mathews V Manoj  
**Department:** Electronics and Communication Engineering  
**Institution:** Muthoot Institute of Technology and Science, Kerala

## Overview

This undergraduate research project studies continuous electrode–tissue interface (ETI) impedance tracking in ear-EEG using in-phase/quadrature (I/Q) lock-in amplification.

The study uses a representative Randles-type equivalent circuit and synthetic EEG. It evaluates lock-in estimation and mitigation modules through numerical simulations.

## Methods covered

- Randles-type electrode–tissue impedance model
- I/Q lock-in demodulation
- Monte Carlo noise and integration-time analysis
- Probe-current and dynamic-range trade-offs
- Comb-locked integration and interference rejection
- Coherent probe subtraction
- Two-frequency impedance parameter fitting
- Adaptive phasor/Kalman tracking

## Files currently committed

- `references.bib` — bibliography from the uploaded Overleaf source export
- `simulation/sim_output.txt` — recorded simulation output
- `.gitignore` — LaTeX/Python/editor ignore rules

## Files still to add

The source ZIP and the latest PDF are available in the ChatGPT conversation, but the GitHub connector operations available here do not provide direct binary attachment upload. The following files are therefore **not yet committed**:

- `main.tex` — Overleaf source (the supplied source export predates the corrections in the latest PDF)
- All five PNG figure assets
- `eti_sim.py` — exact original simulation source
- `Mathews V Manoj Submission.pdf` — latest five-page PDF

The original LaTeX source export is not yet suitable to be represented as the final corrected source: it still contains pre-correction values/wording in Table 6, the dynamic-range discussion, and the Kalman description. Do not compile or cite it as the source of the corrected PDF without applying the correction brief first.

## Add the remaining files locally

1. Download/keep the Overleaf source ZIP and extract it.
2. Copy the five original PNG files and `main.tex` into the repository after applying the correction brief to the LaTeX source.
3. Copy the exact original `eti_sim.py` and the latest PDF into the repository root/folders.
4. From the cloned repository, run:

```bash
git add .
git status
git commit -m "Add corrected LaTeX source, figures, simulation and final PDF"
git push
```

## Reproducibility and scope

The reported results are simulation-based. The study uses synthetic EEG and a representative Randles model; no hardware, clinical, or electrical-safety validation is claimed.

The saved output is a historical record from the supplied simulation run. A new run should be performed from the exact source before describing the results as freshly reproduced.

## License

No open-source license has been specified. All rights remain with the author unless a license is added.
