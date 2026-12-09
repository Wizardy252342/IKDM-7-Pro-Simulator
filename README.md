# IKDM-7 Pro: Hierarchical Cascade-Dynamic Model of Abiogenesis & Biosignature Evolution

[![License: MIT](https://shields.io)](https://opensource.org)
[![Python 3.10+](https://shields.io)](https://python.org)
[![Data Source: NASA Exoplanet Archive]([https://shields.io)](https://caltech.edu](https://exoplanetarchive.ipac.caltech.edu/))

**IKDM-7 Pro** (*Иерархическая каскадно-динамическая модель абиогенеза и эволюции биосигнатур*) is an end-to-end 7-level astrobiological simulation framework coupling galactic metallicity, stellar flare activity, planetary interior geophysics, meteoritic remanent magnetism, and spatio-temporal prebiotic reaction-diffusion kinetics with exoplanet observability.

**Author:** Vadim Alexandrovich Efremov (Independent Researcher, Russia)  
**Preprint:** *Иерархическая каскадно-динамическая модель абиогенеза и эволюции биосигнатур (ИКДМ-7 Pro)* (included in this repository)

---

## 🔬 Key Scientific Features

1. **7-Level Hierarchical Cascade:** Links macro-scale astrophysics (galactic radiation, stellar UV/X-ray flux, tidal resonances) with micro-scale prebiotic chemistry (nanoporous mineral templates, CISS spin selectivity, wet-dry cycles).
2. **Spatio-Temporal Reaction-Diffusion Engine:** Simulates prebiotic complexity $C(\vec{r}, t)$ across 3 planetary climate zones (*Equator/Day*, *Terminator/Lagoons*, *Pole/Night*) with substrate depletion $S(t)$ (Michaelis–Menten kinetics for bio-available phosphorus) and crater thermal memory (Volterra kernel).
3. **Physical Contradiction Detector ($\Omega_{\text{phys}}$):** Evaluates 6 fundamental thermodynamic and informational constraints (including the Eigen error threshold and high-pressure Ice-VII seafloor isolation) and automatically switches evolution into protected niches (terminator rings or subsurface oceans).
4. **Cosmological Light-Cone Observability ($T_2$):** Accounts for $\Lambda\text{CDM}$ lookback time $\Delta t_{\text{cosm}}(z)$, interstellar extinction, and cloud/transit spectral filtering.

---

## 📊 Simulation Results & NASA Catalog Scan

### 1. Monte Carlo Evolution Trajectories ($N = 1000$ runs per planet)
![Monte Carlo Simulation Results](ikdm7_pro_results.png)

### 2. Habitability Map of Unique Rocky Exoplanets (NASA Exoplanet Archive)
![NASA Exoplanet Habitability Map](ikdm7_nasa_map.png)

---

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com
cd IKDM-7-Pro-Simulator
pip install numpy scipy matplotlib pandas
```

### Running the Simulator
```bash
python ikdm7_pro_simulator.py
```
* **With `PS_2026.12.08_23.49.46.csv` (or `nasa_exoplanets.csv`):** Scans unique rocky planets and super-Earths ($R \le 2.6 R_\oplus$) from the NASA Exoplanet Archive, tracks multi-round abiogenesis timelines, exports `ikdm7_nasa_ranking.csv`, and generates `ikdm7_nasa_map.png`.
* **Standalone Mode:** Runs 1,000 Monte Carlo trajectories on benchmark targets (*LHS 1140 b*, *Gl 725 B c*, *K2-18 b*, *TRAPPIST-1 e*).

---

## 📂 Repository Contents
* `ikdm7_pro_simulator.py` — Full Python source code of the IKDM-7 Pro simulator and NASA archive scanner.
* `ИЕРАРХИЧЕСКАЯ_КАСКАДНО_ДИНАМИЧЕСКАЯ_МОДЕЛЬ...pdf` — Full scientific preprint (Russian with English Abstract).
* `ikdm7_nasa_ranking.csv` — Ranked output dataset with abiogenesis probabilities, median $T_1$ timescales, and evolution rounds.
* `ikdm7_pro_results.png` & `ikdm7_nasa_map.png` — High-resolution (300 DPI) simulation plots.
