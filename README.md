# Vacuum Probe

vacuumprobe explores high energy collision mechanisms for liberation of virtual quark-antiquark pairs from the vacuum.

Multiple types of collisions are analyzed to discern their relative impact on particle reification.

## Physics background

### The QCD vacuum

The quantum vacuum is not empty. In Quantum Chromodynamics (QCD), it is filled with fluctuating gluon fields and virtual quark-antiquark pair condensates. The quark condensate, a nonzero expectation value of quark-antiquark pairs, signals the spontaneous breaking of chiral symmetry and is a defining feature of the strong interaction at low energies.

### Schwinger mechanism

When high-energy particles collide, the strong color force stretches a chromoelectric flux tube (string) between separating quarks. New quark-antiquark pairs can tunnel out of this string via the Schwinger mechanism, with probability

    P ~ exp(-pi * m_perp^2 / kappa)

where `m_perp = sqrt(m_q^2 + pT^2)` is the transverse mass and `kappa ~ 0.2 GeV^2/fm` is the string tension. This exponentially suppresses heavier flavors: strange quarks (m_s ~ 95 MeV) are produced ~3x less often than up or down quarks, while charm quarks (m_c ~ 1.27 GeV) are suppressed by ~10 orders of magnitude.

### Lund string fragmentation

The produced quark pairs break the string into segments that form hadrons. The energy sharing between hadrons follows the Lund symmetric fragmentation function:

    f(z) = (1/z) * (1-z)^a * exp(-b * m_perp^2 / z)

where `z` is the fraction of the string's light-cone momentum taken by each hadron, and `a`, `b` are tunable parameters. This model, implemented in PYTHIA, successfully describes hadron production across a wide range of collision energies.

### Why Lambda hyperons are special

The Lambda baryon (uds) has a unique spin structure. In the SU(6) quark model, the light u and d quarks couple to spin-0 and isospin-0:

    |Lambda> = (1/sqrt(2)) * (|ud> - |du>) x |s>

This means the strange quark carries 100% of the Lambda's spin. When a spin-correlated strange quark-antiquark pair is produced from the vacuum, their spin alignment is directly inherited by the Lambda and Lambda-bar hyperons they form.

### Feed-down depolarization

Not all reconstructed Lambdas are produced directly. About 89% come from the electromagnetic decay Sigma0 -> Lambda + gamma, which partially depolarizes the Lambda. The depolarization factor is 1/3, meaning feed-down Lambdas retain only one-third of the parent Sigma0 polarization. This dilutes the observable spin correlation signal.

### Quantum decoherence

The spin correlation between Lambda-Lambda-bar pairs is strongest when the pair emerges close together in phase space (small angular separation Delta_R). At larger separations, the correlation vanishes, consistent with quantum decoherence during hadronization. The STAR collaboration observed this effect by measuring the correlation as a function of Delta_R = sqrt(Delta_y^2 + Delta_phi^2).

### The STAR measurement

The STAR experiment at RHIC measured spin correlations in Lambda-Lambda-bar pairs from proton-proton collisions at sqrt(s) = 200 GeV. The key observable is the angular distribution of Lambda decay products:

    (1/N) dN/d(cos theta*) = (1/2)[1 + alpha_1 * alpha_2 * P * cos(theta*)]

where theta\* is the angle between daughter proton directions in their respective Lambda rest frames, alpha_Lambda = 0.747 and alpha_Lambda-bar = -0.757 are the weak decay asymmetry parameters, and P is the spin correlation. They reported P = 0.181 +/- 0.035 (stat) +/- 0.022 (sys) for short-range pairs, providing direct evidence that matter can emerge from the vacuum with preserved quantum spin correlations.

## Collision types

| System | Description | Key physics |
|--------|-------------|-------------|
| p+p at sqrt(s) = 200 GeV | Proton-proton (STAR/RHIC) | Vacuum spin correlation signal; primary measurement |
| p+p at sqrt(s) = 510 GeV | Proton-proton (higher energy) | Energy dependence of pair production |
| e+e- at sqrt(s) = 91 GeV | Electron-positron (LEP/Z pole) | Clean string fragmentation, no underlying event |
| Au+Au at sqrt(s_NN) = 200 GeV | Heavy-ion (STAR/RHIC) | Extreme multiplicity dilutes vacuum signal; global polarization from vorticity |

## Module guide

The simulation is organized as a pipeline from physics parameters through event generation to analysis and visualization:

```
config -> particles/kinematics -> schwinger/spin -> string_fragmentation
       -> collisions -> analysis -> visualization
```

| Module | Physics implemented |
|--------|--------------------|
| `particles.py` | PDG particle data: masses, quantum numbers, decay channels for quarks, mesons (pi, K), and baryons (Lambda, Sigma0, proton) |
| `kinematics.py` | Relativistic four-vectors, Lorentz boosts, two-body decay (isotropic and polarized with parity-violating angular distributions) |
| `config.py` | All tunable physics parameters: string tension, strangeness suppression, Lund a/b, spin decoherence scale, feed-down fraction, analysis cuts |
| `schwinger.py` | Schwinger tunneling pair production from the chromoelectric flux tube with flavor selection, transverse momentum, and spin state assignment |
| `spin.py` | Spin-1/2 density formalism: vacuum pair alignment (triplet state), SU(6) spin transfer to Lambda, Sigma0 feed-down depolarization, Gaussian decoherence |
| `string_fragmentation.py` | Lund string breaking with meson and baryon (diquark) production; Lambda-Lambda-bar pair kinematics preserving same-origin proximity |
| `collisions.py` | Event generation for p+p, e+e-, and heavy-ion collisions with appropriate string multiplicities and collective effects |
| `observables.py` | cos(theta\*) sampling from the correlated pair angular distribution; P extraction via curve fit to the linear distribution |
| `analysis.py` | STAR-style analysis chain: kinematic cuts (pT, rapidity), pair finding, short/long-range classification, signal extraction using MC truth |
| `visualization.py` | Publication-quality matplotlib plots for all physics observables and model components |

## Usage

```bash
# Install
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Simulate p+p collisions at 200 GeV
python -m vacuumprobe simulate --collision pp --energy 200 --events 50000

# Compare all collision types side by side
python -m vacuumprobe compare --events 30000

# Plot Schwinger production rates only
python -m vacuumprobe schwinger

# Full analysis with all systems and all plots
python run_analysis.py
```

## Output guide

### Physics concept plots

| File | What it shows | How to interpret |
|------|---------------|------------------|
| `schwinger_rates.png` | Pair production probability vs quark mass | Exponential suppression: u,d are copious; s is suppressed ~3x; c is negligible |
| `lund_fragmentation.png` | Fragmentation function f(z) for several m_perp | Higher m_perp shifts the peak to larger z (heavier hadrons carry more momentum) |
| `feeddown_depolarization.png` | Lambda sample composition and signal dilution curve | Left bar chart shows 89% feed-down; right curve shows how P drops from 1/3 toward zero with increasing feed-down |
| `decoherence_model.png` | Theoretical decoherence curves with data overlay | Three P_0 values shown; correlation falls as exp(-DR^2/2sigma^2) |

### Per-collision-system plots (generated for each of pp_200, pp_510, ee_91, auau_200)

| File pattern | What it shows | What to look for |
|-------------|---------------|-------------------|
| `*_angular_dist_LLbar.png` | cos(theta\*) distribution for short-range and long-range pairs | A negative slope (for LLbar) means positive P; red band shows fit uncertainty; flat = no correlation |
| `*_P_vs_deltaR.png` | Spin correlation vs pair separation Delta_R | Signal strongest at small Delta_R, vanishing at large; STAR data point in red; dashed curve is decoherence fit |
| `*_kinematics.png` | Lambda pT, rapidity, and event multiplicity | Gray shading shows regions outside STAR acceptance cuts |
| `*_signal_extraction.png` | MC-truth decomposition of signal vs combinatorial pairs | Left: same-origin (green) vs combinatorial (red dashed); right: signal fraction enrichment at small Delta_R |

### Cross-system comparison

| File | What it shows |
|------|---------------|
| `collision_comparison.png` | Three panels: short-range P across systems; P vs Delta_R overlaid; Lambda pT spectra. Key result: p+p shows clear signal, heavy-ion is washed out by combinatorial dilution |

## Key parameters

| Parameter | Default | Controls |
|-----------|---------|----------|
| `string_tension` | 0.2 GeV^2/fm | Schwinger tunneling rate; higher = more pair production |
| `strangeness_suppression` | 0.3 | s/u production ratio; lower = fewer Lambda pairs |
| `lund.a` | 0.68 | Soft hadron suppression in fragmentation |
| `lund.b` | 0.98 GeV^-2 | Hard hadron suppression in fragmentation |
| `feeddown_fraction` | 0.89 | Fraction of Lambdas from Sigma0 decay |
| `sigma0_depolarization` | 1/3 | Spin dilution factor per feed-down Lambda |
| `decoherence_scale` | 0.80 | Gaussian width (in Delta_R) for spin decoherence |
| `vacuum_spin_correlation` | 1.0 | Fraction of ss-bar pairs with aligned spins |

## References

- STAR Collaboration, "Measuring spin correlation between quarks during QCD confinement", Nature 650, 65-71 (2026). https://www.nature.com/articles/s41586-025-09920-0
- B. Andersson et al., "The Lund model", Cambridge University Press (1998)
- J. Schwinger, "On gauge invariance and vacuum polarization", Phys. Rev. 82, 664 (1951)
