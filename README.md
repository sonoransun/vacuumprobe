# Vacuum Probe

vacuumprobe explores high energy collision mechanisms for liberation of virtual quark-antiquark pairs from the vacuum.

Multiple types of collisions are analyzed to discern their relative impact on particle reification.

**Live site:** https://sonoransun.github.io/vacuumprobe/ 


## Physics background

### The QCD vacuum

The quantum vacuum is not empty. In Quantum Chromodynamics (QCD), it is filled with fluctuating gluon fields and virtual quark-antiquark pair condensates. The quark condensate, a nonzero expectation value of quark-antiquark pairs, signals the spontaneous breaking of chiral symmetry and is a defining feature of the strong interaction at low energies.

### Schwinger mechanism

When high-energy particles collide, the strong color force stretches a chromoelectric flux tube (string) between separating quarks. New quark-antiquark pairs can tunnel out of this string via the Schwinger mechanism, with probability

    P ~ exp(-pi * m_perp^2 / kappa)

where `m_perp = sqrt(m_q^2 + pT^2)` is the transverse mass and `kappa ~ 1 GeV/fm ~ 0.2 GeV^2` is the string tension. The simulation evaluates this exponential with effective *constituent* quark masses (u,d ~ 330 MeV, s ~ 430 MeV) — bare masses would give almost no suppression — so the phenomenological strangeness suppression s/u ~ 0.3 *emerges* from kappa rather than being imposed. Charm (constituent ~1.6 GeV) comes out suppressed by ~17 orders of magnitude, i.e. never produced from the vacuum.

### Lund string fragmentation

The produced quark pairs break the string into segments that form hadrons. The energy sharing between hadrons follows the Lund symmetric fragmentation function:

    f(z) = (1/z) * (1-z)^a * exp(-b * m_perp^2 / z)

where `z` is the fraction of the string's light-cone momentum taken by each hadron, and `a`, `b` are tunable parameters. This model, implemented in PYTHIA, successfully describes hadron production across a wide range of collision energies.

### Why Lambda hyperons are special

The Lambda baryon (uds) has a unique spin structure. In the SU(6) quark model, the light u and d quarks couple to spin-0 and isospin-0:

    |Lambda> = (1/sqrt(2)) * (|ud> - |du>) x |s>

This means the strange quark carries 100% of the Lambda's spin. When a spin-correlated strange quark-antiquark pair is produced from the vacuum, their spin alignment is directly inherited by the Lambda and Lambda-bar hyperons they form.

### Feed-down depolarization

Not all reconstructed Lambdas are produced directly: some come from the electromagnetic decay Sigma0 -> Lambda + gamma. The full spin-transfer chain is s -> Sigma0 (SU(6) coefficient -1/3) followed by the M1 decay Sigma0 -> Lambda gamma (transfer -1/3), so a feed-down Lambda retains only +1/9 of the s-quark polarization. The simulation applies this factor per feed-down Lambda, with the feed-down fraction set by `feeddown_fraction` (default 0.25, from the produced Sigma0/Lambda ratio of about 1/3). Larger feed-down rapidly dilutes the pair correlation — it enters squared, P = ((1 - f_fd) + f_fd/9)^2 / 3 — so at the 89% figure sometimes quoted for inclusive samples the maximum observable correlation would be only 0.015, far below the STAR measurement.

### Quantum decoherence

The spin correlation between Lambda-Lambda-bar pairs is strongest when the pair emerges close together in phase space (small angular separation Delta_R). At larger separations, the correlation vanishes, consistent with quantum decoherence during hadronization. The STAR collaboration observed this effect by measuring the correlation as a function of Delta_R = sqrt(Delta_y^2 + Delta_phi^2). The simulation applies Gaussian decoherence at generation time: each pair's spins are scaled so the pair correlation carries a factor exp(-Delta_R^2 / 2 sigma^2) evaluated at the pair's actual separation. The measured P(Delta_R) falloff is therefore the product of this intrinsic decoherence and the combinatorial dilution from cross-pair backgrounds.

### The gluon junction and baryon-number transport

Baryon number may not be carried by the three valence quarks at all. In the
baryon-junction picture (Rossi & Veneziano; Kharzeev), it rides on the Y-shaped
gluon junction that ties the quarks together — and STAR's comparison of net-baryon
and net-charge stopping in nuclear collisions supports this: roughly twice as much
baryon number as electric charge is transported to midrapidity, with the net-baryon
rapidity distribution falling as exp(-alpha_B * dy) from the beam, alpha_B ~ 0.64
("Tracking the baryon number with nuclear collisions", Science 393, 727 (2026)).
The simulation implements this as an optional per-event afterburner
(`junction.BaryonTransport`, configured by `JunctionParams`, OFF by default so all
seeded results are unchanged): each beam baryon deposits its baryon number at a
rapidity drawn from the mechanism's exponential (one pair per pp collision, one per
simulated binary collision in heavy ion; e+e- has no incoming baryon number),
hadronizing democratically from sea quarks in `mode="junction"` (p/n equally plus a
Schwinger-derived Lambda share, mean stopped charge ~ 0.44 -> B/Q ~ 2.3) or keeping
its valence identity in the schematic `mode="quark"` contrast. Enable it on the
command line with `--junction junction` (or `--junction quark`).

Two further signatures separate the mechanisms. **The discriminator across beams**:
in quark transport the charge rides with the baryon number, so the stopped-baryon
B/Q equals A/Z of the beam — `BaryonTransport` receives Z/A from
`HeavyIonParams.charge_number_Z` and in `mode="quark"` stops a proton with that
probability, a neutron otherwise (pp beams keep the always-proton B/Q = 1 path).
In junction transport the junction dresses with an isospin-symmetric sea, so
B/Q ~ 2.3 *independent* of the beam's Z/A — exactly the Z-dependence STAR's
Ru-96/Zr-96 isobar comparison exploited. **The energy scan**: the midrapidity
net-baryon density falls as exp(-alpha_B * y_beam) with beam rapidity, so the
shallow junction slope (0.64, against the steeper valence expectation) is why
stopped baryons persist all the way up to collider energies. One back-reaction on
the main measurement: a junction-stopped Lambda enters the analysis as an unpaired,
unpolarized candidate, so enabling transport slightly dilutes the short-range signal
fraction f_sig (measured in panel d of the study; P_short moves only within errors).
The 4-panel `junction` study measures all of this, the way the experiment framed it.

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
| `particles.py` | PDG particle data: masses, quantum numbers, decay channels, weak-decay alphas, and the constituent masses used in the Schwinger weight |
| `kinematics.py` | Relativistic four-vectors, Lorentz boosts, two-body decay (isotropic, and polarized with the parity-violating 1 + alpha P cos(theta) distribution — used to decay every Lambda) |
| `config.py` | All tunable physics parameters: string tension, Lund a/b, fragmentation/baryon-pair kinematics, spin decoherence scale, feed-down fraction, analysis cuts |
| `schwinger.py` | Schwinger tunneling pair production: flavor weights derived from exp(-pi m^2/kappa) at constituent masses (u, d, s, c), transverse momentum |
| `spin.py` | Polarization-vector formalism: vacuum pair alignment (triplet state), SU(6) spin transfer to Lambda, per-instance Sigma0 depolarization, pair-level Gaussian decoherence |
| `string_fragmentation.py` | Lund string breaking with meson and baryon (diquark) production; collimated Lambda-Lambda-bar pair kinematics placing same-origin pairs at small Delta_R |
| `collisions.py` | Event generation for p+p, e+e-, and heavy-ion collisions (impact-parameter-sampled centrality and vorticity polarization); polarized Lambda -> p pi decay pass |
| `observables.py` | cos(theta\*) from boosted daughter protons (physical mode) or sampled from the analytic pair distribution (truth mode); P extraction via curve fit |
| `analysis.py` | STAR-style analysis chain: kinematic cuts (pT, rapidity), pair finding for LLbar + same-sign controls, short/long-range classification, MC-truth signal extraction |
| `export.py` | JSON serialization of `AnalysisResult` (`simulate --json`) |
| `visualization.py` | Publication-quality matplotlib plots for all physics observables and model components |

Model simplifications worth knowing: string endpoint flavors are decorative (the
e+e- charge^2 flavor selection does not alter the produced hadron mix — there is
no leading-particle effect), and "long-range" pairs are defined as the complement
of the short-range box rather than by an independent outer cut. Every stored
hadron is exactly on-shell (E^2 = p^2 + m^2).

## Usage

```bash
# Install
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

# Simulate p+p collisions at 200 GeV
python -m vacuumprobe simulate --collision pp --energy 200 --events 50000

# Same, with the gluon-junction baryon-transport afterburner enabled
# (--junction quark gives the valence-quark contrast; default off)
python -m vacuumprobe simulate --collision pp --energy 200 --events 50000 --junction junction

# Parallel event generation (deterministic per (seed, workers), but a
# different random stream than the serial run) and JSON export
python -m vacuumprobe simulate --events 200000 --seed 42 --workers 4 --json output/pp200.json

# Compare all collision types side by side
python -m vacuumprobe compare --events 30000

# Plot Schwinger production rates only
python -m vacuumprobe schwinger

# Full analysis with all systems and all plots (systems run in parallel processes)
python run_analysis.py
python run_analysis.py --events 5000       # reduced smoke run

# Exploratory studies (see the Studies section below)
python -m vacuumprobe study --list
python -m vacuumprobe study hypothesis
python -m vacuumprobe study all            # everything, a few minutes

# Test suite
pip install -e ".[dev]"
python -m pytest -q                        # 41 tests, ~10 s
```

## Interactive tutorial

`docs/index.html` is a self-contained interactive tutorial and exploration of the
physics — Schwinger flavor gate, Lund fragmentation, the self-analyzing Lambda
decay, the cos(theta*) measurement, decoherence, a CHSH/Bell explorable, and the
actual simulation output — with every chart computed live in the browser from the
same formulas this package implements. Open it locally
(`open docs/index.html`) or serve the repository with GitHub Pages
(Settings -> Pages -> deploy from branch, folder `/docs`; a `.nojekyll` marker is
included).

## Output guide

### Physics concept plots

| File | What it shows | How to interpret |
|------|---------------|------------------|
| `schwinger_rates.png` | Pair production probability vs quark mass | Exponential suppression: u,d are copious; s is suppressed ~3x; c is negligible |
| `lund_fragmentation.png` | Fragmentation function f(z) for several m_perp | Higher m_perp shifts the peak to larger z (heavier hadrons carry more momentum) |
| `feeddown_depolarization.png` | Lambda sample composition and signal dilution curve | Left bar chart shows the configured feed-down fraction (default 25%); right curve shows how P drops from 1/3 toward zero with increasing feed-down |
| `decoherence_model.png` | The decoherence model the generator applies, against the measured points | Intrinsic curve (1/3)E[f1f2]D(DR); multiplying by the measured signal fraction should reproduce the inclusive simulation points (closure) |

### Per-collision-system plots (generated for each of pp_200, pp_510, ee_91, auau_200)

| File pattern | What it shows | What to look for |
|-------------|---------------|-------------------|
| `*_angular_dist_{LLbar,LL,LbarLbar}.png` | cos(theta\*) distribution for short-range and long-range pairs, per pair type | A negative slope (for LLbar) means positive P; red band shows fit uncertainty. LL and LbarLbar are pure-combinatorial control channels — expect flat |
| `*_P_vs_deltaR.png` | Spin correlation vs pair separation Delta_R, with the same-sign controls overlaid | Signal strongest at small Delta_R, vanishing at large; STAR data point in red; dashed curve is decoherence fit; open markers (controls) should sit at zero |
| `*_kinematics.png` | Lambda pT, rapidity, and event multiplicity | Gray shading shows regions outside STAR acceptance cuts |
| `*_signal_extraction.png` | MC-truth decomposition of signal vs combinatorial pairs | Left: same-origin (green) vs combinatorial (red dashed); right: signal fraction enrichment at small Delta_R |

### Cross-system comparison

| File | What it shows |
|------|---------------|
| `collision_comparison.png` | Three panels: short-range P across systems; P vs Delta_R overlaid; Lambda pT spectra. Key result: p+p shows clear signal, heavy-ion is washed out by combinatorial dilution |

## Key parameters

| Parameter | Default | Controls |
|-----------|---------|----------|
| `schwinger.string_tension` | 1.0 GeV/fm | Schwinger tunneling rate (0.197 GeV^2); sets the derived flavor suppression |
| `schwinger.strangeness_suppression` | None (derived ~0.30) | s/u production ratio; None derives it from the Schwinger exponential at constituent masses |
| `schwinger.pt_sigma` | 0.32 GeV | Produced-quark pT width; None derives sqrt(kappa/2pi) ~ 0.18 |
| `lund.a` | 0.68 | Hard hadron suppression: the (1-z)^a factor kills z -> 1 |
| `lund.b` | 0.98 GeV^-2 | Soft hadron suppression: the exp(-b m_perp^2/z) factor kills z -> 0 |
| `fragmentation.diquark_prob` | 0.15 | Baryon-pair probability per string break (Lambda yield vs combinatorial purity) |
| `fragmentation.strange_baryon_prob` | 0.45 | Lambda/Sigma vs proton when a diquark fires |
| `fragmentation.pair_pt_sigma` | 1.6 GeV | Common transverse boost of the pair system; main lever for the short-range signal fraction |
| `fragmentation.pair_mass_excess_scale` | 0.15 GeV | Pair invariant mass above threshold (relative momentum) |
| `fragmentation.pair_rapidity_width` | 0.5 | Pair-system rapidity width at 200 GeV (grows ~ln sqrt_s) |
| `spin.decay_mode` | "physical" | Real polarized Lambda decays vs analytic truth-P sampling |
| `junction.mode` | "off" | Baryon-number transport: "junction" (slope 0.64, sea hadronization) or "quark" (schematic contrast); off = bit-identical to no transport |
| `junction.junction_slope` | 0.64 | STAR's fitted net-baryon rapidity-loss slope alpha_B |
| `heavy_ion.charge_number_Z` | 79 (Au) | Beam proton number; Z/A sets the quark-mode stopped p:n mix (B/Q = A/Z, the isobar discriminator) — junction mode is Z-independent |
| `spin.feeddown_fraction` | 0.25 | Fraction of Lambdas from Sigma0 decay |
| `spin.sigma0_depolarization` | 1/9 | Net s->Sigma0->Lambda spin transfer per feed-down Lambda ((-1/3) x (-1/3)) |
| `spin.decoherence_scale` | 0.80 | Gaussian width (in Delta_R) for pair spin decoherence |
| `spin.vacuum_spin_correlation` | 1.0 | Fraction of ss-bar pairs with aligned spins |

## Exploratory studies

`python -m vacuumprobe study <name>` runs self-contained physics studies; each writes `output/studies/<name>.png` plus a JSON record of every number on the plot. Tier-1 studies share one "maximum information" base run and replay it under different spin-side parameters (spins never feed back into kinematics, so a parameter point costs milliseconds instead of a re-simulation); tier-2 studies add regeneration sweeps.

| Study | Tier | Question it answers |
|-------|------|---------------------|
| `hypothesis` | 1 | What would STAR have seen if the vacuum produced quantum singlets (P = -1), classical antiparallel pairs (P = -1/3), or uncorrelated spins — instead of aligned pairs? The sign of the slope discriminates unambiguously, and the quantum-vs-classical singlet gap is a Bell-type distinction. |
| `bell` | 1 | The full CHSH construction on simulated decay daughters: E(a,b) recovered via the 9/(alpha alpha-bar) amplification, |S| per vacuum hypothesis against the classical bound 2 and Tsirelson's 2 sqrt(2), and the decoherence window Delta_R < sigma sqrt(ln 2) inside which a hypothetical vacuum singlet would still violate Bell. Any classical spin-vector assignment caps at 2 sqrt(2)/3 ~ 0.94; only the entangled state crosses 2. |
| `sensitivity` | 1 | Which parameters dominate the measured signal: 1D scans in feed-down, correlated fraction and decoherence scale (Monte Carlo points on exact analytic curves), plus the chi^2 region of (feed-down x decoherence) values compatible with STAR's 0.181 +/- 0.041. |
| `projection` | 1 | How many pairs/events establish P = 0.18 at 3 sigma / 5 sigma? Bootstrap error scaling against the analytic 3.06/sqrt(N) law. |
| `feeddown_anatomy` | 1 | How the Sigma0-chain spin transfer propagates: pair classes P-P/P-F/F-F with correlations (1/3), (1/3)d, (1/3)d^2 for the chain factor d = 1/9, whose weighted sum reproduces `expected_correlation_su6` to ~1%. |
| `centrality` | 1 | Where multiplicity kills the signal: the same-origin correlation is intact at every centrality, but the signal fraction collapses ~1/N and the inclusive P drowns — why STAR used p+p, not Au+Au. |
| `decoherence_closure` | 2 | Can the standard Gaussian fit to P(Delta_R) recover an injected decoherence scale? Only at small sigma: at large sigma the fit saturates because it starts measuring the signal-fraction falloff instead — the two effects are degenerate in the inclusive observable. |
| `energy_scan` | 2 | pp yields, purity and signal from 62.4 to 900 GeV (energy enters via string count and rapidity width). |
| `flavor_hierarchy` | 2 | The Schwinger flavor hierarchy with bare vs constituent masses: bare masses give s/u = 0.87 (no suppression!) — the textbook story requires constituent masses, where s/u = 0.30 emerges and charm lands at 1e-17. |
| `vorticity` | 2 | The other spin signal in heavy ions: global Lambda polarization from fluid vorticity vs centrality, measured from decay daughters the way STAR measures it. Lambda and Lambda-bar align the same way (unlike any magnetic effect), the polarization grows toward peripheral collisions, and the yield-weighted mean closes on the configured 1%. |
| `junction` | 2 | Where does the baryon number go? Four panels: (a) rapidity-loss spectra with fitted slopes (junction 0.64 vs schematic quark 1.4); (b) the stopping excitation function — fraction of transported baryons landing at \|y\| < 1 vs beam rapidity, MC points on the closed-form truncated-exponential curve whose log-slope *is* alpha_B (why the shallow junction slope still delivers baryons at collider energies); (c) the isobar discriminator — stopped B/Q vs beam A/Z for p+p, Ru-96, Zr-96, Au-197: quark transport tracks A/Z, the junction sits flat at 2/(1-f_s) ~ 2.3, the Z-dependence STAR's Ru/Zr comparison exploited; (d) the back-reaction on the spin measurement — junction-stopped unpaired Lambdas pad the combinatorial background for a small f_sig dip, P_short stable within errors (Science 393, 727 (2026)). |

## References

- STAR Collaboration, "Measuring spin correlation between quarks during QCD confinement", Nature 650, 65-71 (2026). https://www.nature.com/articles/s41586-025-09920-0
- B. Andersson et al., "The Lund model", Cambridge University Press (1998)
- J. Schwinger, "On gauge invariance and vacuum polarization", Phys. Rev. 82, 664 (1951)
- STAR Collaboration, "Tracking the baryon number with nuclear collisions", Science 393, 727 (2026). DOI 10.1126/science.ads5962 — the junction study's subject
- STAR Collaboration, "Global Lambda hyperon polarization in nuclear collisions", Nature 548, 62 (2017) — the vorticity study's subject
- J. F. Clauser, M. A. Horne, A. Shimony, R. A. Holt, "Proposed experiment to test local hidden-variable theories", Phys. Rev. Lett. 23, 880 (1969) — the CHSH inequality used by the bell study
