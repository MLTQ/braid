#!/usr/bin/env python3
"""
Extract multi-context concept manifolds for Demo #2 ("Concept Body" 3D Iso-Surface):
  - Concept A: WAVE   (120 distinct contextual realizations across 6 domains)
  - Concept B: ENERGY (120 distinct contextual realizations across 6 domains)

Streams 16 key milestones (Step 0 -> 71,000) through GPU 1 (RTX 2070 SUPER)
without touching GPU 0 (RTX 4090 running the 31M causal control).
"""
import json, math, os, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/home/m/Code/Braid/scripts")
import extract_platonic_trajectories as ept

OUT_DIR = "/run/media/m/Akashic/ML/Braid/analysis"

WAVE_DOMAINS = [
    ("Fluid & Ocean", "#38bdf8", [
        "Ocean waves rise and curl into white foam as they approach the sandy shore.",
        "Dropping a pebble into a calm pond sends circular surface ripples expanding outward.",
        "Wind blowing across open water transfers momentum into growing gravity waves.",
        "A fast boat carves a V-shaped Kelvin wake wave trailing behind its stern.",
        "Undersea earthquakes displace entire water columns to trigger devastating tsunami waves.",
        "Capillary waves on water are tiny ripples governed mainly by surface tension.",
        "Surfers wait beyond the break zone for long-period ocean swell waves to arrive.",
        "Water molecules in a deep ocean wave move in nearly circular orbits as the crest passes.",
        "Shoaling waves grow taller and steeper when entering shallow coastal waters.",
        "Tidal bores send a single rolling wave surging upstream against a river current.",
        "Rogue waves form in the open sea when multiple wave trains constructively superpose.",
        "Breaking waves dissipate their kinetic energy into turbulent surf and coastal erosion.",
        "Internal waves propagate slowly beneath the ocean surface along density thermoclines.",
        "Harbor seawalls reflect incoming storm waves to create choppy standing water.",
        "A stone skipping across a lake excites concentric rings of trailing surface waves.",
        "Tsunami waves travel hundreds of kilometers per hour across deep ocean basins.",
        "Windward swells generate long rhythmic wave trains that cross entire oceans.",
        "Ripples in a puddle refract around submerged stones and bend into shadowed regions.",
        "Wave crests and troughs alternate smoothly along the wind-swept surface of a lake.",
        "A solitary soliton wave travels down a narrow canal without dispersing its shape.",
    ]),
    ("Acoustic & Music", "#fb923c", [
        "Sound waves travel through air as alternating compressions and rarefactions of pressure.",
        "Plucking a guitar string sets up standing waves with fixed nodes at both bridges.",
        "The harmonic overtones of a violin string give each musical note its rich timbre.",
        "Two musical tones slightly out of tune produce slow periodic amplitude beats.",
        "An organ pipe resonates when its air column supports an integer number of half-waves.",
        "A passing ambulance siren shifts pitch due to the acoustic Doppler wave effect.",
        "Concert halls are designed so reflected sound waves blend smoothly without harsh echoes.",
        "Ultrasonic sound waves bounce off internal tissues to create medical sonogram images.",
        "A singer shatters a crystal glass by matching its natural acoustic resonant wave frequency.",
        "Subwoofers push large volumes of air to radiate long-wavelength bass sound waves.",
        "Chladni sand patterns reveal the two-dimensional nodal lines of vibrating acoustic waves.",
        "Noise-canceling headphones inject inverted sound waves to destructively cancel cabin hum.",
        "A supersonic jet outruns its own pressure waves and trails a sharp conical shock wave.",
        "Bats navigate dark caves by timing the echoes of high-frequency chirped sound waves.",
        "Musical octaves correspond to doubling the fundamental frequency of a vibrating wave.",
        "Longitudinal acoustic waves oscillate parallel to the direction the sound energy travels.",
        "Flute players excite standing air waves inside a cylindrical tube by blowing across an edge.",
        "Acoustic impedance mismatch between air and water reflects most airborne sound waves.",
        "A tuning fork radiates a nearly pure sinusoidal pressure wave at a single pitch.",
        "Reverberation occurs when overlapping reflected sound waves decay gradually in a room.",
    ]),
    ("Math & Fourier", "#fbbf24", [
        "A pure sine wave is uniquely parameterized by its amplitude, angular frequency, and phase.",
        "Fourier's theorem decomposes any periodic wave into a sum of orthogonal harmonic sinusoids.",
        "The one-dimensional wave equation relates the second time derivative to spatial curvature.",
        "D'Alembert's solution splits a linear wave into left-traveling and right-traveling profiles.",
        "Superposition means two solutions to a linear wave equation add directly without distortion.",
        "Dispersion occurs when different frequency components of a wave packet travel at different speeds.",
        "Phase velocity tracks a single wave crest whereas group velocity tracks the envelope energy.",
        "The Fourier transform maps a time-domain wave signal into its complex frequency spectrum.",
        "Wavelet transforms analyze localized non-stationary waves simultaneously in time and frequency.",
        "Constructive interference doubles wave amplitude whenever two sinusoids meet exactly in phase.",
        "Destructive interference cancels a wave completely when two equal waves differ by pi radians.",
        "Standing waves are mathematically the sum of two identical counter-propagating traveling waves.",
        "Eigenfunctions of the Laplacian operator define the natural spatial wave modes of a domain.",
        "Complex exponentials exp(i*(kx - wt)) encode plane waves compactly in linear algebra.",
        "The Nyquist sampling theorem states how fast one must sample a bandlimited wave without aliasing.",
        "Square waves require infinitely many odd Fourier harmonics and exhibit Gibbs overshoot.",
        "Wave number k equals two pi divided by wavelength and measures spatial oscillation rate.",
        "Nonlinear Korteweg-de Vries equations balance steepening and dispersion to stabilize soliton waves.",
        "Green's functions describe the outgoing wave response to an instantaneous point impulse.",
        "Helmholtz's equation separates spatial wave geometry from harmonic time dependence.",
    ]),
    ("Optics & EM", "#34d399", [
        "Light propagates through vacuum as transverse oscillating electric and magnetic field waves.",
        "Maxwell's equations predict that electromagnetic waves travel at the constant speed of light.",
        "Young's double-slit experiment proved light behaves as a wave through bright interference fringes.",
        "A glass prism separates white light into a rainbow because different wavelengths refract differently.",
        "Polarizing sunglasses block horizontally polarized light waves reflected off wet roads.",
        "Diffraction causes light waves passing through a narrow aperture to spread out into rings.",
        "Radio antennas broadcast long-wavelength electromagnetic waves carrying modulated information.",
        "Soap bubbles shimmer with iridescent colors due to thin-film optical wave interference.",
        "Lasers emit highly coherent light waves whose crests stay locked in phase over long distances.",
        "Microwaves heat food by driving rotational oscillations in polar water molecules.",
        "X-rays are short-wavelength electromagnetic waves that diffract off crystal atomic lattices.",
        "Optical fibers guide infrared light waves across continents using total internal reflection.",
        "A diffraction grating splits light waves into sharp spectral orders based on wavelength.",
        "Holograms record both the amplitude and phase of scattered light waves to rebuild 3D images.",
        "Brewster's angle eliminates reflected light waves polarized parallel to the plane of incidence.",
        "Radar tracks aircraft by measuring the time delay and Doppler shift of bounced radio waves.",
        "Anti-reflective lens coatings cancel surface reflections using quarter-wavelength wave interference.",
        "Electromagnetic wave spectra span continuously from kilometers-long radio waves to gamma rays.",
        "Evanescent optical waves decay exponentially across a boundary during frustrated reflection.",
        "Huygens' principle models every point on a wavefront as a source of secondary spherical wavelets.",
    ]),
    ("Quantum Mechanics", "#a78bfa", [
        "Louis de Broglie proposed that every moving particle possesses a matter wavelength h over p.",
        "The Schrodinger wave equation governs the unitary time evolution of a quantum wavefunction.",
        "Born's rule interprets the squared modulus of the complex wavefunction as probability density.",
        "Individual electrons fired one by one through two slits still build up a wave interference pattern.",
        "Quantum tunneling lets a matter wavefunction penetrate exponentially through a potential barrier.",
        "Atomic orbitals are three-dimensional standing electron waves bound around a positively charged nucleus.",
        "Heisenberg's uncertainty principle mirrors the Fourier trade-off between wave position and momentum.",
        "A localized quantum particle is described by a wave packet combining many momentum eigenstates.",
        "Superposition allows a quantum wavefunction to occupy multiple basis states simultaneously.",
        "Wavefunction phase differences drive Aharonov-Bohm interference even where magnetic fields vanish.",
        "Measurement decoherence entangles a quantum wave with its environment, suppressing interference.",
        "Bloch waves describe electrons propagating coherently through the periodic potential of a crystal.",
        "Bose-Einstein condensates lock millions of ultracold atoms into a single macroscopic matter wave.",
        "Quantum harmonic oscillators possess quantized stationary wave states with discrete energy levels.",
        "Neutron interferometry demonstrates gravitational phase shifts directly on quantum matter waves.",
        "Wave-particle duality shows photons exhibit wave diffraction yet deposit energy in discrete quanta.",
        "Feynman's path integral sums complex wave amplitudes over every possible spacetime trajectory.",
        "Evanescent electron waves inside a scanning tunneling microscope image individual surface atoms.",
        "Spinors represent relativistic fermionic wavefunctions governed by the Dirac wave equation.",
        "Quantum wave packets spread in width over time due to free-particle quadratic dispersion.",
    ]),
    ("Cosmos & Seismic", "#f43f5e", [
        "Gravitational waves are ripples in the curvature of spacetime predicted by general relativity.",
        "LIGO laser interferometers detected spacetime waves from two inspiraling black holes colliding.",
        "Merging neutron stars emit both gravitational waves and a bright kilonova flash of light.",
        "Baryon acoustic oscillations froze primordial sound waves into the cosmic microwave background.",
        "Spiral arms in disk galaxies behave like grand-design gravitational density waves.",
        "Earthquakes radiate fast compressional P-waves followed by slower shear S-waves through rock.",
        "Seismic S-waves cannot travel through liquid iron, proving Earth has a molten outer core.",
        "Helioseismology maps the Sun's interior by observing acoustic waves rippling across its surface.",
        "Alfven waves propagate along magnetic field lines threading the solar corona and space plasma.",
        "Cosmological redshift stretches ancient light waves as the fabric of the universe expands.",
        "Pulsar timing arrays search for ultra-low-frequency gravitational waves from supermassive binaries.",
        "Planetary Rossby waves meander across Earth's jet stream due to Coriolis force gradients.",
        "Atmospheric gravity waves sculpt lenticular clouds downwind of steep mountain ranges.",
        "Shock waves from supernova explosions compress interstellar gas clouds to trigger star birth.",
        "Magnetohydrodynamic waves heat plasma inside accretion disks swirling around black holes.",
        "Seismographs triangulate earthquake epicenters from arrival-time gaps between P and S waves.",
        "Primordial inflationary tensor waves could imprint faint B-mode swirls on CMB polarization.",
        "Surface Rayleigh and Love seismic waves roll horizontally and cause the heaviest building damage.",
        "Radio telescopes capture 21-centimeter hydrogen waves from cold neutral gas across galaxies.",
        "Solar flares launch coronal blast waves and energetic particle storms across the heliosphere.",
    ]),
]

ENERGY_DOMAINS = [
    ("Everyday & Mechanics", "#38bdf8", [
        "A rolling boulder gains kinetic energy proportional to its mass and the square of its speed.",
        "Lifting a heavy box onto a high shelf stores gravitational potential energy against gravity.",
        "Compressing a coiled steel spring stores elastic potential energy that snaps back when released.",
        "A swinging pendulum continuously trades potential energy at its peak for kinetic energy at bottom.",
        "Braking a speeding car converts kinetic energy into frictional heat inside the brake rotors.",
        "Roller coasters plunge down tall hills converting stored height energy into thrilling speed.",
        "Mechanical work equals the force applied along a displacement, transferring energy to an object.",
        "Friction slowly drains mechanical energy from a sliding puck until it glides to a stop.",
        "A taut bowstring holds elastic strain energy before launching an arrow rapidly forward.",
        "Power measures the rate at which energy is transferred or mechanical work is performed per second.",
        "Hydroelectric dams capture the gravitational energy of falling river water to spin turbines.",
        "Flywheels store rotational kinetic energy in heavy spinning disks to smooth engine output.",
        "In an elastic billiard collision both total momentum and total kinetic energy are conserved.",
        "Inelastic car crashes deform metal frames and convert kinetic energy into heat and sound.",
        "Wind turbines harvest the kinetic energy of moving air masses to generate electrical power.",
        "Escape velocity is the minimum speed whose kinetic energy overcomes a planet's gravitational well.",
        "A diver bouncing on a springboard channels downward motion into stored bending energy.",
        "Potential energy curves reveal stable equilibria wherever the energy landscape forms a local valley.",
        "Conservative forces like gravity allow total mechanical energy to stay constant along closed paths.",
        "Trebuchet counterweights drop heavy stones to transfer gravitational energy into projectile flight.",
    ]),
    ("Thermal & Entropy", "#fb923c", [
        "Temperature measures the average random translational kinetic energy of molecules in a gas.",
        "The first law of thermodynamics states that internal energy changes by heat added minus work done.",
        "Heat flows spontaneously from hot bodies to cold bodies until thermal equilibrium is reached.",
        "Carnot's theorem caps the maximum fraction of thermal energy a heat engine can turn into work.",
        "Melting ice absorbs latent heat energy to break crystal bonds without raising its temperature.",
        "Boiling water consumes vaporization energy to free liquid molecules into expanding steam.",
        "Entropy quantifies how energy disperses across accessible microscopic configurations of a system.",
        "Helmholtz free energy F equals U minus TS and determines usable work at constant temperature.",
        "Gibbs free energy predicts whether a chemical reaction proceeds spontaneously at constant pressure.",
        "The equipartition theorem assigns half kT of thermal energy to each quadratic degree of freedom.",
        "Blackbody radiation distributes electromagnetic thermal energy across wavelengths via Planck's law.",
        "Steam engines burn coal to convert chemical energy into hot gas expansion and mechanical work.",
        "Thermal conduction transfers vibrational energy from atom to atom across a heated metal bar.",
        "Convection currents carry warm buoyant fluid upward, redistributing thermal energy in oceans.",
        "Specific heat capacity measures how much thermal energy raises one kilogram by one kelvin.",
        "Adiabatic compression pumps work into a gas and raises its internal thermal energy rapidly.",
        "Heat pumps expend electrical energy to move thermal energy uphill from cold air into a home.",
        "Waste heat represents degraded low-grade thermal energy that can no longer drive useful work.",
        "Boltzmann factors weight microstates exponentially by their energy divided by thermal energy kT.",
        "Phase transitions occur when competition between internal energy and entropy tips free energy.",
    ]),
    ("Chemical & Biological", "#34d399", [
        "Photosynthesis captures solar photon energy to synthesize glucose from carbon dioxide and water.",
        "Cellular respiration oxidizes sugars inside mitochondria to store chemical energy in ATP bonds.",
        "Adenosine triphosphate acts as the universal energy currency powering molecular motors in cells.",
        "Activation energy is the barrier reactants must surmount before a chemical bond rearranges.",
        "Enzymes accelerate biochemical reactions by lowering the activation energy transition state.",
        "Combusting methane releases exothermic chemical bond energy as bright flame and hot exhaust.",
        "Lithium-ion batteries store electrochemical energy by shuttling ions between layered electrodes.",
        "Endothermic reactions absorb heat energy from their surroundings to forge higher-energy bonds.",
        "Food calories measure the chemical energy human metabolism extracts from carbohydrates and fats.",
        "Hydrogen fuel cells convert chemical energy directly into electricity with water as exhaust.",
        "Chlorophyll pigments absorb red and blue light energy to excite electrons in plant leaves.",
        "Proton gradients across mitochondrial membranes store chemiosmotic energy driving ATP synthase.",
        "Muscle fibers contract by hydrolyzing ATP chemical energy into pulling mechanical force.",
        "Bond dissociation energy measures the strength required to cleave a covalent chemical bond.",
        "Electrolysis uses electrical energy to split water molecules into hydrogen and oxygen gas.",
        "Ecosystem food webs lose roughly ninety percent of biological energy at each trophic level.",
        "Fermentation yields modest cellular energy anaerobically when oxygen is unavailable to yeast.",
        "Bioluminescent fireflies convert chemical energy directly into cold visible light efficiently.",
        "Fossil fuels lock ancient photosynthetic solar energy inside underground hydrocarbon deposits.",
        "Calorimeters measure enthalpy changes by tracking thermal energy released during reactions.",
    ]),
    ("Electric & Fields", "#fbbf24", [
        "A charged capacitor stores electrostatic energy inside the electric field between its plates.",
        "An inductor carrying current stores magnetic field energy proportional to half L times I squared.",
        "Voltage measures electrical potential energy per unit charge separating two circuit terminals.",
        "Poynting's vector tracks the directional flow of electromagnetic energy through empty space.",
        "Photovoltaic solar panels convert incoming light energy directly into electric current.",
        "Joule heating dissipates electrical energy as warmth whenever current flows through resistance.",
        "Electric power grids step up voltage to minimize resistive energy loss across long transmission lines.",
        "Electromagnetic field energy density sums the squares of local electric and magnetic fields.",
        "Lightning bolts discharge colossal electrostatic potential energy built up inside storm clouds.",
        "Superconducting coils circulate electric current indefinitely without losing magnetic energy.",
        "Transformers transfer electrical energy magnetically between primary and secondary wire windings.",
        "Electric motors turn electrical energy into rotating shaft torque using Lorentz magnetic forces.",
        "A battery electromotive force does work lifting charges to higher electrical potential energy.",
        "Piezoelectric crystals convert mechanical squeezing energy directly into small electric voltages.",
        "Radio receivers capture tiny fractions of electromagnetic wave energy oscillating across antennas.",
        "Capacitive flashguns dump stored electrical energy in milliseconds to produce brilliant light.",
        "Eddy currents induced in metal plates dissipate kinetic energy cleanly in magnetic braking.",
        "Dielectric materials polarize to increase the electrical energy a capacitor holds at fixed voltage.",
        "Thermoelectric generators convert temperature differences directly into electrical voltage energy.",
        "Alternating current oscillates energy back and forth between electric and magnetic components.",
    ]),
    ("Quantum & Nuclear", "#a78bfa", [
        "Max Planck discovered that electromagnetic radiation exchanges energy in discrete quanta h times f.",
        "Einstein's equation E equals mc squared equates rest mass directly to immense relativistic energy.",
        "Atomic electrons emit a photon whose energy exactly matches the jump between quantized levels.",
        "Zero-point energy prevents a quantum harmonic oscillator from ever sitting completely motionless.",
        "Nuclear fusion in stellar cores combines hydrogen into helium, releasing binding energy as light.",
        "Nuclear fission splits heavy uranium nuclei, liberating kinetic energy of flying daughter fragments.",
        "The photoelectric effect requires each photon's energy to exceed a metal's work function.",
        "Fermi energy marks the highest occupied quantum energy level of electrons in a cold metal.",
        "Semiconductor band gaps separate valence electron energies from mobile conduction band states.",
        "Particle accelerators boost protons to tera-electronvolt energies to create heavy exotic particles.",
        "Pair production converts a high-energy gamma photon directly into an electron and a positron.",
        "Matter-antimatter annihilation transforms one hundred percent of rest mass into pure photon energy.",
        "The Hamiltonian operator generates time evolution and its eigenvalues are the system's energy levels.",
        "Noether's theorem proves conservation of energy follows directly from time-translation symmetry.",
        "Nuclear binding energy per nucleon peaks near iron, explaining why fusion and fission both release heat.",
        "Quantum vacuum fluctuations briefly borrow energy allowed by the energy-time uncertainty relation.",
        "Superconductors open an energy gap that protects paired electrons from scattering off lattice vibrations.",
        "Beta decay releases nuclear energy shared continuously among an electron, antineutrino, and recoil.",
        "Ionization energy is the minimum quantum energy needed to strip an electron completely from an atom.",
        "Relativistic total energy satisfies E squared equals p squared c squared plus m squared c fourth.",
    ]),
    ("Cosmos & Info", "#f43f5e", [
        "Dark energy drives the accelerating expansion of the universe and dominates cosmic energy density.",
        "The stress-energy tensor tells spacetime how mass, energy, and pressure curve gravitational geometry.",
        "Quasars shine brighter than entire galaxies by converting gravitational accretion energy into radiation.",
        "A core-collapse supernova radiates almost all its gravitational binding energy in a burst of neutrinos.",
        "Landauer's principle establishes a minimum kT ln 2 energy cost to erase a single bit of information.",
        "Hopfield neural networks recall stored memories by rolling downhill on an abstract energy landscape.",
        "Energy-based generative models assign low scalar energy to plausible data and high energy to noise.",
        "Cosmic ray particles strike Earth's upper atmosphere carrying macroscopic kinetic energies in one proton.",
        "Black hole Hawking radiation slowly drains mass-energy away over astronomical evaporation timescales.",
        "The Penrose process extracts rotational energy from the ergosphere surrounding a spinning black hole.",
        "Stars maintain hydrostatic equilibrium by balancing inward gravity with outward nuclear energy flux.",
        "Dyson spheres are hypothetical megastructures imagined to capture a star's entire luminous energy.",
        "Kardashev scales classify hypothetical civilizations by their total rate of energy harnessing.",
        "Simulated annealing escapes local minima of an optimization energy function by cooling temperature.",
        "Free-energy minimization frames perception and inference as reducing variational surprise energy.",
        "Cosmic microwave background photons lost nearly all their energy to cosmological expansion redshift.",
        "Gravitational wave emission drains orbital energy from binary pulsars, causing their orbits to shrink.",
        "Active galactic jets channel magnetic spin energy from black holes across millions of light-years.",
        "Maxwell's demon thought experiment links information erasure directly to thermodynamic energy limits.",
        "The Friedmann equation connects the universe's expansion rate directly to its total energy density.",
    ]),
]

# 16 well-spaced milestones spanning Step 0 -> 71,000 across every Spiral phase & depth shift!
TARGET_STEPS = [0, 1000, 2000, 4000, 7000, 10000, 14000, 18000, 24000, 28000, 36000, 42000, 48000, 56000, 64000, 71000]


@torch.no_grad()
def main():
    device = torch.device("cuda:1")  # RTX 2070 SUPER (leaves RTX 4090 untouched!)
    print(f"Extracting multi-context WAVE & ENERGY manifolds on {device}: {torch.cuda.get_device_name(device)}", flush=True)

    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", local_files_only=True)

    def pack_concept(domains):
        items = []
        for di, (dname, dcol, sents) in enumerate(domains):
            for s in sents:
                items.append({"domain_idx": di, "domain": dname, "color": dcol, "text": s})
        enc = [tok.encode(it["text"], add_special_tokens=False)[:48] for it in items]
        lens = np.array([len(e) for e in enc], dtype=np.int32)
        smax = int(lens.max())
        x = np.zeros((len(items), smax), dtype=np.int64)
        for i, e in enumerate(enc):
            x[i, : len(e)] = e
        return items, x, lens, smax

    wave_items, x_w, l_w, smax_w = pack_concept(WAVE_DOMAINS)
    ener_items, x_e, l_e, smax_e = pack_concept(ENERGY_DOMAINS)
    print(f"WAVE: {len(wave_items)} contexts (max_tok={smax_w}) | ENERGY: {len(ener_items)} contexts (max_tok={smax_e})", flush=True)

    catalog = ept.build_checkpoint_catalog(ept.CKPT_DIR)
    selected = [e for e in catalog if (not e["is_twin"]) and e["step"] in TARGET_STEPS]
    assert len(selected) == len(TARGET_STEPS), f"Matched {len(selected)}/{len(TARGET_STEPS)}"

    smax = max(smax_w, smax_e)
    cos, sin = ept.precompute_rope(smax + 8, device)

    def run_bank(w, x_np, l_np, bs=40):
        C = len(l_np)
        S = x_np.shape[1]
        xg = torch.from_numpy(x_np).to(device)
        lg = torch.from_numpy(l_np).to(device)
        pos = torch.arange(S, device=device)[None, :]
        out_mean = np.empty((C, ept.D), dtype=np.float16)
        out_nll = np.empty((C,), dtype=np.float32)
        emb_w = w["embed_tokens.weight"]
        for b0 in range(0, C, bs):
            b1 = min(C, b0 + bs)
            xb, lb = xg[b0:b1], lg[b0:b1]
            mask = (pos < lb[:, None]).unsqueeze(-1).float()
            denom = lb.float().unsqueeze(-1)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                hn = ept.forward_toroid(xb, w, cos, sin, n_passes=4)
            out_mean[b0:b1] = ((hn.float() * mask).sum(dim=1) / denom).to(torch.float16).cpu().numpy()
            out_nll[b0:b1] = ept.compute_sequence_nll(hn, xb, lb, emb_w).cpu().numpy()
        return out_mean, out_nll

    M = len(selected)
    h_wave = np.empty((M, len(wave_items), ept.D), dtype=np.float16)
    nll_wave = np.empty((M, len(wave_items)), dtype=np.float32)
    h_ener = np.empty((M, len(ener_items), ept.D), dtype=np.float16)
    nll_ener = np.empty((M, len(ener_items)), dtype=np.float32)

    t0 = time.time()
    for mi, entry in enumerate(selected):
        tc = time.time()
        w = ept.load_weights(entry["path"], device)
        h_wave[mi], nll_wave[mi] = run_bank(w, x_w, l_w)
        h_ener[mi], nll_ener[mi] = run_bank(w, x_e, l_e)
        del w
        torch.cuda.empty_cache()
        print(
            f"  [{mi+1:2d}/{M}] step={entry['step']:5d} ({entry['filename']}) | "
            f"WAVE PPL={math.exp(nll_wave[mi].mean()):6.2f} | ENERGY PPL={math.exp(nll_ener[mi].mean()):6.2f} | "
            f"{time.time()-tc:.1f}s (tot {time.time()-t0:.1f}s)",
            flush=True,
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    out_npz = os.path.join(OUT_DIR, "multicontext_wave_energy.npz")
    np.savez(
        out_npz,
        steps=np.array([e["step"] for e in selected], dtype=np.int32),
        h_wave=h_wave,
        nll_wave=nll_wave,
        h_ener=h_ener,
        nll_ener=nll_ener,
    )
    out_meta = os.path.join(OUT_DIR, "multicontext_wave_energy_meta.json")
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump({
            "steps": [e["step"] for e in selected],
            "wave_domains": [(n, c) for n, c, _ in WAVE_DOMAINS],
            "energy_domains": [(n, c) for n, c, _ in ENERGY_DOMAINS],
            "wave_items": wave_items,
            "energy_items": ener_items,
        }, f, indent=2)
    print(f"DONE! Saved {out_npz} ({os.path.getsize(out_npz)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
