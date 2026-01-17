"""
Protocol Comparison with Noise + Paper-Ready Figures
=====================================================
Site and block indices: 1-based for all graphs
Includes: Workflow outcome classification matching LaTeX diagram
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear
from enum import Enum

# =============================================================================
# CONFIGURATION
# =============================================================================
N_PAIRS = 10
TIME_MAX = 30.0
N_POINTS = 2000
RANDOM_SEED = 42
N_SHOTS = 1000

J_PARAMS = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])

INITIAL_AMPS = np.array([
    1.0 + 0.0j, 0.5 + 0.5j, 0.3 + 0.2j, 0.1 + 0.4j, 0.2 + 0.1j,
    0.4 + 0.3j, 0.6 + 0.2j, 0.3 + 0.6j, 0.2 + 0.2j, 0.5 + 0.1j,
])

AMPS_NORM = INITIAL_AMPS / np.linalg.norm(INITIAL_AMPS)
TRUE_WEIGHTS = np.abs(AMPS_NORM)**2


# =============================================================================
# WORKFLOW OUTCOME CLASSIFICATION
# =============================================================================

class RecoveryOutcome(Enum):
    EASY_INVERSION = "Easy Inversion"
    SUCCESS = "Success"
    FAILURE = "Failure"
    ARTIFACT = "Artifact"


def classify_outcome(w_rec, w_true, kappa, A_eff, fidelity,
                     kappa_threshold=10.0, 
                     A_eff_threshold=0.5,
                     fidelity_success_threshold=0.90,
                     fidelity_failure_threshold=0.50):
    """
    Classify result according to workflow diagram (refined logic).
    
    Step 1: κ < threshold → Easy Inversion
    Step 2: A_eff < threshold → Failure (DPC/alignment not satisfied)
    Step 3: Tikhonov applied
    Step 4: Verification with fidelity sanity checks
    
    Refinements:
    - F < 0.50 → Failure (regardless of d_true vs d_unif)
    - F ≥ 0.90 AND d_true < d_unif → Success
    - F ≥ 0.90 AND d_true ≥ d_unif → Success (fidelity overrides)
    - 0.50 ≤ F < 0.90 → use d_true vs d_unif to decide
    """
    N = len(w_rec)
    w_unif = np.ones(N) / N
    
    d_true = np.linalg.norm(w_rec - w_true)
    d_unif = np.linalg.norm(w_rec - w_unif)
    
    # Step 1: κ check (well-conditioned system)
    if kappa < kappa_threshold:
        return RecoveryOutcome.EASY_INVERSION, d_true, d_unif
    
    # Step 2: Alignment check (Picard condition proxy)
    if A_eff < A_eff_threshold:
        return RecoveryOutcome.FAILURE, d_true, d_unif
    
    # Step 4: Verification with refined logic
    
    # Hard failure: fidelity too low
    if fidelity < fidelity_failure_threshold:
        return RecoveryOutcome.FAILURE, d_true, d_unif
    
    # Clear success: high fidelity
    if fidelity >= fidelity_success_threshold:
        return RecoveryOutcome.SUCCESS, d_true, d_unif
    
    # Middle ground (0.50 ≤ F < 0.90): use distance check
    if d_true < d_unif:
        return RecoveryOutcome.SUCCESS, d_true, d_unif
    else:
        return RecoveryOutcome.ARTIFACT, d_true, d_unif


# =============================================================================
# PHYSICS ENGINE
# =============================================================================

class LadderSystem:
    def __init__(self, J, K):
        self.J = np.array(J)
        self.K = np.array(K)
        self.N = len(K)
    
    def get_block_hamiltonian(self, m_index):
        N = self.N
        K_sum = np.sum(self.K)
        diag = np.array([
            K_sum if i == m_index 
            else K_sum - 2 * (self.K[i] + self.K[m_index]) 
            for i in range(N)
        ])
        H = np.diag(diag)
        for i in range(N - 1):
            H[i, i + 1] = self.J[i]
            H[i + 1, i] = self.J[i]
        return H
    
    def get_block_probability(self, m_index, times, readout_site):
        H = self.get_block_hamiltonian(m_index)
        evals, evecs = np.linalg.eigh(H)
        coeffs = evecs[readout_site, :] * evecs[0, :].conj()
        psi_t = sum(coeffs[n] * np.exp(-1j * evals[n] * times) for n in range(self.N))
        return np.abs(psi_t)**2


def generate_K_profiles(N, base=1.0, amplitude=1.5):
    x = np.linspace(0, 1, N)
    np.random.seed(RANDOM_SEED)
    return {
        'Gradient (asc)': np.linspace(base, base + amplitude, N),
        'Gradient (desc)': np.linspace(base + amplitude, base, N),
        'Flat (uniform)': np.full(N, base + amplitude / 2),
        'Peak (symmetric)': base + amplitude * (1 - np.abs(2 * x - 1)),
        'Valley (symmetric)': base + amplitude * np.abs(2 * x - 1),
        'Random': base + amplitude * np.random.rand(N),
    }


def measure_and_collapse(probability):
    return 1 if np.random.rand() < probability else 0


def run_ensemble_experiment(prob_theoretical, shots=10000):
    counts = sum(measure_and_collapse(prob_theoretical) for _ in range(shots))
    return counts / shots


# =============================================================================
# EFFECTIVE ALIGNMENT (needed before protocols)
# =============================================================================

def compute_effective_alignment(Y, w_true, lam_factor=1e-3):
    """
    Compute EFFECTIVE alignment score - accounts for regularisation filtering.
    
    A_eff = sum_i (s_i^2 * |c_i|^2) / sum_i |c_i|^2
    
    where s_i = sigma_i^2 / (sigma_i^2 + lambda) is the filter factor.
    """
    U, sigma, Vt = np.linalg.svd(Y, full_matrices=False)
    V = Vt.T
    
    lam = lam_factor * np.linalg.norm(Y, 2)**2
    c = V.T @ w_true
    c_sq = np.abs(c)**2
    sigma_sq = sigma**2
    s = sigma_sq / (sigma_sq + lam) if lam > 0 else np.ones_like(sigma)
    
    if np.sum(c_sq) > 1e-15:
        A_eff = np.sum((s**2) * c_sq) / np.sum(c_sq)
    else:
        A_eff = 0.0
    
    A_raw = np.sum(c_sq * sigma_sq) / np.sum(c_sq) if np.sum(c_sq) > 1e-15 else 0.0
    A_raw_norm = (A_raw - sigma[-1]**2) / (sigma[0]**2 - sigma[-1]**2) if sigma[0] != sigma[-1] else 0.5
    
    kappa = sigma[0] / sigma[-1] if sigma[-1] > 0 else np.inf
    
    return {
        'A_eff': A_eff,
        'A_raw': A_raw_norm,
        'c_i': c,
        'sigma_i': sigma,
        's_i': s,
        'lambda': lam,
        'kappa': kappa,
        'c_sq_norm': c_sq / np.sum(c_sq) if np.sum(c_sq) > 0 else c_sq
    }


def get_effective_alignment_for_protocol(system, true_weights, times, readout_site, lam_factor=1e-3):
    """Build measurement matrix and compute effective alignment."""
    N = system.N
    Y = np.array([system.get_block_probability(m, times, readout_site) for m in range(N)]).T
    return compute_effective_alignment(Y, true_weights, lam_factor)


# =============================================================================
# RECOVERY PROTOCOLS
# =============================================================================

def run_protocol1(system, true_weights, times, readout_site, add_noise=True):
    N = system.N
    Y = np.array([system.get_block_probability(m, times, readout_site) for m in range(N)]).T
    y_theory = Y @ true_weights
    
    if add_noise:
        y_measured = np.array([run_ensemble_experiment(p, N_SHOTS) for p in y_theory])
    else:
        y_measured = y_theory
    
    lam = 1e-3 * np.linalg.norm(Y, 2)**2
    Y_aug = np.vstack([Y, np.sqrt(lam) * np.eye(N)])
    y_aug = np.concatenate([y_measured, np.zeros(N)])

    try:
        result = lsq_linear(Y_aug, y_aug, bounds=(0, 1))
        rec_w = result.x
        if rec_w.sum() > 0:
            rec_w = rec_w / rec_w.sum()

        svals = np.linalg.svd(Y, compute_uv=False)
        cond_num = svals[0] / svals[-1] if svals[-1] > 0 else np.inf
        fidelity = np.dot(np.sqrt(true_weights), np.sqrt(rec_w))**2
    except (np.linalg.LinAlgError, ValueError):
        rec_w = np.zeros(N)
        svals = np.linalg.svd(Y, compute_uv=False)
        cond_num = svals[0] / svals[-1] if svals[-1] > 0 else np.inf
        fidelity = 0.0

    return {'recovered_weights': rec_w, 'fidelity': fidelity,
            'condition_number': cond_num, 'n_measurements': len(times)}


def find_best_sampling_time(target_idx, all_signals, times):
    others = np.sum([all_signals[i] for i in range(len(all_signals)) if i != target_idx], axis=0)
    contrast = all_signals[target_idx] / (others + 1e-10)
    return np.argmax(contrast)


def run_protocol2_original(system, true_weights, times, readout_site, add_noise=True):
    N = system.N
    all_signals = [system.get_block_probability(m, times, readout_site) for m in range(N)]
    P_total = sum(true_weights[m] * all_signals[m] for m in range(N))
    sampling_indices = [find_best_sampling_time(m, all_signals, times) for m in range(N)]
    
    M = np.zeros((N, N))
    y_measured = np.zeros(N)
    
    for row, idx in enumerate(sampling_indices):
        for col in range(N):
            M[row, col] = all_signals[col][idx]
        prob = P_total[idx]
        y_measured[row] = run_ensemble_experiment(prob, N_SHOTS) if add_noise else prob
    
    cond_num = np.linalg.cond(M)
    
    try:
        if cond_num > 1e12:
            rec_w = np.linalg.lstsq(M, y_measured, rcond=None)[0]
        else:
            rec_w = np.linalg.solve(M, y_measured)
        rec_w = np.clip(rec_w, 0, None)
        if rec_w.sum() > 0:
            rec_w = rec_w / rec_w.sum()
        fidelity = np.dot(np.sqrt(true_weights), np.sqrt(rec_w))**2
    except np.linalg.LinAlgError:
        rec_w = np.zeros(N)
        fidelity = 0.0
    
    return {'recovered_weights': rec_w, 'fidelity': fidelity,
            'condition_number': cond_num, 'n_measurements': N}


def run_protocol2_multisite(system, true_weights, times, probe_sites, add_noise=True):
    N = system.N
    n_sites = len(probe_sites)
    
    all_signals = {}
    P_totals = {}
    
    for site in probe_sites:
        all_signals[site] = [system.get_block_probability(m, times, site) for m in range(N)]
        P_totals[site] = sum(true_weights[m] * all_signals[site][m] for m in range(N))
    
    n_measurements = n_sites * N
    M = np.zeros((n_measurements, N))
    y_measured = np.zeros(n_measurements)
    
    row = 0
    for site in probe_sites:
        for m in range(N):
            idx = find_best_sampling_time(m, all_signals[site], times)
            for col in range(N):
                M[row, col] = all_signals[site][col][idx]
            prob = P_totals[site][idx]
            y_measured[row] = run_ensemble_experiment(prob, N_SHOTS) if add_noise else prob
            row += 1
    
    cond_num = np.linalg.cond(M)
    lam = 1e-4 * np.linalg.norm(M, 2)**2
    M_aug = np.vstack([M, np.sqrt(lam) * np.eye(N)])
    y_aug = np.concatenate([y_measured, np.zeros(N)])

    try:
        result = lsq_linear(M_aug, y_aug, bounds=(0, 1))
        rec_w = result.x
        if rec_w.sum() > 0:
            rec_w = rec_w / rec_w.sum()
        fidelity = np.dot(np.sqrt(true_weights), np.sqrt(rec_w))**2
    except (np.linalg.LinAlgError, ValueError):
        rec_w = np.zeros(N)
        fidelity = 0.0

    return {'recovered_weights': rec_w, 'fidelity': fidelity,
            'condition_number': cond_num, 'n_measurements': n_measurements}


# =============================================================================
# RUN COMPARISON (with workflow classification)
# =============================================================================

def run_all_protocols(add_noise=True):
    # Set random seed for reproducible noise simulation
    np.random.seed(RANDOM_SEED)

    times = np.linspace(0, TIME_MAX, N_POINTS)
    K_profiles = generate_K_profiles(N_PAIRS)
    results = {}
    
    for name, K in K_profiles.items():
        system = LadderSystem(J_PARAMS, K)

        # Run protocols
        p1 = run_protocol1(system, TRUE_WEIGHTS, times, N_PAIRS-1, add_noise=False)
        p1_noisy = run_protocol1(system, TRUE_WEIGHTS, times, N_PAIRS-1, add_noise=True)
        p2_orig = run_protocol2_original(system, TRUE_WEIGHTS, times, N_PAIRS-1, add_noise=True)
        p2_multi = run_protocol2_multisite(system, TRUE_WEIGHTS, times,
                                           [0, N_PAIRS//2, N_PAIRS-1], add_noise=True)

        # === Compute alignment and classify outcomes ===

        # Protocol I (no noise): lam_factor = 1e-3
        align_p1 = get_effective_alignment_for_protocol(system, TRUE_WEIGHTS, times, N_PAIRS-1, lam_factor=1e-3)
        p1['A_eff'] = align_p1['A_eff']
        p1['A_raw'] = align_p1['A_raw']
        p1['outcome'], p1['d_true'], p1['d_unif'] = classify_outcome(
            p1['recovered_weights'], TRUE_WEIGHTS, p1['condition_number'], p1['A_eff'], p1['fidelity'])

        # Protocol I (with noise): lam_factor = 1e-3
        p1_noisy['A_eff'] = align_p1['A_eff']
        p1_noisy['A_raw'] = align_p1['A_raw']
        p1_noisy['outcome'], p1_noisy['d_true'], p1_noisy['d_unif'] = classify_outcome(
            p1_noisy['recovered_weights'], TRUE_WEIGHTS, p1_noisy['condition_number'], p1_noisy['A_eff'], p1_noisy['fidelity'])

        # Protocol II-A: no regularisation (lam_factor ~ 0)
        align_p2 = get_effective_alignment_for_protocol(system, TRUE_WEIGHTS, times, N_PAIRS-1, lam_factor=1e-10)
        p2_orig['A_eff'] = align_p2['A_eff']
        p2_orig['A_raw'] = align_p2['A_raw']
        p2_orig['outcome'], p2_orig['d_true'], p2_orig['d_unif'] = classify_outcome(
            p2_orig['recovered_weights'], TRUE_WEIGHTS, p2_orig['condition_number'], p2_orig['A_eff'], p2_orig['fidelity'])

        # Protocol II-B: multi-site, lam_factor = 1e-4
        sites = [0, N_PAIRS//2, N_PAIRS-1]
        aligns_multi = [get_effective_alignment_for_protocol(system, TRUE_WEIGHTS, times, s, lam_factor=1e-4)
                        for s in sites]
        p2_multi['A_eff'] = np.mean([a['A_eff'] for a in aligns_multi])
        p2_multi['A_raw'] = np.mean([a['A_raw'] for a in aligns_multi])
        p2_multi['outcome'], p2_multi['d_true'], p2_multi['d_unif'] = classify_outcome(
            p2_multi['recovered_weights'], TRUE_WEIGHTS, p2_multi['condition_number'], p2_multi['A_eff'], p2_multi['fidelity'])

        results[name] = {'K': K, 'P1': p1, 'P1_noisy': p1_noisy, 'P2_orig': p2_orig, 'P2_multi': p2_multi}
    
    return results


# =============================================================================
# PRINT FUNCTIONS
# =============================================================================

def print_comparison_table(results):
    print("\n" + "=" * 117)
    print("PROTOCOL COMPARISON")
    print("=" * 117)
    print(f"{'K-Profile':<20} │ {'P1 (No Noise)':^22} │ {'P1 (Noisy)':^22} │ {'P2 (Sparse)':^22} │ {'P2 (Multi-Site)':^22}")
    print(f"{'':20} │ {'F':>10} {'κ':>11} │ {'F':>10} {'κ':>11} │ {'F':>10} {'κ':>11} │ {'F':>10} {'κ':>11}")
    print("─" * 117)

    for name, res in results.items():
        print(f"{name:<20} │ {res['P1']['fidelity']:>10.4f} {res['P1']['condition_number']:>11.1e} │ "
              f"{res['P1_noisy']['fidelity']:>10.4f} {res['P1_noisy']['condition_number']:>11.1e} │ "
              f"{res['P2_orig']['fidelity']:>10.4f} {res['P2_orig']['condition_number']:>11.1e} │ "
              f"{res['P2_multi']['fidelity']:>10.4f} {res['P2_multi']['condition_number']:>11.1e}")

    print("─" * 117)
    print(f"{'Measurements:':<20} │ {'2000':^22} │ {'2000':^22} │ {'10':^22} │ {'30':^22}")
    print(f"{'Noise:':<20} │ {'No':^22} │ {'Yes':^22} │ {'Yes':^22} │ {'Yes':^22}")
    print("=" * 117)


def print_workflow_summary(results):
    """Print workflow outcome classification matching the LaTeX diagram."""
    print("\n" + "=" * 115)
    print("WORKFLOW OUTCOME CLASSIFICATION")
    print("=" * 115)
    print(f"{'K-Profile':<20} │ {'Protocol':<12} │ {'Outcome':<16} │ {'κ':>10} │ {'A_eff':>7} │ {'d_true':>7} │ {'d_unif':>7} │ {'F':>7}")
    print("─" * 115)

    for name, res in results.items():
        for proto_name, proto_key in [('P1 No-Noise', 'P1'), ('P1 Noisy', 'P1_noisy'), ('P2 Sparse', 'P2_orig'), ('P2 Multi', 'P2_multi')]:
            p = res[proto_key]
            print(f"{name:<20} │ {proto_name:<12} │ {p['outcome'].value:<16} │ "
                  f"{p['condition_number']:>10.1e} │ {p['A_eff']:>7.3f} │ "
                  f"{p['d_true']:>7.4f} │ {p['d_unif']:>7.4f} │ {p['fidelity']:>7.4f}")
        print("─" * 115)

    # Summary counts
    all_outcomes = []
    for res in results.values():
        for key in ['P1', 'P1_noisy', 'P2_orig', 'P2_multi']:
            all_outcomes.append(res[key]['outcome'])

    print("\nOUTCOME SUMMARY:")
    for outcome in RecoveryOutcome:
        count = all_outcomes.count(outcome)
        pct = 100 * count / len(all_outcomes)
        bar = "█" * int(pct / 5)
        print(f"  {outcome.value:<16}: {count:>2} ({pct:>5.1f}%) {bar}")
    print("=" * 115)


def print_weight_comparison(results):
    """Print true vs recovered weights (1-based block indices)."""
    labels = [str(i) for i in range(1, N_PAIRS + 1)]

    for name, res in results.items():
        print("\n" + "=" * 107)
        print(f"K-PROFILE: {name}")
        print("=" * 107)
        print(f"{'Block':<6} {'True':>10} │ {'P1':>10} {'Err':>8} │ {'P1-N':>10} {'Err':>8} │ {'P2-Sp':>10} {'Err':>8} │ {'P2-Mu':>10} {'Err':>8}")
        print("-" * 107)

        w_true = TRUE_WEIGHTS
        w_p1 = res['P1']['recovered_weights']
        w_p1n = res['P1_noisy']['recovered_weights']
        w_p2 = res['P2_orig']['recovered_weights']
        w_p2m = res['P2_multi']['recovered_weights']

        for i in range(N_PAIRS):
            print(f"{labels[i]:<6} {w_true[i]:>10.4f} │ "
                  f"{w_p1[i]:>10.4f} {w_p1[i]-w_true[i]:>+8.4f} │ "
                  f"{w_p1n[i]:>10.4f} {w_p1n[i]-w_true[i]:>+8.4f} │ "
                  f"{w_p2[i]:>10.4f} {w_p2[i]-w_true[i]:>+8.4f} │ "
                  f"{w_p2m[i]:>10.4f} {w_p2m[i]-w_true[i]:>+8.4f}")

        print("-" * 107)
        print(f"{'F':<6} {'':<10} │ {res['P1']['fidelity']:>10.4f} {'':<8} │ "
              f"{res['P1_noisy']['fidelity']:>10.4f} {'':<8} │ "
              f"{res['P2_orig']['fidelity']:>10.4f} {'':<8} │ "
              f"{res['P2_multi']['fidelity']:>10.4f}")
        print(f"{'Out':<6} {'':<10} │ {res['P1']['outcome'].value:>18} │ "
              f"{res['P1_noisy']['outcome'].value:>18} │ "
              f"{res['P2_orig']['outcome'].value:>18} │ "
              f"{res['P2_multi']['outcome'].value:>18}")
        print("=" * 107)


# =============================================================================
# PAPER-READY FIGURES
# =============================================================================

def create_paper_figure(results, save_path='protocol_comparison_paper.png'):
    names = list(results.keys())
    n_profiles = len(names)
    N = N_PAIRS
    
    short_names = {
        'Gradient (asc)': 'Grad↑', 'Gradient (desc)': 'Grad↓', 
        'Flat (uniform)': 'Flat', 'Peak (symmetric)': 'Peak',
        'Valley (symmetric)': 'Valley', 'Random': 'Random'
    }
    
    colors = {'P1': '#2E86AB', 'P1_noisy': '#5DADE2', 'P2_orig': '#E94F37', 'P2_multi': '#2ECC71'}
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 6, height_ratios=[0.8, 1, 1.2], hspace=0.35, wspace=0.3)
    
    site_indices = np.arange(1, N + 1)
    for i, name in enumerate(names):
        ax = fig.add_subplot(gs[0, i])
        K = results[name]['K']
        ax.plot(site_indices, K, 'o-', color='teal', lw=2, ms=4)
        ax.fill_between(site_indices, K, alpha=0.25, color='teal')
        ax.set_title(short_names[name], fontsize=11, fontweight='bold')
        ax.set_xlim(0.5, N + 0.5)
        ax.set_ylim(0.8, 2.8)
        ax.set_xticks([1, N])
        ax.tick_params(labelsize=9)
        if i == 0:
            ax.set_ylabel('$K_i$', fontsize=11)
        if i == 2:
            ax.set_xlabel('Site index $i$', fontsize=10)
    
    fig.text(0.02, 0.92, '(a)', fontsize=14, fontweight='bold')
    
    ax_fid = fig.add_subplot(gs[1, :3])
    x = np.arange(n_profiles)
    width = 0.2

    fid_p1 = [results[n]['P1']['fidelity'] for n in names]
    fid_p1_noisy = [results[n]['P1_noisy']['fidelity'] for n in names]
    fid_p2_orig = [results[n]['P2_orig']['fidelity'] for n in names]
    fid_p2_multi = [results[n]['P2_multi']['fidelity'] for n in names]

    ax_fid.bar(x - 1.5*width, fid_p1, width, label='P1: No Noise (2000)',
               color=colors['P1'], edgecolor='black', lw=0.5)
    ax_fid.bar(x - 0.5*width, fid_p1_noisy, width, label='P1: Noisy (2000)',
               color=colors['P1_noisy'], edgecolor='black', lw=0.5)
    ax_fid.bar(x + 0.5*width, fid_p2_orig, width, label='P2: Sparse (10)',
               color=colors['P2_orig'], edgecolor='black', lw=0.5)
    ax_fid.bar(x + 1.5*width, fid_p2_multi, width, label='P2: Multi-site (30)',
               color=colors['P2_multi'], edgecolor='black', lw=0.5)
    
    ax_fid.axhline(0.99, color='red', ls='--', lw=1.5, alpha=0.7)
    ax_fid.axhline(0.95, color='orange', ls=':', lw=1.5, alpha=0.7)
    ax_fid.set_ylabel('Recovery Fidelity $F$', fontsize=12)
    ax_fid.set_xticks(x)
    ax_fid.set_xticklabels([short_names[n] for n in names], fontsize=10)
    ax_fid.set_ylim(0, 1.15)
    ax_fid.set_yticks([0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    ax_fid.legend(loc='upper right', fontsize=9)
    ax_fid.grid(axis='y', alpha=0.3)
    ax_fid.set_title('Recovery Fidelity by Protocol', fontsize=12, fontweight='bold')
    ax_fid.text(5.6, 0.995, '$F=0.99$', fontsize=9, color='red', va='bottom')
    ax_fid.text(5.6, 0.955, '$F=0.95$', fontsize=9, color='orange', va='bottom')
    
    fig.text(0.02, 0.62, '(b)', fontsize=14, fontweight='bold')
    
    ax_cond = fig.add_subplot(gs[1, 3:])
    kappa_p1 = [np.log10(results[n]['P1']['condition_number']) for n in names]
    kappa_p1_noisy = [np.log10(results[n]['P1_noisy']['condition_number']) for n in names]
    kappa_p2_orig = [np.log10(results[n]['P2_orig']['condition_number']) for n in names]
    kappa_p2_multi = [np.log10(results[n]['P2_multi']['condition_number']) for n in names]

    ax_cond.bar(x - 1.5*width, kappa_p1, width, label='P1: No Noise', color=colors['P1'], edgecolor='black', lw=0.5)
    ax_cond.bar(x - 0.5*width, kappa_p1_noisy, width, label='P1: Noisy', color=colors['P1_noisy'], edgecolor='black', lw=0.5)
    ax_cond.bar(x + 0.5*width, kappa_p2_orig, width, label='P2: Sparse', color=colors['P2_orig'], edgecolor='black', lw=0.5)
    ax_cond.bar(x + 1.5*width, kappa_p2_multi, width, label='P2: Multi-site', color=colors['P2_multi'], edgecolor='black', lw=0.5)
    
    ax_cond.axhline(12, color='red', ls='--', lw=1.5, alpha=0.7)
    ax_cond.text(5.6, 12.3, 'Ill-conditioned', fontsize=9, color='red', va='bottom')
    ax_cond.set_ylabel(r'$\log_{10}(\kappa)$', fontsize=12)
    ax_cond.set_xticks(x)
    ax_cond.set_xticklabels([short_names[n] for n in names], fontsize=10)
    ax_cond.legend(loc='upper right', fontsize=9)
    ax_cond.grid(axis='y', alpha=0.3)
    ax_cond.set_title('Condition Number by Protocol', fontsize=12, fontweight='bold')
    
    fig.text(0.52, 0.62, '(c)', fontsize=14, fontweight='bold')
    
    ax_weights = fig.add_subplot(gs[2, :3])
    example_profile = 'Gradient (asc)'
    res = results[example_profile]

    x_w = np.arange(N)
    width_w = 0.16
    block_labels = [str(i) for i in range(1, N + 1)]

    ax_weights.bar(x_w - 2*width_w, TRUE_WEIGHTS, width_w, label='True',
                   color='gray', edgecolor='black', lw=0.5, alpha=0.7)
    ax_weights.bar(x_w - width_w, res['P1']['recovered_weights'], width_w,
                   label=f"P1 No-Noise (F={res['P1']['fidelity']:.3f})", color=colors['P1'], edgecolor='black', lw=0.5)
    ax_weights.bar(x_w, res['P1_noisy']['recovered_weights'], width_w,
                   label=f"P1 Noisy (F={res['P1_noisy']['fidelity']:.3f})", color=colors['P1_noisy'], edgecolor='black', lw=0.5)
    ax_weights.bar(x_w + width_w, res['P2_orig']['recovered_weights'], width_w,
                   label=f"P2 Sparse (F={res['P2_orig']['fidelity']:.3f})", color=colors['P2_orig'], edgecolor='black', lw=0.5)
    ax_weights.bar(x_w + 2*width_w, res['P2_multi']['recovered_weights'], width_w,
                   label=f"P2 Multi (F={res['P2_multi']['fidelity']:.3f})", color=colors['P2_multi'], edgecolor='black', lw=0.5)
    
    ax_weights.set_xlabel('Block index $m$', fontsize=11)
    ax_weights.set_ylabel('Weight $|a_m|^2$', fontsize=11)
    ax_weights.set_xticks(x_w)
    ax_weights.set_xticklabels(block_labels, fontsize=9)
    ax_weights.legend(loc='upper right', fontsize=8)
    ax_weights.set_title(f'Weight Recovery Example: {example_profile}', fontsize=12, fontweight='bold')
    ax_weights.grid(axis='y', alpha=0.3)
    
    fig.text(0.02, 0.30, '(d)', fontsize=14, fontweight='bold')
    
    ax_eff = fig.add_subplot(gs[2, 3:])
    avg_fid_p1 = np.mean(fid_p1)
    avg_fid_p1_noisy = np.mean(fid_p1_noisy)
    avg_fid_p2_orig = np.mean(fid_p2_orig)
    avg_fid_p2_multi = np.mean(fid_p2_multi)

    for i, name in enumerate(names):
        ax_eff.scatter(2000, fid_p1[i], color=colors['P1'], s=60, alpha=0.6, marker='o', edgecolors='black', lw=0.5)
        ax_eff.scatter(2000, fid_p1_noisy[i], color=colors['P1_noisy'], s=60, alpha=0.6, marker='d', edgecolors='black', lw=0.5)
        ax_eff.scatter(10, fid_p2_orig[i], color=colors['P2_orig'], s=60, alpha=0.6, marker='s', edgecolors='black', lw=0.5)
        ax_eff.scatter(30, fid_p2_multi[i], color=colors['P2_multi'], s=60, alpha=0.6, marker='^', edgecolors='black', lw=0.5)

    ax_eff.scatter(2000, avg_fid_p1, color=colors['P1'], s=200, marker='o', edgecolors='black', lw=2, zorder=10, label='P1: No Noise')
    ax_eff.scatter(2000, avg_fid_p1_noisy, color=colors['P1_noisy'], s=200, marker='d', edgecolors='black', lw=2, zorder=10, label='P1: Noisy')
    ax_eff.scatter(10, avg_fid_p2_orig, color=colors['P2_orig'], s=200, marker='s', edgecolors='black', lw=2, zorder=10, label='P2: Sparse')
    ax_eff.scatter(30, avg_fid_p2_multi, color=colors['P2_multi'], s=200, marker='^', edgecolors='black', lw=2, zorder=10, label='P2: Multi-site')
    
    ax_eff.axhline(0.99, color='red', ls='--', lw=1, alpha=0.5)
    ax_eff.axhline(0.95, color='orange', ls=':', lw=1, alpha=0.5)
    ax_eff.set_xscale('log')
    ax_eff.set_xlabel('Number of Measurements', fontsize=11)
    ax_eff.set_ylabel('Recovery Fidelity $F$', fontsize=11)
    ax_eff.set_xlim(5, 5000)
    ax_eff.set_ylim(0, 1.1)
    ax_eff.legend(loc='lower right', fontsize=9)
    ax_eff.grid(True, alpha=0.3)
    ax_eff.set_title('Measurement Efficiency', fontsize=12, fontweight='bold')
    ax_eff.annotate('67× fewer\nmeasurements', xy=(30, avg_fid_p2_multi), 
                    xytext=(150, 0.75), fontsize=10, ha='center',
                    arrowprops=dict(arrowstyle='->', color='green', lw=1.5), color='green', fontweight='bold')
    
    fig.text(0.52, 0.30, '(e)', fontsize=14, fontweight='bold')
    
    fig.suptitle('Quantum Weight Recovery: Protocol Comparison', fontsize=16, fontweight='bold', y=0.98)
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"\nFigure saved to {save_path}")


def create_workflow_figure(results, save_path='fig_workflow_outcomes.png'):
    """
    Visual summary of workflow outcomes - matches the LaTeX flowchart.
    """
    names = list(results.keys())
    short_names = {
        'Gradient (asc)': 'Grad↑', 'Gradient (desc)': 'Grad↓',
        'Flat (uniform)': 'Flat', 'Peak (symmetric)': 'Peak',
        'Valley (symmetric)': 'Valley', 'Random': 'Random'
    }
    
    outcome_colors = {
        RecoveryOutcome.EASY_INVERSION: '#3498DB',
        RecoveryOutcome.SUCCESS: '#2ECC71',
        RecoveryOutcome.FAILURE: '#E74C3C',
        RecoveryOutcome.ARTIFACT: '#F39C12'
    }
    
    fig, axes = plt.subplots(1, 4, figsize=(20, 6))
    protocols = [('P1', 'Protocol I: No Noise'), ('P1_noisy', 'Protocol I: Noisy'), ('P2_orig', 'Protocol II-A: Sparse'), ('P2_multi', 'Protocol II-B: Multi-site')]
    
    for ax, (proto_key, proto_title) in zip(axes, protocols):
        x = np.arange(len(names))
        fidelities = [results[n][proto_key]['fidelity'] for n in names]
        outcomes = [results[n][proto_key]['outcome'] for n in names]
        colors = [outcome_colors[o] for o in outcomes]
        
        bars = ax.bar(x, fidelities, color=colors, edgecolor='black', lw=1)
        
        ax.axhline(0.99, color='red', ls='--', lw=1.5, alpha=0.5, label='F=0.99')
        ax.axhline(0.95, color='orange', ls=':', lw=1.5, alpha=0.5, label='F=0.95')
        
        ax.set_xticks(x)
        ax.set_xticklabels([short_names[n] for n in names], rotation=45, ha='right', fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel('Fidelity $F$', fontsize=11)
        ax.set_title(proto_title, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        for i, (bar, outcome) in enumerate(zip(bars, outcomes)):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    outcome.value.split()[0], ha='center', va='bottom', fontsize=8,
                    fontweight='bold', color=outcome_colors[outcome])
    
    legend_handles = [plt.Rectangle((0,0), 1, 1, facecolor=c, edgecolor='black', label=o.value) 
                      for o, c in outcome_colors.items()]
    fig.legend(handles=legend_handles, loc='upper center', ncol=4, fontsize=10,
               bbox_to_anchor=(0.5, 0.02), framealpha=0.95)
    
    fig.suptitle('Workflow Outcome Classification by Protocol', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"\nFigure saved to {save_path}")


def create_puzzle_figure(results, save_path='puzzle_figure.png'):
    """Puzzle figure: same κ, different outcomes."""
    N = len(results['Gradient (asc)']['K'])
    
    K_asc = results['Gradient (asc)']['K']
    K_desc = results['Gradient (desc)']['K']
    rec_asc = results['Gradient (asc)']['P1']['recovered_weights']
    rec_desc = results['Gradient (desc)']['P1']['recovered_weights']
    kappa_asc = float(results['Gradient (asc)']['P1']['condition_number'])
    kappa_desc = float(results['Gradient (desc)']['P1']['condition_number'])
    F_asc = results['Gradient (asc)']['P1']['fidelity']
    F_desc = results['Gradient (desc)']['P1']['fidelity']
    outcome_asc = results['Gradient (asc)']['P1']['outcome'].value
    outcome_desc = results['Gradient (desc)']['P1']['outcome'].value
    
    fig = plt.figure(figsize=(10, 6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3], hspace=0.35, wspace=0.3)
    
    color_true = '#808080'
    color_success = '#2ECC71'
    color_fail = '#E74C3C'
    
    site_indices = np.arange(1, N + 1)
    x = np.arange(N)
    block_labels = [str(i) for i in range(1, N + 1)]
    
    ax_k1 = fig.add_subplot(gs[0, 0])
    ax_k1.plot(site_indices, K_asc, 'o-', color='teal', lw=2, ms=6)
    ax_k1.fill_between(site_indices, K_asc, alpha=0.3, color='teal')
    ax_k1.set_ylabel(r'$K_i$', fontsize=12)
    ax_k1.set_xlabel(r'Site index $i$', fontsize=11)
    ax_k1.set_xlim(0.5, N + 0.5)
    ax_k1.set_ylim(0.8, 2.8)
    ax_k1.set_xticks([1, N])
    ax_k1.set_title('Gradient (ascending)', fontsize=12, fontweight='bold')
    ax_k1.text(0.95, 0.95, rf'$\kappa \approx 10^{{{int(np.log10(kappa_asc))}}}$' + '\n' + rf'$F = {F_asc:.3f}$' + f'\n{outcome_asc}',
               transform=ax_k1.transAxes, fontsize=10, va='top', ha='right',
               bbox=dict(boxstyle='round', facecolor=color_success, alpha=0.3))
    
    ax_k2 = fig.add_subplot(gs[0, 1])
    ax_k2.plot(site_indices, K_desc, 'o-', color='teal', lw=2, ms=6)
    ax_k2.fill_between(site_indices, K_desc, alpha=0.3, color='teal')
    ax_k2.set_xlabel(r'Site index $i$', fontsize=11)
    ax_k2.set_xlim(0.5, N + 0.5)
    ax_k2.set_ylim(0.8, 2.8)
    ax_k2.set_xticks([1, N])
    ax_k2.set_title('Gradient (descending)', fontsize=12, fontweight='bold')
    ax_k2.text(0.95, 0.95, rf'$\kappa \approx 10^{{{int(np.log10(kappa_desc))}}}$' + '\n' + rf'$F = {F_desc:.3f}$' + f'\n{outcome_desc}',
               transform=ax_k2.transAxes, fontsize=10, va='top', ha='right',
               bbox=dict(boxstyle='round', facecolor=color_fail, alpha=0.3))
    
    width = 0.35
    ax_w1 = fig.add_subplot(gs[1, 0])
    ax_w1.bar(x - width/2, TRUE_WEIGHTS, width, label='True', color=color_true, edgecolor='black', lw=0.5, alpha=0.7)
    ax_w1.bar(x + width/2, rec_asc, width, label='Recovered', color=color_success, edgecolor='black', lw=0.5)
    ax_w1.set_ylabel(r'Weight $|a_m|^2$', fontsize=11)
    ax_w1.set_xlabel(r'Block $m$', fontsize=11)
    ax_w1.set_xticks(x)
    ax_w1.set_xticklabels(block_labels, fontsize=9)
    ax_w1.set_ylim(0, max(TRUE_WEIGHTS) * 1.4)
    ax_w1.legend(fontsize=9)
    ax_w1.set_title(f'Recovery: {outcome_asc.upper()}', fontsize=11, fontweight='bold', color=color_success)
    ax_w1.grid(axis='y', alpha=0.3)
    
    ax_w2 = fig.add_subplot(gs[1, 1])
    ax_w2.bar(x - width/2, TRUE_WEIGHTS, width, label='True', color=color_true, edgecolor='black', lw=0.5, alpha=0.7)
    ax_w2.bar(x + width/2, rec_desc, width, label='Recovered', color=color_fail, edgecolor='black', lw=0.5)
    ax_w2.set_xlabel(r'Block $m$', fontsize=11)
    ax_w2.set_xticks(x)
    ax_w2.set_xticklabels(block_labels, fontsize=9)
    ax_w2.set_ylim(0, max(TRUE_WEIGHTS) * 1.4)
    ax_w2.legend(fontsize=9)
    ax_w2.set_title(f'Recovery: {outcome_desc.upper()}', fontsize=11, fontweight='bold', color=color_fail)
    ax_w2.grid(axis='y', alpha=0.3)
    
    fig.suptitle('The Puzzle: Same Condition Number, Opposite Outcomes', fontsize=14, fontweight='bold', y=0.98)
    fig.text(0.02, 0.95, '(a)', fontsize=12, fontweight='bold')
    fig.text(0.52, 0.95, '(b)', fontsize=12, fontweight='bold')
    fig.text(0.02, 0.48, '(c)', fontsize=12, fontweight='bold')
    fig.text(0.52, 0.48, '(d)', fontsize=12, fontweight='bold')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"\nFigure saved to {save_path}")


def create_readable_picard_plot(save_path='picard_plot_readable.png'):
    """Generates a clean Picard Plot with smoothing and noise floor visualization."""
    times = np.linspace(0, TIME_MAX, N_POINTS)
    K_profiles = generate_K_profiles(N_PAIRS)
    
    case_good = 'Gradient (asc)'
    case_bad = 'Gradient (desc)'
    noise_floor = 1.0 / np.sqrt(10000)

    def get_data(K_profile):
        system = LadderSystem(J_PARAMS, K_profile)
        readout_site = N_PAIRS - 1
        Y = np.array([system.get_block_probability(m, times, readout_site) for m in range(N_PAIRS)]).T
        y_clean = Y @ TRUE_WEIGHTS
        U, s, Vt = np.linalg.svd(Y, full_matrices=False)
        beta = np.abs(U.T @ y_clean)
        window_size = 3
        beta_smooth = np.convolve(np.log10(beta + 1e-20), np.ones(window_size)/window_size, mode='same')
        beta_smooth = 10**beta_smooth
        return s, beta, beta_smooth

    s_good, beta_good, trend_good = get_data(K_profiles[case_good])
    s_bad, beta_bad, trend_bad = get_data(K_profiles[case_bad])
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    indices = np.arange(1, len(s_good) + 1)
    
    ax = axes[0]
    ax.semilogy(indices, s_good, 'k-', lw=3, alpha=0.3, label=r'Singular Values $\sigma_i$')
    ax.semilogy(indices, beta_good, 'go', alpha=0.3, ms=5)
    ax.semilogy(indices, trend_good, 'g-', lw=2.5, label='Signal Trend')
    ax.axhline(noise_floor, color='gray', ls=':', lw=1.5, label='Shot Noise Floor')
    ax.set_title(f"Satisfies Picard Condition\n({case_good})", fontsize=12, fontweight='bold', color='green')
    ax.set_ylabel('Magnitude (log scale)', fontsize=12)
    ax.legend(loc='lower left')
    ax.grid(True, which="both", alpha=0.2)
    ax.annotate('Signal decays FASTER\nthan singular values', xy=(5, 1e-2), xytext=(2, 1e-5),
                arrowprops=dict(facecolor='green', shrink=0.05), fontsize=10, color='green', fontweight='bold')

    ax = axes[1]
    ax.semilogy(indices, s_bad, 'k-', lw=3, alpha=0.3, label=r'Singular Values $\sigma_i$')
    ax.semilogy(indices, beta_bad, 'ro', alpha=0.3, ms=5)
    ax.semilogy(indices, trend_bad, 'r-', lw=2.5, label='Signal Trend')
    ax.axhline(noise_floor, color='gray', ls=':', lw=1.5)
    ax.set_title(f"Violates Picard Condition\n({case_bad})", fontsize=12, fontweight='bold', color='darkred')
    ax.legend(loc='lower left')
    ax.grid(True, which="both", alpha=0.2)
    ax.annotate('Signal hits noise floor\nBEFORE decaying', xy=(3, 1e-2), xytext=(4, 1e-1),
                arrowprops=dict(facecolor='darkred', shrink=0.05), fontsize=10, color='darkred', fontweight='bold')

    for a in axes:
        a.set_xlabel('Singular Value Index $i$', fontsize=12)
        a.set_ylim(1e-7, 10)
        a.set_xlim(0.5, 10.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Picard plot saved to {save_path}")
    
def create_regime_map_with_outcomes(results, save_path='fig_regime_map_outcomes.png'):
    """Regime map - two-panel version for poster clarity."""
    names = list(results.keys())
    short_names = {
        'Gradient (asc)': 'Grad↑', 'Gradient (desc)': 'Grad↓',
        'Flat (uniform)': 'Flat', 'Peak (symmetric)': 'Peak',
        'Valley (symmetric)': 'Valley', 'Random': 'Rand'
    }
    
    outcome_colors = {
        RecoveryOutcome.EASY_INVERSION: '#3498DB',
        RecoveryOutcome.SUCCESS: '#2ECC71',
        RecoveryOutcome.FAILURE: '#E74C3C',
        RecoveryOutcome.ARTIFACT: '#F39C12'
    }
    
    markers = {'P1': 'o', 'P1_noisy': 'd', 'P2_orig': 's', 'P2_multi': '^'}
    sizes = {'P1': 220, 'P1_noisy': 200, 'P2_orig': 180, 'P2_multi': 280}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # =========================================================================
    # Panel (a): κ vs Fidelity
    # =========================================================================
    ax = axes[0]
    ax.axhline(0.99, color='red', ls='--', lw=2, alpha=0.5)
    ax.axhline(0.95, color='orange', ls=':', lw=1.5, alpha=0.4)
    
    # Collect actual kappa range
    all_kappas = []
    for protocol in ['P1', 'P1_noisy', 'P2_orig', 'P2_multi']:
        for name in names:
            res = results[name][protocol]
            kappa = res['condition_number']
            fid = res['fidelity']
            outcome = res['outcome']
            all_kappas.append(kappa)

            ax.scatter(kappa, fid, marker=markers[protocol],
                       c=outcome_colors[outcome], s=sizes[protocol],
                       edgecolors='black', lw=1.5, zorder=3)
    
    # Add annotation showing the key insight (optional callout)
    ax.annotate('Same κ,\nopposite\noutcomes', 
                xy=(2e2, 0.85), fontsize=9, ha='center', style='italic',
                color='gray', alpha=0.8)
    
    ax.set_xscale('log')
    ax.set_xlim(0.5 * min(all_kappas), 2 * max(all_kappas))
    ax.set_ylim(0, 1.12)
    ax.set_xlabel(r'Condition Number $\kappa$', fontsize=13)
    ax.set_ylabel(r'Recovery Fidelity $F$', fontsize=13)
    ax.set_title(r'(a) $\kappa$ alone does not predict success', fontsize=12, fontweight='bold')
    ax.grid(True, which='both', alpha=0.2)
    
    # =========================================================================
    # Panel (b): A_eff vs Fidelity
    # =========================================================================
    ax = axes[1]
    
    # Shaded danger zone (low A_eff region)
    ax.axvspan(0, 0.55, alpha=0.08, color='red', zorder=0)
    ax.text(0.27, 0.15, 'High-risk\nregion', fontsize=10, ha='center', 
            color='darkred', alpha=0.6, style='italic')
    
    ax.axhline(0.99, color='red', ls='--', lw=2, alpha=0.5)
    ax.axhline(0.95, color='orange', ls=':', lw=1.5, alpha=0.4)
    ax.axvline(0.55, color='gray', ls='--', lw=1.5, alpha=0.4)  # A_eff threshold
    
    for protocol in ['P1', 'P1_noisy', 'P2_orig', 'P2_multi']:
        for name in names:
            res = results[name][protocol]
            A_eff = res['A_eff']
            fid = res['fidelity']
            outcome = res['outcome']

            ax.scatter(A_eff, fid, marker=markers[protocol],
                       c=outcome_colors[outcome], s=sizes[protocol],
                       edgecolors='black', lw=1.5, zorder=3)
    
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel(r'Effective Alignment $A_{\mathrm{eff}}$', fontsize=13)
    ax.set_ylabel(r'Recovery Fidelity $F$', fontsize=13)
    ax.set_title(r'(b) Low $A_{\mathrm{eff}}$ correlates with failure', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.2)
    
    # =========================================================================
    # Shared legend at bottom
    # =========================================================================
    proto_handles = [
        plt.scatter([], [], marker=markers['P1'], c='gray', s=sizes['P1'],
                    edgecolors='black', lw=1.5, label='P-I: No Noise (2000)'),
        plt.scatter([], [], marker=markers['P1_noisy'], c='gray', s=sizes['P1_noisy'],
                    edgecolors='black', lw=1.5, label='P-I: Noisy (2000)'),
        plt.scatter([], [], marker=markers['P2_orig'], c='gray', s=sizes['P2_orig'],
                    edgecolors='black', lw=1.5, label='P-II-A: Sparse (10)'),
        plt.scatter([], [], marker=markers['P2_multi'], c='gray', s=sizes['P2_multi'],
                    edgecolors='black', lw=1.5, label='P-II-B: Multi-site (30)')
    ]
    
    outcome_handles = [
        plt.Rectangle((0,0), 1, 1, facecolor=outcome_colors[RecoveryOutcome.EASY_INVERSION], 
                       edgecolor='black', label='Easy Inversion'),
        plt.Rectangle((0,0), 1, 1, facecolor=outcome_colors[RecoveryOutcome.SUCCESS], 
                       edgecolor='black', label='Success'),
        plt.Rectangle((0,0), 1, 1, facecolor=outcome_colors[RecoveryOutcome.FAILURE], 
                       edgecolor='black', label='Failure'),
        plt.Rectangle((0,0), 1, 1, facecolor=outcome_colors[RecoveryOutcome.ARTIFACT], 
                       edgecolor='black', label='Artifact')
    ]
    
    fig.legend(handles=proto_handles + outcome_handles, loc='lower center',
               ncol=8, fontsize=9, bbox_to_anchor=(0.5, -0.02),
               framealpha=0.95, edgecolor='gray')
    
    plt.tight_layout(rect=[0, 0.08, 1, 1])
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white')
    plt.show()
    print(f"\nFigure saved to {save_path}")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("Running protocols (P1: with/without noise, P2s: with shot noise)...")
    results = run_all_protocols()

    print_comparison_table(results)
    print_workflow_summary(results)
    print_weight_comparison(results)

    print("\nGenerating figures...")
    create_paper_figure(results)
    create_workflow_figure(results)
    create_regime_map_with_outcomes(results)
    create_puzzle_figure(results)
    create_readable_picard_plot()

    print("\n✓ All figures generated successfully!")