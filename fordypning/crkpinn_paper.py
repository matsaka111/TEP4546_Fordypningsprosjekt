# fordypning/crkpinn_paper.py
"""
CRK-PINN as in Zhang, Zhang & Wang, "CRK-PINN: A physics-informed neural network for
solving combustion reaction kinetics ordinary differential equations",
Combustion and Flame 269 (2024) 113647.  (No public code exists; this follows the paper.)

Contents
  TorchKinetics     law of mass action (Eqs. 5-10) in PyTorch, built from a Cantera
                    mechanism: Arrhenius, three-body and falloff (Lindemann, Troe)
                    reactions, reverse rates from the equilibrium constant. Also NASA-7
                    enthalpies (Eq. E.1) and element counts. Checked against Cantera
                    (test_crkpinn_paper.py).
  Normalization     log-normalized mole fractions and z-scores (Eqs. 15a-d).
  CRKPINNPaper      MLP, 3 hidden layers x 128, ELU (Eq. 19). Input (Eq. 17):
                    [X'_1..X'_K, T', T0', P', dt'] at t; output (Eq. 18): [X'_1..X'_K, T']
                    at t + dt. For H2/air (K = 10): 14 inputs, 11 outputs.
  crk_losses        L_ODEs (Eqs. 21-30), L_Enthalpy (E.5), L_Element (E.8), L_Mole (E.9),
                    L_Data (Eq. 31) and the weighted total (Eq. 20).
  IDTNetPaper       ignition-delay MLP of Appendix B (inputs ln P, T0, phi; 2 hidden
                    layers x 64; LeakyReLU 0.1; loss Eq. B.2).

Paper settings (Section 4.2, training with data):
  weights  lambda_ODEs 1e-6, lambda_Enthalpy 1e-4, lambda_Element 1e2, lambda_Mole 1e2,
           lambda_Data 1  (PAPER_WEIGHTS below)
  Adam, learning rate 1e-4, batch 1024, 100 epochs
  mole fractions clipped at 1e-10 before ln; IDT = time of the HO2 peak; t_end = 5 IDT

Choices the paper does not state (marked "ASSUMPTION" in the code):
  - T0' uses its own mean/std (Eq. 17 lists T0' without a definition).
  - dt' is normalized like Eq. 15d: (dt / t_end - mu) / sigma.
  - Enthalpy in kJ/kg (molar mass in g/mol in Eq. E.2); this matches the
    magnitudes in Table 2 (L_Enthalpy ~ 1e1 for the data-driven ANN).
  - Element loss over all elements of the mechanism (H, O, N, Ar for H2/air,
    + C for hydrocarbons), averaged over the elements as in Eq. E.8.
  - A normalization std below 1e-6 (a species that is always at the 1e-10 clip in the
    data) is replaced by 1, so z-scores stay finite.

ODE loss, two forms (crk_losses(..., ode_form=...)):
  "paper" (default): exactly Eqs. 25 and 29. The paper takes d[X_k]/dt from the law of
      mass action (Eq. 5) and adds X_k/T dT/dt (Eq. 21). In a constant-pressure reactor
      that is not exact: the volume changes, so d[X_k]/dt = w_k - [X_k] dlnV/dt, and the
      exact mole-fraction rate is
          dX_k/dt = (w_k - X_k * sum_j w_j) / c .
      Eq. 21 with d[X_k]/dt = w_k is the constant-volume form; the two differ by
      X_k (sum_j w_j / c + dlnT/dt), which is large during ignition.
  "exact_const_p": the AD derivative dX'_k/dt' is compared with
          t_end sigma[t/t_end] / sigma[ln X_k] * (w_k - X_k sum_j w_j) / (c X_k).
  test_crkpinn_paper.py shows the difference on a Cantera trajectory.

Units inside: SI with kmol (Cantera's convention): concentrations kmol/m^3,
production rates kmol/m^3/s, R = 8314.462618 J/(kmol K).
"""
import numpy as np
import torch
import torch.nn as nn
import cantera as ct

R_U = ct.gas_constant          # J/(kmol K)
P_REF = ct.one_atm             # Pa, reference pressure of the standard state
X_MIN = 1e-10                  # clipping before the logarithm (paper, Appendix A)
T_MIN_RATES = 200.0            # K, lower limit of the NASA-7 fits in GRI-Mech 3.0; T is clipped here in L_ODEs
PAPER_WEIGHTS = {"ODEs": 1e-6, "Enthalpy": 1e-4, "Element": 1e2, "Mole": 1e2, "Data": 1.0}
# Sizes of the losses in the paper (Section 3.2 / Appendix D). The paper chooses the
# weights from these sizes; paper_rule_weights() applies the same rule to other problems.
PAPER_MAGNITUDES = {"ODEs": 1e0, "Enthalpy": 1e1, "Element": 1e-7, "Mole": 1e-7, "Data": 1e-3}


def paper_rule_weights(L):
    """Weights that give the same balance lambda_i * L_i / L_Data as in the paper:
    lambda_i = PAPER_WEIGHTS_i * (PAPER_MAGNITUDES_i / PAPER_MAGNITUDES_Data) * (L_Data / L_i).
    L: measured size of each loss term (dict with the keys of PAPER_WEIGHTS)."""
    return {k: PAPER_WEIGHTS[k] * PAPER_MAGNITUDES[k] / PAPER_MAGNITUDES["Data"] * L["Data"] / L[k]
            for k in PAPER_WEIGHTS}


# =============================================================================
# Kinetics and thermodynamics in PyTorch
# =============================================================================
class TorchKinetics(nn.Module):
    """Net molar production rates d[X_k]/dt (kmol/m^3/s) from the law of mass action,
    differentiable in PyTorch. Built once from a Cantera Solution."""

    def __init__(self, gas: ct.Solution):
        super().__init__()
        K, I = gas.n_species, gas.n_reactions
        self.species = gas.species_names
        self.elements = gas.element_names
        sidx = {s: k for k, s in enumerate(self.species)}

        # NASA-7 coefficients [T_mid, high(7), low(7)]
        coeffs = []
        for sp in gas.species():
            th = sp.thermo
            if not isinstance(th, ct.NasaPoly2):
                raise NotImplementedError(f"{sp.name}: only NASA-7 thermo is supported")
            coeffs.append(th.coeffs)
        coeffs = np.array(coeffs)
        self.register_buffer("T_mid", torch.tensor(coeffs[:, 0]))
        self.register_buffer("a_high", torch.tensor(coeffs[:, 1:8]))
        self.register_buffer("a_low", torch.tensor(coeffs[:, 8:15]))
        self.register_buffer("W", torch.tensor(gas.molecular_weights))                  # kg/kmol
        self.register_buffer("n_atoms", torch.tensor(
            [[gas.n_atoms(s, e) for e in self.elements] for s in self.species], dtype=torch.float64))

        # stoichiometry, net and per side
        nu_r = np.zeros((I, K))
        nu_p = np.zeros((I, K))
        for i, r in enumerate(gas.reactions()):
            if r.orders:
                raise NotImplementedError(f"reaction {i} ({r.equation}): non-mass-action orders")
            for s, v in r.reactants.items():
                nu_r[i, sidx[s]] = v
            for s, v in r.products.items():
                nu_p[i, sidx[s]] = v
        self.register_buffer("nu_net", torch.tensor(nu_p - nu_r))                      # (I, K)
        self.register_buffer("dnu", torch.tensor((nu_p - nu_r).sum(1)))               # (I,)
        # reactant / product "slots": one slot per molecule, padded with index K (a column of ones)
        def slots(nu):
            lists = [[k for k in range(K) for _ in range(int(round(nu[i, k])))] for i in range(I)]
            for i in range(I):
                if not np.allclose(nu[i], np.round(nu[i])):
                    raise NotImplementedError(f"reaction {i}: non-integer stoichiometry")
            m = max(len(l) for l in lists)
            return torch.tensor([l + [K] * (m - len(l)) for l in lists], dtype=torch.long)
        self.register_buffer("r_slots", slots(nu_r))
        self.register_buffer("p_slots", slots(nu_p))

        # rate parameters
        A_f, b_f, E_f = np.zeros(I), np.zeros(I), np.zeros(I)            # Arrhenius or high-pressure limit
        A_0, b_0, E_0 = np.zeros(I), np.zeros(I), np.zeros(I)            # falloff low-pressure limit
        kind = np.zeros(I, dtype=np.int64)                                # 0 Arrhenius, 1 three-body, 2 falloff
        troe = np.zeros((I, 4))                                           # a, T3, T1, T2
        has_troe = np.zeros(I, bool)
        has_T2 = np.zeros(I, bool)
        eff = np.zeros((I, K))                                            # third-body efficiencies
        reversible = np.zeros(I, bool)
        for i, r in enumerate(gas.reactions()):
            reversible[i] = r.reversible
            rate = r.rate
            if isinstance(rate, ct.ArrheniusRate):
                A_f[i], b_f[i], E_f[i] = rate.pre_exponential_factor, rate.temperature_exponent, rate.activation_energy
                kind[i] = 1 if r.reaction_type.startswith("three-body") else 0
            elif isinstance(rate, (ct.TroeRate, ct.LindemannRate)):
                hi, lo = rate.high_rate, rate.low_rate
                A_f[i], b_f[i], E_f[i] = hi.pre_exponential_factor, hi.temperature_exponent, hi.activation_energy
                A_0[i], b_0[i], E_0[i] = lo.pre_exponential_factor, lo.temperature_exponent, lo.activation_energy
                kind[i] = 2
                if isinstance(rate, ct.TroeRate):
                    fc = np.asarray(rate.falloff_coeffs, float)
                    has_troe[i] = True
                    troe[i, :len(fc)] = fc
                    has_T2[i] = len(fc) == 4
            else:
                raise NotImplementedError(f"reaction {i} ({r.equation}): rate type {type(rate).__name__}")
            if kind[i] in (1, 2):
                tb = r.third_body
                if tb.name == "M":
                    eff[i, :] = tb.default_efficiency
                    for s, e in tb.efficiencies.items():
                        eff[i, sidx[s]] = e
                else:                                                     # specific collider, e.g. (+AR)
                    eff[i, sidx[tb.name]] = 1.0
        for name, v in [("A_f", A_f), ("b_f", b_f), ("E_f", E_f), ("A_0", A_0), ("b_0", b_0), ("E_0", E_0),
                        ("troe", troe), ("eff", eff)]:
            self.register_buffer(name, torch.tensor(v))
        for name, v in [("kind", kind), ("has_troe", has_troe), ("has_T2", has_T2), ("reversible", reversible)]:
            self.register_buffer(name, torch.tensor(v))

    # ---- thermodynamics (per species, NASA-7)
    def _coeffs(self, T):
        hi = (T.unsqueeze(-1) > self.T_mid).unsqueeze(-1)                 # (N, K, 1)
        return torch.where(hi, self.a_high, self.a_low)                   # (N, K, 7)

    def h_RT(self, T):
        """H_k / (R T), Eq. E.1."""
        a, T1 = self._coeffs(T), T.unsqueeze(-1)
        return (a[..., 0] + a[..., 1] * T1 / 2 + a[..., 2] * T1**2 / 3 + a[..., 3] * T1**3 / 4
                + a[..., 4] * T1**4 / 5 + a[..., 5] / T1)

    def s_R(self, T):
        a, T1 = self._coeffs(T), T.unsqueeze(-1)
        return (a[..., 0] * torch.log(T1) + a[..., 1] * T1 + a[..., 2] * T1**2 / 2
                + a[..., 3] * T1**3 / 3 + a[..., 4] * T1**4 / 4 + a[..., 6])

    def h_mass_kJkg(self, T):
        """Mass enthalpy of each species h_k = H_k / W_k in kJ/kg (Eq. E.2)."""
        return self.h_RT(T) * R_U * T.unsqueeze(-1) / self.W / 1000.0

    # ---- conversions
    def mass_fractions(self, X):
        """Eq. E.3."""
        m = X * self.W
        return m / m.sum(-1, keepdim=True)

    def element_mole_fractions(self, X):
        """Eqs. E.6-E.7 (the factor c cancels)."""
        n = X @ self.n_atoms
        return n / n.sum(-1, keepdim=True)

    # ---- kinetics
    def production_rates(self, T, X, P):
        """d[X_k]/dt in kmol/m^3/s for temperature T (K), mole fractions X, pressure P (Pa).
        T, P: (N,); X: (N, K). Computed in float64."""
        T, X, P = T.double(), X.double(), P.double()
        c = P / (R_U * T)                                                 # kmol/m^3, Eq. 3
        C = X * c.unsqueeze(-1)                                           # [X_k]
        T1 = T.unsqueeze(-1)
        k_inf = self.A_f * T1**self.b_f * torch.exp(-self.E_f / (R_U * T1))      # (N, I)
        M = C @ self.eff.T                                                # (N, I), Eq. 8
        k_f = torch.where(self.kind == 1, k_inf * M, k_inf)
        # falloff (Eq. 9): Pr = k0 [M] / k_inf, k = k_inf Pr / (1 + Pr) F
        k_0 = self.A_0 * T1**self.b_0 * torch.exp(-self.E_0 / (R_U * T1))
        Pr = torch.clamp(k_0 * M / torch.clamp(k_inf, min=1e-300), min=1e-300)
        a, T3, T1t, T2 = self.troe.unbind(-1)
        Fcent = ((1 - a) * torch.exp(-T1 / torch.where(T3 == 0, torch.ones_like(T3), T3)) * (T3 != 0)
                 + a * torch.exp(-T1 / torch.where(T1t == 0, torch.ones_like(T1t), T1t)) * (T1t != 0)
                 + torch.where(self.has_T2, torch.exp(-T2 / T1), torch.zeros_like(T1)))
        log_Fc = torch.log10(torch.clamp(Fcent, min=1e-300))
        cc = -0.4 - 0.67 * log_Fc
        nn_ = 0.75 - 1.27 * log_Fc
        lp = torch.log10(Pr) + cc
        log_F = log_Fc / (1 + (lp / (nn_ - 0.14 * lp))**2)
        F = torch.where(self.has_troe, 10**log_F, torch.ones_like(log_F))
        k_fall = k_inf * Pr / (1 + Pr) * F
        k_f = torch.where(self.kind == 2, k_fall, k_f)
        # reverse: k_r = k_f / K_c, K_c = exp(-dG/RT) (P_ref / R T)^dnu   (Eq. 10)
        g_RT = self.h_RT(T) - self.s_R(T)                                 # (N, K)
        dG_RT = g_RT @ self.nu_net.T                                      # (N, I)
        log_Kc = -dG_RT + self.dnu * torch.log(P_REF / (R_U * T1))
        k_r = torch.where(self.reversible, k_f * torch.exp(-log_Kc), torch.zeros_like(k_f))
        # rates of progress (Eq. 5): products over the molecules of each side
        Cp = torch.cat([C, torch.ones_like(C[:, :1])], dim=1)             # extra column of ones
        q = k_f * Cp[:, self.r_slots].prod(-1) - k_r * Cp[:, self.p_slots].prod(-1)
        return q @ self.nu_net                                            # (N, K)


# =============================================================================
# Normalization (Eqs. 15a-d)
# =============================================================================
class Normalization(nn.Module):
    """mean/std of ln X_k (clipped at 1e-10), T, T0 (ASSUMPTION: own stats), ln P and dt/t_end."""

    def __init__(self, n_species):
        super().__init__()
        for name, n in [("lnX", n_species), ("T", 1), ("T0", 1), ("lnP", 1), ("tau", 1)]:
            self.register_buffer(f"{name}_mean", torch.zeros(n))
            self.register_buffer(f"{name}_std", torch.ones(n))

    @torch.no_grad()
    def fit(self, X, T, T0, P, dt_over_tend):
        lnX = torch.log(torch.clamp(X, min=X_MIN))
        for name, v in [("lnX", lnX), ("T", T.unsqueeze(-1)), ("T0", T0.unsqueeze(-1)),
                        ("lnP", torch.log(P).unsqueeze(-1)), ("tau", dt_over_tend.unsqueeze(-1))]:
            sd = v.std(0)
            getattr(self, f"{name}_mean").copy_(v.mean(0))
            getattr(self, f"{name}_std").copy_(torch.where(sd < 1e-6, torch.ones_like(sd), sd))

    def X_to_n(self, X):
        return (torch.log(torch.clamp(X, min=X_MIN)) - self.lnX_mean) / self.lnX_std

    def X_from_n(self, Xn):
        return torch.exp(Xn * self.lnX_std + self.lnX_mean)

    def T_to_n(self, T):
        return (T - self.T_mean) / self.T_std

    def T_from_n(self, Tn):
        return Tn * self.T_std + self.T_mean

    def inputs(self, X, T, T0, P, dt, t_end):
        """Eq. 17: [X'_1..X'_K, T', T0', P', dt']."""
        return torch.cat([self.X_to_n(X), self.T_to_n(T).unsqueeze(-1),
                          ((T0 - self.T0_mean) / self.T0_std).unsqueeze(-1),
                          ((torch.log(P) - self.lnP_mean) / self.lnP_std).unsqueeze(-1),
                          ((dt / t_end - self.tau_mean) / self.tau_std).unsqueeze(-1)], dim=-1)


# =============================================================================
# Network (Eq. 19)
# =============================================================================
class CRKPINNPaper(nn.Module):
    """y = W4 g(W3 g(W2 g(W1 x + b1) + b2) + b3) + b4, g = ELU, 128 nodes per hidden layer."""

    def __init__(self, n_species, hidden=128):
        super().__init__()
        self.n_species = n_species
        self.norm = Normalization(n_species)
        self.net = nn.Sequential(
            nn.Linear(n_species + 4, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, n_species + 1))

    def forward(self, X, T, T0, P, dt, t_end):
        """Physical inputs at t -> (X, T) at t + dt, plus the normalized output y_hat."""
        y = self.net(self.norm.inputs(X, T, T0, P, dt, t_end))
        K = self.n_species
        return self.norm.X_from_n(y[:, :K]), self.norm.T_from_n(y[:, K]), y


# =============================================================================
# Losses (Eq. 20)
# =============================================================================
def crk_losses(model, kin, b, weights=PAPER_WEIGHTS, ode_form="paper", return_pred=False):
    """All CRK-PINN losses for one batch.

    b: dict of tensors, N samples, mole fractions X (not mass fractions):
       X_t (N,K), T_t (N,), T0 (N,), P (N,), dt (N,), t_end (N,)  -> input state at t
       X_next (N,K), T_next (N,)                                  -> data at t + dt
    Returns dict: ODEs, Enthalpy, Element, Mole, Data, total (weighted, Eq. 20).
    return_pred=True: returns (dict, X_hat, T_hat), the predicted state at t + dt."""
    norm, K = model.norm, model.n_species
    x = norm.inputs(b["X_t"], b["T_t"], b["T0"], b["P"], b["dt"], b["t_end"])

    # forward pass + derivative of every output w.r.t. the time input dt' (forward-mode AD,
    # one pass for all K+1 outputs), Eqs. 26-27
    v = torch.zeros_like(x)
    v[:, -1] = 1.0
    y, dy_dt = torch.func.jvp(model.net, (x,), (v,))
    X_hat = norm.X_from_n(y[:, :K])                                       # X at t + dt
    T_hat = norm.T_from_n(y[:, K])

    # ---- L_ODEs (Eqs. 25, 29, 30)
    s_tau = norm.tau_std                                                  # sigma[t/t_end]
    s_lnX = norm.lnX_std                                                  # sigma[ln X_k], (K,)
    # computed in float64: for species near zero the terms are very large (overflow in float32).
    # X is clipped at X_MIN = 1e-10 here, as everywhere else in the paper (Appendix A): the
    # term has 1/X, which is unbounded for X -> 0 (inf, then nan in training)
    X_d = torch.clamp(torch.exp(y[:, :K].double() * norm.lnX_std.double() + norm.lnX_mean.double()), min=X_MIN)
    # T clipped at T_MIN_RATES for the rates: for T -> 0 the reverse rates (via the equilibrium
    # constant, ~exp(1/T)) overflow, and T < 0 gives nan. Only the ODE term uses this clipped T.
    T_d, P_d = torch.clamp(T_hat.double(), min=T_MIN_RATES), b["P"].double()
    dy_dt = dy_dt.double()
    s_tau, s_lnX = s_tau.double(), s_lnX.double()
    c = P_d / (R_U * T_d)                                                 # kmol/m^3
    w = kin.production_rates(T_d, X_d, P_d)                               # mass action, kmol/m^3/s
    scale = (b["t_end"].double() * s_tau).unsqueeze(-1) / s_lnX / X_d / c.unsqueeze(-1)
    if ode_form == "paper":
        rhs = scale * w                                                   # Eq. 25
        ad = dy_dt[:, :K] - (norm.T_std.double() / s_lnX) * (dy_dt[:, K] / T_d).unsqueeze(-1)   # Eq. 29
    elif ode_form == "exact_const_p":
        rhs = scale * (w - X_d * w.sum(-1, keepdim=True))
        ad = dy_dt[:, :K]
    else:
        raise ValueError(ode_form)
    L_ode = ((rhs - ad) ** 2).mean()

    # ---- L_Enthalpy (E.5): mixture enthalpy at t (input) vs t + dt (prediction), kJ/kg
    h_t = (kin.mass_fractions(b["X_t"].double()) * kin.h_mass_kJkg(b["T_t"].double())).sum(-1)
    h_n = (kin.mass_fractions(X_hat.double()) * kin.h_mass_kJkg(T_hat.double())).sum(-1)
    L_h = ((h_t - h_n) ** 2).mean().to(X_hat.dtype)

    # ---- L_Element (E.8): element mole fractions at t vs t + dt
    L_e = ((kin.element_mole_fractions(b["X_t"].double())
            - kin.element_mole_fractions(X_hat.double())) ** 2).mean().to(X_hat.dtype)

    # ---- L_Mole (E.9)
    L_m = ((X_hat.sum(-1) - 1.0) ** 2).mean()

    # ---- L_Data (Eq. 31): MSE of the normalized outputs
    y_true = torch.cat([norm.X_to_n(b["X_next"]), norm.T_to_n(b["T_next"]).unsqueeze(-1)], dim=-1)
    L_d = ((y - y_true) ** 2).mean()

    out = {"ODEs": L_ode, "Enthalpy": L_h, "Element": L_e, "Mole": L_m, "Data": L_d}
    out["total"] = sum(weights[k] * out[k] for k in PAPER_WEIGHTS if weights[k] != 0)   # 0 * inf would be nan
    return (out, X_hat, T_hat) if return_pred else out


# =============================================================================
# Ignition delay model (Appendix B)
# =============================================================================
class IDTNetPaper(nn.Module):
    """ln IDT = W3 g(W2 g(W1 [ln P, T0, phi] + b1) + b2) + b3, 64 nodes, LeakyReLU(0.1).
    As in Eq. B.1 the inputs are not normalized (P in atm, T0 in K)."""

    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, hidden), nn.LeakyReLU(0.1),
                                 nn.Linear(hidden, hidden), nn.LeakyReLU(0.1),
                                 nn.Linear(hidden, 1))

    def forward(self, P_atm, T0, phi):
        return self.net(torch.stack([torch.log(P_atm), T0, phi], dim=-1)).squeeze(-1)   # ln IDT

    @staticmethod
    def loss(ln_idt_pred, idt_true):
        """Eq. B.2."""
        idt_pred = torch.exp(ln_idt_pred)
        return ((ln_idt_pred - torch.log(idt_true)) ** 2 + ((idt_pred - idt_true) / idt_true) ** 2).mean()