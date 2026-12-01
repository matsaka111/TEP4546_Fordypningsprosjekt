import torch
import torch.nn as nn


class DeepONetCRK(nn.Module):
    """
    Branch net encodes the fixed initial condition of a trajectory
    (Y0, T0, phi, P) into a latent vector. Trunk net encodes the query
    time t. Output is their dot product per channel (T + n_species).
    No autoregressive chaining, state(t) is one forward pass, so
    per-step compounding error (the reason CRKPINN needed K-step rollout
    training) cannot occur here by construction.
    """

    Y_MIN = 1e-10

    def __init__(self, n_species, p=64, branch_hidden=128, trunk_hidden=64,
                 branch_layers=3, trunk_layers=3, log_time=False, delta=False, tau=1e-6,
                 activation="elu", trunk_per_output=False):
        super().__init__()
        # activation: "elu" (our model) or "tanh" (as Goswami et al.)
        # trunk_per_output=True: the trunk gives p functions for EACH output variable (as Goswami
        #   et al.), output_i = sum_k b_ik t_ik; False: one set of p functions shared by all outputs.
        act = {"elu": nn.ELU, "tanh": nn.Tanh}[activation]
        self.trunk_per_output = trunk_per_output
        # delta=True: predict the change from the starting state instead of the state,
        #   T = T0 + g(t) * rT,   ln Y = ln Y0 + g(t) * rY,   g(t) = t / (t + tau),
        # so the prediction equals the starting state at t = 0 (see forward()).
        self.delta = delta
        self.tau = tau
        # log_time=True: trunk input is ln(t / t_end) instead of t / t_end.
        # Needed for one global model, where t/t_end spans ~1e-6 to ~1e3.
        self.log_time = log_time
        self.n_species = n_species
        self.n_outputs = n_species + 1
        self.p = p

        branch_in = n_species + 3  # Y0, T0, phi, P
        b_layers = [nn.Linear(branch_in, branch_hidden), act()]
        for _ in range(branch_layers - 1):
            b_layers += [nn.Linear(branch_hidden, branch_hidden), act()]
        b_layers += [nn.Linear(branch_hidden, p * self.n_outputs)]
        self.branch = nn.Sequential(*b_layers)

        t_out = p * self.n_outputs if trunk_per_output else p
        t_layers = [nn.Linear(1, trunk_hidden), act()]
        for _ in range(trunk_layers - 1):
            t_layers += [nn.Linear(trunk_hidden, trunk_hidden), act()]
        t_layers += [nn.Linear(trunk_hidden, t_out), act()]
        self.trunk = nn.Sequential(*t_layers)

        self.bias = nn.Parameter(torch.zeros(self.n_outputs))

        self.register_buffer("logY0_mean", torch.zeros(n_species))
        self.register_buffer("logY0_std", torch.ones(n_species))
        self.register_buffer("T0_mean", torch.tensor(0.0))
        self.register_buffer("T0_std", torch.tensor(1.0))
        self.register_buffer("phi_mean", torch.tensor(0.0))
        self.register_buffer("phi_std", torch.tensor(1.0))
        self.register_buffer("logP_mean", torch.tensor(0.0))
        self.register_buffer("logP_std", torch.tensor(1.0))
        self.register_buffer("tprime_mean", torch.tensor(0.0))
        self.register_buffer("tprime_std", torch.tensor(1.0))
        self.register_buffer("logY_mean", torch.zeros(n_species))
        self.register_buffer("logY_std", torch.ones(n_species))
        self.register_buffer("T_mean", torch.tensor(0.0))
        self.register_buffer("T_std", torch.tensor(1.0))
        # delta=True: mean/std of the scaled changes rT = (T - T0)/g and rY = (ln Y - ln Y0)/g
        self.register_buffer("rT_mean", torch.tensor(0.0))
        self.register_buffer("rT_std", torch.tensor(1.0))
        self.register_buffer("rY_mean", torch.zeros(n_species))
        self.register_buffer("rY_std", torch.ones(n_species))

    def set_norm_stats(self, logY0_mean, logY0_std, T0_mean, T0_std,
                        phi_mean, phi_std, logP_mean, logP_std,
                        tprime_mean, tprime_std, logY_mean, logY_std,
                        T_mean, T_std):
        self.logY0_mean.copy_(torch.as_tensor(logY0_mean))
        self.logY0_std.copy_(torch.as_tensor(logY0_std).clamp_min(1e-3))
        self.T0_mean.copy_(torch.as_tensor(T0_mean))
        self.T0_std.copy_(torch.as_tensor(T0_std).clamp_min(1e-3))
        self.phi_mean.copy_(torch.as_tensor(phi_mean))
        self.phi_std.copy_(torch.as_tensor(phi_std).clamp_min(1e-3))
        self.logP_mean.copy_(torch.as_tensor(logP_mean))
        self.logP_std.copy_(torch.as_tensor(logP_std).clamp_min(1e-3))
        self.tprime_mean.copy_(torch.as_tensor(tprime_mean))
        self.tprime_std.copy_(torch.as_tensor(tprime_std).clamp_min(1e-3))
        self.logY_mean.copy_(torch.as_tensor(logY_mean))
        self.logY_std.copy_(torch.as_tensor(logY_std).clamp_min(1e-3))
        self.T_mean.copy_(torch.as_tensor(T_mean))
        self.T_std.copy_(torch.as_tensor(T_std).clamp_min(1e-3))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # models saved before --delta existed have no rT/rY buffers: keep the defaults
        for name in ["rT_mean", "rT_std", "rY_mean", "rY_std"]:
            state_dict.setdefault(prefix + name, getattr(self, name))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def set_delta_stats(self, rT_mean, rT_std, rY_mean, rY_std):
        self.rT_mean.copy_(torch.as_tensor(rT_mean))
        self.rT_std.copy_(torch.as_tensor(rT_std).clamp_min(1e-6))
        self.rY_mean.copy_(torch.as_tensor(rY_mean))
        self.rY_std.copy_(torch.as_tensor(rY_std).clamp_min(1e-6))

    def g(self, t):
        """Weight of the change: 0 at t = 0, about 1 for t >> tau."""
        return t / (t + self.tau)

    def normalize_Y0(self, Y0):
        logY0 = torch.log(torch.clamp(Y0, min=self.Y_MIN))
        return (logY0 - self.logY0_mean) / self.logY0_std

    def normalize_T0(self, T0):
        return (T0 - self.T0_mean) / self.T0_std

    def normalize_phi(self, phi):
        return (phi - self.phi_mean) / self.phi_std

    def normalize_P(self, P):
        logP = torch.log(torch.clamp(P, min=1e-6))
        return (logP - self.logP_mean) / self.logP_std

    def normalize_tprime(self, t, t_end):
        raw = t / torch.clamp(t_end, min=1e-12)
        if self.log_time:
            raw = torch.log(torch.clamp(raw, min=1e-12))
        return (raw - self.tprime_mean) / self.tprime_std

    def denormalize_Y(self, Yn):
        logY = torch.clamp(Yn * self.logY_std + self.logY_mean, max=80.0)
        return torch.exp(logY)

    def denormalize_T(self, Tn):
        return Tn * self.T_std + self.T_mean

    def forward(self, Y0, T0, phi, P, t, t_end):
        """Y0/T0/phi/P: the trajectory's FIXED initial condition (can repeat
        across rows sharing one trajectory). t/t_end: the query time for
        each row -- can differ row to row even with the same IC."""
        Y0n = self.normalize_Y0(Y0)
        T0n = self.normalize_T0(T0)
        phin = self.normalize_phi(phi)
        Pn = self.normalize_P(P)
        tn = self.normalize_tprime(t, t_end)

        branch_in = torch.cat([Y0n, T0n.unsqueeze(-1), phin.unsqueeze(-1), Pn.unsqueeze(-1)], dim=-1)
        b = self.branch(branch_in).view(-1, self.n_outputs, self.p)
        trk = self.trunk(tn.unsqueeze(-1))
        if self.trunk_per_output:
            out = torch.einsum("bop,bop->bo", b, trk.view(-1, self.n_outputs, self.p)) + self.bias
        else:
            out = torch.einsum("bop,bp->bo", b, trk) + self.bias

        Tn_pred, Yn_pred = out[:, 0], out[:, 1:]
        if self.delta:
            # outputs are the normalized scaled changes; add g(t) * change to the starting state
            g = self.g(t)
            rT = Tn_pred * self.rT_std + self.rT_mean
            rY = Yn_pred * self.rY_std + self.rY_mean
            T_pred = torch.clamp(T0 + g * rT, min=200.0, max=6000.0)
            logY = torch.log(torch.clamp(Y0, min=self.Y_MIN)) + g.unsqueeze(-1) * rY
            Y_pred = torch.clamp(torch.exp(torch.clamp(logY, max=0.0)), min=0.0, max=1.0)
            return T_pred, Y_pred, {"Tn_pred": Tn_pred, "Yn_pred": Yn_pred}
        T_pred = torch.clamp(self.denormalize_T(Tn_pred), min=200.0, max=6000.0)
        Y_pred = torch.clamp(self.denormalize_Y(Yn_pred), min=0.0, max=1.0)
        return T_pred, Y_pred, {"Tn_pred": Tn_pred, "Yn_pred": Yn_pred}