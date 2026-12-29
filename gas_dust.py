"""Extinction by the residual gas of an nbody6SF run (KZ(14)=5 background potential).

nbody6SF's gas is an analytic sphere fixed at the coordinate origin:
    rho(r) = rho0 (r / AP)^-KRHO   for r < AP,   0 outside,
whose mass falls linearly as stars form, MP(t) = MP0 - MPDOT (t - TDELAY), floored
at 0 (intgrt.F; xtrnl0.F reads KRHO, MP, AP, MPDOT, TDELAY). The run's output.txt
logs MP at every output ('GAS EXPULSION ... T N <R> M MP DETOT'); without it, MP(t)
is rebuilt from the input file (MP0 = MP - M_stars(0), as the logs show).

A star at gas-frame position p sees the column from p to an observer at +infinity
along the line of sight. With w = R/AP, u = s/AP and a core c = r_core/AP that keeps
the centre finite (rho -> rho0 ((r^2 + r_core^2)/AP^2)^(-KRHO/2)):
    Sigma = rho0 AP [F(q, u_max) - F(q, u_star)],  q^2 = w^2 + c^2,  u_max = sqrt(1 - w^2),
    F(q, u) = u q^-k 2F1(1/2, k/2; 3/2; -u^2/q^2)       (exact antiderivative)
rho0 from the gas mass inside AP. A_V = scale x Sigma / (1.4 m_H) / (N_H/A_V),
N_H/A_V = 2.21e21 cm^-2 mag^-1 (Guver & Ozel 2009): 193 mag per g cm^-2.
The smooth sphere has no feedback-cleared cavities, so this is an upper bound on the
dust actually in front of the stars; SCALE < 1 mimics clumpy or cleared gas.
"""
import os

import numpy as np

MSUN_PC2_TO_G_CM2 = 1.98847e33 / 3.08568e18 ** 2
AV_PER_G_CM2 = 1.0 / (1.4 * 1.6726e-24 * 2.21e21)
LOS = {"xy": 2, "yz": 0, "zx": 1}          # projection plane -> line-of-sight axis
_CACHE = {}


def gas_model(folder, reader=None):
    """Gas parameters and history of one run, in pc, Msun, Myr."""
    if folder in _CACHE:
        return _CACHE[folder]
    if reader is None:
        from nbody6tools import Reader as reader
    inp = reader.parse_inputfile(os.path.join(folder, "input"))
    if inp["KZ"][14] != 5:
        raise SystemExit(f"--gas-dust: {folder} has KZ(14)={inp['KZ'][14]}, not the power-law gas (5)")
    g = reader.get_globals(folder)
    tnb, tmyr = np.asarray(g["TIME[NB]"], float), np.asarray(g["TIME[Myr]"], float)
    ok = tnb > 0
    tstar = float(np.median(tmyr[ok] / tnb[ok]))
    m = dict(k=float(inp["KRHO"]), ap_pc=float(inp["AP"]) * float(inp["RBAR"]),
             mstar=float(inp["ZMBAR"]) * float(inp["N"]), tstar=tstar)
    t, mp = [], []
    out = os.path.join(folder, "output.txt")
    if os.path.exists(out):
        with open(out, errors="replace") as f:
            for line in f:
                if "GAS EXPULSION" in line:
                    w = line.split()
                    try:
                        t.append(float(w[8]))
                        mp.append(float(w[12]))
                    except (IndexError, ValueError):
                        pass
    if t:
        t, i = np.unique(np.asarray(t), return_index=True)
        m.update(src="output.txt", t_myr=t * tstar, mgas=np.asarray(mp)[i] * m["mstar"])
    else:
        s0 = reader.read_snapshot(folder, time=0.0)
        m0 = float(np.sum(np.asarray(s0.stars.mass, float)))          # N-body units
        mp0 = float(inp["MP"]) - m0      # matches the logged MP(0) (2.000 - 0.075 = 1.925 locally)
        tt = np.linspace(0, 200, 4001)
        mg = np.clip(mp0 - float(inp["MPDOT"]) * np.clip(tt - float(inp["TDELAY"]), 0, None), 0, None)
        m.update(src="input", t_myr=tt * tstar, mgas=mg * m["mstar"])
    _CACHE[folder] = m
    return m


def gas_mass(m, t_myr):
    return float(np.interp(t_myr, m["t_myr"], m["mgas"], right=m["mgas"][-1]))


def _shape_integral(k, c):
    from scipy.integrate import quad
    return quad(lambda x: x * x * (x * x + c * c) ** (-k / 2), 0, 1, limit=200)[0]


def _F(q, u, k):
    from scipy.special import hyp2f1
    return u * q ** (-k) * hyp2f1(0.5, k / 2, 1.5, -(u / q) ** 2)


def column_av(pos_pc, m, t_myr, proj="xy", core_pc=0.005, scale=1.0):
    """A_V [mag] in front of each star; pos_pc = (x, y, z) in the gas (simulation) frame."""
    pos = [np.asarray(p, float) for p in pos_pc]
    mg = gas_mass(m, t_myr)
    if mg <= 0 or scale <= 0:
        return np.zeros(len(pos[0])), mg
    los = LOS[proj]
    tr = [pos[i] for i in range(3) if i != los]
    ap, k = m["ap_pc"], m["k"]
    c = core_pc / ap
    w = np.hypot(tr[0], tr[1]) / ap
    umax = np.sqrt(np.clip(1 - w * w, 0, None))
    u = np.clip(pos[los] / ap, -umax, umax)
    q = np.sqrt(w * w + c * c)
    integ = np.where(w < 1, _F(q, umax, k) - _F(q, u, k), 0.0)
    rho0 = mg / (4 * np.pi * ap ** 3 * _shape_integral(k, c))      # Msun / pc^3
    sigma = rho0 * ap * integ * MSUN_PC2_TO_G_CM2                    # g / cm^2
    return scale * AV_PER_G_CM2 * sigma, mg
