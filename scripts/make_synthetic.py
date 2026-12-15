"""Generate SYNTHETIC files in the Freddie Mac sample-file format, for smoke-testing.

The numbers produced on this data are meaningless for a resume or report: they only
show that the pipeline runs end-to-end. Use the real Freddie Mac files for results.

Simulated mechanics (loosely realistic):
  * borrower risk from FICO / DTI / LTV / occupancy plus a hidden frailty term;
  * monthly delinquency transitions (current -> 30 -> 60 -> 90+ -> REO / short sale);
  * temporary "stress spells" that create the intermittent-late patterns a GRU can use;
  * rate-driven prepayment (2020-21 refinance wave);
  * a COVID shock: forbearance from 2020-04 that reports loans as delinquent without
    them being true defaults, followed by cure/deferral/modification or real default.

    python scripts/make_synthetic.py --out data/synthetic --loans-per-year 6000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MARKET_RATE = {2013: 4.0, 2014: 4.2, 2015: 3.9, 2016: 3.7, 2017: 4.0, 2018: 4.6, 2019: 4.0,
               2020: 3.2, 2021: 3.0, 2022: 5.3, 2023: 6.8, 2024: 6.7}
STATES = ["CA", "TX", "FL", "NY", "IL", "PA", "OH", "GA", "NC", "MI", "WA", "AZ", "NJ", "VA",
          "CO", "MA"]
STATE_W = np.array([14, 9, 8, 5, 4, 4, 4, 4, 4, 3, 4, 3, 3, 3, 3, 3], dtype=float)
COVID_ENTRY = {202004: 0.045, 202005: 0.025, 202006: 0.012, 202007: 0.006, 202008: 0.005,
               202009: 0.004, 202010: 0.004, 202011: 0.004, 202012: 0.004, 202101: 0.003,
               202102: 0.003, 202103: 0.002}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def ym(mi):  # month index -> YYYYMM
    return (mi // 12) * 100 + mi % 12 + 1


def make(out: Path, n_per_year: int, start_year: int, end_year: int, data_end: int, seed: int):
    rng = np.random.default_rng(seed)
    years = np.arange(start_year, end_year + 1)
    N = n_per_year * len(years)
    vint = np.repeat(years, n_per_year)
    first_mi = vint * 12 + rng.integers(0, 12, N)

    # ---- origination attributes
    fico = np.clip(rng.normal(752, 45, N), 580, 832).round()
    dti = np.clip(rng.normal(34, 9, N), 5, 50).round()
    ltv = np.clip(rng.normal(76, 14, N), 20, 97).round()
    cltv = ltv + (rng.random(N) < 0.08) * rng.integers(1, 10, N)
    mi_pct = np.where(ltv > 80, rng.choice([12, 25, 30], N), 0)
    occ = rng.choice(["P", "S", "I"], N, p=[0.88, 0.04, 0.08])
    purpose = rng.choice(["P", "C", "N"], N, p=[0.5, 0.2, 0.3])
    channel = rng.choice(["R", "B", "C"], N, p=[0.5, 0.15, 0.35])
    prop = rng.choice(["SF", "PU", "CO", "MH"], N, p=[0.7, 0.2, 0.08, 0.02])
    state = rng.choice(STATES, N, p=STATE_W / STATE_W.sum())
    n_borr = rng.choice([1, 2], N, p=[0.45, 0.55])
    fthb = np.where(purpose == "P", np.where(rng.random(N) < 0.35, "Y", "N"), "N")
    term = np.where(rng.random(N) < 0.85, 360, 180)
    rate = np.array([MARKET_RATE[y] for y in vint]) + 0.25 * (740 - fico) / 40 \
        + rng.normal(0, 0.2, N) - (term == 180) * 0.6
    rate = np.round(np.clip(rate, 2.0, 8.0) * 8) / 8
    upb0 = np.clip(np.round(rng.lognormal(np.log(230_000), 0.45, N), -3), 30_000, 800_000)

    # hidden borrower risk
    z = (0.9 * (740 - fico) / 45 + 0.35 * (dti - 34) / 9 + 0.3 * (ltv - 76) / 14
         + 0.4 * (occ == "I") + 0.3 * (n_borr == 1) + rng.normal(0, 0.7, N))
    state_shock = {s: rng.normal(0, 0.25) for s in STATES}
    z_state = np.array([state_shock[s] for s in state])

    # ---- monthly simulation
    r_m = rate / 1200
    pmt = upb0 * r_m / (1 - (1 + r_m) ** (-term))
    upb = upb0.copy()
    d = np.zeros(N, dtype=int)
    alive = np.ones(N, dtype=bool)
    stress = np.zeros(N, dtype=int)
    forb_left = np.zeros(N, dtype=int)
    ever_mod = np.zeros(N, dtype=bool)
    ever_def = np.zeros(N, dtype=bool)
    cur_rate = rate.copy()
    hpi = 1.0

    recs = []
    end_mi = (data_end // 100) * 12 + data_end % 100 - 1
    for mi in range(first_mi.min(), end_mi + 1):
        period = ym(mi)
        year = period // 100
        hpi *= 1.003 if year < 2022 else 1.001
        act = alive & (first_mi <= mi)
        if not act.any():
            continue
        u = rng.random((8, N))
        covid = 202004 <= period <= 202012

        # forbearance entry (COVID)
        p_f = COVID_ENTRY.get(period, 0.0) * np.exp(0.35 * z)
        enter = act & (forb_left == 0) & (d < 3) & (u[0] < p_f)
        forb_left[enter] = rng.integers(3, 16, enter.sum())
        in_forb = act & (forb_left > 0)

        # stress spells
        start_stress = act & (stress == 0) & (u[1] < 0.004 * np.exp(0.45 * (z + z_state)))
        stress[start_stress] = rng.integers(3, 13, start_stress.sum())
        st = stress > 0

        h01 = sigmoid(-5.4 + 0.9 * (z + z_state)) * np.where(st, 6.0, 1.0) * (1.8 if covid else 1.0)
        p_roll1 = np.clip(0.22 * np.exp(0.3 * z) * np.where(st, 2.0, 1.0), 0, 0.7)
        p_cure1 = np.where(st, 0.3, 0.55)
        p_roll2 = np.clip(0.45 * np.exp(0.25 * z) * np.where(st, 1.5, 1.0), 0, 0.85)

        nd = d.copy()
        normal = act & ~in_forb
        # current
        m0 = normal & (d == 0)
        nd[m0 & (u[2] < h01)] = 1
        # 30 DPD
        m1 = normal & (d == 1)
        nd[m1 & (u[2] < p_cure1)] = 0
        nd[m1 & (u[2] >= p_cure1) & (u[2] < p_cure1 + p_roll1)] = 2
        # 60 DPD
        m2 = normal & (d == 2)
        nd[m2 & (u[2] < 0.2)] = 0
        nd[m2 & (u[2] >= 0.2) & (u[2] < 0.35)] = 1
        nd[m2 & (u[2] >= 0.35) & (u[2] < 0.35 + p_roll2 * 0.65)] = 3
        # 90+
        m3 = normal & (d >= 3)
        nd[m3 & (u[2] < 0.85)] = d[m3 & (u[2] < 0.85)] + 1
        mod_cure = m3 & (u[2] > 0.96)
        nd[mod_cure] = 0
        ever_mod |= mod_cure
        cur_rate[mod_cure] = np.maximum(2.0, cur_rate[mod_cure] - 1.5)
        # forbearance: often reported delinquent, not a credit default
        nd[in_forb & (u[3] < 0.7)] = np.minimum(d[in_forb & (u[3] < 0.7)] + 1, 15)
        forb_left[in_forb] -= 1
        exiting = in_forb & (forb_left == 0)
        bad_exit = exiting & (u[4] < sigmoid(-2.6 + 0.8 * z))
        good_exit = exiting & ~bad_exit
        nd[good_exit] = 0
        defer = good_exit & (u[5] < 0.75)
        mod_exit = good_exit & ~defer
        ever_mod |= mod_exit
        ever_def |= defer
        nd[bad_exit] = np.maximum(d[bad_exit], 3)

        # amortisation (paid months only) and curtailment
        paid = act & (nd <= d) & ~(in_forb & (nd > d))
        interest = upb * cur_rate / 1200
        curtail = np.where((u[6] < 0.05) & ~st, upb * rng.uniform(0.01, 0.03, N), 0.0)
        upb = np.where(paid, np.maximum(upb + interest - pmt - curtail, 0), upb)

        # exits
        age = mi - first_mi
        mkt = MARKET_RATE.get(year, 6.0)
        p_prepay = 0.006 + np.clip(cur_rate - mkt, 0, None) * 0.012
        prepay = act & (nd == 0) & ~in_forb & (u[7] < p_prepay) & (age > 2)
        reo = act & (nd >= 7) & ~in_forb & (u[6] < 0.08)
        zb = np.full(N, "", dtype=object)
        zb[prepay] = "01"
        zb[reo] = np.where(u[5][reo] < 0.7, "09", "03")

        dlq_str = nd.astype(str).astype(object)
        dlq_str[reo & (zb == "09")] = "RA"
        rep = act
        cur_upb = np.where(age < 6, 0.0, np.round(upb, 2))
        cur_upb[prepay | reo] = 0.0
        eltv = np.clip(np.round(ltv * upb / upb0 / hpi), 1, 250)
        recs.append(pd.DataFrame({
            "loan_idx": np.nonzero(rep)[0],
            "period": period,
            "cur_upb": cur_upb[rep],
            "dlq": dlq_str[rep],
            "loan_age": age[rep],
            "rem": (term - age)[rep],
            "mod": np.where(ever_mod, "Y", "")[rep],
            "zb": zb[rep],
            "rate": cur_rate[rep],
            "defer": np.where(ever_def, "Y", "")[rep],
            "eltv": eltv[rep].astype(int),
            "disaster": np.where(in_forb, "Y", "")[rep],
            "assist": np.where(in_forb, "F", "")[rep],
        }))
        d = nd
        stress = np.maximum(stress - 1, 0)
        alive &= ~(prepay | reo)

    perf = pd.concat(recs, ignore_index=True)
    loan_id = np.array([f"F{v % 100:02d}Q{(f % 12) // 3 + 1}{i:07d}"
                        for i, (v, f) in enumerate(zip(vint, first_mi))])

    out.mkdir(parents=True, exist_ok=True)
    blank = ""
    for y in years:
        idx = np.nonzero(vint == y)[0]
        o = pd.DataFrame({
            "fico": fico[idx].astype(int), "first_pay": [ym(m) for m in first_mi[idx]],
            "fthb": fthb[idx], "maturity": [ym(m + t) for m, t in zip(first_mi[idx], term[idx])],
            "msa": blank, "mi": mi_pct[idx], "units": 1, "occ": occ[idx],
            "cltv": cltv[idx].astype(int), "dti": dti[idx].astype(int),
            "upb": upb0[idx].astype(int), "ltv": ltv[idx].astype(int), "rate": rate[idx],
            "channel": channel[idx], "ppm": "N", "amort": "FRM", "state": state[idx],
            "prop": prop[idx], "zip": "12300", "loan_id": loan_id[idx], "purpose": purpose[idx],
            "term": term[idx], "nb": n_borr[idx], "seller": "Other sellers",
            "sc": blank, "preharp": blank, "prog": "9",
            "harp": blank, "val": "2", "io": "N", "vantage": 9999,
        })
        o.to_csv(out / f"sample_orig_{y}.txt", sep="|", header=False, index=False)

        p = perf[np.isin(perf["loan_idx"], idx)].sort_values(["loan_idx", "period"])
        n = len(p)
        cols = {
            "loan_id": loan_id[p["loan_idx"].to_numpy()], "period": p["period"].to_numpy(),
            "cur_upb": p["cur_upb"].to_numpy(), "dlq": p["dlq"].to_numpy(),
            "age": p["loan_age"].to_numpy(), "rem": p["rem"].to_numpy(), "defect": blank,
            "mod": p["mod"].to_numpy(), "zb": p["zb"].to_numpy(),
            "zb_date": np.where(p["zb"].to_numpy() != "", p["period"].to_numpy().astype(str), ""),
            "rate": p["rate"].to_numpy(),
        }
        for k in ["nonint_upb", "ddlpi", "mi_rec", "nsp", "nonmi_rec", "exp", "legal", "maint",
                  "tax", "misc", "loss", "cum_mod"]:
            cols[k] = blank
        cols["step_mod"] = "N"
        cols["defer"] = p["defer"].to_numpy()
        cols["eltv"] = p["eltv"].to_numpy()
        cols["zb_rem_upb"] = blank
        cols["dlq_int"] = blank
        cols["disaster"] = p["disaster"].to_numpy()
        cols["assist"] = p["assist"].to_numpy()
        cols["cur_mod_cost"] = blank
        cols["ib_upb"] = blank
        cols["mic"] = "N"
        cols["servicer"] = "Other servicers"
        cols["cramdown"] = blank
        pd.DataFrame(cols, index=range(n)).to_csv(out / f"sample_perf_{y}.txt", sep="|",
                                                  header=False, index=False)
    print(f"Wrote {N:,} loans and {len(perf):,} monthly rows to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--loans-per-year", type=int, default=6000)
    ap.add_argument("--start-year", type=int, default=2014)
    ap.add_argument("--end-year", type=int, default=2021)
    ap.add_argument("--data-end", type=int, default=202312)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    make(a.out, a.loans_per_year, a.start_year, a.end_year, a.data_end, a.seed)
