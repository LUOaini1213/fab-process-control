"""Gauge study of five resistivity probes (NIST/SEMATECH e-Handbook case study 2.6.1).

Data: 300 published averages and standard deviations (SD) of 6 readings each,
5 wafers x 5 probes x 2 runs x 6 occasions. The single readings are not
published; nothing here pretends to use them. Formulas are the handbook's
(docs/sources.md G2-G5). The use / correct / stop lines are this study's own and
were written down in docs/gauge_design.md before the verdicts were computed.

Array layout everywhere: [probe, wafer, run, occasion].
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from scipy.stats import chi2, f as f_dist, t as t_dist

DATA = Path(__file__).resolve().parents[2] / "data" / "nist_resistivity.csv"
SHA256 = "0f19891734ca03659821d4d54bfb9cab00ecd1ea9f0a37cdbfb3bb0247126057"

PROBES = (1, 281, 283, 2062, 2362)
WAFERS = (138, 139, 140, 141, 142)
RUNS = (1, 2)
J = 6  # readings behind every published average

# Published for probe 2362 (handbook pages 2.6.1.2 and 2.6.3.2; docs/sources.md G3, G4)
HANDBOOK = (
    ("s1, run 1", "2.6.1.2", 0.0658), ("s1, run 2", "2.6.1.2", 0.0758), ("s1, pooled", "2.6.1.2", 0.0710),
    ("s1, pooled", "2.6.3.2", 0.0729), ("s2, pooled", "2.6.1.2", 0.0362), ("s3, pooled", "2.6.1.2", 0.0197),
    ("bias, run 1", "2.6.3.2", -0.0272), ("bias, run 2", "2.6.3.2", -0.0513), ("bias, both runs", "2.6.3.2", -0.0393),
    ("SD of a corrected value", "2.6.3.2", 0.0388),
)

ALPHA_FAMILY = 0.05            # for the five probes together
LINE_FRACTION = 1.0 / 3.0      # line D as a fraction of the SD of one recorded value (assumption)
NOISE_VARIANCE_RATIO = 2.0     # noise variance doubled = twice as many readings needed

SIM_SEED = 20261224
N_SIM = 2000
LINE_FRACTIONS_TRIED = (0.1, 0.2, 0.25, 1.0 / 3.0, 0.5, 0.6, 0.75)


def load(path: Path = DATA) -> dict:
    """Read the CSV (SHA-256 checked) into arrays [probe, wafer, run, occasion]."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"{path}: SHA-256 differs from the pinned value")
    rows = list(csv.DictReader(io.StringIO(raw.decode("ascii"))))
    cells: dict[tuple, list] = {}
    for r in rows:
        key = (PROBES.index(int(r["probe"])), WAFERS.index(int(r["wafer"])), RUNS.index(int(r["run"])))
        cells.setdefault(key, []).append(r)
    shape = (len(PROBES), len(WAFERS), len(RUNS))
    if len(cells) != np.prod(shape) or {len(v) for v in cells.values()} != {6}:
        raise ValueError("the design is not balanced 5 x 5 x 2 x 6")
    mean, sd = np.empty(shape + (6,)), np.empty(shape + (6,))
    for key, v in cells.items():
        mean[key] = [float(r["mean_ohm_cm"]) for r in v]
        sd[key] = [float(r["sd_ohm_cm"]) for r in v]
    n_dates = [len({(r["month"], r["day"]) for r in v}) for v in cells.values()]
    n_ops = [len({r["operator"] for r in v}) for v in cells.values()]
    return {"mean": mean, "sd": sd, "n_rows": len(rows), "n_cells": len(cells),
            "cells_with_repeated_date": sum(n < 6 for n in n_dates),
            "cells_with_two_operators": sum(n > 1 for n in n_ops)}


# --------------------------------------------------------------- variation

def levels(mean: np.ndarray, sd: np.ndarray) -> dict:
    """Pooled level-1/2/3 variances of one probe; mean, sd are [wafer, run, occasion]."""
    q, l, k = mean.shape
    run_avg = mean.mean(axis=2)
    return {"v1": float(np.mean(sd ** 2)), "df1": q * l * k * (J - 1),
            "v2": float(np.mean(mean.var(axis=2, ddof=1))), "df2": q * l * (k - 1),
            "v3": float(np.mean(run_avg.var(axis=1, ddof=1))), "df3": q * (l - 1), "K": k}


def components(lv: dict) -> dict:
    """Split the variance of one reading into repeat / day / run (handbook 2.4.4)."""
    k = lv["K"]
    raw = {"repeat": lv["v1"], "day": lv["v2"] - lv["v1"] / J, "run": lv["v3"] - lv["v2"] / k}
    direct = lv["v3"] + (k - 1) / k * lv["v2"] + (J - 1) / J * lv["v1"]
    used = {name: max(0.0, v) for name, v in raw.items()}
    return {"raw": raw, "used": used, "total_direct": direct}


def shares(used: dict, n_readings: int = 1) -> dict:
    """Share of each component in the variance of an average of ``n_readings``."""
    v = {**used, "repeat": used["repeat"] / n_readings}
    tot = sum(v.values())
    return {name: x / tot for name, x in v.items()}


def sums_of_squares(mean: np.ndarray, sd: np.ndarray) -> dict:
    """Sums of squares about the wafer averages; within + occasion + run = total."""
    k = mean.shape[2]
    run_avg = mean.mean(axis=2)
    wafer_avg = run_avg.mean(axis=1)
    return {"within": float((J - 1) * np.sum(sd ** 2)),
            "occasion": float(J * np.sum((mean - run_avg[:, :, None]) ** 2)),
            "run": float(J * k * np.sum((run_avg - wafer_avg[:, None]) ** 2))}


def sd_interval(var: float, df: int, conf: float = 0.95) -> tuple[float, float]:
    """Chi-square interval of a standard deviation."""
    a = (1.0 - conf) / 2.0
    return float(np.sqrt(var * df / chi2.ppf(1.0 - a, df))), float(np.sqrt(var * df / chi2.ppf(a, df)))


# --------------------------------------------------------------- bias

def differences(mean: np.ndarray) -> np.ndarray:
    """[..., probe, wafer, run]: probe average minus the average of all probes on that wafer and run."""
    m = mean.mean(axis=-1)
    return m - m.mean(axis=-3, keepdims=True)


def t_interval(x: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean and half-width of a two-sided 1 - alpha t interval over the last axis."""
    n = x.shape[-1]
    half = t_dist.ppf(1.0 - alpha / 2.0, n - 1) * x.std(axis=-1, ddof=1) / np.sqrt(n)
    return x.mean(axis=-1), half


def line_d(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """One third of the SD of one recorded value (average of J), pooled over probes.

    Inputs [..., probe, wafer, run, occasion]; negative components count as zero.
    """
    k = mean.shape[-1]
    v1 = np.mean(sd ** 2, axis=(-1, -2, -3, -4))
    v2 = np.mean(mean.var(axis=-1, ddof=1), axis=(-1, -2, -3))
    v3 = np.mean(mean.mean(axis=-1).var(axis=-1, ddof=1), axis=(-1, -2))
    day = np.maximum(0.0, v2 - v1 / J)
    run = np.maximum(0.0, v3 - v2 / k)
    return LINE_FRACTION * np.sqrt(v1 / J + day + run)


def judge(mean: np.ndarray, sd: np.ndarray, line: np.ndarray | None = None) -> dict:
    """Apply the verdict rule. Inputs [..., probe, wafer, run, occasion]; outputs [..., probe].

    ``line`` overrides line D (used only to try other fractions).
    """
    n_probe, q, _, k = mean.shape[-4:]
    alpha = ALPHA_FAMILY / n_probe
    d = differences(mean)
    line = (line_d(mean, sd) if line is None else np.asarray(line))[..., None]
    bias, half = t_interval(d.mean(axis=-1), alpha)
    change, change_half = t_interval(d[..., 1] - d[..., 0], alpha)
    by_run = d.mean(axis=-2)
    v_run = np.mean(sd ** 2, axis=(-1, -3))
    ratio = v_run[..., 1] / v_run[..., 0]
    df = q * k * (J - 1)
    f_line = f_dist.ppf(1.0 - alpha, df, df)
    moved = (np.abs(change) > change_half) & (np.abs(change) > 2.0 * line)
    noisier = (ratio > f_line) & (ratio > NOISE_VARIANCE_RATIO)
    same_sign = by_run[..., 0] * by_run[..., 1] > 0
    biased = (np.abs(bias) > half) & (np.abs(bias) > line) & same_sign
    stop = moved | noisier
    verdict = np.where(stop, "stop", np.where(biased, "correct", "use"))
    return {"verdict": verdict, "bias": bias, "half": half, "change": change, "change_half": change_half,
            "by_run": by_run, "noise_ratio": ratio, "noise_ratio_f_line": float(f_line), "line": line[..., 0],
            "moved": moved, "noisier": noisier, "same_sign": same_sign,
            "shown_small": np.abs(bias) + half < line}


def sign_rule(d: np.ndarray) -> np.ndarray:
    """Simple method: correct a probe whose wafer differences all have one sign. d = [..., wafer, run]."""
    flat = d.reshape(*d.shape[:-2], -1)
    return np.where(np.all(flat > 0, axis=-1) | np.all(flat < 0, axis=-1), "correct", "use")


def carry_forward(d: np.ndarray) -> list[dict]:
    """Correction estimated on run 1, applied to run 2. d = [probe, wafer, run]."""
    out = []
    for i, name in enumerate(PROBES):
        c = float(d[i, :, 0].mean())
        before, after = d[i, :, 1], d[i, :, 1] - c
        out.append({"probe": name, "run1_bias": c, "run2_bias_uncorrected": float(before.mean()),
                    "run2_bias_after_run1_correction": float(after.mean()),
                    "rms_uncorrected": float(np.sqrt(np.mean(before ** 2))),
                    "rms_after_run1_correction": float(np.sqrt(np.mean(after ** 2)))})
    return out


# --------------------------------------------------------------- simulation with a known answer

def probe_only_run_variance(mean: np.ndarray, sd: np.ndarray) -> float:
    """Run component left after the month-to-month change common to all probes is removed.

    Every wafer read higher in run 2 on average over the probes. That common part cancels in the
    probe differences, so it must not count as an error of a single probe.
    """
    r, k = mean.shape[0], mean.shape[-1]
    d = differences(mean)
    v3 = np.mean((d[..., 1] - d[..., 0]) ** 2) / 2.0 * r / (r - 1)
    v2 = np.mean(mean.var(axis=-1, ddof=1))
    return float(max(0.0, v3 - v2 / k))


def simulate(rng: np.random.Generator, n: int, v: dict, shared: bool, bias: float = 0.0, shift: float = 0.0,
             noise: float = 1.0) -> tuple:
    """n studies of 5 probes x 5 wafers x 2 runs x 6 occasions with known truth.

    Probe 0 reads ``bias`` high, moves by ``shift`` from run 1 to run 2, and its reading variance is
    multiplied by ``noise`` in run 2; the rest are good.
    shared=True: day and run errors of a probe hit all wafers alike.
    """
    p, q, l, k = len(PROBES), len(WAFERS), len(RUNS), 6
    qe = 1 if shared else q
    rep = np.full((p, 1, l, 1), v["repeat"])
    rep[0, 0, 1, 0] *= noise
    mean = (np.sqrt(v["run"]) * rng.standard_normal((n, p, qe, l, 1))
            + np.sqrt(v["day"]) * rng.standard_normal((n, p, qe, l, k))
            + np.sqrt(rep / J) * rng.standard_normal((n, p, q, l, k)))
    sd = np.sqrt(rep * rng.chisquare(J - 1, (n, p, q, l, k)) / (J - 1))
    mean[:, 0] += bias
    mean[:, 0, :, 0] -= shift / 2.0
    mean[:, 0, :, 1] += shift / 2.0
    return mean, sd


def _rates(verdict: np.ndarray) -> dict:
    return {name: float(np.mean(verdict == name)) for name in ("use", "correct", "stop")}


def operating_characteristics(v: dict, probe_only_run: float, line: float, n: int = N_SIM, seed: int = SIM_SEED) -> list[dict]:
    """How often each rule gives each verdict on probes whose true state is known."""
    cases = [("good probe", 0.0, 0.0, 1.0)] + [("constant bias", m, 0.0, 1.0) for m in (2.0, 3.0, 4.0)] \
        + [("bias moves between runs", 0.0, m, 1.0) for m in (4.0, 6.0)] \
        + [("reading variance grows", 0.0, 0.0, m) for m in (2.0, 3.0)]
    models = [("independent per wafer", False, v), ("shared by all wafers", True, v),
              ("shared by all wafers, common run shift removed", True, {**v, "run": probe_only_run})]
    out = []
    for k, (label, shared, var) in enumerate(models):
        for i, (name, b, s, z) in enumerate(cases):
            rng = np.random.default_rng([seed, k, i])
            mean, sd = simulate(rng, n, var, shared, b * line, s * line, z)
            got = judge(mean, sd)["verdict"]
            sgn = sign_rule(differences(mean))
            pick = slice(None) if name == "good probe" else 0
            out.append({"errors": label, "case": name, "bias_in_D": b, "shift_in_D": s, "variance_factor": z,
                        "rule": _rates(got[:, pick]), "sign_rule": _rates(sgn[:, pick])})
    return out


# --------------------------------------------------------------- simulated lots for the disposition form

LOT_SEED = 20261225
LOT_SPEC = (95.0, 105.0)       # assumed specification of the simulated product, ohm.cm
N_LOTS = 12


def simulated_lots(n: int = N_LOTS, seed: int = LOT_SEED) -> list[dict]:
    """SIMULATED lots for the form: probes in turn, a recorded value drawn at random.

    With probability 1/2 a value lies within 0.15 ohm.cm of a limit (otherwise almost no lot would need
    a decision), else it is uniform on the specification less 0.5 at each end.
    """
    rng = np.random.default_rng(seed)
    edge = rng.random(n) < 0.5
    side = rng.integers(0, 2, n)
    near = np.array(LOT_SPEC)[side] + rng.uniform(-0.15, 0.15, n)
    wide = rng.uniform(LOT_SPEC[0] + 0.5, LOT_SPEC[1] - 0.5, n)
    return [{"lot": f"SIM-{i + 1:02d}", "probe": PROBES[i % len(PROBES)],
             "recorded": round(float(near[i] if edge[i] else wide[i]), 3)} for i in range(n)]


def disposition(recorded: float, verdict: str, bias: float, worst: float, u: float) -> dict:
    """What to do with a lot measured on a probe.

    use: result stands. correct: subtract the bias; re-measure if the corrected value is within 2u of a limit.
    stop: hold; re-measure if the recorded value is within worst + 2u of a limit, otherwise release needs quality sign-off.
    ``worst`` = largest bias seen in either run; ``u`` = SD of one recorded value on that probe,
    including the SD of the correction where one is made.
    """
    def distance(x: float) -> float:
        return min(abs(x - LOT_SPEC[0]), abs(x - LOT_SPEC[1]))

    if verdict == "use":
        return {"value": recorded, "margin": 0.0, "action": "result stands"}
    if verdict == "correct":
        value, margin = recorded - bias, 2.0 * u
        return {"value": value, "margin": margin,
                "action": "re-measure" if distance(value) <= margin else "record corrected value"}
    margin = worst + 2.0 * u
    return {"value": None, "margin": margin,
            "action": "hold, re-measure" if distance(recorded) <= margin else "hold, quality decides on record"}


# --------------------------------------------------------------- everything

def run(n_sim: int = N_SIM) -> dict:
    data = load()
    mean, sd = data["mean"], data["sd"]
    d = differences(mean)
    j = judge(mean, sd)
    simple, simple1 = sign_rule(d), sign_rule(d[..., :1])
    probes = []
    for i, name in enumerate(PROBES):
        lv = levels(mean[i], sd[i])
        c = components(lv)
        ss = sums_of_squares(mean[i], sd[i])
        sd1 = sd_interval(lv["v1"], lv["df1"])
        probes.append({
            "probe": name,
            "s1": np.sqrt(lv["v1"]), "s1_ci95": sd1, "s1_df": lv["df1"],
            "s1_by_run": [float(np.sqrt(np.mean(sd[i, :, r] ** 2))) for r in range(2)],
            "s2": np.sqrt(lv["v2"]), "s2_df": lv["df2"], "s3": np.sqrt(lv["v3"]), "s3_df": lv["df3"],
            "component_var_estimated": c["raw"], "component_var_used": c["used"],
            "component_sd_used": {k: np.sqrt(x) for k, x in c["used"].items()},
            "total_var_direct": c["total_direct"], "total_var_used": sum(c["used"].values()),
            "share_one_reading": shares(c["used"]), "share_average_of_6": shares(c["used"], J),
            "sd_correction": float(d[i].std(ddof=1) / np.sqrt(d[i].size)),
            "sd_recorded_value": np.sqrt(c["used"]["repeat"] / J + c["used"]["day"] + c["used"]["run"]),
            "sums_of_squares": ss,
            "bias": j["bias"][i], "bias_ci": [j["bias"][i] - j["half"][i], j["bias"][i] + j["half"][i]],
            "bias_by_run": j["by_run"][i], "change": j["change"][i],
            "change_ci": [j["change"][i] - j["change_half"][i], j["change"][i] + j["change_half"][i]],
            "noise_variance_ratio": j["noise_ratio"][i],
            "stop_because_bias_moved": j["moved"][i], "stop_because_noise_grew": j["noisier"][i],
            "bias_shown_small": j["shown_small"][i],
            "verdict": str(j["verdict"][i]), "sign_rule": str(simple[i]), "sign_rule_run1_only": str(simple1[i]),
        })
    ref = PROBES.index(2362)
    r2362 = probes[ref]
    mine = {"s1, run 1": r2362["s1_by_run"][0], "s1, run 2": r2362["s1_by_run"][1], "s1, pooled": r2362["s1"],
            "s2, pooled": r2362["s2"], "s3, pooled": r2362["s3"], "bias, run 1": r2362["bias_by_run"][0],
            "bias, run 2": r2362["bias_by_run"][1], "bias, both runs": r2362["bias"],
            "SD of a corrected value": np.hypot(r2362["sd_recorded_value"], r2362["sd_correction"])}
    check = [{"quantity": q, "page": page, "published": pub, "here": float(mine[q]),
              "match": bool(abs(round(float(mine[q]), 4) - pub) < 1.5e-4)} for q, page, pub in HANDBOOK]
    table = {"level2_sd": mean[ref].std(axis=2, ddof=1), "run_average": mean[ref].mean(axis=2),
             "level3_sd": mean[ref].mean(axis=2).std(axis=1, ddof=1)}
    others = [i for i, p in enumerate(PROBES) if j["verdict"][i] != "stop"]
    j4 = judge(mean[others], sd[others])
    fleet = [levels(mean[i], sd[i]) for i in range(len(PROBES))]
    pooled = {k: (float(np.mean([x[k] for x in fleet])) if k.startswith("v") else fleet[0][k]) for k in fleet[0]}
    pooled_used = components(pooled)["used"]
    line = float(j["line"])
    common = mean.mean(axis=(0, 3))
    lots = simulated_lots()
    for lot in lots:
        p = probes[PROBES.index(lot["probe"])]
        lot["verdict"] = p["verdict"]
        u = float(np.hypot(p["sd_recorded_value"], p["sd_correction"] if p["verdict"] == "correct" else 0.0))
        lot.update(disposition(lot["recorded"], p["verdict"], float(p["bias"]),
                               float(np.max(np.abs(p["bias_by_run"]))), u))
        lot["in_spec"] = bool(LOT_SPEC[0] <= (lot["recorded"] if lot["value"] is None else lot["value"]) <= LOT_SPEC[1])
    return {
        "data": {"source": "NIST/SEMATECH e-Handbook, MPC61.DAT", "csv_sha256": SHA256, "n_rows": data["n_rows"],
                 "row_is": "average and SD of 6 readings; the readings themselves are not published",
                 "n_cells": data["n_cells"], "cells_with_repeated_date": data["cells_with_repeated_date"],
                 "cells_with_two_operators": data["cells_with_two_operators"], "unit": "ohm.cm"},
        "rule": {"alpha_family": ALPHA_FAMILY, "interval_level_per_probe": 1.0 - ALPHA_FAMILY / len(PROBES),
                 "line_fraction": LINE_FRACTION, "line_D": line, "noise_variance_ratio_line": NOISE_VARIANCE_RATIO,
                 "noise_ratio_f_line": j["noise_ratio_f_line"], "pooled_component_var": pooled_used,
                 "extra_sd_from_bias_D": float(np.sqrt(1.0 + LINE_FRACTION ** 2) - 1.0)},
        "probes": probes,
        "handbook_check": check,
        "handbook_probe_2362": table,
        "differences_by_wafer_and_run": d,
        "wafer_average_change_run2_minus_run1": common[:, 1] - common[:, 0],
        "carry_forward": carry_forward(d),
        "simulation": {"n": n_sim, "seed": SIM_SEED, "probe_only_run_var": probe_only_run_variance(mean, sd),
                       "cases": operating_characteristics(pooled_used, probe_only_run_variance(mean, sd), line, n_sim)},
        "sensitivity": {
            "line_fraction": [{"fraction": fr, "verdicts": [str(x) for x in
                               judge(mean, sd, line / LINE_FRACTION * fr)["verdict"]]} for fr in LINE_FRACTIONS_TRIED],
            "without_stopped_probes": [{"probe": PROBES[i], "bias": j4["bias"][n], "verdict": str(j4["verdict"][n])}
                                       for n, i in enumerate(others)]},
        "simulated_lots": {"note": "SIMULATED lots, not production data", "seed": LOT_SEED,
                           "spec_assumed": LOT_SPEC, "lots": lots},
    }
