"""Gauge study: published tables, identities on rebuilt readings, verdict rule, lot actions."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from fabpc import gauge, report

ROOT = Path(__file__).resolve().parents[1]
DATA = gauge.load()
MEAN, SD = DATA["mean"], DATA["sd"]
P = gauge.PROBES.index
RESULT = json.loads((ROOT / "results" / "gauge_results.json").read_text(encoding="utf-8"))

# handbook 2.6.1.2, "Differences from the mean for each wafer": (wafer, probe): (run 1, run 2)
DIFFS = """138 1 .0248 -.0119|138 281 .0108 .0323|138 283 .0193 -.0258|138 2062 -.0175 .0561|138 2362 -.0372 -.0507
139 1 -.0036 -.0007|139 281 .0394 .0050|139 283 .0057 .0239|139 2062 -.0323 .0373|139 2362 -.0094 -.0657
140 1 .0400 .0109|140 281 .0187 .0106|140 283 -.0201 .0003|140 2062 -.0126 .0182|140 2362 -.0261 -.0398
141 1 .0394 .0324|141 281 -.0107 -.0037|141 283 .0246 -.0191|141 2062 -.0280 .0436|141 2362 -.0252 -.0534
142 1 .0062 .0093|142 281 .0376 .0174|142 283 -.0044 .0192|142 2062 -.0011 .0008|142 2362 -.0383 -.0469"""


def close4(x, published):
    """Equal at 4 decimals, allowing one unit in the last digit."""
    np.testing.assert_allclose(np.round(x, 4), published, atol=1.01e-4)


def rebuild(mean, sd, seed=0):
    """Artificial sextets that have exactly the published averages and SDs (test only)."""
    z = np.random.default_rng(seed).standard_normal(mean.shape + (gauge.J,))
    z -= z.mean(axis=-1, keepdims=True)
    z /= z.std(axis=-1, ddof=1, keepdims=True)
    return mean[..., None] + sd[..., None] * z


# ---- data

def test_data_is_the_balanced_300_row_design():
    assert DATA["n_rows"] == 300 and DATA["n_cells"] == 50 and MEAN.shape == (5, 5, 2, 6)
    # first and last row of the source table
    assert MEAN[0, 0, 0, 0] == 95.1772 and SD[0, 0, 0, 0] == 0.1191
    assert MEAN[4, 4, 1, 5] == 94.2330 and SD[4, 4, 1, 5] == 0.0556
    assert DATA["cells_with_repeated_date"] == 32 and DATA["cells_with_two_operators"] == 39


def test_changed_data_file_is_refused(tmp_path):
    bad = tmp_path / "x.csv"
    bad.write_bytes(gauge.DATA.read_bytes().replace(b"95.1772", b"95.1773"))
    with pytest.raises(ValueError, match="SHA-256"):
        gauge.load(bad)


def test_converter_keeps_the_numbers_and_the_row_count():
    spec = importlib.util.spec_from_file_location("fetch_nist", ROOT / "scripts" / "fetch_nist_gauge.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    row = "1  138.   2362.      3.     15.      1.   23.08   95.1162    0.0480\r\n"
    out = mod.convert(("text\r\n" + row * 300).encode())
    assert out.splitlines()[1] == b"1,138,2362,3,15,1,23.08,95.1162,0.0480"
    with pytest.raises(SystemExit):
        mod.convert((row * 299).encode())


# ---- published values

def test_repeatability_matches_the_handbook_where_it_agrees_with_its_own_table():
    lv = gauge.levels(MEAN[P(2362)], SD[P(2362)])
    close4(np.sqrt(lv["v1"]), 0.0729)               # page 2.6.3.2
    assert (lv["df1"], lv["df2"], lv["df3"]) == (300, 50, 5)
    w140 = gauge.levels(MEAN[P(2362)][2:3], SD[P(2362)][2:3])
    assert np.sqrt(w140["v1"]) == pytest.approx(0.07871, abs=1.1e-5)   # page 2.4.4.1
    assert 60 * w140["v1"] == pytest.approx(0.37176, abs=1.1e-5)
    assert np.sqrt(w140["v2"]) == pytest.approx(0.02742, abs=1.1e-5)   # page 2.4.4.2


def test_the_printed_0_0710_is_reported_as_a_mismatch_not_hidden():
    bad = [(c["quantity"], c["published"]) for c in RESULT["handbook_check"] if not c["match"]]
    assert bad == [("s1, run 1", 0.0658), ("s1, run 2", 0.0758), ("s1, pooled", 0.0710)]
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "| s1, pooled | 2.6.1.2 | 0.0710 | 0.0729 | **no** |" in text


def test_level2_and_level3_tables():
    t = RESULT["handbook_probe_2362"]
    close4(t["level2_sd"], [[.0359, .0453], [.0472, .0215], [.0273, .0276], [.0232, .0537], [.0274, .0370]])
    close4(t["run_average"], [[95.0928, 95.1243], [99.3060, 99.3098], [96.0357, 96.0765], [101.0602, 101.0790], [94.2148, 94.2438]])
    close4(t["level3_sd"], [.0223, .0027, .0289, .0133, .0205])
    lv = gauge.levels(MEAN[P(2362)], SD[P(2362)])
    close4(np.sqrt([lv["v2"], lv["v3"]]), [.0362, .0197])
    close4(np.sqrt(gauge.components(lv)["used"]["run"]), .0130)          # page 2.6.3.2


def test_all_fifty_published_probe_differences():
    d = gauge.differences(MEAN)
    n = 0
    for cell in DIFFS.replace("\n", "|").split("|"):
        w, p, r1, r2 = cell.split()
        close4(d[P(int(p)), gauge.WAFERS.index(int(w))], [float(r1), float(r2)])
        n += 2
    assert n == 50


# ---- identities

@pytest.mark.parametrize("i", range(5))
def test_three_components_add_up_to_the_total_variance(i):
    lv = gauge.levels(MEAN[i], SD[i])
    c = gauge.components(lv)
    assert sum(c["raw"].values()) == pytest.approx(c["total_direct"], rel=1e-12)
    # the same three components from single readings, by a route that never uses levels()
    y = rebuild(MEAN[i], SD[i])
    q, l, k, j = y.shape
    msw = np.mean(y.var(axis=3, ddof=1))
    msd = j * np.mean(y.mean(axis=3).var(axis=2, ddof=1))
    msr = j * k * np.mean(y.mean(axis=(2, 3)).var(axis=1, ddof=1))
    assert c["raw"]["repeat"] == pytest.approx(msw, rel=1e-9)
    assert c["raw"]["day"] == pytest.approx((msd - msw) / j, abs=1e-12)
    assert c["raw"]["run"] == pytest.approx((msr - msd) / (j * k), abs=1e-12)


@pytest.mark.parametrize("i", range(5))
def test_sums_of_squares_add_up_on_rebuilt_readings(i):
    y = rebuild(MEAN[i], SD[i], seed=i)
    total = np.sum((y - y.mean(axis=(1, 2, 3), keepdims=True)) ** 2)
    assert sum(gauge.sums_of_squares(MEAN[i], SD[i]).values()) == pytest.approx(total, rel=1e-9)


def test_components_recover_planted_values():
    v = {"repeat": 0.01, "day": 0.002, "run": 0.003}
    m, s = gauge.simulate(np.random.default_rng(1), 3000, v, shared=False)
    got = [gauge.components(gauge.levels(m[a, 1], s[a, 1]))["raw"] for a in range(3000)]
    for name, true in v.items():
        assert np.mean([g[name] for g in got]) == pytest.approx(true, rel=0.05)


def test_negative_component_counts_as_zero_and_shares_sum_to_one():
    c = gauge.components(gauge.levels(MEAN[P(281)], SD[P(281)]))
    assert c["raw"]["day"] < 0 and c["used"]["day"] == 0.0
    one, six = gauge.shares(c["used"]), gauge.shares(c["used"], 6)
    assert sum(one.values()) == pytest.approx(1.0) and sum(six.values()) == pytest.approx(1.0)
    assert six["repeat"] / six["run"] == pytest.approx(one["repeat"] / one["run"] / 6)


# ---- interval and verdict rule

def test_t_interval_by_hand():
    m, h = gauge.t_interval(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.01)
    assert m == 3.0 and h == pytest.approx(4.604095 * np.sqrt(2.5) / np.sqrt(5), rel=1e-6)   # t(0.995, 4)


def made_up(offsets=(0, 0, 0, 0, 0), shift=(0, 0, 0, 0, 0), noise=(1, 1, 1, 1, 1), scatter=0.004):
    """Study with fixed small scatter: offsets per probe, change per probe, run-2 SD factor per probe."""
    r = np.random.default_rng(5)
    m = 100.0 + scatter * r.standard_normal((5, 5, 2, 6))
    m += np.array(offsets)[:, None, None, None]
    m[:, :, 1] += np.array(shift)[:, None, None]
    s = np.full((5, 5, 2, 6), 0.1)
    s[:, :, 1] *= np.array(noise)[:, None, None]
    return m, s


def test_rule_on_made_up_probes():
    assert list(gauge.judge(*made_up())["verdict"]) == ["use"] * 5
    assert list(gauge.judge(*made_up(offsets=(0, .1, 0, 0, -.1)))["verdict"]) == ["use", "correct", "use", "use", "correct"]
    # a small but significant bias is not worth correcting
    small = gauge.judge(*made_up(offsets=(0, 0, 0, 0, .012), scatter=0.001))
    assert small["verdict"][4] == "use" and abs(small["bias"][4]) > small["half"][4] and small["shown_small"][4]
    # moved by far more than 2D: stop, even though the mean bias is large too
    moved = gauge.judge(*made_up(offsets=(0, 0, .2, 0, 0), shift=(0, 0, .3, 0, 0)))
    assert moved["verdict"][2] == "stop" and moved["moved"][2] and not moved["noisier"][2]
    # variance x 1.96 is under the line of 2, x 2.25 is over it
    assert gauge.judge(*made_up(noise=(1, 1, 1, 1.4, 1)))["verdict"][3] == "use"
    assert gauge.judge(*made_up(noise=(1, 1, 1, 1.5, 1)))["verdict"][3] == "stop"
    # getting quieter is not a reason to stop
    assert gauge.judge(*made_up(noise=(1, 1, 1, .5, 1)))["verdict"][3] == "use"


def test_change_between_d_and_2d_does_not_stop_a_probe():
    m, s = made_up(shift=(0, 0, 0, 0, .035), scatter=0.001)
    j = gauge.judge(m, s)
    assert j["line"] < abs(j["change"][4]) < 2 * j["line"] and abs(j["change"][4]) > j["change_half"][4]
    assert j["verdict"][4] != "stop"


def test_opposite_signs_in_the_two_runs_are_not_corrected():
    # steady mean bias, but run 1 reads high and run 2 low, with changes too scattered to be significant
    m, s = made_up(offsets=(0, 0, 0, 0, -.05), scatter=0.001)
    change = -0.14 + np.array([.11, -.11, .11, -.11, 0.0])
    m[4, :, 0] -= change[:, None] / 2
    m[4, :, 1] += change[:, None] / 2
    j = gauge.judge(m, s)
    assert j["by_run"][4, 0] > 0 > j["by_run"][4, 1] and abs(j["bias"][4]) > max(j["half"][4], j["line"])
    assert not j["moved"][4] and j["verdict"][4] == "use"


def test_line_d_by_hand():
    # no day or run scatter at all: line = one third of s1 / sqrt(6)
    m, s = np.full((5, 5, 2, 6), 100.0), np.full((5, 5, 2, 6), 0.12)
    assert gauge.line_d(m, s) == pytest.approx(0.12 / np.sqrt(6) / 3)
    assert gauge.line_d(MEAN, SD) == pytest.approx(0.02013435, abs=1e-8)     # recomputed outside this package
    fleet = RESULT["rule"]["pooled_component_var"]
    assert RESULT["rule"]["line_D"] == pytest.approx(np.sqrt(fleet["repeat"] / 6 + fleet["day"] + fleet["run"]) / 3)


def test_every_probe_has_bias_interval_and_verdict():
    got = {p["probe"]: p for p in RESULT["probes"]}
    assert {k: v["verdict"] for k, v in got.items()} == {1: "use", 281: "use", 283: "use", 2062: "stop", 2362: "correct"}
    for p in got.values():
        assert p["bias_ci"][0] < p["bias"] < p["bias_ci"][1]
    assert got[2362]["sd_correction"] == pytest.approx(0.0162 / np.sqrt(10), abs=2e-5)     # page 2.6.3.2
    assert got[2062]["stop_because_noise_grew"] and not got[2062]["stop_because_bias_moved"]


def test_intervals_make_room_for_five_probes():
    d = gauge.differences(MEAN)[P(2362)].mean(axis=1)
    half = 4.604095 * d.std(ddof=1) / np.sqrt(5)          # t(1 - 0.05/5/2, 4), not t(0.975, 4)
    assert gauge.judge(MEAN, SD)["half"][P(2362)] == pytest.approx(half, rel=1e-6)


def test_sign_rule_needs_all_differences_on_one_side():
    d = np.ones((2, 5, 2))
    d[1, 3, 1] = -0.001
    assert list(gauge.sign_rule(d)) == ["correct", "use"] and list(gauge.sign_rule(-d)) == ["correct", "use"]


def test_carry_forward_uses_run_1_to_correct_run_2():
    d = np.zeros((5, 5, 2))
    d[4, :, 0], d[4, :, 1] = 0.02, 0.05
    r = gauge.carry_forward(d)[4]
    assert r["rms_uncorrected"] == pytest.approx(0.05) and r["rms_after_run1_correction"] == pytest.approx(0.03)


def test_common_run_shift_does_not_count_against_a_probe():
    m, s = made_up(scatter=0.0)
    assert gauge.probe_only_run_variance(m + np.array([0.0, 0.5])[None, None, :, None], s) == pytest.approx(0.0, abs=1e-12)
    v = {"repeat": 1e-6, "day": 0.0, "run": 0.04}
    m, s = gauge.simulate(np.random.default_rng(2), 400, v, shared=True)
    assert np.mean([gauge.probe_only_run_variance(a, b) for a, b in zip(m, s)]) == pytest.approx(0.04, rel=0.1)


def test_simulation_acts_on_few_good_probes_when_errors_are_independent():
    cases = RESULT["simulation"]["cases"]
    good = next(c for c in cases if c["case"] == "good probe" and c["errors"] == "independent per wafer")
    assert good["rule"]["correct"] + good["rule"]["stop"] <= 0.05      # criterion fixed in docs/gauge_design.md
    for c in cases:
        assert sum(c["rule"].values()) == pytest.approx(1.0)


def test_simulated_fault_is_put_on_probe_0_with_the_stated_size():
    v = {"repeat": 0.01, "day": 0.0, "run": 0.0}
    m, s = gauge.simulate(np.random.default_rng(3), 2000, v, False, bias=0.5, shift=0.2, noise=3.0)
    per = m.mean(axis=(0, 2, 4))
    np.testing.assert_allclose(per[0], [0.4, 0.6], atol=0.003)
    np.testing.assert_allclose(per[1:], 0.0, atol=0.003)
    assert np.mean(s[:, 0, :, 1] ** 2) / np.mean(s[:, 0, :, 0] ** 2) == pytest.approx(3.0, rel=0.03)


# ---- lots and the form

def test_disposition_paths():
    f = gauge.disposition
    assert f(95.001, "use", 0, 0, .04)["action"] == "result stands"
    a = f(95.10, "correct", -.04, .05, .04)
    assert a["value"] == pytest.approx(95.14) and a["action"] == "record corrected value"
    assert f(95.02, "correct", -.04, .05, .04)["action"] == "re-measure"            # 95.06 is within 0.08 of 95
    assert f(105.10, "stop", 0, .03, .09)["action"] == "hold, re-measure"           # within 0.03 + 0.18
    assert f(104.80, "stop", 0, .03, .09)["action"] == "hold, re-measure"
    assert f(104.75, "stop", 0, .03, .09)["action"] == "hold, quality decides on record"


def test_lots_are_labelled_simulated_and_match_the_form():
    lots = RESULT["simulated_lots"]["lots"]
    assert len(lots) == 12 and all(x["lot"].startswith("SIM-") for x in lots)
    form = (ROOT / "docs" / "gauge_oot_form.md").read_text(encoding="utf-8")
    assert "correct: add 0.039 to every value" in report.block_gauge_form(RESULT)   # probe 2362 reads low
    assert "SIMULATED LOTS" in form and "Nobody has signed" in form
    for x in lots:
        assert (f"| {x['lot']} |" in form) == (x["verdict"] != "use")


def test_readme_never_claims_single_readings():
    for p in (ROOT / "README.md", *sorted((ROOT / "docs").glob("gauge*.md"))):
        t = p.read_text(encoding="utf-8")
        assert "1,800" not in t and "1800" not in t, p.name


def test_sentences_written_by_hand_in_the_readme_hold():
    """The bullets under the gauge tables are prose; these are the facts they rest on."""
    cf = {c["probe"]: c["rms_after_run1_correction"] / c["rms_uncorrected"] for c in RESULT["carry_forward"]}
    assert 0.45 < cf[2362] < 0.55 and cf[2062] > 1.2
    left = {c["probe"]: c["run2_bias_after_run1_correction"] for c in RESULT["carry_forward"]}
    assert round(left[2362], 3) == -0.024 and RESULT["rule"]["line_D"] < abs(left[2362]) < 1.25 * RESULT["rule"]["line_D"]
    pr = {p["probe"]: p for p in RESULT["probes"]}
    assert [k for k, p in pr.items() if p["sign_rule"] != p["verdict"]] == [2062]
    assert pr[2062]["sign_rule_run1_only"] == "correct" and pr[2062]["sign_rule"] == "use"
    assert pr[2062]["bias_by_run"][0] < 0 < pr[2062]["bias_by_run"][1]
    assert max(pr[k]["noise_variance_ratio"] for k in (1, 281, 283, 2362)) < 1.4
    assert all(p["share_one_reading"]["repeat"] > 0.8 > p["share_average_of_6"]["repeat"] for p in pr.values())
    one = [round(100 * p["share_one_reading"]["repeat"]) for p in pr.values()]
    assert (min(one), max(one)) == (82, 94)
    rest = {x["probe"]: x for x in RESULT["sensitivity"]["without_stopped_probes"]}
    assert round(rest[2362]["bias"], 3) == -0.038 and all(rest[k]["verdict"] == pr[k]["verdict"] for k in rest) and len(rest) == 4
    for x in RESULT["simulation"]["cases"]:
        if x["case"] == "good probe":
            assert x["sign_rule"]["use"] > x["rule"]["use"]
        if x["bias_in_D"] == 4.0 and x["errors"].startswith("shared"):
            assert x["sign_rule"]["correct"] > x["rule"]["correct"]
    c = {(c["errors"], c["case"], c["bias_in_D"]): c["rule"] for c in RESULT["simulation"]["cases"]}
    assert c[("shared by all wafers, common run shift removed", "good probe", 0.0)]["use"] < 0.80
    assert c[("independent per wafer", "constant bias", 2.0)]["correct"] < 0.5


def test_report_block_lists_every_probe_once_per_table():
    text = report.block_gauge(RESULT)
    for p in gauge.PROBES:
        assert text.count(f"\n| {p} |") == 3
