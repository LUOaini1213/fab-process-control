# Out-of-tolerance disposition: four-point resistivity probes

*Worked example. The probe findings are real (NIST study data, `results/gauge_results.json`). The lots are
**simulated lots**, the specification is assumed and the roles are generic. Nobody has signed this form.*

**1. Finding.** Values in ohm.cm; bias is against the average of five probes, not a certified value.

<!-- BEGIN:gauge_form -->
| Probe | What the check found | Verdict |
|---|---|---|
| 2062 | SD of one reading rose from 0.105 to 0.188 (limit 0.149); bias went from -0.018 to +0.031 | stop: a fixed correction cannot repair it |
| 2362 | bias -0.039 [-0.048, -0.030], low in both runs | correct: add 0.039 to every value |

**Affected lots (SIMULATED LOTS, assumed specification 95.0 to 105.0 ohm.cm).** 12 simulated lots were measured between the two checks; 4 used a probe that failed, 8 did not and stand.

| Lot | Probe | Recorded | Corrected | Distance rule | Action |
|---|---|---|---|---|---|
| SIM-04 | 2062 | 100.345 | not possible | re-measure if within 0.218 of a limit | **hold, quality decides on record** |
| SIM-05 | 2362 | 94.951 | 94.990 | re-measure if within 0.078 of a limit | **re-measure** |
| SIM-09 | 2062 | 105.148 | not possible | re-measure if within 0.218 of a limit | **hold, re-measure** |
| SIM-10 | 2362 | 102.548 | 102.587 | re-measure if within 0.078 of a limit | **record corrected value** |

Distance rule: 2 x SD of a recorded value; for a stopped probe plus the largest bias seen. For probe 2362 the SD includes the uncertainty of the correction (0.0051). Line D = 0.020.
<!-- END:gauge_form -->

**2. Do now.** Metrology engineer: tag the stopped probe "do not use" and lock it in the recipe. Enter the
correction for the other probe with today's date. List every lot measured since the last check that
passed; if no check passed, go back to the probe's first use.

**3. Release.** A lot leaves hold only with the signature shown here; the person who measured it does not release it.

| Case | Released by |
|---|---|
| Corrected value recorded, clear of the limits | metrology engineer |
| Re-measured on a probe with verdict "use", inside the limits | process engineer |
| Stopped probe, recorded value clear of the limits, not re-measured | quality engineer, reason written down |
| Re-measured outside the limits | nobody: normal non-conforming lot route |

**4. Close this form when all are true.**

- [ ] Every affected lot has an action, a result and a name.
- [ ] Corrected values replaced the old ones in the record, and both are kept.
- [ ] Stopped probe: cause found (tip wear, force, contact) and fixed, or probe retired.
- [ ] Stopped probe, if kept: same 5 check wafers, 6 occasions, 6 readings, in two sessions; the SD of one reading is
      under the limit in section 1 both times and the rule in `docs/gauge_design.md` no longer says stop.
- [ ] Corrected probe: one new session shows a remaining bias smaller than line D.
- [ ] Next check date set.

Opened by / date: ____________  Released by / date: ____________  Closed by / date: ____________
