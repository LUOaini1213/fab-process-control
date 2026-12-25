# Out-of-tolerance disposition: four-point resistivity probes

*Worked example. The probe findings are real (NIST study data, `results/gauge_results.json`). The lots are
**simulated lots**, the specification is assumed and the roles are generic. Nobody has signed this form.*

**1. Finding.** Values in ohm.cm; bias is against the average of five probes, not a certified value; 99% interval in brackets.

<!-- BEGIN:gauge_form -->
| Probe | What the check found | Verdict |
|---|---|---|
| 2062 | standard deviation (SD) of one reading rose from 0.105 to 0.188 (limit 0.149); bias went from -0.018 to +0.031 | stop: a fixed correction cannot repair it |
| 2362 | bias -0.039 [-0.048, -0.030], low in both runs | correct: add 0.039 to every value |

**Affected lots (SIMULATED LOTS, assumed specification 95.0 to 105.0 ohm.cm).** 12 simulated lots were measured between the two checks; 4 used a probe that failed and are listed. The results of the other 8 stand as recorded, including 1 outside the specification, which goes the normal non-conforming route.

| Lot | Probe | Recorded | Corrected | Re-measure if within | Action |
|---|---|---|---|---|---|
| SIM-04 | 2062 | 100.345 | none | 0.218 of a limit | **hold, quality decides on record** |
| SIM-05 | 2362 | 94.951 | 94.990 | 0.078 of a limit | **re-measure** |
| SIM-09 | 2062 | 105.148 | none | 0.218 of a limit | **hold, re-measure** |
| SIM-10 | 2362 | 102.548 | 102.587 | 0.078 of a limit | **record corrected value** |

Re-measure distance: 2 x SD of a recorded value; for a stopped probe plus the largest bias seen. For probe 2362 the SD includes the uncertainty of the correction (0.0051). Line D (smallest bias worth acting on) = 0.020.
<!-- END:gauge_form -->

**2. Do now (metrology engineer).** Tag the stopped probe "do not use" and lock it in the recipe. Enter the correction
with today's date. List every lot measured since the last check that passed, or since first use if none passed.

**3. Release.** The person who measured a lot does not release it.

| Case | Released by |
|---|---|
| Corrected value, clear of the limits | metrology engineer |
| Re-measured on a "use" probe, inside the limits | process engineer |
| Stopped probe, clear of the limits, not re-measured | quality engineer, reason written down |
| Re-measured outside the limits | nobody: normal non-conforming lot route |

**4. Close when all are true.**

- [ ] Every affected lot has an action, a result and a name; old and corrected values are both kept.
- [ ] Stopped probe: cause found and fixed, or probe retired.
- [ ] Stopped probe, if kept: 5 check wafers, 6 occasions, 6 readings, two sessions; SD of one reading under the limit in section 1 both times.
- [ ] Corrected probe: one new session shows a remaining bias smaller than line D.

Opened / released / closed by, with dates: ______________________________________________
