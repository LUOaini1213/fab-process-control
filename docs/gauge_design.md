# Gauge study: design (written before the probe verdicts were computed)

Date: 2026-12-24. Data source: NIST/SEMATECH e-Handbook, section 2.6.1 (docs/sources.md, G1-G6).

## Who it is for and what it answers

For a metrology or process engineer who has several nominally identical
four-point probes and has to answer three questions:

1. How much of the scatter in a resistivity value comes from repeating the
   reading, from the day, and from the month?
2. Do the probes agree with each other, and does the disagreement stay put?
3. For each probe: **use** it, **correct** it, or **stop** using it?

## Data

300 rows = 5 wafers x 5 probes x 2 runs x 6 occasions. Each row is the published
average and standard deviation (SD) of 6 readings at the wafer centre. The
individual readings are not published, so nothing here is computed from them.

Two things in the table differ from the handbook's wording and are kept visible:

* "6 days" are 6 *occasions*: in some wafer-probe-run cells two occasions
  carry the same date.
* "one operator" per repetition: most cells contain both operator codes. The
  handbook treats the operator effect as not significant; so does this study.

## Method

**Variation, per probe** (handbook 2.4.4; J = 6 readings, K = 6 occasions, L = 2 runs, Q = 5 wafers):

* `s1` pools the published SDs; `s2` is the SD of occasion averages inside a run; `s3` is the SD of the two run averages; `s2`, `s3` pooled over wafers.
* components: `var_repeat = s1^2`, `var_day = s2^2 - s1^2/J`, `var_run = s3^2 - s2^2/K`.
* a negative component is reported as estimated and counted as zero in the shares (as the handbook does).
* shares are given for one reading and for the average of 6 readings, because the average is what gets recorded.

**Relative bias, per probe** (handbook 2.4.5.4): on each wafer and in each run,
probe average minus the average of the 5 probes. The bias is the mean over 5
wafers and 2 runs. There is no certified value here, so this is bias *relative to
the five-probe average*, not error against a true value.

**Interval**: t interval over the 5 wafers (4 degrees of freedom), each wafer
first averaged over the two runs. Each interval is at 99 %, so that all five
hold together with at least 95 % (Bonferroni). The change between runs gets the
same kind of interval from the 5 wafer-by-wafer changes. These intervals describe
these two runs; two runs cannot say how a third would scatter.

## Verdict rule (fixed now)

The handbook's table of strategies (2.5.3.3) says: a consistent bias is corrected;
an inconsistent one (sign change or varying size) is **not** correctable; no
significant bias needs nothing. It gives no numeric lines. The lines below are
this study's own.

* **Line D** = one third of the SD of one recorded value (average of 6 readings),
  pooled over the five probes. Reason: an uncorrected bias of D raises the
  combined SD by at most `sqrt(1 + 1/9) - 1` = 5.4 %. The choice of one third is an assumption.
* **STOP** if either
  * the bias changed between runs: its interval excludes 0 **and** the change is larger than 2D
    (a constant correction halves the change between the runs, so more than D would be left in each); or
  * the reading noise grew: the variance ratio run 2 / run 1 of the pooled SD is significant
    (one-sided F test at 0.05/5) **and** larger than 2 (twice as many readings would be needed for the same precision).
* **CORRECT** if not stopped, the bias interval excludes 0, |bias| > D, and the sign is the same in both runs.
* **USE** otherwise. "Use" can mean *shown to be small* (interval inside +/- D) or only
  *not shown to be large*; the results say which.

## Simple methods to beat

* **Sign rule** (handbook wording: "consistently above or below"): correct a probe
  if all 10 wafer-run differences have the same sign, otherwise use it. It can never say stop.
* **One session only**: what the sign rule would have said after run 1.
* **Do nothing**: no correction.

## How we know it is right

1. Reproduction: the handbook's published tables for probe 2362 (`s1` by run and pooled,
   10 level-2 SDs, 5 level-3 SDs, pooled values) and its table of 50 probe differences
   must come out to the published digits, allowing one unit in the last digit.
2. Identities: the three estimated components must add up to the total variance computed
   directly, and the sums of squares must add up on readings rebuilt to have the published averages and SDs.
3. Out-of-time check: a correction estimated on run 1 only is applied to run 2.
   It should shrink the run 2 difference of a "correct" probe and is expected to fail for a "stop" probe.
4. Simulation with a known answer: how often the rule acts on a good probe, and how often it finds a planted bias or shift.
   Done twice: with independent errors per wafer (what the handbook's pooling assumes) and with day and run errors shared by all wafers.

**It counts as a failure if** a published table is not reproduced, if a component
sum does not match, or if the rule acts on more than 5 % of good probes in the
independent-error simulation. A higher rate with shared errors is a limit to be stated, not hidden.

## What was already known when this was written

The handbook's own analysis had been read: probe 2362 has the best repeatability
and reads low, and the raw table had been looked at. The five verdicts, the line D
and the simulation had not been computed.

## Not in scope

No operator or temperature model, no comparison with a tolerance (the wafers have
none), and no claim about uncertainty against a national standard. The
out-of-tolerance form uses simulated lots.

## What changed after the first run (2026-12-24)

The text above is unchanged since it was committed. Afterwards:

* **One published table is not reproduced.** The handbook page 2.6.1.2 prints a pooled `s1` of 0.0710
  (0.0658 and 0.0758 by run) for probe 2362. Its own table gives 0.0729 (0.0675 and 0.0779). A later page
  of the same handbook, 2.6.3.2, uses 0.0729 with 300 degrees of freedom. The per-wafer example on page 2.4.4.1
  (0.07871) and all level-2, level-3 and bias tables are reproduced. By the criterion above this is
  a failed check; the cause is in the source, and the results keep 0.0729.
* **The planned shared-error simulation was too harsh**, because every wafer read higher in run 2 on all probes
  together. That common part cancels in probe differences. A third error model without it was added; the two planned ones are still reported.
* **Added cases**: a probe whose reading variance grows, because one of the verdicts rests on that test.
* **Added checks**: other line fractions, and the biases with the stopped probe left out of the average.
* The verdict rule, line D and all thresholds were not changed.
