# infra-readiness

**Infrastructure-readiness and approvals critical-path analyzer for large development sites.**

`infraready` is a small Python package and command-line tool for planning the
enabling works of an industrial park, economic zone or other large real-estate
development: the permits, utility connections, access roads and site works
that must all be in place before plots can be handed to tenants.

## The problem it addresses

On a large site the buildings are rarely what delays the opening. The schedule
is usually driven by a chain of approvals and third-party utility works, each
owned by a different authority or contractor, and each with an uncertain
duration. A developer needs to know:

- which chain of approvals and works actually determines the opening date,
- how likely the target date is once the uncertainty of every step is considered,
- **which agency or utility is the coordination bottleneck**, and how much
  float the others have,
- how "ready" each milestone is today, and which activities are blocking it.

`infraready` answers these questions from one JSON file.

## What it computes

All formulas below are implemented in `src/infraready/` and covered by tests.

### 1. Critical Path Method with FS / SS / FF links and lags

For activity *j* with duration `d_j` and predecessors *i* (lag `l`):

```
ES_j = max( 0,
            EF_i + l          finish-to-start (FS)
            ES_i + l          start-to-start  (SS)
            EF_i + l - d_j    finish-to-finish (FF) )
EF_j = ES_j + d_j
T    = max_j EF_j                               (project duration)
```

Backward pass for activity *i* with successors *j*:

```
LF_i = min( T,
            LS_j - l          FS
            LS_j - l + d_i    SS
            LF_j - l          FF )
LS_i = LF_i - d_i
total float_i = LS_i - ES_i
free float_i  = min over successors of the slack on each link
                (FS: ES_j - l - EF_i,  SS: ES_j - l - ES_i,  FF: EF_j - l - EF_i),
                or T - EF_i if the activity has no successor
```

Activities with zero total float are critical. One driving (longest) path is
traced back from the last-finishing activity and reported as the critical
path. Cycles in the logic are detected and reported with the activities
involved, e.g. `The precedence relationships contain a cycle: A -> B -> C -> A`.

### 2. PERT three-point estimates

For optimistic `a`, most likely `m` and pessimistic `b`:

```
expected duration  t_e = (a + 4m + b) / 6
variance           s^2 = ((b - a) / 6)^2
```

CPM is run on the expected durations. The analytic probability of meeting a
target duration `D` uses the normal approximation along the critical path:

```
mu = T,   sigma^2 = sum of s^2 over the critical path,   P(T <= D) = Phi((D - mu) / sigma)
```

(With SS/FF links an activity's duration may not enter the path length, or may
cancel out; the variance sum accounts for that.)

### 3. Monte Carlo schedule simulation

Each iteration draws every duration from a beta-PERT distribution
(shape parameter 4) and repeats the forward and backward pass:

```
alpha = 1 + 4 (m - a) / (b - a),   beta = 1 + 4 (b - m) / (b - a)
d = a + (b - a) * Beta(alpha, beta)
```

Reported: mean, standard deviation, P10/P50/P80/P90 completion, the
probability of meeting the target, P50/P80 for each milestone, and the
**criticality index** of each activity (share of iterations in which it had
zero total float). The simulation is seeded and reproducible.

Unlike the analytic PERT figure, the simulation accounts for parallel
near-critical paths, so it normally gives a later expected finish and a lower
probability of meeting the target.

### 4. Coordination bottlenecks

Activities are grouped by responsible agency/party and by category. For each
group the report shows the number of (critical) activities, minimum and mean
total float, the highest criticality index, and

```
expected critical days = sum over the group's activities of (criticality index x expected duration)
```

Groups are ranked by this figure: it is high for a party whose work is both
long and usually on the critical path.

### 5. Milestone readiness

A milestone lists the activities it requires. Its prerequisite set *S* is
those activities plus all their transitive predecessors. With `p_i` the
reported fraction complete and `w_i` a weight (the activity's `weight` field,
or its expected duration):

```
readiness = sum_{i in S} w_i p_i / sum_{i in S} w_i
```

If a status day `t` is given, the same index is computed for the plan, using
`p_i = clip((t - ES_i) / d_i, 0, 1)`, so that actual and planned readiness can
be compared. Unfinished prerequisites are listed as blocking activities,
least float first, each marked *in progress*, *ready to start* or *waiting on
predecessors*, and flagged when behind the early schedule.

## Install

Requires Python 3.10+ and NumPy.

```
git clone https://github.com/mkajahid72/infra-readiness.git
cd infra-readiness
pip install -e .
```

## Quickstart

```
infraready analyze examples/industrial_site.json --target 540 --iterations 10000 --seed 1
```

`examples/industrial_site.json` is a **synthetic, illustrative** network of
24 activities for a fictional industrial park. The activities, parties,
durations and progress figures are invented to demonstrate the tool; they do
not describe any real project, agency or approval process.

Output of the command above (run as `python -m infraready.cli analyze ...`):

```
====================================================================================================
INFRASTRUCTURE READINESS AND APPROVALS CRITICAL-PATH ANALYSIS
====================================================================================================
Project : Illustrative industrial park - Phase 1 serviced plots (synthetic example)
Note    : SYNTHETIC, ILLUSTRATIVE DATA ONLY. Activities, parties, durations and progress figures are invented to demonstrate the tool and do not describe any real project, agency or approval process.
Network : 24 activities, 40 relationships, 4 milestones (time unit: days)
Start   : 2027-01-04
Target  : 540 days (2028-06-27)

1. SCHEDULE - CPM on PERT expected durations
----------------------------------------------------------------------------------------------------
ID   Activity                            Agency                   Dur     ES     EF     LS     LF     TF     FF Crit
A01  Master plan approval                Planning Authority      47.5    0.0   47.5   31.7   79.2   31.7    0.0 
A02  Environmental impact study          Developer               62.5    0.0   62.5    0.0   62.5    0.0    0.0 *
A04  Land-use conversion and zone licen~ Zone Authority          50.0   47.5   97.5   79.2  129.2   31.7    0.0 
A05  Detailed infrastructure design      Developer               71.7   20.0   91.7   57.5  129.2   37.5   37.5 
A18  Access road: highway junction perm~ Roads Authority         50.0   47.5   97.5  330.0  380.0  282.5  148.3 
A03  Environmental clearance             Environmental Author~   66.7   62.5  129.2   62.5  129.2    0.0    0.0 *
A09  Power: grid connection approval     Power Utility           55.0   97.5  152.5  247.5  302.5  150.0    0.0 
A13  Gas: connection approval            Gas Utility             66.7   97.5  164.2  293.3  360.0  195.8   81.7 
A06  Site-works construction permit      Building Authority      33.3  129.2  162.5  129.2  162.5    0.0    0.0 *
A15  Water: supply permit                Water Authority         48.3  129.2  177.5  292.5  340.8  163.3  111.7 
A11  Power: transmission line to site    Power Utility          115.0  152.5  267.5  342.5  457.5  190.0  133.3 
A07  Site clearing and earthworks        Site Contractor         83.3  162.5  245.8  162.5  245.8    0.0    0.0 *
A08  Land filling and ground improvement Site Contractor         96.7  192.5  289.2  192.5  289.2    0.0    0.0 *
A10  Power: substation construction      Power Utility          155.0  245.8  400.8  302.5  457.5   56.7    0.0 
A14  Gas: pipeline and regulating stati~ Gas Utility            125.0  245.8  370.8  360.0  485.0  114.2   63.3 
A19  Access road construction            Road Contractor        105.0  245.8  350.8  380.0  485.0  134.2   83.3 
A16  Water: treatment and distribution   Utility Contractor     133.3  289.2  422.5  340.8  474.2   51.7   11.7 
A17  Central effluent treatment plant    Utility Contractor     145.0  289.2  434.2  340.0  485.0   50.8    0.0 
A20  Internal roads and drainage         Road Contractor        123.3  289.2  412.5  356.7  480.0   67.5    0.0 
A23  Pilot standard factory building     Building Contractor    185.0  289.2  474.2  289.2  474.2    0.0    0.0 *
A12  Power: energisation                 Power Utility           16.7  400.8  417.5  457.5  474.2   56.7   16.7 
A21  Telecom ducts and fibre             Telecom Provider        46.7  370.8  417.5  438.3  485.0   67.5   16.7 
A24  Occupancy and fire-safety certific~ Fire Safety Authority   27.5  474.2  501.7  474.2  501.7    0.0    0.0 *
A22  Plot demarcation and handover insp~ Zone Authority          16.7  434.2  450.8  485.0  501.7   50.8   50.8 

Expected project duration: 501.7 days (2028-05-20)
Critical path: A02 -> A03 -> A06 -> A07 -> A08 -> A23 -> A24

2. PERT - analytic, normal approximation along the critical path
----------------------------------------------------------------------------------------------------
Mean 501.7   variance 715.3   std dev 26.7 days
P(finish <= 540) = 92.4%   (z = 1.43)

3. MONTE CARLO - 10000 iterations, beta-PERT sampling, seed 1
----------------------------------------------------------------------------------------------------
Mean 502.6   std dev 28.0   P10 467.2   P50 501.6   P80 525.9   P90 539.7 days
P(finish <= 540) = 90.2%

Criticality index (share of iterations on the critical path), top 10:
  A06  Site-works construction permit      Building Authority    100.0%
  A07  Site clearing and earthworks        Site Contractor       100.0%
  A24  Occupancy and fire-safety certific~ Fire Safety Authority  98.1%
  A08  Land filling and ground improvement Site Contractor        97.5%
  A23  Pilot standard factory building     Building Contractor    95.2%
  A02  Environmental impact study          Developer              92.2%
  A03  Environmental clearance             Environmental Author~  92.2%
  A01  Master plan approval                Planning Authority      7.8%
  A04  Land-use conversion and zone licen~ Zone Authority          6.5%
  A10  Power: substation construction      Power Utility           2.5%

4. COORDINATION BOTTLENECKS
----------------------------------------------------------------------------------------------------
By responsible agency / party:
  Group                        Acts Crit   MinTF   AvgTF   MaxCI  CritDays
  Site Contractor                 2    2     0.0     0.0    1.00     177.6
  Building Contractor             1    1     0.0     0.0    0.95     176.2
  Environmental Authority         1    1     0.0     0.0    0.92      61.5
  Developer                       2    1     0.0    18.7    0.92      58.6
  Building Authority              1    1     0.0     0.0    1.00      33.3
  Fire Safety Authority           1    1     0.0     0.0    0.98      27.0
  Power Utility                   4    0    56.7   113.3    0.02       4.3
  Planning Authority              1    0    31.7    31.7    0.08       3.7
  Zone Authority                  2    0    31.7    41.2    0.06       3.5
  Utility Contractor              2    0    50.8    51.2    0.02       3.1
  Road Contractor                 2    0    67.5   100.8    0.00       0.1
  Telecom Provider                1    0    67.5    67.5    0.00       0.0
  Gas Utility                     2    0   114.2   155.0    0.00       0.0
  Water Authority                 1    0   163.3   163.3    0.00       0.0
  Roads Authority                 1    0   282.5   282.5    0.00       0.0

By category:
  Group                        Acts Crit   MinTF   AvgTF   MaxCI  CritDays
  site-works                      2    2     0.0     0.0    1.00     177.6
  vertical                        1    1     0.0     0.0    0.95     176.2
  permit                         10    3     0.0    90.6    1.00     129.0
  design                          2    1     0.0    18.7    0.92      58.6
  utility                         7    0    50.8    83.9    0.02       7.4
  road                            2    0    67.5   100.8    0.00       0.1

  MinTF/AvgTF = minimum/mean total float; MaxCI = highest criticality index;
  CritDays = sum of (criticality index x expected duration), i.e. expected critical activity-days.

5. MILESTONE READINESS at status day 150
----------------------------------------------------------------------------------------------------
M1  All statutory approvals for site works obtained
    readiness 73.5%  (5/10 prerequisite activities complete); planned at status day 89.7%
    expected finish day 177.5 (2027-07-01); simulated P50 182.9, P80 198.0
    blocking activities (5), least float first:
      A03  Environmental clearance             Environmental Author~   70%  TF    0.0  in progress  BEHIND PLAN
      A06  Site-works construction permit      Building Authority       0%  TF    0.0  waiting on predecessors  BEHIND PLAN
      A09  Power: grid connection approval     Power Utility           80%  TF  150.0  in progress  BEHIND PLAN
      A15  Water: supply permit                Water Authority          0%  TF  163.3  waiting on predecessors  BEHIND PLAN
      A13  Gas: connection approval            Gas Utility             50%  TF  195.8  in progress  BEHIND PLAN
M2  Utilities live (power, gas, water, effluent)
    readiness 25.9%  (4/17 prerequisite activities complete); planned at status day 32.4%
    expected finish day 434.2 (2028-03-14); simulated P50 441.8, P80 464.1
    blocking activities (13), least float first:
      A03  Environmental clearance             Environmental Author~   70%  TF    0.0  in progress  BEHIND PLAN
      A06  Site-works construction permit      Building Authority       0%  TF    0.0  waiting on predecessors  BEHIND PLAN
      A07  Site clearing and earthworks        Site Contractor          0%  TF    0.0  waiting on predecessors
      A08  Land filling and ground improvement Site Contractor          0%  TF    0.0  waiting on predecessors
      A17  Central effluent treatment plant    Utility Contractor       0%  TF   50.8  waiting on predecessors
      ... and 8 more
M3  Plots ready for tenant handover
    readiness 23.7%  (5/22 prerequisite activities complete); planned at status day 28.9%
    expected finish day 450.8 (2028-03-30); simulated P50 459.6, P80 482.3; P(on target) 93.3%
    blocking activities (17), least float first:
      A03  Environmental clearance             Environmental Author~   70%  TF    0.0  in progress  BEHIND PLAN
      A06  Site-works construction permit      Building Authority       0%  TF    0.0  waiting on predecessors  BEHIND PLAN
      A07  Site clearing and earthworks        Site Contractor          0%  TF    0.0  waiting on predecessors
      A08  Land filling and ground improvement Site Contractor          0%  TF    0.0  waiting on predecessors
      A17  Central effluent treatment plant    Utility Contractor       0%  TF   50.8  waiting on predecessors
      ... and 12 more
M4  Pilot factory ready for occupation
    readiness 25.8%  (4/16 prerequisite activities complete); planned at status day 31.5%
    expected finish day 501.7 (2028-05-20); simulated P50 501.4, P80 525.8
    blocking activities (12), least float first:
      A03  Environmental clearance             Environmental Author~   70%  TF    0.0  in progress  BEHIND PLAN
      A06  Site-works construction permit      Building Authority       0%  TF    0.0  waiting on predecessors  BEHIND PLAN
      A07  Site clearing and earthworks        Site Contractor          0%  TF    0.0  waiting on predecessors
      A08  Land filling and ground improvement Site Contractor          0%  TF    0.0  waiting on predecessors
      A23  Pilot standard factory building     Building Contractor      0%  TF    0.0  waiting on predecessors
      ... and 7 more

6. GANTT CHART - early schedule
----------------------------------------------------------------------------------------------------
A01 Master plan approval       |=====....                                                   |
A02 Environmental impact study |#######                                                     |
A05 Detailed infrastructure d~ |  ========....                                              |
A04 Land-use conversion and z~ |     ======...                                              |
A18 Access road: highway junc~ |     ======...............................                  |
A03 Environmental clearance    |       #######                                              |
A09 Power: grid connection ap~ |           ======.................                          |
A13 Gas: connection approval   |           =======......................                    |
A06 Site-works construction p~ |              ####                                          |
A15 Water: supply permit       |              ======..................                      |
A11 Power: transmission line ~ |                 =============.....................         |
A07 Site clearing and earthwo~ |                  #########                                 |
A08 Land filling and ground i~ |                     ###########                            |
A19 Access road construction   |                           ============...............      |
A14 Gas: pipeline and regulat~ |                           ==============.............      |
A10 Power: substation constru~ |                           ==================......         |
A20 Internal roads and draina~ |                                ==============.......       |
A16 Water: treatment and dist~ |                                ===============......       |
A17 Central effluent treatmen~ |                                ================......      |
A23 Pilot standard factory bu~ |                                #####################       |
A21 Telecom ducts and fibre    |                                         =====........      |
A12 Power: energisation        |                                             =.......       |
A22 Plot demarcation and hand~ |                                                ==......    |
A24 Occupancy and fire-safety~ |                                                     ###    |
                               +-----------------------------------------------------------T+
                                0                                                   540 days
                                # critical   = non-critical   . float   T target
```

Add `--json results.json` to export every number in the report (and the full
per-activity table) as JSON.

### Command-line options

```
infraready analyze PROJECT.json [--target DAYS] [--iterations N] [--seed N]
                                [--status-day DAY] [--width COLUMNS] [--json FILE]
```

| Option | Meaning |
| --- | --- |
| `--target` | Target project duration; overrides the file. |
| `--iterations` | Monte Carlo iterations (default 10000; 0 skips the simulation). |
| `--seed` | Random seed, for reproducible results. |
| `--status-day` | Status day for milestone readiness; overrides the file. |
| `--width` | Width of the Gantt chart in characters (default 60). |
| `--json` | Also write the results to a JSON file. |

### Use as a library

```python
from infraready import load_project, run_analysis, format_report

project = load_project("examples/industrial_site.json")
analysis = run_analysis(project, target=540, iterations=10000, seed=1)
print(analysis.cpm.project_duration, analysis.cpm.critical_path)
print(analysis.simulation.p80, analysis.simulation.prob_meet_target)
print(format_report(analysis))
```

## Input schema

A project is one JSON object.

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `name` | string | no | Project name. |
| `note` | string | no | Free text printed in the report. |
| `time_unit` | string | no | Label for durations (default `days`). |
| `start_date` | `YYYY-MM-DD` | no | If given, calendar dates are shown (durations are treated as calendar days). |
| `target_duration` | number | no | Target project duration. Alternatively give `target_date` (needs `start_date`). |
| `status_day` | number | no | Day at which progress was recorded. Alternatively give `status_date`. |
| `activities` | list | yes | See below. |
| `milestones` | list | no | See below. |

Activity:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `id` | string | yes | Unique identifier. |
| `name` | string | no | Description. |
| `category` | string | no | Any label, e.g. `permit`, `utility`, `road`, `site-works`, `vertical`. |
| `agency` | string | no | Responsible agency or party. |
| `optimistic`, `most_likely`, `pessimistic` | numbers | yes* | Three-point duration estimate, `optimistic <= most_likely <= pessimistic`. |
| `duration` | number | yes* | *Alternative to the three-point estimate for a fixed duration. |
| `predecessors` | list | no | Each item is an activity id (finish-to-start, no lag) or an object `{"id": "A07", "type": "SS", "lag": 30}` with `type` one of `FS`, `SS`, `FF`. Lags may be negative. |
| `percent_complete` | number 0-100 | no | Reported progress (default 0). |
| `weight` | number | no | Weight in the readiness index (default: expected duration). |

Milestone:

| Field | Type | Required | Meaning |
| --- | --- | --- | --- |
| `id` | string | yes | Unique identifier. |
| `name` | string | no | Description. |
| `requires` | list of ids | yes | Activities that must be finished. Their predecessors are included automatically. |
| `target_duration` | number | no | Target day for this milestone; the simulated probability of meeting it is reported. |

Invalid input (unknown predecessors, duplicate ids, inconsistent durations,
cycles, unsupported relationship types, and so on) is rejected with a message
that names the offending activity.

## Limitations and assumptions

- **A planning model, not a scheduling system.** There are no working
  calendars, holidays or resource constraints; durations are continuous and,
  when a start date is given, treated as calendar days.
- **Activity durations are sampled independently.** Common causes that delay
  several approvals at once (a policy change, a flood season) are not
  modelled, so the simulated spread is likely to understate real uncertainty.
- **The three-point estimates are the user's judgement.** Results are only as
  good as those estimates; the tool does not calibrate them.
- **The analytic PERT probability considers a single path** and a normal
  distribution; it is optimistic when several paths are nearly critical. Use
  the Monte Carlo figure for decisions.
- **Start-to-finish links are not supported**, and activities cannot be split.
- **Progress does not reschedule the network.** `percent_complete` feeds the
  readiness index and the blocker list only; the CPM dates and the simulation
  describe the baseline plan from day 0, not a forecast of remaining work.
- **The readiness index is a weighted share of work done**, not a probability
  and not an earned-value measure.
- The bundled example is synthetic.

## Development

```
pip install -e ".[test]"
python -m pytest -q
```

The test suite includes a six-activity network solved by hand (dates and both
floats), hand-computed lag cases for each relationship type, PERT formulas,
cycle detection, and a comparison of the Monte Carlo result with the analytic
result on a serial chain where the two should agree.

## Licence

MIT - see [LICENSE](LICENSE). Copyright (c) 2026 MKA Shahinoor Rahman Jahid.
