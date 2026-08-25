# Probabilistic HTN Goal Recognition

Goal recognition over Hierarchical Task Network (HTN) domains, framed as
probabilistic inference rather than plan-cost comparison.

Given an initial state `s_0`, a set of candidate goal task networks `N^g`, and a
(possibly partial) sequence of observed actions `ô`, this code estimates the
posterior distribution

```
P(N^g | ô, s_0)  ∝  P(ô | N^g, s_0) · P(N^g)
```

The core contribution is a **three-stage generative likelihood estimator** that
scores *how probable* an observation sequence is under each candidate goal,
instead of only asking whether the goal is cost-consistent with the observations.

## Approach

### Three-stage generative likelihood

The likelihood of an observation sequence decomposes along the way an HTN agent
actually produces behaviour — decompose, linearize, then reveal:

| Stage | Quantity | Meaning |
|-------|----------|---------|
| I   | `P(N \| N^g)`      | **Network decomposition** — probability of refining the goal network into a primitive network, from per-task method counts (softmax-tempered by `alpha`) |
| II  | `P(π \| N, s_0)`   | **Executable linearization** — probability of the specific action sequence, stepping through the executable frontier under the ordering constraints of the network |
| III | `P(ô \| π)`        | **Observation generation** — probability the observer saw `ô` given the plan `π`, under full or partial observability with per-step detection probability `p_det` |

### Normalization against a baseline

Raw likelihoods across goals are not comparable, so each is normalized by the
unconstrained baseline execution of that same goal:

```
P̂(ô | N^g, s_0)  ≈  P̃(ô, π⁺, N⁺ | N^g, s_0) / P̃(N_base, π_base | N^g, s_0)
```

- **Numerator** — the most probable execution that *embeds* the observations.
- **Denominator** — the most probable *unconstrained* execution for that goal.

This captures the cost-difference intuition in probability space: a goal is
likely when explaining the observations costs it little probability mass relative
to what it would have done anyway. The denominator is floored at the numerator so
that `P̂ ≤ 1`, and all arithmetic is carried in log space.

### Iterative hypothesis selection

Enumerating every candidate goal is expensive, so `compute_posterior.sh` extracts
the top-`k` hypotheses with a planner in the loop, repeating `k` times:

1. Solve the observation-enforcing PGR problem over the remaining hypotheses.
2. Extract the hypothesis the planner selected from the solver log.
3. Solve the unconstrained (baseline) problem for that hypothesis.
4. Compute the normalized likelihood from the two plan logs.
5. Remove that hypothesis from the domain and repeat.

The surviving likelihoods are normalized into a posterior by `compute_posterior`.

## Dependencies

The pipeline shells out to the [PANDA](https://panda-planner-dev.github.io/)
HTN toolchain. These four binaries must be present **in the repository root**:

| Binary | Role |
|--------|------|
| `pandaPIparser`  | HDDL to internal representation |
| `pandaPIgrounder`| grounding to `.psas` |
| `pplanner`       | HTN plan search |
| `pandaPIpgrRepairVerify` | observation-enforcing (PGR) encoding and verification |

Also required: a C++17 compiler, and Python 3 with `matplotlib`/`pandas` for the
plotting script.

> **Not included.** These four binaries are *not* tracked in this repository — a
> fresh clone will not have them, and every script fails its startup check until
> you supply them. Build them from the PANDA sources for your own platform and
> place them in the repository root. (Binaries present in a working copy carried
> over from earlier work were built on macOS and will not run on Linux/WSL.)

## Building

The C++ estimators in this repository are:

| Source | Produces | Role |
|--------|----------|------|
| `compute_normalized_likelihood.cpp` | `compute_normalized_likelihood` | three-stage estimator (kitchen) |
| `compute_monroe.cpp`                | `compute_monroe`                | end-to-end driver for the Monroe domain |
| `compute_posterior.cpp`             | `compute_posterior`             | normalizes likelihoods into a posterior |
| `posterior_helper.cpp`              | `posterior_helper`              | log parsing, hypothesis extraction, MTLT rewriting |

They share the HTN model code in `htnModel/`, `prefEncoding/`, and `utils/`.

> **Known gap.** `build.sh` invokes CMake, but no `CMakeLists.txt` is tracked in
> this repository, and the committed `build/` tree is a stale artifact generated
> on another machine (it hardcodes an absolute macOS source path). `build.sh`
> will not work as checked in. Until a `CMakeLists.txt` is added, compile
> directly, e.g.:
>
> ```bash
> g++ -O2 -std=c++17 -o compute_normalized_likelihood \
>     compute_normalized_likelihood.cpp htnModel/*.cpp utils/*.cpp
> ```

## Usage

### A single problem

```bash
./compute_posterior.sh <domain_file> <problem_file> <observation_file> <num_obs> <k_iterations> [work_dir]
```

For example, using 5 observations and extracting the top 5 hypotheses:

```bash
./compute_posterior.sh \
    benchmark/kitchen-100/00-domain/domain_explicit_hypotheses.hddl \
    benchmark/kitchen-100/01-problems/p-0003-kitchen.hddl \
    benchmark/kitchen-100/02-solutions/p-0003-kitchen.txt \
    5 5
```

Use `compute_posterior_partial.sh` with the same signature for partial
observability.

### The estimator on its own

```bash
./compute_normalized_likelihood <model.psas> <obs_plan_log> <baseline_plan_log> \
    [alpha] [num_obs] [full_obs] [p_det]
```

`alpha` is the Stage I inverse temperature (default `1.0`), `full_obs` is `1`/`0`,
and `p_det` is the per-step detection probability used by Stage III. The result is
printed on a machine-readable `LIKELIHOOD_RESULT` line.

### Full benchmark sweeps

```bash
./run_all_kitchen_problems_full.sh       # kitchen, full observability
./run_all_kitchen_problems_partial.sh    # kitchen, partial observability
./run_all_kitchen_problems_base.sh       # cost-based baseline, full
./run_all_kitchen_problems_base_partial.sh
./run_all_monroe_problems_full.sh        # monroe, full observability
```

Each sweeps every observation prefix length per problem and writes per-run logs
and timings under `results_full/` (or the results directory named in the script).
`MAX_JOBS` controls parallelism (default `10`).

> **Known gap.** These scripts all reference a `benchmarks/` directory, but the
> benchmarks in this repository live under `benchmark/` (singular). Either rename
> the directory or fix the paths in the scripts before running a sweep.

## Benchmarks

| Suite | Problems | Notes |
|-------|----------|-------|
| `benchmark/kitchen-100` | 100 | meal-preparation domain; `domain_explicit_hypotheses.hddl` enumerates candidate goals as explicit hypotheses. Ships full (`02-solutions/`) and partial (`03-partial-solutions/`) observation traces |
| `benchmark/monroe-100`  | 100 | Monroe emergency-response domain (road clearing, power lines, medical, shelter) |

`benchmark/kitchen-100/generate_partial_observations.py` derives the partial
traces from the full solutions.

## Repository layout

```
compute_*.cpp / *.sh      estimators and pipeline drivers
htnModel/                 HTN model and progression network
prefEncoding/             ground prefix encoding for observation enforcement
utils/                    shared data structures
benchmark/                kitchen-100 and monroe-100 suites
figures/                  accuracy plots, binned results (CSV), plot.py
example-pgr/              minimal PGR invocation examples
example-verify/           plan-verification example
smoke/                    small end-to-end and estimator-comparison checks
build/                    stale CMake tree (see "Building")
```

## Results

`figures/plot.py` renders recognition accuracy against observation ratio from
`full_bins.csv` and `partial_bins.csv`, producing `figure_accuracy.{png,pdf}` and
a top-3 accuracy variant.

The headline empirical finding is a **crossover**: the three-stage generative
estimator outperforms cost-based recognition below roughly 60% observation ratio,
and loses to it at high observability. Both methods share the same consistency
floor — inconsistent hypotheses are ruled out either way — so all of the
difference lies in how the *consistent* set is graded. Grading pays off most when
that set is large (few observations), and matters least once observations have
narrowed it to near a single candidate, at which point the per-step modelling
error in Stage II accumulates over the longer observed prefix.
