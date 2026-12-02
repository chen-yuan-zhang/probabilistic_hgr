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

This is the reference implementation for the KR 2026 paper
[*A Probabilistic Framework for Hierarchical Goal Recognition*](https://arxiv.org/abs/2604.22256),
the first planning-based probabilistic framework for hierarchical goal
recognition over HTNs.

## Quick start

```bash
git clone https://github.com/chen-yuan-zhang/probabilistic_hgr.git
cd probabilistic_hgr
./build.sh                       # builds everything into the repo root

./compute_posterior.sh     benchmarks/kitchen-100/00-domain/domain_explicit_hypotheses.hddl     benchmarks/kitchen-100/01-problems/p-0003-kitchen.hddl     benchmarks/kitchen-100/02-solutions/p-0003-kitchen.txt     3 1
```

Linux x86-64, CMake ≥ 3.16 and a C++17 compiler. The PANDA planning binaries
are shipped, so nothing else needs installing.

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
to what it would have done anyway. Both plans are scored in the order the planner returned
them, as in the paper (Sec. 4.1). The denominator is floored at the numerator's Stage I + II
(the observation-consistent execution is itself an unconstrained execution), so `P̂ ≤ 1`, and
all arithmetic is carried in log space.

Two more adjustments, which move the plans toward the most probable executions the estimate is
defined with, are off by default since 2026-12-02; `LIKELIHOOD_TIERS=1` in the environment
switches them on:

- Tier 2: the denominator also scores the baseline plan's steps in a greedy order (at each
  point the step that leaves the fewest steps available next) and keeps the better of the
  two orders;
- Tier 3 (partial observability): before scoring, the observation-consistent plan's unobserved
  steps are moved after the last observation wherever the ordering and the state allow.

The floor itself is Tier 1 and always applies.

### Plan steps, not action names

Stage II follows the paper's primitive network `N = <L, α, ≺>` (Sec. 3.2): one node per plan
step, ordered as the methods the plan applied order their subtasks. The estimator reads each
plan's decomposition tree from the planner log, identifies the ground method of every
application (by task, method name and the tasks of its children, since ground methods of one
name differ in the variables their task does not bind), and attaches each ordering of that
method to the plan steps below the two subtasks. A step is available when its predecessor
steps have run and its action is applicable; `|A_t|` counts the distinct actions of the
available steps.

Versions before 2026-12-01 keyed the ordering constraints by ground task name instead:

- an ordering between two abstract subtasks constrained no step, since no plan step carries
  an abstract task's name. In a domain where every action sits under an abstract task (the
  multi-agent `ma_bench` Kitchen wraps each in `assign-<action>`), Stage II saw no ordering
  at all;
- repeated actions shared their constraints. When two dishes use one pot after the other, the
  plan has two steps `claim[pot1]`, and the first `release[pot1]` counted as blocked until the
  second claim had run (the "model mismatch" warnings). Repeats within one method gave
  self-loops, which were dropped with a warning.

Stage I likewise multiplies one factor per method application, the paper's multiset
`Steps(N)`; before, a task decomposed several times counted once. When switched on, the greedy
order of Tier 2 and the placement of Tier 3 search with backtracking: a choice after which no
step can follow is undone. Before, the greedy preferred such dead ends (their next available
set is the smallest possible, empty) and then forced arbitrary steps at probability 1. When
the search exhausts its budget (200,000 expansions), the planner's own order is used, with a
warning.

Effect on this repository's examples:

| Example | Before 2026-12-01 | Plan steps (Tiers 2 and 3 on) | Default since 2026-12-02 (Tiers 2 and 3 off) |
|---|---|---|---|
| kitchen-100 p-0003, 8 observations, k = 3: hypothesis-1 / -182 / -181 | −4.91 / −3.14 / −3.22 | unchanged | −3.00 / −3.14 / −3.22: hypothesis-1 moves from third to first |
| monroe-100 p-0035 | −2.89 | −1.79 (Stage II of both plans from −4.28 and −3.18 to −0.69; the old version dropped 9 self/symmetric pairs) | −1.79 |
| monroe-100 p-0033 | −16.28 | −13.10 | −13.10 |

### Which baseline plan

A hypothesis often leaves choices open: a Kitchen menu names dishes, not the pots, pans and
bowls they are cooked in. The denominator is the hypothesis's most probable execution without
the observations, so the planner should make those choices itself. By default
(`BASELINE=unconstrained`), `compute_posterior.sh` and `compute_posterior_partial.sh`
therefore solve the `(mtlt)` problem with only the selected hypothesis left in the domain
(`posterior_helper keep`), and then solve the observation-consistent plan again on that same
grounded model (Step 7b). Both plans of the ratio are then scored in one model. This matters
because the estimator finds a plan's methods, and with them its Stage I counts and Stage II
ordering constraints, by name; the plan of Step 4 comes from the model with all remaining
hypotheses, whose grounder-compressed method names often do not exist in a one-hypothesis
model.

`BASELINE=instantiated` restores the behaviour from before this option: the baseline keeps
the hypothesis's subtasks as the observation-consistent plan instantiated them (so its
containers are fixed to that plan's choice), and the plan of Step 4 is scored. On kitchen-100
p-0003 the estimator then finds none of that plan's methods in the baseline's model, so the
numerator is scored without its ordering constraints (Stage II −39.3, against −10.6 with them).

```bash
BASELINE=instantiated ./compute_posterior.sh <domain> <problem> <observations> <num_obs> <k>
```

`compute_monroe` does the same re-solve (its step 6b). A Monroe goal names its arguments,
so its baseline was already the goal's own plan; but the plan of its step 3 comes from the
model with all goals, and on monroe-100 p-0035 two of its five decomposition steps were not
found in the baseline's model (the likelihood happened not to change there).

### Iterative hypothesis selection

Enumerating every candidate goal is expensive, so `compute_posterior.sh` extracts
the top-`k` hypotheses with a planner in the loop, repeating `k` times:

1. Solve the observation-enforcing PGR problem over the remaining hypotheses (with
   `pplanner` on the ground encoding; see
   [Observation enforcement in HDDL](#observation-enforcement-in-hddl-for-any-htn-planner)
   for the same problem in HDDL, for other planners).
2. Extract the hypothesis the planner selected from the solver log.
3. Solve the unconstrained (baseline) problem for that hypothesis (see
   [Which baseline plan](#which-baseline-plan)).
4. Compute the normalized likelihood from the two plan logs.
5. Remove that hypothesis from the domain and repeat.

The surviving likelihoods are normalized into a posterior by `compute_posterior`.

## Dependencies

The pipeline shells out to the [PANDA](https://panda-planner-dev.github.io/)
HTN toolchain, which it invokes as four binaries in the repository root:

| Binary | Role |
|--------|------|
| `pandaPIparser`  | HDDL to internal representation |
| `pandaPIgrounder`| grounding to `.psas` |
| `pplanner`       | HTN plan search |
| `pandaPIpgrRepairVerify` | observation-enforcing (PGR) encoding and verification |

Also required: a C++17 compiler, and Python 3 with `matplotlib`/`pandas` for the
plotting script.

**These four are shipped in this repository**, so a fresh clone can run the
pipeline without building PANDA yourself. They are **Linux x86-64** builds
(compiled on Ubuntu 22.04): `pandaPIparser` and `pandaPIgrounder` are statically
linked and should run on any modern x86-64 Linux; `pplanner` and
`pandaPIpgrRepairVerify` are dynamically linked and additionally need a system
`glibc`/`libstdc++`. On macOS, on ARM, or under a much older glibc, rebuild them
from the [PANDA sources](https://github.com/panda-planner-dev) and replace them
in the repository root.

## Building

The C++ estimators in this repository are:

| Source | Produces | Role |
|--------|----------|------|
| `compute_normalized_likelihood.cpp` | `compute_normalized_likelihood` | three-stage estimator (kitchen) |
| `compute_monroe.cpp`                | `compute_monroe`                | end-to-end driver for the Monroe domain |
| `compute_posterior.cpp`             | `compute_posterior`             | normalizes likelihoods into a posterior |
| `posterior_helper.cpp`              | `posterior_helper`              | log parsing, hypothesis extraction, MTLT rewriting, baseline domains (`keep`) |

They share the HTN model code in `htnModel/` and `utils/`.

**One command builds everything**, the `pandaPIpgrRepairVerify` encoder
included, and installs the binaries into the repository root where the pipeline
scripts expect them:

```bash
./build.sh
```

```
./build.sh --clean      wipe the build directory first
./build.sh -j 8         set parallelism (default: all cores)
./build.sh --debug      build with CMAKE_BUILD_TYPE=Debug
```

`build.sh` is a thin wrapper over CMake, so the underlying build is equally
available directly:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

CMake leaves the binaries in `build/`; only `build.sh` copies them to the root.
Needs CMake ≥ 3.16 and a C++17 compiler; verified with g++ 11.4 and CMake 3.22
on Ubuntu 22.04 x86-64.

Note that `pandaPIpgrRepairVerify` is *tracked* in this repository, so building
replaces it with your own binary and it will show as modified. That is expected —
`build.sh` says so when it happens, and `git checkout -- pandaPIpgrRepairVerify`
restores the shipped one.

### Provenance

This repository derives from
[pandaPIpgrRepairVerify](https://github.com/panda-planner-dev/pandaPIpgrRepairVerify)
(BSD 3-Clause; see `LICENSE.pandaPIpgrRepairVerify`). `main.cpp` and `verifier/`
are vendored from it unmodified, apart from one change in
`verifier/CMakeLists.txt`, noted at the top of that file, so its include paths do
not depend on the top-level `project()` name. `htnModel/`, `utils/` and
`prefEncoding/` are this repository's modified copies — in particular
`prefEncoding/GroundPrefixEncoding.cpp` fixes an upstream bug where `numTasks`
was left uninitialized on the non-verification path, and tolerates CRLF input.

## Usage

### A single problem

```bash
./compute_posterior.sh <domain_file> <problem_file> <observation_file> <num_obs> <k_iterations> [work_dir]
```

For example, using 5 observations and extracting the top 5 hypotheses:

```bash
./compute_posterior.sh \
    benchmarks/kitchen-100/00-domain/domain_explicit_hypotheses.hddl \
    benchmarks/kitchen-100/01-problems/p-0003-kitchen.hddl \
    benchmarks/kitchen-100/02-solutions/p-0003-kitchen.txt \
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
printed on machine-readable `LIKELIHOOD_RESULT` and `LOG_LIKELIHOOD_RESULT` lines.
`LIKELIHOOD_TIERS=1` in the environment switches on Tiers 2 and 3 (see
[Normalization against a baseline](#normalization-against-a-baseline)); a line
`TIER1_CLAMP 0|1 <margin>` reports whether the floor applied.

The estimator finds each plan's decomposition steps in `model.psas` by task and method
name, and the ground method of each by the tasks of its children (see
[Plan steps, not action names](#plan-steps-not-action-names)). A line
`DECOMPOSITION_MATCH observation=found/steps baseline=found/steps` reports how
many it found, and a warning goes to stderr when some are missing: those steps then add no
Stage I factor and no ordering constraints, so the plan scores as less probable than it is.
This happens when a plan is scored in another grounded model than the one it was solved in,
since the grounder compresses and renames methods per model (see
[Which baseline plan](#which-baseline-plan)).

### Observation enforcement in HDDL, for any HTN planner

`htnPrefixEncoding` compiles the observations into PANDA's grounded model, so only
PANDA's `pplanner` can solve the observation-enforcing problem.
`lifted_encoding/hddl_pgr.py` writes the same problem as an ordinary HDDL domain and
problem, so any HDDL planner can solve it, and maps the planner's plan back to the
original domain. It needs only Python 3.7 or newer.

```bash
python3 lifted_encoding/hddl_pgr.py encode domain.hddl problem.hddl observations.txt \
    obs_domain.hddl obs_problem.hddl [--num-obs N] [--mode pgrpo|pgrfo]
<HTN planner> obs_domain.hddl obs_problem.hddl > plan.txt      # IPC 2020 plan format
python3 lifted_encoding/hddl_pgr.py decode plan.txt original_plan.txt
python3 lifted_encoding/hddl_pgr.py check original_plan.txt observations.txt [--mode pgrpo|pgrfo]
python3 lifted_encoding/hddl_pgr.py hypothesis original_plan.txt   # the method chosen for mtlt
```

`observations.txt` has the format `htnPrefixEncoding` reads, e.g. `(add oil pan1)(roast oil pan1)`.
With PANDA, convert the engine's output with `pandaPIparser -c` before `decode`.

The construction is that of Höller et al. (2018a, Sec. IV-B), written over lifted
actions:

| Höller et al. (2018a) | `hddl_pgr.py` |
|---|---|
| facts `l_0 … l_m`, with `l_0` initially true | `(pgr-done ?i)` over the objects `pgr-i0 … pgr-i<m-1>` and the constant `pgr-end`, ordered by `(pgr-next ?i ?j)` |
| a copy `o'_k` of each observed action, which needs `l_{k-1}` and turns it into `l_k` | one action `pgr-observed-<a>` per observed action name `a`, with `a`'s parameters, preconditions and effects plus `(pgr-obs-<a> ?i <args>)`, `(pgr-done ?i)` and `(pgr-next ?i ?j)`; it moves the counter from `?i` to `?j`. The problem's static facts `(pgr-obs-<a> pgr-i<k-1> <arguments of o_k>)` make its groundings exactly the copies `o'_k` |
| a final task `t_G` that needs `l_m`, after the goal task | the action `pgr-all-observed`, after all tasks of the problem's task network (`--end goal` puts `(pgr-done pgr-end)` into `:goal` instead) |
| a new abstract task per action, with one method to the action and one to each of its copies, in place of the action in every method | `pgr-do-<a>`, with the methods `pgr-do-<a>-unobserved` and `pgr-do-<a>-observed`; only observed action names are wrapped, as in `htnPrefixEncoding` (`--wrap-all` wraps every action) |
| full observability: every original action also needs `l_m` | `--mode pgrfo` (`--unobservable a,b` exempts actions that are never observed) |

Every plan of the encoded problem contains the observations in order (under `pgrfo`, as
its first actions), and every plan of the original problem that does corresponds to one
of them (Theorem 1 of Höller et al. 2018a). `decode` turns the copies back into the
observed actions and removes the wrapper tasks and the final check, so the decoded plan
verifies against the original files with `pandaPIparser -v`. A planner may place
`pgr-all-observed` before unobserved actions that follow the last observation, although
the problem orders it last (PANDA's SAT planner often does so with actions that have no
precondition); the decoded plan is not affected, since the check can only run once every
observation has been matched.

`smoke/lifted_encoding.sh` checks all of this on kitchen-100 p-0003 with the shipped
binaries, including a problem whose observations the goal cannot produce. The binaries
must be executable (`chmod +x pandaPIparser pandaPIgrounder pplanner`), or `TOOLS=dir`
points the script at executable copies.

The rest of the pipeline (`posterior_helper`, `compute_normalized_likelihood`) still reads
`pplanner` logs, whose action names are those of PANDA's grounded model (`add[oil,pan1]`).
A plan from another planner must be converted to that form before it can be scored there.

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

They are run from the repository root and resolve their benchmark paths
relative to it, so no path editing is needed.

## Benchmarks

| Suite | Problems | Notes |
|-------|----------|-------|
| `benchmarks/kitchen-100` | 100 | Multi-course meal preparation: 5 starters, 30 main dishes and 5 desserts, giving over 1000 distinct goal combinations. `domain_explicit_hypotheses.hddl` enumerates candidate goals as explicit hypotheses. Ships full (`02-solutions/`) and partial (`03-partial-solutions/`) observation traces |
| `benchmarks/monroe-100`  | 100 | Monroe emergency response (road clearing, power lines, medical, shelter): 10 lifted goals, 46 methods, 30 actions, averaging 9.6 actions per plan |

`benchmarks/kitchen-100/generate_partial_observations.py` derives the partial
traces from the full solutions.

## Repository layout

```
compute_*.cpp / *.sh      estimators and pipeline drivers
build.sh                  one-step build (wraps CMake, installs to root)
CMakeLists.txt            build definition for all five binaries
main.cpp                  pandaPIpgrRepairVerify entry point (upstream)
pandaPI* / pplanner       prebuilt PANDA toolchain (Linux x86-64)
htnModel/                 HTN model and progression network
prefEncoding/             ground prefix encoding for observation enforcement
lifted_encoding/          the same encoding in HDDL, for any HTN planner (hddl_pgr.py)
verifier/                 TO plan verifier (upstream, vendored)
utils/                    shared data structures
benchmarks/               kitchen-100 and monroe-100 suites
figures/                  accuracy plots, binned results (CSV), plot.py
example-pgr/              minimal PGR invocation examples
example-verify/           plan-verification example
smoke/                    small end-to-end and estimator-comparison checks,
                          and lifted_encoding.sh for lifted_encoding/
```

## Results

`figures/plot.py` renders recognition accuracy against observation ratio from
`full_bins.csv` and `partial_bins.csv`, producing `figure_accuracy.{png,pdf}` and
a top-3 accuracy variant.

The paper evaluates three recognizers: the full **three-stage** model, a
**simplified Boltzmann** (cost-based) formulation following prior work, and the
existing HTN baseline of Höller et al. (2018a).

The headline finding is a **crossover in observation ratio**. On short
observation prefixes (20–40%) the three-stage estimator beats the baseline on
top-1 accuracy and the simplified estimator on top-3/top-5; the early-observation
gain is largest on Monroe, where top-3 accuracy at 10% observation is roughly 65%
against 30%. From about 60% observation onward, the simplified model — whose
assumptions match the actor's underlying behaviour — overtakes the three-stage
estimator, and under partial observability that crossover arrives earlier.

Intuitively, both share a consistency floor (inconsistent hypotheses are ruled
out either way), so the difference lies entirely in how the *consistent* set is
graded. Grading pays off most when that set is large, and least once observations
have narrowed it to near a single candidate.

Recognition accuracy comes at a runtime cost: roughly 23.9 s per instance against
5.1 s for the baseline.

See the paper for the full protocol and per-decile results. These results were produced with
the estimator as it was before 2026-12-01: ordering constraints keyed by task names, Stage I
counting each task once, and Tiers 1–3 on (see
[Plan steps, not action names](#plan-steps-not-action-names)). They have not been recomputed
with the current version.

## Citation

If you use this code, please cite:

> Chenyuan Zhang, Katherine Ip, Hamid Rezatofighi, Buser Say, and Mor Vered.
> **A Probabilistic Framework for Hierarchical Goal Recognition.**
> In *Proceedings of the 23rd International Conference on Principles of
> Knowledge Representation and Reasoning (KR 2026)*, Lisbon, Portugal, 2026.

```bibtex
@inproceedings{zhang2026probabilistic,
  title     = {A Probabilistic Framework for Hierarchical Goal Recognition},
  author    = {Zhang, Chenyuan and Ip, Katherine and Rezatofighi, Hamid
               and Say, Buser and Vered, Mor},
  booktitle = {Proceedings of the 23rd International Conference on Principles
               of Knowledge Representation and Reasoning (KR 2026)},
  year      = {2026},
  address   = {Lisbon, Portugal},
  eprint    = {2604.22256},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```

A preprint is available at [arXiv:2604.22256](https://arxiv.org/abs/2604.22256).
