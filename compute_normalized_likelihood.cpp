/**
 * Compute Normalized Likelihood for HTN Goal Recognition
 * 
 * Implements: P̂(ô | N^g, s_0) ≈ P̃(ô, π^+, N^+ | N^g, s_0) / P̃(N_base, π_base | N^g, s_0)
 * 
 * Where:
 *   - Numerator: Most probable execution that embeds observations ô
 *   - Denominator: Most probable unconstrained execution (baseline)
 * 
 * This normalization accounts for the "cost difference" intuition:
 * Goals are more likely when the observation-consistent execution is nearly as
 * probable as the baseline execution.
 * 
 * Usage: ./compute_normalized_likelihood <model.psas> <observation_plan_log> <baseline_plan_log> [alpha] [num_obs] [full_obs] [p_det]
 *
 * Both plans are scored as the planner returned them (paper, Sec. 4.1), and the denominator is
 * floored at the numerator's Stage I + II so the ratio stays at most 1 (Tier 1). LIKELIHOOD_TIERS=1
 * in the environment also switches on Tiers 2 and 3, which reorder the plans toward the most
 * probable executions (see main).
 */

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <set>
#include <unordered_set>
#include <algorithm>
#include <cmath>
#include <climits>
#include <iomanip>
#include <cstdlib>
#include <functional>
#include <numeric>
#include <tuple>
#include "htnModel/Model.h"

using namespace std;
using namespace progression;

// ============================================================================
// UTILITY FUNCTIONS (from compute_full_likelihood.cpp)
// ============================================================================

// Find task ID by name
int findTaskId(Model* htn, const string& name) {
    for (int i = 0; i < htn->numTasks; i++) {
        if (htn->taskNames[i] == name) return i;
    }
    // Try lowercase
    string lower = name;
    transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    for (int i = 0; i < htn->numTasks; i++) {
        string taskLower = htn->taskNames[i];
        transform(taskLower.begin(), taskLower.end(), taskLower.begin(), ::tolower);
        if (taskLower == lower) return i;
    }
    return -1;
}

// Check if action is applicable in state
bool isApplicable(Model* htn, const unordered_set<int>& state, int action) {
    for (int i = 0; i < htn->numPrecs[action]; i++) {
        if (state.find(htn->precLists[action][i]) == state.end()) {
            return false;
        }
    }
    return true;
}

// Apply action to state
void applyAction(Model* htn, unordered_set<int>& state, int action) {
    // Delete effects
    for (int i = 0; i < htn->numDels[action]; i++) {
        state.erase(htn->delLists[action][i]);
    }
    // Add effects
    for (int i = 0; i < htn->numAdds[action]; i++) {
        state.insert(htn->addLists[action][i]);
    }
}

// findTaskId is a linear scan; plan trees look up the same names many times
int findTaskIdCached(Model* htn, const string& name) {
    static map<string, int> cache;
    auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    return cache[name] = findTaskId(htn, name);
}

// How many decomposition steps ("task -> method" lines) of a plan log were found in the model.
// A step whose task or method name is not in the model is left out of Stage I and gives no
// ordering constraints to Stage II, which makes the plan look less probable than it is. This
// happens when a plan is scored in another grounded model than the one it was solved in: the
// grounder compresses and renames methods differently per model.
struct DecompositionMatch {
    int steps = 0;
    int found = 0;
    vector<string> missing;  // a few examples
};

// A plan as the planner wrote it: the primitive steps in execution order ("ID ACTION" after
// "==>") and the decomposition tree ("ID TASK -> METHOD CHILD-IDS" after "root").
struct PlanLog {
    struct Node {
        string task, method;
        vector<int> children;
    };
    vector<int> stepIds;        // log ids of the primitive steps, in plan order
    map<int, string> primitive; // log id -> action name
    map<int, Node> abstract;    // log id -> how that abstract task was decomposed
};

PlanLog parsePlanLog(const string& logFile) {
    PlanLog log;
    ifstream file(logFile);
    if (!file.is_open()) {
        cerr << "Error: Cannot open log file: " << logFile << endl;
        return log;
    }
    string line;
    int section = 0;  // 0 before "==>", 1 the plan's steps, 2 the decomposition tree
    while (getline(file, line)) {
        if (section == 0) {
            if (line.find("==>") != string::npos) section = 1;
            continue;
        }
        if (line.find("<==") != string::npos) break;
        if (line.rfind("root", 0) == 0) {
            section = 2;
            continue;
        }
        stringstream ss(line);
        int id;
        string name;
        if (!(ss >> id >> name)) continue;
        if (section == 1) {
            if (line.find("<abs>") != string::npos || line.find("->") != string::npos) continue;
            log.stepIds.push_back(id);
            log.primitive[id] = name;
        } else {
            string arrow, method;
            if (!(ss >> arrow >> method) || arrow != "->") continue;
            PlanLog::Node node{name, method, {}};
            int child;
            while (ss >> child) node.children.push_back(child);
            log.abstract[id] = node;
        }
    }
    return log;
}

// The plan's primitive network N = <L, alpha, <> of the paper (Sec. 3.1-3.2): one node per plan
// step, ordered as the methods the plan applied order their subtasks. The orderings are attached
// to the steps each method application produced, not to action names: two dishes that both
// claim pot2 give two steps claim[pot2], and the first dish's release[pot2] waits only for the
// first claim.
struct PlanSteps {
    vector<int> action;               // ground action of each step, in the planner's order
    vector<vector<int>> preds;        // direct predecessors of each step (step indices)
    vector<pair<string, int>> applied;// (task, |M(task)|) per method application, for Stage I
    int technical = 0;                // "__" steps, projected out (see main)
    int constraints = 0;              // ordered step pairs
    int unmatched = 0;                // applications whose ground method could not be identified
    vector<string> unmatchedExamples;
    DecompositionMatch match;
};

// Positions of a method's subtasks in an order its ordering allows (ties: position)
vector<int> topologicalRank(Model* htn, int m) {
    int k = htn->numSubTasks[m];
    vector<int> indegree(k, 0), rank(k, 0);
    vector<vector<int>> after(k);
    for (int i = 0; i < htn->numOrderings[m]; i += 2) {
        after[htn->ordering[m][i]].push_back(htn->ordering[m][i + 1]);
        indegree[htn->ordering[m][i + 1]]++;
    }
    set<int> ready;
    for (int i = 0; i < k; i++) if (indegree[i] == 0) ready.insert(i);
    int next = 0;
    while (!ready.empty()) {
        int i = *ready.begin();
        ready.erase(ready.begin());
        rank[i] = next++;
        for (int j : after[i]) if (--indegree[j] == 0) ready.insert(j);
    }
    for (int i = 0; i < k; i++) if (indegree[i] > 0) rank[i] = next++;  // cyclic orderings: keep going
    return rank;
}

bool buildPlanSteps(Model* htn, const PlanLog& log, const string& label, PlanSteps& out) {
    static map<int, vector<int>> methodsOf;  // task -> its methods
    if (methodsOf.empty()) {
        for (int m = 0; m < htn->numMethods; m++) methodsOf[htn->decomposedTask[m]].push_back(m);
    }

    // Steps: the plan's actions in order, technical "__" steps projected out. Fail loudly on
    // an unmapped action name: silently dropping it would shift the plan.
    map<int, int> stepOf;  // log id -> step index, -1 for a technical step
    for (int id : log.stepIds) {
        const string& name = log.primitive.at(id);
        if (name.rfind("__", 0) == 0) {
            out.technical++;
            stepOf[id] = -1;
            continue;
        }
        int a = findTaskIdCached(htn, name);
        if (a < 0) {
            cerr << "ERROR: action \"" << name << "\" from " << label << " plan log not found in model" << endl;
            return false;
        }
        if (a >= htn->numActions) {
            cerr << "ERROR: \"" << name << "\" from " << label << " plan log is not a primitive action" << endl;
            return false;
        }
        stepOf[id] = out.action.size();
        out.action.push_back(a);
    }
    out.preds.assign(out.action.size(), {});

    // The observation-enforcing compilation wraps an observed action in an abstract task
    // "<abs>ACTION -> _!<method2prefK>ACTION ID"; the original model has the action itself there.
    auto resolve = [&](int id) {
        for (int guard = 0; guard < 64; guard++) {
            auto it = log.abstract.find(id);
            if (it == log.abstract.end() || it->second.task.rfind("<abs>", 0) != 0 ||
                it->second.children.size() != 1) {
                return id;
            }
            id = it->second.children[0];
        }
        return id;
    };
    auto taskOf = [&](int id) {
        auto p = log.primitive.find(id);
        if (p != log.primitive.end()) return findTaskIdCached(htn, p->second);
        auto a = log.abstract.find(id);
        return a != log.abstract.end() ? findTaskIdCached(htn, a->second.task) : -1;
    };
    map<int, vector<int>> descMemo;  // log id -> the steps below it, in plan order
    function<const vector<int>&(int)> desc = [&](int id) -> const vector<int>& {
        auto memo = descMemo.find(id);
        if (memo != descMemo.end()) return memo->second;
        vector<int> steps;
        auto p = stepOf.find(id);
        if (p != stepOf.end()) {
            if (p->second >= 0) steps.push_back(p->second);
        } else {
            auto a = log.abstract.find(id);
            if (a != log.abstract.end()) {
                for (int c : a->second.children) {
                    const vector<int>& d = desc(resolve(c));
                    steps.insert(steps.end(), d.begin(), d.end());
                }
            }
        }
        sort(steps.begin(), steps.end());
        return descMemo[id] = steps;
    };
    // Does the plan respect every ordering of method m when slot[k] is the child at position k?
    auto consistent = [&](int m, const vector<int>& slot) {
        for (int i = 0; i < htn->numOrderings[m]; i += 2) {
            const vector<int>& before = desc(slot[htn->ordering[m][i]]);
            const vector<int>& after = desc(slot[htn->ordering[m][i + 1]]);
            if (!before.empty() && !after.empty() && before.back() > after.front()) return false;
        }
        return true;
    };

    for (const auto& [id, node] : log.abstract) {
        if (node.task.rfind("<abs>", 0) == 0 || node.task.rfind("__method_precondition", 0) == 0) continue;
        int taskId = findTaskIdCached(htn, node.task);
        out.match.steps++;
        vector<int> named;
        if (taskId >= 0) {
            for (int m : methodsOf[taskId]) if (htn->methodNames[m] == node.method) named.push_back(m);
        }
        if (!named.empty()) {
            out.match.found++;
        } else if (out.match.missing.size() < 2) {
            out.match.missing.push_back(node.task + " -> " + node.method.substr(0, 80));
        }
        if (taskId >= 0 && !methodsOf[taskId].empty()) {
            out.applied.push_back({node.task, (int)methodsOf[taskId].size()});
        }
        if (named.empty()) continue;

        // The ground method: methods of one name differ in the variables their task does not
        // bind (a helper bowl, the cook of a step), so pick the one whose subtasks are the
        // children's tasks.
        vector<int> kids, kidTask;
        for (int c : node.children) {
            kids.push_back(resolve(c));
            kidTask.push_back(taskOf(kids.back()));
        }
        vector<int> wanted = kidTask;
        sort(wanted.begin(), wanted.end());
        int method = -1;
        for (int m : named) {
            vector<int> st(htn->subTasks[m], htn->subTasks[m] + htn->numSubTasks[m]);
            sort(st.begin(), st.end());
            if (st == wanted) {
                method = m;
                break;
            }
        }
        if (method < 0) {
            out.unmatched++;
            if (out.unmatchedExamples.size() < 2) out.unmatchedExamples.push_back(node.task + " -> " + node.method.substr(0, 80));
            continue;
        }

        // Children to subtask positions. Children with the same task are interchangeable for the
        // subtask list but not for the ordering: first try them in plan order against the
        // positions in an order the method allows, then every permutation of such groups,
        // keeping the first assignment the plan respects (a valid plan always has one).
        vector<int> rank = topologicalRank(htn, method);
        map<int, vector<int>> positions, children;  // task -> subtask positions / children
        for (int k = 0; k < htn->numSubTasks[method]; k++) positions[htn->subTasks[method][k]].push_back(k);
        for (size_t c = 0; c < kids.size(); c++) children[kidTask[c]].push_back(kids[c]);
        vector<vector<int>*> groups;
        for (auto& [task, pos] : positions) {
            sort(pos.begin(), pos.end(), [&](int a, int b) { return rank[a] < rank[b]; });
            vector<int>& ch = children[task];
            stable_sort(ch.begin(), ch.end(), [&](int a, int b) {
                const vector<int>& da = desc(a);
                const vector<int>& db = desc(b);
                return (da.empty() ? INT_MAX : da.front()) < (db.empty() ? INT_MAX : db.front());
            });
            if (ch.size() > 1) groups.push_back(&ch);
        }
        vector<int> slot(htn->numSubTasks[method], -1);
        auto fill = [&]() {
            for (auto& [task, pos] : positions) {
                for (size_t i = 0; i < pos.size(); i++) slot[pos[i]] = children[task][i];
            }
        };
        fill();
        if (!consistent(method, slot) && !groups.empty()) {
            // odometer over the permutations of each group
            vector<vector<int>> initial;  // the plan-order try, kept for the warning case
            for (auto* g : groups) {
                initial.push_back(*g);
                sort(g->begin(), g->end());
            }
            bool found = false;
            for (long tries = 0; tries < 100000 && !found; tries++) {
                fill();
                if (consistent(method, slot)) {
                    found = true;
                    break;
                }
                size_t g = 0;
                while (g < groups.size() && !next_permutation(groups[g]->begin(), groups[g]->end())) g++;
                if (g == groups.size()) break;
            }
            if (!found) {
                for (size_t g = 0; g < groups.size(); g++) *groups[g] = initial[g];
                fill();
                out.unmatched++;
                if (out.unmatchedExamples.size() < 2) {
                    out.unmatchedExamples.push_back(node.task + " -> " + node.method.substr(0, 80) +
                                                    " (the plan breaks its ordering)");
                }
                continue;
            }
        }
        for (int i = 0; i < htn->numOrderings[method]; i += 2) {
            const vector<int>& before = desc(slot[htn->ordering[method][i]]);
            const vector<int>& after = desc(slot[htn->ordering[method][i + 1]]);
            for (int t : after) out.preds[t].insert(out.preds[t].end(), before.begin(), before.end());
        }
    }
    for (auto& p : out.preds) {
        sort(p.begin(), p.end());
        p.erase(unique(p.begin(), p.end()), p.end());
        out.constraints += p.size();
    }
    if (out.unmatched > 0) {
        cerr << "WARNING [" << label << "]: " << out.unmatched << " method applications of the plan were not "
             << "identified in the model (e.g. " << out.unmatchedExamples[0]
             << "); their ordering constraints are left out" << endl;
    }
    return true;
}

// ============================================================================
// STAGE I: NETWORK DECOMPOSITION PROBABILITY P(N | N^g)
// ============================================================================

// Returns log P(N | N^g); linear-space value only used for display
// One factor per method application: the paper's product over the multiset Steps(N), so a task
// decomposed twice (two waits, two dishes that both add water to pot1) counts twice.
double computeStage1LogProbability(const vector<pair<string, int>>& applied, bool verbose = true) {
    double logProb = 0.0;
    int numCompoundTasks = 0;

    if (verbose) {
        cout << "\n=== STAGE I: Network Decomposition ===" << endl;
        cout << "Using uniform method selection: P(m|X) = 1/|M(X)|" << endl;
        cout << endl;
    }

    map<string, pair<int, int>> perTask;  // task -> (|M(X)|, applications)
    for (const auto& [taskName, numMethods] : applied) {
        if (numMethods == 0) continue;
        perTask[taskName].first = numMethods;
        perTask[taskName].second++;
        logProb += log(1.0 / numMethods);
        numCompoundTasks++;
    }
    if (verbose) {
        for (const auto& [taskName, entry] : perTask) {
            cout << "  Task: " << taskName
                 << " | |M(X)| = " << entry.first
                 << " | P(m|X) = " << 1.0 / entry.first
                 << " | applied " << entry.second << "x" << endl;
        }
    }

    if (verbose) {
        cout << "\nMethod applications: " << numCompoundTasks << endl;
        cout << "log P(N | N^g) = " << logProb << endl;
        cout << "P(N | N^g) = " << exp(logProb) << endl;
    }

    return logProb;
}

// ============================================================================
// STAGE II: EXECUTABLE LINEARIZATION PROBABILITY P(π | N, s_0)
// ============================================================================

// Distinct actions of the unexecuted steps that have no unexecuted predecessor and whose action is
// applicable in the state: the paper's A_t (Sec. 3.2), of which |A_t| counts the distinct actions.
// With steps, the step indices behind them.
set<int> availableActions(Model* htn, const PlanSteps& s, const vector<char>& done,
                          const unordered_set<int>& state, vector<int>* steps = nullptr) {
    set<int> actions;
    map<int, bool> applicable;
    for (size_t i = 0; i < s.action.size(); i++) {
        if (done[i]) continue;
        bool ready = true;
        for (int p : s.preds[i]) {
            if (!done[p]) {
                ready = false;
                break;
            }
        }
        if (!ready) continue;
        auto known = applicable.find(s.action[i]);
        bool ok = known != applicable.end() ? known->second
                                            : (applicable[s.action[i]] = isApplicable(htn, state, s.action[i]));
        if (ok) {
            actions.insert(s.action[i]);
            if (steps) steps->push_back(i);
        }
    }
    return actions;
}

// Depth-first search for a complete linearization of the steps. At each point `rank` lists the
// candidates, best first (it may leave steps out); a choice after which no step can follow while
// steps remain is undone and the next candidate tried. Returns the order, or an empty vector when
// none is found within `budget` expansions. A plan's own order is always a complete
// linearization, so the search only fails on the budget.
using Ranker = function<vector<int>(const vector<char>& done, const unordered_set<int>& state,
                                    const vector<int>& available)>;

vector<int> linearize(Model* htn, const PlanSteps& s, const Ranker& rank, long budget = 200000) {
    size_t n = s.action.size();
    vector<char> done(n, 0);
    struct Frame {
        unordered_set<int> state;
        vector<int> candidates;
        size_t next;
    };
    vector<Frame> stack;
    vector<int> order;
    auto open = [&](unordered_set<int> state) {
        vector<int> steps;
        availableActions(htn, s, done, state, &steps);
        vector<int> candidates = rank(done, state, steps);
        stack.push_back({move(state), move(candidates), 0});
    };
    unordered_set<int> s0;
    for (int i = 0; i < htn->s0Size; i++) s0.insert(htn->s0List[i]);
    open(s0);
    long expansions = 0;
    while (!stack.empty()) {
        if (order.size() == n) return order;
        if (++expansions > budget) return {};
        Frame& f = stack.back();
        if (f.next >= f.candidates.size()) {  // dead end: undo the choice that led here
            stack.pop_back();
            if (!order.empty()) {
                done[order.back()] = 0;
                order.pop_back();
            }
            continue;
        }
        int step = f.candidates[f.next++];
        unordered_set<int> state = f.state;
        applyAction(htn, state, s.action[step]);
        done[step] = 1;
        order.push_back(step);
        open(move(state));
    }
    return {};
}

// The available steps ordered by the size of the next available set, smallest first (ties:
// smaller action id, then earlier step), leaving out steps after which nothing could follow
vector<int> rankByNextSize(Model* htn, const PlanSteps& s, const vector<char>& done,
                           const unordered_set<int>& state, const vector<int>& available) {
    size_t left = count(done.begin(), done.end(), 0);
    vector<tuple<int, int, int>> scored;  // (next size, action, step)
    vector<char> after = done;
    for (int i : available) {
        unordered_set<int> next = state;
        applyAction(htn, next, s.action[i]);
        after[i] = 1;
        int size = availableActions(htn, s, after, next).size();
        after[i] = 0;
        if (size == 0 && left > 1) continue;
        scored.push_back({size, s.action[i], i});
    }
    sort(scored.begin(), scored.end());
    vector<int> out;
    for (const auto& entry : scored) out.push_back(get<2>(entry));
    return out;
}

double computeStage2LogProbability(Model* htn, const PlanSteps& s, const vector<int>& order,
                                   const string& label, bool verbose);

// Greedy approximation of the MOST PROBABLE linearization of a task network:
// same steps and ordering constraints as the given plan, but at each
// step the executed step is chosen (1-step lookahead) to keep the next
// available set as small as possible, backtracking from dead ends. The
// planner's baseline plan is an arbitrary cost-optimal linearization, which for
// long plans is often among the LEAST probable executions — using it as the
// denominator argmax proxy produced likelihood ratios > 1 and spurious superset
// wins at high obs.
double computeGreedyMaxProbLogProbability(Model* htn, const PlanSteps& s,
                                          const string& label,
                                          bool verbose = true) {
    vector<int> order = linearize(htn, s, [&](const vector<char>& done, const unordered_set<int>& state,
                                               const vector<int>& available) {
        return rankByNextSize(htn, s, done, state, available);
    });
    if (order.empty()) {
        cerr << "WARNING [" << label << "]: no complete greedy linearization found; using the planner's order"
             << endl;
        order.resize(s.action.size());
        iota(order.begin(), order.end(), 0);
    }
    double logProb = computeStage2LogProbability(htn, s, order, label, false);

    if (verbose) {
        cout << "\n=== Greedy max-probability linearization (" << label << ") ===" << endl;
        cout << "log P(π_greedy | N, s_0) = " << scientific << logProb << " nats" << endl;
    }

    return logProb;
}

// Returns log P(π | N, s_0) of the steps executed in the given order
double computeStage2LogProbability(Model* htn, const PlanSteps& s, const vector<int>& order,
                                   const string& label, bool verbose = true) {

    if (verbose) {
        cout << "\n=== STAGE II: Executable Linearization (" << label << ") ===" << endl;
        cout << "Computing available sets based on ordering constraints" << endl;
        cout << "Ordering constraints: " << s.constraints << " ordered step pairs" << endl;
        cout << endl;
    }

    // Initialize state from s0
    unordered_set<int> currentState;
    for (int i = 0; i < htn->s0Size; i++) {
        currentState.insert(htn->s0List[i]);
    }

    vector<char> done(s.action.size(), 0);
    double logProb = 0.0;
    int emptyAvailableSteps = 0;
    int selectedNotAvailableSteps = 0;

    for (size_t t = 0; t < order.size(); t++) {
        int step = order[t];
        int selectedAction = s.action[step];
        set<int> availableActionsNow = availableActions(htn, s, done, currentState);

        int applicableCount = availableActionsNow.size();
        if (applicableCount == 0) {
            emptyAvailableSteps++;
            applicableCount = 1; // forced choice; counted and reported below
        } else if (availableActionsNow.find(selectedAction) == availableActionsNow.end()) {
            selectedNotAvailableSteps++;
        }

        double stepProb = 1.0 / applicableCount;
        logProb += log(stepProb);

        if (verbose) {
            cout << "  Step " << (t+1) << ": " << htn->taskNames[selectedAction]
                 << " | |A_" << (t+1) << "| = " << applicableCount
                 << " | P = " << scientific << stepProb << endl;
        }

        // Execute the step
        applyAction(htn, currentState, selectedAction);
        done[step] = 1;
    }

    if (emptyAvailableSteps > 0) {
        cerr << "WARNING [" << label << "]: " << emptyAvailableSteps << "/" << order.size()
             << " steps had an empty available set (ordering or state mismatch); treated as forced choices" << endl;
    }
    if (selectedNotAvailableSteps > 0) {
        cerr << "WARNING [" << label << "]: " << selectedNotAvailableSteps << "/" << order.size()
             << " executed actions were not in the computed available set (model mismatch)" << endl;
    }

    if (verbose) {
        cout << "\nlog P(π | N, s_0) = " << scientific << logProb << " nats" << endl;
        cout << "P(π | N, s_0) = " << scientific << exp(logProb) << endl;
    }

    return logProb;
}

// ============================================================================
// STAGE III: OBSERVATION GENERATION PROBABILITY P(ô | π)
// ============================================================================

double progressPrior(int t, int planLength) {
    return 1.0 / (planLength + 1);
}

double alignmentLikelihoodFullObs(const vector<int>& observations, const vector<int>& planPrefix) {
    if (observations.size() != planPrefix.size()) {
        return 0.0;
    }
    
    for (size_t i = 0; i < observations.size(); i++) {
        if (observations[i] != planPrefix[i]) {
            return 0.0;
        }
    }
    
    return 1.0;
}

double alignmentLikelihoodPartialObs(const vector<int>& observations, 
                                     const vector<int>& planPrefix, 
                                     double pDet) {
    int m = observations.size();
    int n = planPrefix.size();
    
    if (m > n) return 0.0;
    
    // DP table: dp[i][j] = P(ô_{1:i} | π_{1:j})
    vector<vector<double>> dp(m + 1, vector<double>(n + 1, 0.0));
    dp[0][0] = 1.0;
    
    for (int j = 1; j <= n; j++) {
        dp[0][j] = dp[0][j-1] * (1 - pDet);
    }
    
    for (int i = 1; i <= m; i++) {
        for (int j = i; j <= n; j++) {
            double match = 0.0;
            if (observations[i-1] == planPrefix[j-1]) {
                match = dp[i-1][j-1] * pDet;
            }
            double skip = dp[i][j-1] * (1 - pDet);
            dp[i][j] = match + skip;
        }
    }
    
    return dp[m][n];
}

// Returns log P(ô | π); -infinity when the observations cannot be generated
double computeStage3LogProbability(const vector<int>& observations,
                               const vector<int>& plan,
                               bool fullObservability,
                               double pDet,
                               Model* htn,
                               bool verbose = true) {

    if (verbose) {
        cout << "\n=== STAGE III: Observation Generation ===" << endl;
        cout << "Observations: " << observations.size() << " actions" << endl;
        cout << "Plan: " << plan.size() << " actions" << endl;
        cout << "Full observability: " << (fullObservability ? "yes" : "no") << endl;
    }

    if (fullObservability) {
        double progress = progressPrior(observations.size(), plan.size());
        vector<int> planPrefix(plan.begin(), plan.begin() + min(observations.size(), plan.size()));
        double alignment = alignmentLikelihoodFullObs(observations, planPrefix);
        double prob = progress * alignment;

        if (verbose) {
            cout << "P(Execute " << observations.size() << " actions | π) = " << progress << endl;
            cout << "1[π_{1:" << observations.size() << "} = ô] = " << alignment << endl;
            cout << "P(ô | π) = " << prob << endl;
        }

        return prob > 0.0 ? log(prob) : -INFINITY;
    } else {
        double totalProb = 0.0;
        
        if (verbose) {
            cout << "\nMarginalizing over execution progress:" << endl;
        }
        
        for (size_t t = observations.size(); t <= plan.size(); t++) {
            double progress = progressPrior(t, plan.size());
            vector<int> planPrefix(plan.begin(), plan.begin() + t);
            double alignment = alignmentLikelihoodPartialObs(observations, planPrefix, pDet);
            double contribution = progress * alignment;
            totalProb += contribution;
            
            if (verbose && contribution > 1e-10) {
                cout << "  t=" << t << ": P(Execute " << t << " | π) = " << progress 
                     << ", P(ô | π_{1:" << t << "}) = " << alignment 
                     << ", contribution = " << contribution << endl;
            }
        }
        
        if (verbose) {
            cout << "\nP(ô | π) = " << totalProb << endl;
        }

        return totalProb > 0.0 ? log(totalProb) : -INFINITY;
    }
}

// Parse an observation subsequence file: one action per line in "(name a b c)"
// form, converted to the model's "name[a,b,c]" naming. Used for partial
// observability, where the observed actions are a gapped subsequence of the
// plan and must NOT be approximated by a prefix of the numerator plan.
// Returns {-1} on an unmapped action (caller should treat as hard error).
vector<int> parseObservationFile(const string& obsFile, Model* htn, int limit) {
    vector<int> obs;
    ifstream f(obsFile);
    if (!f.is_open()) {
        cerr << "ERROR: cannot open observation file: " << obsFile << endl;
        return {-1};
    }
    string line;
    while (getline(f, line)) {
        size_t a = line.find_first_not_of(" \t\r\n");
        size_t b = line.find_last_not_of(" \t\r\n");
        if (a == string::npos) continue;
        line = line.substr(a, b - a + 1);
        if (line.empty() || line[0] == ';') continue;
        if (line.front() == '(') line.erase(0, 1);
        if (!line.empty() && line.back() == ')') line.pop_back();
        stringstream ss(line);
        string name; ss >> name;
        string arg, args;
        bool first = true;
        while (ss >> arg) {
            if (first) { args = arg; first = false; }
            else args += "," + arg;
        }
        string canonical = args.empty() ? name : (name + "[" + args + "]");
        int id = findTaskId(htn, canonical);
        if (id < 0 || id >= htn->numActions) {
            cerr << "ERROR: observed action \"" << canonical << "\" (from " << obsFile
                 << ") not found as a primitive action in model" << endl;
            return {-1};
        }
        obs.push_back(id);
        if (limit > 0 && (int)obs.size() >= limit) break;
    }
    return obs;
}

// Tier 3 (partial observability): rebuild the observation-consistent plan into
// each hypothesis's MOST FAVORABLE valid execution — observed steps stay in
// observation order, scheduled as early as possible; unobserved steps are
// deferred past the last observation whenever ordering constraints and
// executability allow. The planner's plan interleaves unobserved actions
// arbitrarily, which forces them to be scored as sensor misses (×(1-p_det))
// even when a valid deferred placement would let them be "not executed yet".
// The observed steps are those of the leftmost embedding of the observations
// into the plan. The search backtracks from dead ends; it returns the new order
// of the steps, or the planner's order on any failure (with a warning), so
// behaviour degrades to the previous semantics rather than corrupting the result.
vector<int> rearrangeMostFavorablePlacement(Model* htn, const PlanSteps& s,
                                            const vector<int>& observations,
                                            int* unobsBeforeLastObs_orig,
                                            int* unobsBeforeLastObs_new) {
    size_t n = s.action.size();
    size_t m = observations.size();
    vector<int> planOrder(n);
    iota(planOrder.begin(), planOrder.end(), 0);

    // the observed step of each observation: leftmost embedding into the plan
    vector<int> observedStep;
    vector<char> isObserved(n, 0);
    for (size_t i = 0; i < n && observedStep.size() < m; i++) {
        if (s.action[i] == observations[observedStep.size()]) {
            observedStep.push_back(i);
            isObserved[i] = 1;
        }
    }
    if (observedStep.size() < m) {
        cerr << "WARNING [tier3]: observations are not a subsequence of the numerator plan; "
             << "keeping the planner's placement" << endl;
        return planOrder;
    }

    // diagnostic: unobserved actions before the last observed action, original
    if (unobsBeforeLastObs_orig) {
        *unobsBeforeLastObs_orig = m ? observedStep.back() + 1 - (int)m : 0;
    }

    // the steps that must come before an observed step (transitively)
    map<int, set<int>> ancestorsOf;
    auto ancestors = [&](int step) -> const set<int>& {
        auto known = ancestorsOf.find(step);
        if (known != ancestorsOf.end()) return known->second;
        set<int> seen;
        vector<int> stack(s.preds[step].begin(), s.preds[step].end());
        while (!stack.empty()) {
            int p = stack.back();
            stack.pop_back();
            if (seen.insert(p).second) stack.insert(stack.end(), s.preds[p].begin(), s.preds[p].end());
        }
        return ancestorsOf[step] = seen;
    };

    vector<int> result = linearize(htn, s, [&](const vector<char>& done, const unordered_set<int>& state,
                                                const vector<int>& available) {
        size_t obsPtr = 0;  // observed steps run in order, so the done ones are a prefix
        while (obsPtr < m && done[observedStep[obsPtr]]) obsPtr++;
        if (obsPtr == m) {
            // observations all placed: schedule the deferred tail, preferring
            // choices that keep the next available set small (probable tail)
            return rankByNextSize(htn, s, done, state, available);
        }
        // schedule the next observed step as early as possible; else an
        // unobserved step, preferring one the observed step has to wait for
        int target = observedStep[obsPtr];
        const set<int>& needed = ancestors(target);
        vector<int> sorted = available;
        sort(sorted.begin(), sorted.end(), [&](int a, int b) {
            return s.action[a] != s.action[b] ? s.action[a] < s.action[b] : a < b;
        });
        vector<int> out;
        if (find(sorted.begin(), sorted.end(), target) != sorted.end()) out.push_back(target);
        for (int i : sorted) if (!isObserved[i] && needed.count(i)) out.push_back(i);
        for (int i : sorted) if (!isObserved[i] && !needed.count(i)) out.push_back(i);
        return out;
    });
    if (result.empty()) {
        cerr << "WARNING [tier3]: no rearrangement found; keeping the planner's placement" << endl;
        return planOrder;
    }

    if (unobsBeforeLastObs_new) {
        size_t oi = 0, lastObsPos = 0;
        for (size_t i = 0; i < result.size() && oi < m; i++) {
            if (s.action[result[i]] == observations[oi]) { oi++; lastObsPos = i; }
        }
        if (oi < m) {
            cerr << "WARNING [tier3]: verification re-embedding failed; "
                 << "keeping the planner's placement" << endl;
            return planOrder;
        }
        *unobsBeforeLastObs_new = m ? (int)lastObsPos + 1 - (int)m : 0;
    }

    return result;
}

// ============================================================================
// MAIN: NORMALIZED LIKELIHOOD COMPUTATION
// ============================================================================

int main(int argc, char* argv[]) {
    if (argc < 4) {
        cout << "Usage: " << argv[0] 
             << " <model.psas> <observation_plan_log> <baseline_plan_log> [alpha=1.0] [num_obs=all] [full_obs=1] [p_det=0.9]" << endl;
        cout << "\nArguments:" << endl;
        cout << "  model.psas            : Grounded HTN model" << endl;
        cout << "  observation_plan_log  : Log file with plan embedding observations (π^+)" << endl;
        cout << "  baseline_plan_log     : Log file with unconstrained baseline plan (π_base)" << endl;
        cout << "  alpha                 : Inverse temperature for Stage I (default: 1.0)" << endl;
        cout << "  num_obs               : Number of observations to use (default: all)" << endl;
        cout << "  full_obs              : 1 for full observability, 0 for partial (default: 1)" << endl;
        cout << "  p_det                 : Detection probability for partial obs (default: 0.9)" << endl;
        cout << "\nComputes normalized likelihood:" << endl;
        cout << "  P̂(ô | N^g, s_0) ≈ P̃(ô, π^+, N^+ | N^g, s_0) / P̃(N_base, π_base | N^g, s_0)" << endl;
        return 1;
    }
    
    string modelFile = argv[1];
    string observationLogFile = argv[2];
    string baselineLogFile = argv[3];
    double alpha = (argc > 4) ? atof(argv[4]) : 1.0;
    int numObservations = (argc > 5) ? atoi(argv[5]) : -1;
    bool fullObservability = (argc > 6) ? (atoi(argv[6]) != 0) : true;
    double pDet = (argc > 7) ? atof(argv[7]) : 0.9;
    // Optional: file holding the actual observed subsequence (partial obs).
    // When given, Stage III scores these real (gapped) observations instead of
    // slicing a prefix of the numerator plan.
    string obsFile = (argc > 8) ? argv[8] : "";

    cout << "============================================================" << endl;
    cout << "Normalized HTN Goal Recognition Likelihood" << endl;
    cout << "============================================================" << endl;
    cout << "\nInput:" << endl;
    cout << "  Model: " << modelFile << endl;
    cout << "  Observation plan log: " << observationLogFile << endl;
    cout << "  Baseline plan log: " << baselineLogFile << endl;
    cout << "  α (Stage I): " << alpha << endl;
    cout << "  Observability: " << (fullObservability ? "Full" : "Partial") << endl;
    if (!fullObservability) {
        cout << "  p_det: " << pDet << endl;
    }
    
    // Load HTN model
    Model* htn = new Model();
    htn->read(modelFile);
    
    // Parse both plans: their steps and decomposition trees. Fail loudly on
    // unmapped action names: silently dropping them shifts the plan, corrupting
    // every stage's result without any visible symptom. "__"-prefixed names are
    // technical compiler artifacts (method-precondition markers etc.): zero-cost,
    // effect-free, with grounding-specific names. They are projected out of BOTH
    // plans unconditionally — scoring them as decision steps in one plan but not
    // the other (they rarely map across groundings) would asymmetrically deflate
    // that plan's probability.
    PlanLog obsLog = parsePlanLog(observationLogFile);
    if (obsLog.stepIds.empty()) {
        cerr << "Error: No plan found in observation log file" << endl;
        return 1;
    }
    PlanLog baseLog = parsePlanLog(baselineLogFile);
    if (baseLog.stepIds.empty()) {
        cerr << "Error: No plan found in baseline log file" << endl;
        return 1;
    }
    // Keep the two plans' constraints separate: pooling them lets the baseline's
    // ordering constraints leak into scoring the observed plan and vice versa.
    PlanSteps obsSteps, baseSteps;
    if (!buildPlanSteps(htn, obsLog, "observation", obsSteps)) return 2;
    if (!buildPlanSteps(htn, baseLog, "baseline", baseSteps)) return 2;
    const vector<int>& obsPlan = obsSteps.action;
    vector<int> obsOrder(obsPlan.size()), baseOrder(baseSteps.action.size());
    for (size_t i = 0; i < obsOrder.size(); i++) obsOrder[i] = i;
    for (size_t i = 0; i < baseOrder.size(); i++) baseOrder[i] = i;

    cout << "\nObservation plan (π^+): " << obsPlan.size() << " actions"
         << " (projected out " << obsSteps.technical << " technical)" << endl;
    cout << "Baseline plan (π_base): " << baseSteps.action.size() << " actions"
         << " (projected out " << baseSteps.technical << " technical)" << endl;
    
    // Prepare observations
    vector<int> observations;
    if (!obsFile.empty()) {
        // Partial observability: the observed actions are a gapped subsequence
        // of the plan, read from file — not a contiguous prefix of π^+.
        observations = parseObservationFile(obsFile, htn, numObservations);
        if (observations.size() == 1 && observations[0] == -1) {
            return 2;
        }
        numObservations = observations.size();
        cout << "Using " << numObservations << " observed actions from " << obsFile
             << " (partial subsequence)" << endl;
    } else {
        if (numObservations < 0 || numObservations > (int)obsPlan.size()) {
            observations = obsPlan;
            numObservations = obsPlan.size();
        } else {
            observations = vector<int>(obsPlan.begin(), obsPlan.begin() + numObservations);
        }
        cout << "Using " << numObservations << " observations (plan prefix)" << endl;
    }

    // Machine-readable: decomposition steps of each plan found in the model (found/steps).
    const DecompositionMatch& obsMatch = obsSteps.match;
    const DecompositionMatch& baseMatch = baseSteps.match;
    cout << "DECOMPOSITION_MATCH observation=" << obsMatch.found << "/" << obsMatch.steps
         << " baseline=" << baseMatch.found << "/" << baseMatch.steps << endl;
    for (const auto& [label, m] : {make_pair(string("observation"), &obsMatch),
                                   make_pair(string("baseline"), &baseMatch)}) {
        if (m->found < m->steps) {
            cerr << "WARNING: " << (m->steps - m->found) << " of " << m->steps << " decomposition steps of the "
                 << label << " plan are not in the given model (e.g. " << m->missing[0]
                 << "); their Stage I factors and ordering constraints are left out, so that plan scores as less "
                 << "probable than it is. Score each plan in the grounded model it was solved in." << endl;
        }
    }

    // Ordering constraints come from each plan's own decomposition, step by step
    cout << "Ordering constraints from the decomposition trees: observation plan " << obsSteps.constraints
         << " ordered step pairs (" << obsSteps.applied.size() << " method applications), baseline plan "
         << baseSteps.constraints << " (" << baseSteps.applied.size() << ")" << endl;

    // The tiers (added 2026-08-25) push the two plans toward the most probable
    // executions the estimate is defined with (paper, Sec. 3.4): Tier 3 reorders
    // the observation plan, Tier 2 also scores the baseline's steps in a greedy
    // order, Tier 1 floors the denominator at the numerator's Stage I + II. The
    // paper (Sec. 4.1) scores the planner's two plans as they are. Since
    // 2026-12-02 Tiers 2 and 3 are off unless LIKELIHOOD_TIERS=1; Tier 1 always
    // applies.
    const char* tiersEnv = getenv("LIKELIHOOD_TIERS");
    bool tiers = tiersEnv != nullptr && string(tiersEnv) == "1";
    cout << "Tiers 2 and 3: " << (tiers ? "on (LIKELIHOOD_TIERS=1)" : "off (the planner's plans are scored as they are)")
         << endl;

    // Tier 3: under partial observability, replace the planner's arbitrary
    // placement of unobserved actions with the hypothesis's most favorable
    // valid placement (defer past the last observation where possible)
    if (tiers && !fullObservability && !obsFile.empty()) {
        int beforeOrig = -1, beforeNew = -1;
        obsOrder = rearrangeMostFavorablePlacement(htn, obsSteps, observations, &beforeOrig, &beforeNew);
        cout << "TIER3_PLACEMENT unobs_before_last_obs_orig=" << beforeOrig
             << " rearranged=" << beforeNew << endl;
    }
    vector<int> obsExecuted;
    for (int i : obsOrder) obsExecuted.push_back(obsPlan[i]);

    // ========================================================================
    // STEP 1: COMPUTE NUMERATOR P̃(ô, π^+, N^+ | N^g, s_0)
    // ========================================================================

    cout << "\n" << string(60, '=') << endl;
    cout << "STEP 1: Numerator - Observation-Consistent Execution" << endl;
    cout << string(60, '=') << endl;
    double obs_stage1_log = computeStage1LogProbability(obsSteps.applied, true);
    double obs_stage2_log = computeStage2LogProbability(htn, obsSteps, obsOrder, "numerator", true);
    double obs_stage3_log = computeStage3LogProbability(observations, obsExecuted, fullObservability, pDet, htn, true);

    double log_numerator = obs_stage1_log + obs_stage2_log + obs_stage3_log;

    cout << "\nNumerator: log P̃(ô, π^+, N^+ | N^g, s_0) = " << scientific << log_numerator << endl;

    // ========================================================================
    // STEP 2: COMPUTE DENOMINATOR P̃(N_base, π_base | N^g, s_0)
    // ========================================================================

    cout << "\n" << string(60, '=') << endl;
    cout << "STEP 2: Denominator - Baseline Unconstrained Execution" << endl;
    cout << string(60, '=') << endl;

    double base_stage1_log = computeStage1LogProbability(baseSteps.applied, true);
    double base_stage2_planner_log = computeStage2LogProbability(htn, baseSteps, baseOrder, "denominator", true);
    double base_stage2_log = base_stage2_planner_log;
    double base_stage2_greedy_log = NAN;
    if (tiers) {
        // Tier 2: the denominator is defined as the MOST PROBABLE unconstrained
        // execution; approximate its linearization greedily instead of trusting the
        // planner's arbitrary cost-optimal one, and keep whichever scores higher.
        base_stage2_greedy_log = computeGreedyMaxProbLogProbability(htn, baseSteps, "denominator-greedy", true);
        base_stage2_log = max(base_stage2_planner_log, base_stage2_greedy_log);
    }

    double log_denominator = base_stage1_log + base_stage2_log;

    // Tier 1 clamp: the observation-consistent execution is itself one of the
    // unconstrained executions the denominator maximizes over, so the
    // denominator can never be smaller than the numerator without Stage III.
    // This guarantees P̂ = exp(numerator - denominator) * StageIII <= 1.
    // A positive margin means the baseline proxy failed to dominate the
    // observed execution — reported machine-readably to quantify proxy quality.
    double obs_execution_log = obs_stage1_log + obs_stage2_log;
    double clamp_margin = obs_execution_log - log_denominator;
    cout << "TIER1_CLAMP " << (clamp_margin > 0 ? 1 : 0) << " "
         << fixed << setprecision(6) << clamp_margin << endl;
    if (clamp_margin > 0) {
        cout << "Note: observation-consistent execution outscores the baseline" << endl;
        cout << "execution; clamping denominator to it (ratio <= 1 invariant)." << endl;
        log_denominator = obs_execution_log;
    }

    cout << "\nDenominator: log P̃(N*, π* | N^g, s_0) = " << scientific << log_denominator;
    if (tiers) {
        cout << "  (planner: " << base_stage2_planner_log << ", greedy: " << base_stage2_greedy_log << ")";
    } else {
        cout << "  (the planner's baseline plan)";
    }
    cout << endl;

    // ========================================================================
    // STEP 3: COMPUTE NORMALIZED LIKELIHOOD (in log space)
    // ========================================================================

    if (!isfinite(log_denominator)) {
        cerr << "ERROR: denominator probability is zero or invalid (log = "
             << log_denominator << "); cannot normalize" << endl;
        return 3;
    }

    double log_normalized_likelihood = log_numerator - log_denominator;
    double normalized_likelihood = exp(log_normalized_likelihood);

    cout << "\n" << string(60, '=') << endl;
    cout << "FINAL RESULTS" << endl;
    cout << string(60, '=') << endl;
    cout << fixed << setprecision(10);
    cout << "\nNumerator (ô, π^+, N^+):" << endl;
    cout << "  Stage I:   log P(N^+ | N^g)       = " << obs_stage1_log << endl;
    cout << "  Stage II:  log P(π^+ | N^+, s_0)  = " << obs_stage2_log << endl;
    cout << "  Stage III: log P(ô | π^+)         = " << obs_stage3_log << endl;
    cout << "  Sum:       log P̃(ô, π^+, N^+)    = " << scientific << log_numerator << endl;

    cout << "\nDenominator (baseline):" << endl;
    cout << "  Stage I:   log P(N_base | N^g)          = " << fixed << base_stage1_log << endl;
    cout << "  Stage II:  log P(π_base | N_base, s_0)  = " << scientific << base_stage2_log << endl;
    cout << "  Sum:       log P̃(N_base, π_base)       = " << log_denominator << endl;

    cout << "\n" << string(60, '-') << endl;
    cout << "Normalized Likelihood:" << endl;
    cout << "  P̂(ô | N^g, s_0) = " << normalized_likelihood << endl;
    cout << "  log P̂(ô | N^g, s_0) = " << fixed << log_normalized_likelihood << endl;
    cout << string(60, '=') << endl;

    // Machine-readable result line (parsed by compute_posterior.sh; avoids
    // grepping for the unicode P̂ character, which is locale-sensitive)
    cout << "LIKELIHOOD_RESULT " << scientific << setprecision(10) << normalized_likelihood << endl;
    cout << "LOG_LIKELIHOOD_RESULT " << fixed << setprecision(10) << log_normalized_likelihood << endl;

    delete htn;
    return 0;
}


