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
#include "htnModel/Model.h"

using namespace std;
using namespace progression;

// ============================================================================
// UTILITY FUNCTIONS (from compute_full_likelihood.cpp)
// ============================================================================

// Parse plan from log file
vector<string> parsePlanFromLog(const string& logFile) {
    vector<string> plan;
    ifstream file(logFile);
    if (!file.is_open()) {
        cerr << "Error: Cannot open log file: " << logFile << endl;
        return plan;
    }

    string line;
    bool inPlanSection = false;
    
    while (getline(file, line)) {
        if (line.find("==>") != string::npos) {
            inPlanSection = true;
            continue;
        }
        
        if (line.find("<==") != string::npos || line.find("root ") == 0) {
            break;
        }
        
        if (inPlanSection) {
            if (line.find("<abs>") != string::npos || line.find("->") != string::npos) {
                continue;
            }
            
            size_t spacePos = line.find(' ');
            if (spacePos != string::npos) {
                string actionPart = line.substr(spacePos + 1);
                size_t start = actionPart.find_first_not_of(" \t");
                size_t end = actionPart.find_last_not_of(" \t\r\n");
                if (start != string::npos && end != string::npos) {
                    string action = actionPart.substr(start, end - start + 1);
                    if (action.find("->") == string::npos && !action.empty()) {
                        plan.push_back(action);
                    }
                }
            }
        }
    }
    return plan;
}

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

// Helper to find method ID by name and decomposed task
int findMethodId(Model* htn, const string& methodName, int taskId) {
    for (int m = 0; m < htn->numMethods; m++) {
        if (htn->decomposedTask[m] == taskId && htn->methodNames[m] == methodName) {
            return m;
        }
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

// Parse decomposition tree from planner log to get task-method pairs actually used
// Returns map of task name -> number of alternative methods for that task
// Also populates usedMethodIds with the actual method IDs that were used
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

map<string, int> parseDecompositionTreeFromLog(const string& logFile, Model* htn, set<int>* usedMethodIds = nullptr,
                                               DecompositionMatch* match = nullptr) {
    map<string, int> taskMethodCounts;
    map<int, vector<int>> taskToMethods;
    
    // First, build the full task-to-methods mapping from the model
    for (int m = 0; m < htn->numMethods; m++) {
        int taskId = htn->decomposedTask[m];
        taskToMethods[taskId].push_back(m);
    }
    
    ifstream file(logFile);
    if (!file.is_open()) {
        cerr << "Warning: Cannot open log file: " << logFile << endl;
        return taskMethodCounts;
    }
    
    string line;
    bool inDecompTree = false;
    
    while (getline(file, line)) {
        // Look for start of decomposition tree
        if (line.find("root 0") != string::npos) {
            inDecompTree = true;
            continue;
        }
        
        // Look for end of decomposition tree
        if (inDecompTree && line.find("<==") != string::npos) {
            break;
        }
        
        // Parse decomposition lines: "ID TASK -> METHOD ..."
        if (inDecompTree && line.find(" -> ") != string::npos) {
            // Extract task name (between first space and " -> ")
            size_t firstSpace = line.find(' ');
            size_t arrow = line.find(" -> ");
            
            if (firstSpace != string::npos && arrow != string::npos && arrow > firstSpace) {
                string taskName = line.substr(firstSpace + 1, arrow - firstSpace - 1);
                
                // Skip abstract action markers and method preconditions
                if (taskName.find("<abs>") == 0 || taskName.find("__method_precondition") == 0) {
                    continue;
                }
                
                // Extract method name (after " -> ")
                size_t methodStart = arrow + 4;
                size_t methodEnd = line.find(' ', methodStart);
                if (methodEnd == string::npos) methodEnd = line.length();
                string methodName = line.substr(methodStart, methodEnd - methodStart);
                
                // Find this task in the model to get the number of alternative methods
                int taskId = findTaskId(htn, taskName);
                if (match != nullptr) {
                    match->steps++;
                    if (taskId >= 0 && findMethodId(htn, methodName, taskId) >= 0) {
                        match->found++;
                    } else if (match->missing.size() < 2) {
                        match->missing.push_back(taskName + " -> " + methodName.substr(0, 80));
                    }
                }
                if (taskId >= 0 && taskToMethods.find(taskId) != taskToMethods.end()) {
                    int numMethods = taskToMethods[taskId].size();
                    // Only count compound tasks (that have methods), not primitive actions
                    if (numMethods > 0) {
                        taskMethodCounts[taskName] = numMethods;
                        
                        // Track which method was actually used
                        if (usedMethodIds != nullptr) {
                            int usedMethodId = findMethodId(htn, methodName, taskId);
                            if (usedMethodId >= 0) {
                                usedMethodIds->insert(usedMethodId);
                            }
                        }
                    }
                }
            }
        }
    }


    file.close();
    return taskMethodCounts;
}

// Get methods per task (for Stage I) - OLD VERSION, kept for compatibility
map<int, vector<int>> getMethodsPerTask(Model* htn) {
    map<int, vector<int>> taskToMethods;
    for (int m = 0; m < htn->numMethods; m++) {
        int taskId = htn->decomposedTask[m];
        taskToMethods[taskId].push_back(m);
    }
    return taskToMethods;
}

// ============================================================================
// STAGE I: NETWORK DECOMPOSITION PROBABILITY P(N | N^g)
// ============================================================================

// Returns log P(N | N^g); linear-space value only used for display
double computeStage1LogProbability(const map<string, int>& taskMethodCounts, bool verbose = true) {
    double logProb = 0.0;
    int numCompoundTasks = 0;

    if (verbose) {
        cout << "\n=== STAGE I: Network Decomposition ===" << endl;
        cout << "Using uniform method selection: P(m|X) = 1/|M(X)|" << endl;
        cout << endl;
    }

    for (const auto& entry : taskMethodCounts) {
        string taskName = entry.first;
        int numMethods = entry.second;
        double prob = 1.0;
        if (numMethods == 0) {
            continue;
        }
        prob = 1.0 / numMethods;

        if (verbose) {
            cout << "  Task: " << taskName
                 << " | |M(X)| = " << numMethods
                 << " | P(m|X) = " << prob << endl;
        }

        logProb += log(prob);
        numCompoundTasks++;
    }

    if (verbose) {
        cout << "\nCompound tasks with methods: " << numCompoundTasks << endl;
        cout << "log P(N | N^g) = " << logProb << endl;
        cout << "P(N | N^g) = " << exp(logProb) << endl;
    }

    return logProb;
}

// ============================================================================
// STAGE II: EXECUTABLE LINEARIZATION PROBABILITY P(π | N, s_0)
// ============================================================================

set<pair<int,int>> extractOrderingConstraints(Model* htn, const set<int>* methodFilter = nullptr) {
    set<pair<int,int>> orderings;
    
    for (int m = 0; m < htn->numMethods; m++) {
        // Skip methods not in the filter if a filter is provided
        if (methodFilter != nullptr && methodFilter->find(m) == methodFilter->end()) {
            continue;
        }
        
        for (int i = 0; i < htn->numOrderings[m]; i += 2) {
            int beforeIdx = htn->ordering[m][i];
            int afterIdx = htn->ordering[m][i + 1];
            int beforeTask = htn->subTasks[m][beforeIdx];
            int afterTask = htn->subTasks[m][afterIdx];
            orderings.insert({beforeTask, afterTask});
        }
    }
    
    // Compute transitive closure
    bool changed = true;
    while (changed) {
        changed = false;
        set<pair<int,int>> newPairs;

        for (const auto& p1 : orderings) {
            for (const auto& p2 : orderings) {
                if (p1.second == p2.first) {
                    pair<int,int> newPair = {p1.first, p2.second};
                    if (orderings.find(newPair) == orderings.end()) {
                        newPairs.insert(newPair);
                        changed = true;
                    }
                }
            }
        }

        for (const auto& p : newPairs) {
            orderings.insert(p);
        }
    }

    // Constraints are keyed by ground task ID, so a method containing the same
    // action twice (e.g. roast trout < turn trout < roast trout) aliases both
    // occurrences into one node, producing self-loops and symmetric pairs after
    // the closure. Those are artifacts, not real constraints: drop them, or the
    // availability check blocks both actions forever.
    set<pair<int,int>> cleaned;
    int dropped = 0;
    for (const auto& p : orderings) {
        if (p.first == p.second) { dropped++; continue; }
        if (orderings.count({p.second, p.first})) { dropped++; continue; }
        cleaned.insert(p);
    }
    if (dropped > 0) {
        cerr << "WARNING: dropped " << dropped
             << " self/symmetric ordering pairs caused by duplicate actions within a method" << endl;
    }

    return cleaned;
}

// Distinct action types that are applicable and have no unexecuted predecessor
set<int> computeAvailableSet(Model* htn, const map<int,int>& remaining,
                             const unordered_set<int>& state,
                             const set<pair<int,int>>& orderingConstraints) {
    set<int> available;
    for (const auto& rem : remaining) {
        int taskId = rem.first;
        if (rem.second <= 0) continue;

        bool hasUnexecutedPredecessor = false;
        for (const auto& ord : orderingConstraints) {
            if (ord.second == taskId && ord.first != taskId) {
                auto it = remaining.find(ord.first);
                if (it != remaining.end() && it->second > 0) {
                    hasUnexecutedPredecessor = true;
                    break;
                }
            }
        }

        if (!hasUnexecutedPredecessor && isApplicable(htn, state, taskId)) {
            available.insert(taskId);
        }
    }
    return available;
}

// Greedy approximation of the MOST PROBABLE linearization of a task network:
// same action multiset and ordering constraints as the given plan, but at each
// step the executed action is chosen (1-step lookahead) to keep the next
// available set as small as possible. The planner's baseline plan is an
// arbitrary cost-optimal linearization, which for long plans is often among
// the LEAST probable executions — using it as the denominator argmax proxy
// produced likelihood ratios > 1 and spurious superset wins at high obs.
double computeGreedyMaxProbLogProbability(Model* htn, const vector<int>& plan,
                                          const set<pair<int,int>>& orderingConstraints,
                                          const string& label,
                                          bool verbose = true) {
    unordered_set<int> currentState;
    for (int i = 0; i < htn->s0Size; i++) {
        currentState.insert(htn->s0List[i]);
    }

    map<int,int> remaining;
    for (int taskId : plan) {
        if (taskId >= 0 && taskId < htn->numActions) {
            remaining[taskId]++;
        }
    }

    double logProb = 0.0;
    size_t steps = plan.size();
    int emptyAvailableSteps = 0;

    for (size_t t = 0; t < steps; t++) {
        set<int> available = computeAvailableSet(htn, remaining, currentState, orderingConstraints);

        int applicableCount = available.size();
        int chosen = -1;

        if (applicableCount == 0) {
            emptyAvailableSteps++;
            applicableCount = 1;
            // deadlocked by constraint noise: force any remaining action
            for (const auto& rem : remaining) {
                if (rem.second > 0) { chosen = rem.first; break; }
            }
            if (chosen < 0) break; // nothing left at all
        } else {
            // 1-step lookahead: pick the available action minimizing the next
            // available-set size (ties: smaller action id, for determinism)
            int bestNext = INT_MAX;
            for (int a : available) {
                unordered_set<int> nextState = currentState;
                applyAction(htn, nextState, a);
                map<int,int>& rem = remaining;
                rem[a]--;
                int nextSize = (int)computeAvailableSet(htn, rem, nextState, orderingConstraints).size();
                rem[a]++;
                if (nextSize < bestNext) {
                    bestNext = nextSize;
                    chosen = a;
                }
            }
        }

        logProb += log(1.0 / applicableCount);
        applyAction(htn, currentState, chosen);
        auto it = remaining.find(chosen);
        if (it != remaining.end() && it->second > 0) {
            it->second--;
        }
    }

    if (emptyAvailableSteps > 0) {
        cerr << "WARNING [" << label << "]: " << emptyAvailableSteps << "/" << steps
             << " greedy steps had an empty available set; forced arbitrary choices" << endl;
    }

    if (verbose) {
        cout << "\n=== Greedy max-probability linearization (" << label << ") ===" << endl;
        cout << "log P(π_greedy | N, s_0) = " << scientific << logProb << " nats" << endl;
    }

    return logProb;
}

// Returns log P(π | N, s_0)
double computeStage2LogProbability(Model* htn, const vector<int>& plan,
                                const set<pair<int,int>>& orderingConstraints,
                                const string& label,
                                bool verbose = true) {

    if (verbose) {
        cout << "\n=== STAGE II: Executable Linearization (" << label << ") ===" << endl;
        cout << "Computing available sets based on ordering constraints" << endl;
        cout << "Ordering constraints: " << orderingConstraints.size() << endl;
        cout << endl;
    }

    // Initialize state from s0
    unordered_set<int> currentState;
    for (int i = 0; i < htn->s0Size; i++) {
        currentState.insert(htn->s0List[i]);
    }

    // Plans repeat ground actions (within a method or across dishes), so track
    // remaining occurrence counts instead of a set — a set would erase an action
    // after its first occurrence and mis-count every later available set.
    map<int,int> remaining;
    for (int taskId : plan) {
        if (taskId >= 0 && taskId < htn->numActions) {
            remaining[taskId]++;
        }
    }

    double logProb = 0.0;
    int emptyAvailableSteps = 0;
    int selectedNotAvailableSteps = 0;

    for (size_t t = 0; t < plan.size(); t++) {
        int selectedAction = plan[t];

        // Find available actions at this step (distinct remaining action types)
        set<int> availableActions;

        for (const auto& rem : remaining) {
            int taskId = rem.first;
            if (rem.second <= 0) continue;

            // Check 1: Minimal w.r.t. partial order (no unexecuted predecessors)
            bool hasUnexecutedPredecessor = false;
            for (const auto& ord : orderingConstraints) {
                if (ord.second == taskId && ord.first != taskId) {
                    auto it = remaining.find(ord.first);
                    if (it != remaining.end() && it->second > 0) {
                        hasUnexecutedPredecessor = true;
                        break;
                    }
                }
            }

            // Check 2: Applicable in current state
            bool applicable = isApplicable(htn, currentState, taskId);

            if (!hasUnexecutedPredecessor && applicable) {
                availableActions.insert(taskId);
            }
        }

        int applicableCount = availableActions.size();
        if (applicableCount == 0) {
            emptyAvailableSteps++;
            applicableCount = 1; // forced choice; counted and reported below
        } else if (availableActions.find(selectedAction) == availableActions.end()) {
            selectedNotAvailableSteps++;
        }

        double stepProb = 1.0 / applicableCount;
        logProb += log(stepProb);

        if (verbose) {
            cout << "  Step " << (t+1) << ": " << htn->taskNames[selectedAction]
                 << " | |A_" << (t+1) << "| = " << applicableCount
                 << " | P = " << scientific << stepProb << endl;
        }

        // Execute the action
        applyAction(htn, currentState, selectedAction);
        auto it = remaining.find(selectedAction);
        if (it != remaining.end() && it->second > 0) {
            it->second--;
        }
    }

    if (emptyAvailableSteps > 0) {
        cerr << "WARNING [" << label << "]: " << emptyAvailableSteps << "/" << plan.size()
             << " steps had an empty available set (ordering or state mismatch); treated as forced choices" << endl;
    }
    if (selectedNotAvailableSteps > 0) {
        cerr << "WARNING [" << label << "]: " << selectedNotAvailableSteps << "/" << plan.size()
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
// each hypothesis's MOST FAVORABLE valid execution — observed actions stay in
// observation order, scheduled as early as possible; unobserved actions are
// deferred past the last observation whenever ordering constraints and
// executability allow. The planner's plan interleaves unobserved actions
// arbitrarily, which forces them to be scored as sensor misses (×(1-p_det))
// even when a valid deferred placement would let them be "not executed yet".
// Returns the rearranged plan, or the original plan on any failure (with a
// warning), so behaviour degrades to the previous semantics rather than
// corrupting the result.
vector<int> rearrangeMostFavorablePlacement(Model* htn, const vector<int>& plan,
                                            const vector<int>& observations,
                                            const set<pair<int,int>>& orderingConstraints,
                                            int* unobsBeforeLastObs_orig,
                                            int* unobsBeforeLastObs_new) {
    size_t n = plan.size();
    size_t m = observations.size();

    // Occurrence bookkeeping per action id: how many occurrences of this id
    // must be scheduled as observed (in observation order) vs unobserved.
    map<int,int> remainingObs, remainingUnobs, remainingTotal;
    for (int a : plan) remainingTotal[a]++;
    {
        // leftmost embedding of observations into the plan determines the
        // observed-occurrence multiset
        map<int,int> tmp = remainingTotal;
        size_t oi = 0;
        for (size_t i = 0; i < n && oi < m; i++) {
            if (plan[i] == observations[oi]) oi++;
        }
        if (oi < m) {
            cerr << "WARNING [tier3]: observations are not a subsequence of the numerator plan; "
                 << "keeping the planner's placement" << endl;
            return plan;
        }
        for (size_t j = 0; j < m; j++) remainingObs[observations[j]]++;
        for (const auto& e : remainingTotal) {
            remainingUnobs[e.first] = e.second - (remainingObs.count(e.first) ? remainingObs[e.first] : 0);
            if (remainingUnobs[e.first] < 0) {
                cerr << "WARNING [tier3]: observation multiset exceeds plan multiset; "
                     << "keeping the planner's placement" << endl;
                return plan;
            }
        }
    }

    // diagnostic: unobserved actions before the last observed action, original
    if (unobsBeforeLastObs_orig) {
        size_t oi = 0, lastObsPos = 0;
        for (size_t i = 0; i < n && oi < m; i++) {
            if (plan[i] == observations[oi]) { oi++; lastObsPos = i; }
        }
        *unobsBeforeLastObs_orig = (int)lastObsPos + 1 - (int)m;
    }

    unordered_set<int> state;
    for (int i = 0; i < htn->s0Size; i++) state.insert(htn->s0List[i]);

    vector<int> result;
    result.reserve(n);
    size_t obsPtr = 0;

    for (size_t step = 0; step < n; step++) {
        set<int> available = computeAvailableSet(htn, remainingTotal, state, orderingConstraints);
        if (available.empty()) {
            cerr << "WARNING [tier3]: rearrangement deadlocked at step " << step
                 << "; keeping the planner's placement" << endl;
            return plan;
        }

        int chosen = -1;
        bool asObserved = false;

        if (obsPtr < m && available.count(observations[obsPtr]) &&
            remainingObs[observations[obsPtr]] > 0) {
            // schedule the next observed action as early as possible
            chosen = observations[obsPtr];
            asObserved = true;
        } else if (obsPtr < m) {
            // must unblock the next observation: schedule an unobserved action,
            // preferring a known ordering-predecessor of it
            int target = observations[obsPtr];
            for (int a : available) {
                if (remainingUnobs[a] > 0 && orderingConstraints.count({a, target})) {
                    chosen = a; break;
                }
            }
            if (chosen < 0) {
                for (int a : available) {
                    if (remainingUnobs[a] > 0) { chosen = a; break; }
                }
            }
            if (chosen < 0) {
                cerr << "WARNING [tier3]: only out-of-order observed occurrences available; "
                     << "keeping the planner's placement" << endl;
                return plan;
            }
        } else {
            // observations all placed: schedule the deferred tail, preferring
            // choices that keep the next available set small (probable tail)
            int bestNext = INT_MAX;
            for (int a : available) {
                if (remainingTotal[a] <= 0) continue;
                unordered_set<int> ns = state;
                applyAction(htn, ns, a);
                remainingTotal[a]--;
                int sz = (int)computeAvailableSet(htn, remainingTotal, ns, orderingConstraints).size();
                remainingTotal[a]++;
                if (sz < bestNext) { bestNext = sz; chosen = a; }
            }
        }

        if (chosen < 0) {
            cerr << "WARNING [tier3]: no schedulable action at step " << step
                 << "; keeping the planner's placement" << endl;
            return plan;
        }

        result.push_back(chosen);
        applyAction(htn, state, chosen);
        remainingTotal[chosen]--;
        if (asObserved) { remainingObs[chosen]--; obsPtr++; }
        else if (remainingUnobs[chosen] > 0) remainingUnobs[chosen]--;
        else if (remainingObs[chosen] > 0) {
            // consumed an occurrence reserved for a (later) observation of the
            // same id — the leftmost re-matching below still validates this
            remainingObs[chosen]--;
        }
    }

    if (obsPtr < m) {
        cerr << "WARNING [tier3]: rearranged plan dropped observations; "
             << "keeping the planner's placement" << endl;
        return plan;
    }

    if (unobsBeforeLastObs_new) {
        size_t oi = 0, lastObsPos = 0;
        for (size_t i = 0; i < result.size() && oi < m; i++) {
            if (result[i] == observations[oi]) { oi++; lastObsPos = i; }
        }
        if (oi < m) {
            cerr << "WARNING [tier3]: verification re-embedding failed; "
                 << "keeping the planner's placement" << endl;
            return plan;
        }
        *unobsBeforeLastObs_new = (int)lastObsPos + 1 - (int)m;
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
    
    // Parse observation plan (π^+)
    vector<string> obsPlanStrings = parsePlanFromLog(observationLogFile);
    if (obsPlanStrings.empty()) {
        cerr << "Error: No plan found in observation log file" << endl;
        return 1;
    }
    
    // Fail loudly on unmapped action names: silently dropping them shifts the
    // plan, corrupting every stage's result without any visible symptom.
    // "__"-prefixed names are technical compiler artifacts (method-precondition
    // markers etc.): zero-cost, effect-free, with grounding-specific names.
    // They are projected out of BOTH plans unconditionally — scoring them as
    // decision steps in one plan but not the other (they rarely map across
    // groundings) would asymmetrically deflate that plan's probability.
    int obsTechnical = 0;
    vector<int> obsPlan;
    for (const string& actionStr : obsPlanStrings) {
        if (actionStr.rfind("__", 0) == 0) {
            obsTechnical++;
            continue;
        }
        int actionId = findTaskId(htn, actionStr);
        if (actionId < 0) {
            cerr << "ERROR: action \"" << actionStr
                 << "\" from observation plan log not found in model" << endl;
            return 2;
        }
        if (actionId >= htn->numActions) {
            cerr << "ERROR: \"" << actionStr << "\" from observation plan log is not a primitive action" << endl;
            return 2;
        }
        obsPlan.push_back(actionId);
    }

    // Parse baseline plan (π_base)
    vector<string> basePlanStrings = parsePlanFromLog(baselineLogFile);
    if (basePlanStrings.empty()) {
        cerr << "Error: No plan found in baseline log file" << endl;
        return 1;
    }

    int baseTechnical = 0;
    vector<int> basePlan;
    for (const string& actionStr : basePlanStrings) {
        if (actionStr.rfind("__", 0) == 0) {
            baseTechnical++;
            continue;
        }
        int actionId = findTaskId(htn, actionStr);
        if (actionId < 0) {
            cerr << "ERROR: action \"" << actionStr
                 << "\" from baseline plan log not found in model" << endl;
            return 2;
        }
        if (actionId >= htn->numActions) {
            cerr << "ERROR: \"" << actionStr << "\" from baseline plan log is not a primitive action" << endl;
            return 2;
        }
        basePlan.push_back(actionId);
    }
    
    cout << "\nObservation plan (π^+): " << obsPlan.size() << " actions"
         << " (projected out " << obsTechnical << " technical)" << endl;
    cout << "Baseline plan (π_base): " << basePlan.size() << " actions"
         << " (projected out " << baseTechnical << " technical)" << endl;
    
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
    
    // Parse decomposition trees to get task-method counts and track used methods.
    // Keep the two plans' method sets separate: pooling them lets the baseline's
    // ordering constraints leak into scoring the observed plan and vice versa.
    set<int> obsUsedMethodIds;
    set<int> baseUsedMethodIds;
    DecompositionMatch obsMatch, baseMatch;
    map<string, int> obsTaskMethodCounts =
        parseDecompositionTreeFromLog(observationLogFile, htn, &obsUsedMethodIds, &obsMatch);
    map<string, int> baseTaskMethodCounts =
        parseDecompositionTreeFromLog(baselineLogFile, htn, &baseUsedMethodIds, &baseMatch);

    // Machine-readable: decomposition steps of each plan found in the model (found/steps).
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

    cout << "Extracting ordering constraints (observation plan: " << obsUsedMethodIds.size()
         << " methods, baseline plan: " << baseUsedMethodIds.size()
         << " methods, out of " << htn->numMethods << " total)..." << endl;
    set<pair<int,int>> obsOrderingConstraints = extractOrderingConstraints(htn, &obsUsedMethodIds);
    set<pair<int,int>> baseOrderingConstraints = extractOrderingConstraints(htn, &baseUsedMethodIds);
    cout << "Extraction complete. Observation plan: " << obsOrderingConstraints.size()
         << " constraints, baseline plan: " << baseOrderingConstraints.size() << " constraints." << endl;

    // Tier 3: under partial observability, replace the planner's arbitrary
    // placement of unobserved actions with the hypothesis's most favorable
    // valid placement (defer past the last observation where possible)
    if (!fullObservability && !obsFile.empty()) {
        int beforeOrig = -1, beforeNew = -1;
        vector<int> rearranged = rearrangeMostFavorablePlacement(
            htn, obsPlan, observations, obsOrderingConstraints, &beforeOrig, &beforeNew);
        cout << "TIER3_PLACEMENT unobs_before_last_obs_orig=" << beforeOrig
             << " rearranged=" << beforeNew << endl;
        obsPlan = rearranged;
    }

    // ========================================================================
    // STEP 1: COMPUTE NUMERATOR P̃(ô, π^+, N^+ | N^g, s_0)
    // ========================================================================

    cout << "\n" << string(60, '=') << endl;
    cout << "STEP 1: Numerator - Observation-Consistent Execution" << endl;
    cout << string(60, '=') << endl;
    double obs_stage1_log = computeStage1LogProbability(obsTaskMethodCounts, true);
    double obs_stage2_log = computeStage2LogProbability(htn, obsPlan, obsOrderingConstraints, "numerator", true);
    double obs_stage3_log = computeStage3LogProbability(observations, obsPlan, fullObservability, pDet, htn, true);

    double log_numerator = obs_stage1_log + obs_stage2_log + obs_stage3_log;

    cout << "\nNumerator: log P̃(ô, π^+, N^+ | N^g, s_0) = " << scientific << log_numerator << endl;

    // ========================================================================
    // STEP 2: COMPUTE DENOMINATOR P̃(N_base, π_base | N^g, s_0)
    // ========================================================================

    cout << "\n" << string(60, '=') << endl;
    cout << "STEP 2: Denominator - Baseline Unconstrained Execution" << endl;
    cout << string(60, '=') << endl;

    // Use pre-parsed baseline task-method counts
    double base_stage1_log = computeStage1LogProbability(baseTaskMethodCounts, true);
    double base_stage2_planner_log = computeStage2LogProbability(htn, basePlan, baseOrderingConstraints, "denominator", true);
    // Tier 2: the denominator is defined as the MOST PROBABLE unconstrained
    // execution; approximate its linearization greedily instead of trusting the
    // planner's arbitrary cost-optimal one, and keep whichever scores higher.
    double base_stage2_greedy_log = computeGreedyMaxProbLogProbability(htn, basePlan, baseOrderingConstraints, "denominator-greedy", true);
    double base_stage2_log = max(base_stage2_planner_log, base_stage2_greedy_log);

    double log_denominator = base_stage1_log + base_stage2_log;

    // Tier 1 clamp: the observation-consistent execution is itself one of the
    // unconstrained executions the denominator maximizes over, so the
    // denominator can never be smaller than the numerator without Stage III.
    // This guarantees P̂ = exp(numerator - denominator) * StageIII <= 1.
    // A positive margin means the greedy argmax proxy failed to dominate the
    // observed execution — reported machine-readably to quantify proxy quality.
    double obs_execution_log = obs_stage1_log + obs_stage2_log;
    double clamp_margin = obs_execution_log - log_denominator;
    cout << "TIER1_CLAMP " << (clamp_margin > 0 ? 1 : 0) << " "
         << fixed << setprecision(6) << clamp_margin << endl;
    if (clamp_margin > 0) {
        cout << "Note: observation-consistent execution outscores both denominator" << endl;
        cout << "linearizations; clamping denominator to it (ratio <= 1 invariant)." << endl;
        log_denominator = obs_execution_log;
    }

    cout << "\nDenominator: log P̃(N*, π* | N^g, s_0) = " << scientific << log_denominator
         << "  (planner: " << base_stage2_planner_log
         << ", greedy: " << base_stage2_greedy_log << ")" << endl;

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


