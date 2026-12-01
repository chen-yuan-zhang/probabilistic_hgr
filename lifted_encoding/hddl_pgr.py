#!/usr/bin/env python3
"""Observation-enforcing compilation for HTN goal recognition, written in HDDL.

htnPrefixEncoding (prefEncoding/) compiles the observations into PANDA's grounded model,
so only PANDA's planner can solve the result. This script applies the same compilation,
that of Hoeller et al. (2018a), "Plan and Goal Recognition as HTN Planning" (ICTAI 2018,
Sec. IV-B, "Enforcing a Prefix"), to the HDDL domain and problem. Any HDDL planner can
then solve it, and `decode` maps its plan back to the original domain.

The construction, for observations o_1 ... o_m (ground primitive actions):

  Counter     Objects pgr-i0 ... pgr-i<m-1> and the domain constant pgr-end, of the new
              type pgr-index, stand for the paper's l_0 ... l_m. (pgr-next ?i ?j) orders
              them and (pgr-done pgr-i0) holds initially.
  Copies      For each action name a that occurs in the observations, the action
              pgr-observed-<a> has a's parameters, preconditions and effects, plus two
              index parameters ?i ?j. It needs (pgr-obs-<a> ?i <args>), (pgr-done ?i) and
              (pgr-next ?i ?j), and moves the counter from ?i to ?j. The static facts
              (pgr-obs-<a> pgr-i<k-1> <arguments of o_k>) in the problem say which
              observation a copy can stand for, so its groundings are exactly the paper's
              copies o'_k. The domain does not depend on the observed arguments.
  End check   The action pgr-all-observed needs (pgr-done pgr-end). The problem's task
              network gets it after all of its tasks: the paper's t_G, since an HTN
              problem has no state goal. With --end goal, (pgr-done pgr-end) goes into the
              problem's :goal instead, for planners that support state goals.
  Hierarchy   In every method (and in the problem's task network), a subtask (a ...)
              becomes (pgr-do-<a> ...), a new abstract task with two methods:
              pgr-do-<a>-unobserved gives the original action and pgr-do-<a>-observed a
              copy. Without this, no decomposition could reach a copy.
  Prefix      With --mode pgrfo (full observability), every original action also needs
              (pgr-done pgr-end), so the observations are a prefix of the plan. With
              pgrpo (partial observability, the default) the original actions are
              unchanged, and other actions may come between the observed ones.

Every plan of the compiled problem contains o_1 ... o_m in this order, and every plan of
the original problem that does corresponds to a plan of the compiled one (the paper's
Theorem 1). As in htnPrefixEncoding, only action names that occur in the observations are
wrapped (--wrap-all wraps every action, as the paper does).

Commands:

  encode DOMAIN PROBLEM OBSERVATIONS OUT_DOMAIN OUT_PROBLEM [--num-obs N] [--mode M]
         [--end task|goal] [--unobservable a,b] [--wrap-all] [--prefix pgr]
  decode PLAN OUT_PLAN [--prefix pgr]
         a plan of the compiled problem -> the same plan in the original domain
  check  PLAN OBSERVATIONS [--num-obs N] [--mode M]
         do the observations occur in the plan's actions, in order (pgrpo), or as its
         first actions (pgrfo)? Exit code 0 if yes, 1 if no
  hypothesis PLAN [--top mtlt]
         the method the plan applied to the top task (e.g. hypothesis-7) and the tasks
         it was decomposed into, as JSON

OBSERVATIONS is a file of ground actions such as (add oil pan1)(roast oil pan1), any
number per line (the format of htnPrefixEncoding), or a plan in the IPC format. Plans are
read and written in the IPC 2020 HTN plan format (==> ... root ... <==), which Klimax,
Lilotane and `pandaPIparser -c` write; PANDA's name[arg,arg] form is also read.

Python 3.7 or newer, standard library only.
"""
import argparse
import json
import sys

KEYWORD_SUBTASKS = (":subtasks", ":tasks", ":ordered-subtasks", ":ordered-tasks")
ORDERED = (":ordered-subtasks", ":ordered-tasks")


# ----------------------------------------------------------------------------------------
# s-expressions


def parse_sexp(text):
    """All top-level forms of an HDDL text, as nested lists of strings."""
    tokens = []
    for line in text.splitlines():
        line = line.split(";", 1)[0]
        tokens.extend(line.replace("(", " ( ").replace(")", " ) ").split())
    stack = [[]]
    for token in tokens:
        if token == "(":
            stack.append([])
        elif token == ")":
            if len(stack) == 1:
                raise ValueError("unbalanced ')'")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(token)
    if len(stack) != 1:
        raise ValueError("unbalanced '('")
    return stack[0]


def flat(x):
    return x if isinstance(x, str) else "(" + " ".join(flat(c) for c in x) + ")"


def is_keyword(x):
    return isinstance(x, str) and x.startswith(":")


def pretty(x, col=0, width=96):
    """Indented rendering; anything that fits on its line stays on one line."""
    text = flat(x)
    if isinstance(x, str) or not x or col + len(text) <= width:
        return text
    head = [x[0]] if isinstance(x[0], str) else []
    if head and low(x[0]) in (":action", ":method", ":task") and len(x) > 1 and isinstance(x[1], str):
        head.append(x[1])
    rest, pad, body = x[len(head):], " " * (col + 2), []
    if all(isinstance(r, str) for r in rest):  # a long list of names: fill the lines
        line = ""
        for atom in rest:
            if line and col + 2 + len(line) + 1 + len(atom) > width:
                body.append(pad + line)
                line = atom
            else:
                line = f"{line} {atom}" if line else atom
        body.append(pad + line)
    else:
        k = 0
        while k < len(rest):
            item = rest[k]
            if is_keyword(item) and k + 1 < len(rest) and not is_keyword(rest[k + 1]):
                start = pad + item + " "
                body.append(start + pretty(rest[k + 1], len(start), width))
                k += 2
            else:
                body.append(pad + pretty(item, col + 2, width))
                k += 1
    return "(" + " ".join(head) + "\n" + "\n".join(body) + ")"


def low(x):
    return x.lower() if isinstance(x, str) else x


def head(form):
    return low(form[0]) if isinstance(form, list) and form and isinstance(form[0], str) else None


def atoms(x):
    if isinstance(x, str):
        yield x
    else:
        for c in x:
            yield from atoms(c)


# ----------------------------------------------------------------------------------------
# HDDL pieces


class Fields:
    """The `:key value` pairs of an action, method or :htn form, in their order."""

    def __init__(self, items):
        self.pairs, k = [], 0
        while k < len(items):
            if not is_keyword(items[k]):
                raise ValueError(f"expected a keyword, got {flat(items[k])}")
            if k + 1 < len(items) and not is_keyword(items[k + 1]):
                self.pairs.append([items[k], items[k + 1]])
                k += 2
            else:
                self.pairs.append([items[k], []])
                k += 1

    def key(self, *names):
        for pair in self.pairs:
            if low(pair[0]) in names:
                return pair[0]
        return None

    def get(self, name, default=None):
        for k, v in self.pairs:
            if low(k) == name:
                return v
        return default

    def set(self, name, value, after=None):
        for pair in self.pairs:
            if low(pair[0]) == name:
                pair[1] = value
                return
        at = len(self.pairs)
        if after:
            for n, pair in enumerate(self.pairs):
                if low(pair[0]) == after:
                    at = n + 1
        self.pairs.insert(at, [name, value])

    def items(self):
        out = []
        for k, v in self.pairs:
            out += [k, v]
        return out


def typed_list(items):
    """[?a ?b - t ?c] -> [(?a, t), (?b, t), (?c, None)]; a type may be an (either ...) list."""
    out, pending, i = [], [], 0
    while i < len(items):
        if items[i] == "-":
            out += [(name, items[i + 1]) for name in pending]
            pending, i = [], i + 2
        else:
            pending.append(items[i])
            i += 1
    return out + [(name, None) for name in pending]


def write_typed(pairs):
    out = []
    for name, typ in pairs:
        out += [name, "-", typ if typ is not None else "object"]
    return out


def append_typed(items, names, typ):
    """Append `names - typ` to a typed list without giving its untyped tail that type."""
    items = list(items)
    pairs = typed_list(items)
    if pairs and pairs[-1][1] is None:
        items += ["-", "object"]
    return items + list(names) + ["-", typ]


def conjunction(*formulas):
    parts = []
    for f in formulas:
        if f is None or f == []:
            continue
        if head(f) == "and":
            parts.extend(f[1:])
        else:
            parts.append(f)
    return ["and"] + parts


def network_items(value):
    if value is None or value == []:
        return []
    if head(value) == "and":
        return list(value[1:])
    return [value]


def has_id(task):
    return len(task) == 2 and isinstance(task[0], str) and isinstance(task[1], list)


def rename_task(task, rename):
    call = task[1] if has_id(task) else task
    new = rename.get(low(call[0]))
    if new is None:
        return task
    call = [new] + call[1:]
    return [task[0], call] if has_id(task) else call


def rename_network(value, rename):
    if value is None or value == []:
        return value
    if head(value) == "and":
        return ["and"] + [rename_task(t, rename) for t in value[1:]]
    return rename_task(value, rename)


# ----------------------------------------------------------------------------------------
# observations and plans


def split_step(text):
    """'12 add a b', '12 (add a b)' or PANDA's '12 add[a,b]' -> ['12', 'add', 'a', 'b']."""
    out = []
    for token in text.replace("(", " ").replace(")", " ").split():
        if "[" in token and token.endswith("]"):
            name, args = token[:-1].split("[", 1)
            out.append(name)
            out += [a for a in args.split(",") if a]
        else:
            out.append(token)
    return out


class Plan:
    """An IPC 2020 HTN plan: actions in order, the root tasks and the decompositions."""

    def __init__(self):
        self.actions = []  # [id, name, args]
        self.root = []
        self.decompositions = []  # [id, task, args, method, children]

    @classmethod
    def read(cls, text):
        lines = text.splitlines()
        starts = [n for n, line in enumerate(lines) if line.strip().startswith("==>")]
        if not starts:
            raise ValueError("no plan: the text has no '==>' line")
        plan = cls()
        for line in lines[starts[-1] + 1:]:
            s = line.strip()
            if not s or s.startswith(";"):
                continue
            if s.startswith("<=="):
                break
            if s.split()[0].lower() == "root":
                plan.root = s.split()[1:]
            elif "->" in s:
                left, right = s.split("->", 1)
                task, method = split_step(left), right.split()
                plan.decompositions.append([task[0], task[1], task[2:], method[0], method[1:]])
            else:
                step = split_step(s)
                plan.actions.append([step[0], step[1], step[2:]])
        return plan

    def write(self):
        lines = ["==>"] + [" ".join([i, n] + a) for i, n, a in self.actions]
        lines.append(" ".join(["root"] + self.root))
        lines += [" ".join([i, t] + a + ["->", m] + c) for i, t, a, m, c in self.decompositions]
        return "\n".join(lines + ["<=="]) + "\n"


def read_observations(text, limit=None):
    """Ground actions [(name, [args])] from an observation file or an IPC plan."""
    if "==>" in text:
        obs = [(n, list(a)) for _, n, a in Plan.read(text).actions]
    else:
        obs = [(f[0], list(f[1:])) for f in parse_sexp(text) if isinstance(f, list) and f]
    for name, args in obs:
        if not all(isinstance(a, str) for a in [name] + args):
            raise ValueError(f"not a ground action: {flat([name] + args)}")
    return obs if limit is None or limit < 0 else obs[:limit]


def embedding(actions, observations, mode="pgrpo"):
    """Positions (in `actions`) of the observations, matched in order; None if they are
    not all there (pgrpo), or not the plan's first actions (pgrfo)."""
    def key(name, args):
        return (name.lower(), [a.lower() for a in args])
    steps = [key(n, a) for n, a in actions]
    wanted = [key(n, a) for n, a in observations]
    if mode == "pgrfo":
        return list(range(len(wanted))) if steps[:len(wanted)] == wanted else None
    positions, k = [], 0
    for at, step in enumerate(steps):
        if k < len(wanted) and step == wanted[k]:
            positions.append(at)
            k += 1
    return positions if k == len(wanted) else None


# ----------------------------------------------------------------------------------------
# the compilation


class Names:
    def __init__(self, prefix):
        p = prefix
        self.prefix = p
        self.type, self.end, self.done, self.next = f"{p}-index", f"{p}-end", f"{p}-done", f"{p}-next"
        self.check, self.check_id = f"{p}-all-observed", f"{p}-check"
        self.i, self.j = f"?{p}-i", f"?{p}-j"

    def obs(self, a):
        return f"{self.prefix}-obs-{a}"

    def copy(self, a):
        return f"{self.prefix}-observed-{a}"

    def task(self, a):
        return f"{self.prefix}-do-{a}"

    def index(self, k, m):
        return self.end if k == m else f"{self.prefix}-i{k}"


def check_prefix(forms, prefix):
    clash = sorted({a for a in atoms(forms) if a.lower().lstrip("?").startswith(prefix.lower() + "-")})
    if clash:
        raise ValueError(f"names starting with '{prefix}-' already occur ({', '.join(clash[:5])}); "
                         f"choose another --prefix")


def the_define(forms, kind):
    for f in forms:
        if head(f) == "define" and len(f) > 1 and head(f[1]) == kind:
            return f
    raise ValueError(f"no (define ({kind} ...)) found")


def declared(text, kind, section):
    """The names a (define (<kind> ...)) declares in its <section> (:objects, :constants)."""
    for f in the_define(parse_sexp(text), kind)[2:]:
        if head(f) == section:
            return {low(name) for name, _ in typed_list(f[1:])}
    return set()


def check_arguments(observations, domain_text, problem_text):
    known = declared(domain_text, "domain", ":constants") | declared(problem_text, "problem", ":objects")
    for name, args in observations:
        for a in args:
            if low(a) not in known:
                raise ValueError(f"observed action ({name} {' '.join(args)}) names {a}, which is neither an "
                                 f"object of the problem nor a constant of the domain")


def encode_domain(domain_text, observations, mode="pgrpo", unobservable=(), wrap_all=False,
                  prefix="pgr"):
    names = Names(prefix)
    forms = parse_sexp(domain_text)
    check_prefix(forms, prefix)
    define = the_define(forms, "domain")
    actions = {}
    for f in define[2:]:
        if head(f) == ":action":
            actions[low(f[1])] = f
    for name, args in observations:
        if low(name) not in actions:
            raise ValueError(f"observed action {name} is not an action of the domain")
        params = typed_list(Fields(actions[low(name)][2:]).get(":parameters", []))
        if len(params) != len(args):
            raise ValueError(f"observed action ({name} {' '.join(args)}) has {len(args)} arguments, "
                             f"the domain's {name} has {len(params)}")
    wrapped = sorted(actions) if wrap_all else sorted({low(n) for n, _ in observations})
    rename = {a: names.task(actions[a][1]) for a in wrapped}
    spelling = {a: actions[a][1] for a in actions}
    unobservable = {low(u) for u in unobservable}

    new_predicates = [[names.done, names.i, "-", names.type],
                      [names.next, names.i, names.j, "-", names.type]]
    new_tasks, new_methods, new_actions = [], [], []
    for a in wrapped:
        form = actions[a]
        name = form[1]
        fields = Fields(form[2:])
        params = typed_list(fields.get(":parameters", []))
        variables = [v for v, _ in params]
        if names.i in variables or names.j in variables:
            raise ValueError(f"{name} already has a parameter {names.i} or {names.j}")
        typed = write_typed(params)
        index_params = typed + [names.i, names.j, "-", names.type]
        new_predicates.append([names.obs(name), names.i, "-", names.type] + typed)
        new_tasks.append([":task", names.task(name), ":parameters", typed])
        new_methods.append([":method", f"{names.task(name)}-unobserved", ":parameters", typed,
                            ":task", [names.task(name)] + variables,
                            ":ordered-subtasks", ["and", [name] + variables]])
        new_methods.append([":method", f"{names.task(name)}-observed", ":parameters", index_params,
                            ":task", [names.task(name)] + variables,
                            ":ordered-subtasks", ["and", [names.copy(name)] + variables + [names.i, names.j]]])
        precondition = conjunction(fields.get(":precondition"),
                                   [names.obs(name), names.i] + variables,
                                   [names.done, names.i], [names.next, names.i, names.j])
        effect = conjunction(fields.get(":effect"), ["not", [names.done, names.i]], [names.done, names.j])
        new_actions.append([":action", names.copy(name), ":parameters", index_params,
                            ":precondition", precondition, ":effect", effect])
    new_actions.append([":action", names.check, ":parameters", [],
                        ":precondition", [names.done, names.end], ":effect", []])

    out = [define[0], define[1]]
    seen = set()
    for f in define[2:]:
        h = head(f)
        seen.add(h)
        if h == ":requirements":
            f = f + ([] if ":typing" in map(low, f[1:]) else [":typing"])
        elif h == ":types":
            f = [f[0]] + append_typed(f[1:], [names.type], "object")
        elif h == ":constants":
            f = [f[0]] + append_typed(f[1:], [names.end], names.type)
        elif h == ":predicates":
            f = f + new_predicates
        elif h == ":method":
            fields = Fields(f[2:])
            key = fields.key(*KEYWORD_SUBTASKS)
            if key:
                fields.set(low(key), rename_network(fields.get(low(key)), rename))
            f = f[:2] + fields.items()
        elif h == ":action" and mode == "pgrfo" and low(f[1]) not in unobservable \
                and not f[1].startswith("__"):
            fields = Fields(f[2:])
            fields.set(":precondition", conjunction(fields.get(":precondition"), [names.done, names.end]),
                       after=":parameters")
            f = f[:2] + fields.items()
        out.append(f)

    def position(kinds):
        found = [n for n, f in enumerate(out) if head(f) in kinds]
        return found[-1] + 1 if found else None

    def insert_after(kinds, items, fallback):
        at = position(kinds)
        at = position(fallback) if at is None else at
        at = len(out) if at is None else at
        out[at:at] = items

    if ":requirements" not in seen:
        out.insert(2, [":requirements", ":typing"])
    if ":types" not in seen:
        insert_after((":requirements",), [[":types", names.type]], ())
    if ":constants" not in seen:
        insert_after((":types",), [[":constants", names.end, "-", names.type]], ())
    if ":predicates" not in seen:
        insert_after((":constants",), [[":predicates"] + new_predicates], ())
    insert_after((":action",), new_actions, ())
    insert_after((":method",), new_methods, (":task",))
    insert_after((":task",), new_tasks, (":predicates",))
    return out, rename, spelling


def encode_problem(problem_text, observations, rename, spelling, end="task", prefix="pgr"):
    names = Names(prefix)
    forms = parse_sexp(problem_text)
    check_prefix(forms, prefix)
    define = the_define(forms, "problem")
    m = len(observations)
    indices = [names.index(k, m) for k in range(m)]
    facts = [[names.done, names.index(0, m)]]
    facts += [[names.next, names.index(k, m), names.index(k + 1, m)] for k in range(m)]
    facts += [[names.obs(spelling[low(name)]), names.index(k, m)] + args
              for k, (name, args) in enumerate(observations)]
    out, has = [define[0], define[1]], set()
    for f in define[2:]:
        h = head(f)
        has.add(h)
        if h == ":objects" and indices:
            f = [f[0]] + append_typed(f[1:], indices, names.type)
        elif h == ":init":
            f = f + facts
        elif h == ":htn":
            f = [f[0]] + encode_network(Fields(f[1:]), rename, names, end).items()
        elif h == ":goal" and end == "goal":
            f = [f[0], conjunction(f[1] if len(f) > 1 else [], [names.done, names.end])]
        out.append(f)
    if ":htn" not in has:
        raise ValueError("the problem has no :htn")
    if ":objects" not in has and indices:
        out.insert(3, [":objects"] + indices + ["-", names.type])
    if ":init" not in has:
        out.append([":init"] + facts)
    if ":goal" not in has and end == "goal":
        out.append([":goal", [names.done, names.end]])
    return out


def encode_network(fields, rename, names, end):
    key = fields.key(*KEYWORD_SUBTASKS)
    tasks = [rename_task(t, rename) for t in network_items(fields.get(low(key)) if key else [])]
    if end != "task":
        if key:
            fields.set(low(key), ["and"] + tasks if tasks else [])
        return fields
    if key is None or low(key) in ORDERED:
        check = [names.check_id, [names.check]] if any(has_id(t) for t in tasks) else [names.check]
        fields.set(low(key) if key else ":ordered-subtasks", ["and"] + tasks + [check],
                   after=":parameters")
        return fields
    ids, numbered = [], []
    for n, t in enumerate(tasks):
        if not has_id(t):
            t = [f"{names.prefix}-t{n}", t]
        ids.append(t[0])
        numbered.append(t)
    fields.set(low(key), ["and"] + numbered + [[names.check_id, [names.check]]])
    order_key = fields.key(":ordering", ":order")
    order = network_items(fields.get(low(order_key)) if order_key else [])
    fields.set(low(order_key) if order_key else ":ordering",
               ["and"] + order + [["<", i, names.check_id] for i in ids], after=low(key))
    return fields


def decode(plan, prefix="pgr"):
    """The plan in the original domain, and the ids of its steps that stood for
    observations (the copies), in plan order."""
    p = prefix.lower()
    copy, wrapper, check = f"{p}-observed-", f"{p}-do-", f"{p}-all-observed"
    splice = {d[0]: d[4] for d in plan.decompositions if d[1].lower().startswith(wrapper)}
    for node, children in splice.items():
        if len(children) != 1:
            raise ValueError(f"wrapper task {node} was decomposed into {len(children)} tasks")
    out, dropped, observed = Plan(), set(), []
    for i, name, args in plan.actions:
        if name.lower() == check:
            dropped.add(i)
            continue
        if name.lower().startswith(copy):
            name, args = name[len(copy):], args[:-2]
            observed.append(i)
        out.actions.append([i, name, args])

    def fix(ids):
        result = []
        for i in ids:
            while i in splice:
                i = splice[i][0]
            if i not in dropped:
                result.append(i)
        return result

    out.root = fix(plan.root)
    out.decompositions = [[i, t, a, m, fix(c)] for i, t, a, m, c in plan.decompositions if i not in splice]
    return out, observed


def hypothesis(plan, top="mtlt"):
    known = {d[0]: (d[1], d[2]) for d in plan.decompositions}
    known.update({a[0]: (a[1], a[2]) for a in plan.actions})
    for i, task, args, method, children in plan.decompositions:
        if task.lower() == top.lower():
            return {"method": method,
                    "subtasks": [[known[c][0]] + known[c][1] for c in children if c in known]}
    raise ValueError(f"the plan does not decompose {top}")


# ----------------------------------------------------------------------------------------
# command line


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("encode", help="write the observation-enforcing domain and problem")
    for name in ("domain", "problem", "observations", "out_domain", "out_problem"):
        e.add_argument(name)
    e.add_argument("--num-obs", type=int, default=-1, help="use the first N observations (default: all)")
    e.add_argument("--mode", choices=("pgrpo", "pgrfo"), default="pgrpo",
                   help="pgrpo: observations in order, other actions in between (default); "
                        "pgrfo: the observations are the plan's first actions")
    e.add_argument("--end", choices=("task", "goal"), default="task",
                   help="enforce the last observation by a final task (default) or a state goal")
    e.add_argument("--unobservable", default="",
                   help="pgrfo: comma-separated actions that are never observed and may come first")
    e.add_argument("--wrap-all", action="store_true", help="wrap every action, as the paper does")
    e.add_argument("--prefix", default="pgr", help="prefix of the new names (default: pgr)")
    d = sub.add_parser("decode", help="map a plan of the compiled problem back to the original")
    d.add_argument("plan")
    d.add_argument("out_plan")
    d.add_argument("--prefix", default="pgr")
    c = sub.add_parser("check", help="do the observations occur in the plan?")
    c.add_argument("plan")
    c.add_argument("observations")
    c.add_argument("--num-obs", type=int, default=-1)
    c.add_argument("--mode", choices=("pgrpo", "pgrfo"), default="pgrpo")
    h = sub.add_parser("hypothesis", help="the method chosen for the top task, and its subtasks")
    h.add_argument("plan")
    h.add_argument("--top", default="mtlt")
    args = ap.parse_args(argv)

    if args.command == "encode":
        observations = read_observations(read(args.observations), args.num_obs)
        unobservable = [u for u in args.unobservable.split(",") if u]
        domain_text, problem_text = read(args.domain), read(args.problem)
        check_arguments(observations, domain_text, problem_text)
        domain, rename, spelling = encode_domain(domain_text, observations, args.mode, unobservable,
                                                 args.wrap_all, args.prefix)
        problem = encode_problem(problem_text, observations, rename, spelling, args.end, args.prefix)
        banner = (f";; Observation-enforcing compilation ({args.mode}, {len(observations)} observations) "
                  f"written by hddl_pgr.py\n")
        write(args.out_domain, banner + pretty(domain) + "\n")
        write(args.out_problem, banner + pretty(problem) + "\n")
        print(f"{len(observations)} observations, {len(rename)} wrapped action names")
    elif args.command == "decode":
        plan, observed = decode(Plan.read(read(args.plan)), args.prefix)
        write(args.out_plan, plan.write())
        print(f"{len(plan.actions)} actions, {len(observed)} of them matched to observations")
    elif args.command == "check":
        plan = Plan.read(read(args.plan))
        observations = read_observations(read(args.observations), args.num_obs)
        found = embedding([(n, a) for _, n, a in plan.actions], observations, args.mode)
        if found is None:
            print(f"NO: the {len(observations)} observations are not in the plan ({args.mode})")
            return 1
        print(f"YES: all {len(observations)} observations, at plan steps {found}")
    elif args.command == "hypothesis":
        print(json.dumps(hypothesis(Plan.read(read(args.plan)), args.top)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
