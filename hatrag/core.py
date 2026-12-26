"""Exact (Fraction) model of hierarchical coarse-to-fine retrieval.

Corpus = tuple of documents; document = tuple of chunks;
chunk = (value, fine_score): value >= 0 is the true evidence value
(value > 0 means "gold"), fine_score is what a chunk-level retriever
sees.  A coarse (document-level) score aggregates fine scores.

Policies
--------
flat_topk : rank every chunk by fine score, take top k.
            Reading cost = fine-scan of every chunk.
hier      : rank documents by coarse score, keep top g documents,
            rank their chunks by fine score, take top k.
            Reading cost = 1 coarse scan per document + fine-scan of
            chunks in kept documents.
threshold : keep documents whose coarse score >= tau, then fine top k.
oracle    : top k by true value (upper bound at the same k).

Everything is exact rational arithmetic; censuses enumerate all
assignments of chunk types, no Monte Carlo anywhere.
"""

from fractions import Fraction
from itertools import combinations, product
from math import comb

F = Fraction

# chunk types for the census: (name, value, fine)
GOLD = (1, 2)        # true evidence, moderately scored
DISTRACTOR = (0, 3)  # no evidence, scored above gold
FILLER = (0, 0)      # neither
TYPES = (GOLD, DISTRACTOR, FILLER)


def total_value(docs):
    return sum(v for doc in docs for v, _ in doc)


def _metrics(docs, picked, cost):
    """picked: list of (doc_idx, chunk_idx). Returns dict of Fractions."""
    tv = total_value(docs)
    got = sum(docs[d][c][0] for d, c in picked)
    gold_picked = sum(1 for d, c in picked if docs[d][c][0] > 0)
    return {
        "recall": F(got, tv) if tv else F(1),
        "precision": F(gold_picked, len(picked)) if picked else F(0),
        "value": F(got),
        "cost": F(cost),
        "picked": tuple(picked),
    }


def flat_topk(docs, k):
    flat = [(docs[d][c][1], d, c) for d in range(len(docs))
            for c in range(len(docs[d]))]
    flat.sort(key=lambda t: (-t[0], t[1], t[2]))
    picked = [(d, c) for _, d, c in flat[:k]]
    return _metrics(docs, picked, sum(len(doc) for doc in docs))


def oracle_topk(docs, k):
    flat = [(docs[d][c][0], docs[d][c][1], d, c) for d in range(len(docs))
            for c in range(len(docs[d]))]
    flat.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
    picked = [(d, c) for _, _, d, c in flat[:k]]
    return _metrics(docs, picked, sum(len(doc) for doc in docs))


def coarse_score(doc, agg="mean"):
    scores = sorted((s for _, s in doc), reverse=True)
    if agg == "mean":
        return F(sum(scores), len(scores))
    if agg == "max":
        return F(scores[0])
    if agg == "sum":
        return F(sum(scores))
    if agg == "top2mean":
        top = scores[:2]
        return F(sum(top), len(top))
    raise ValueError(agg)


def _fine_topk_in(docs, kept_docs, k):
    flat = [(docs[d][c][1], d, c) for d in kept_docs
            for c in range(len(docs[d]))]
    flat.sort(key=lambda t: (-t[0], t[1], t[2]))
    return [(d, c) for _, d, c in flat[:k]]


def hier(docs, g, k, agg="mean"):
    order = sorted(range(len(docs)),
                   key=lambda d: (-coarse_score(docs[d], agg), d))
    kept = sorted(order[:g])
    picked = _fine_topk_in(docs, kept, k)
    cost = len(docs) + sum(len(docs[d]) for d in kept)
    m = _metrics(docs, picked, cost)
    m["kept_docs"] = tuple(kept)
    return m


def threshold(docs, tau, k, agg="mean"):
    kept = [d for d in range(len(docs)) if coarse_score(docs[d], agg) >= tau]
    picked = _fine_topk_in(docs, kept, k)
    cost = len(docs) + sum(len(docs[d]) for d in kept)
    m = _metrics(docs, picked, cost)
    m["kept_docs"] = tuple(kept)
    return m


def coarse_cut_gold(docs, g, agg="mean"):
    """True iff some gold chunk sits in a document cut at coarse stage."""
    order = sorted(range(len(docs)),
                   key=lambda d: (-coarse_score(docs[d], agg), d))
    kept = set(order[:g])
    return any(v > 0 for d in range(len(docs)) if d not in kept
               for v, _ in docs[d])


# ---------------------------------------------------------------- census

def census_docs(n_docs=3, per_doc=3):
    """All assignments of TYPES to n_docs x per_doc chunks, >=1 gold."""
    n = n_docs * per_doc
    for assign in product(range(len(TYPES)), repeat=n):
        docs = tuple(
            tuple(TYPES[assign[d * per_doc + c]] for c in range(per_doc))
            for d in range(n_docs))
        if total_value(docs) > 0:
            yield docs


def census_average(policy, n_docs=3, per_doc=3):
    """Average recall/precision/cost + P(coarse cut) over the census.

    policy(docs) -> metrics dict (may carry 'kept_docs').
    """
    tot = {"recall": F(0), "precision": F(0), "cost": F(0), "cut": F(0)}
    count = 0
    for docs in census_docs(n_docs, per_doc):
        m = policy(docs)
        tot["recall"] += m["recall"]
        tot["precision"] += m["precision"]
        tot["cost"] += m["cost"]
        if "kept_docs" in m:
            kept = set(m["kept_docs"])
            if any(v > 0 for d in range(len(docs)) if d not in kept
                   for v, _ in docs[d]):
                tot["cut"] += 1
        count += 1
    return {key: val / count for key, val in tot.items()} | {"count": count}


# ------------------------------------------------- budget DP over the tree

def dp_budget(docs, budget, open_cost):
    """Oracle: choose chunks maximising value s.t.
    sum over opened docs of (open_cost + #chunks taken) <= budget.
    Within a document the t best-value chunks are taken. Exact DP."""
    # dp[cost] = best value after processing some documents
    dp = {0: F(0)}
    for doc in docs:
        values = sorted((v for v, _ in doc), reverse=True)
        prefix = [F(0)]
        for v in values:
            prefix.append(prefix[-1] + v)
        ndp = dict(dp)  # open nothing here
        for cost, val in dp.items():
            for t in range(1, len(doc) + 1):
                nc = cost + open_cost + t
                if nc <= budget:
                    nv = val + prefix[t]
                    if nv > ndp.get(nc, F(-1)):
                        ndp[nc] = nv
        dp = ndp
    return max(dp.values())


def brute_budget(docs, budget, open_cost):
    chunks = [(d, docs[d][c][0]) for d in range(len(docs))
              for c in range(len(docs[d]))]
    best = F(0)
    for r in range(len(chunks) + 1):
        for subset in combinations(chunks, r):
            opened = {d for d, _ in subset}
            cost = open_cost * len(opened) + len(subset)
            if cost <= budget:
                best = max(best, F(sum(v for _, v in subset)))
    return best


def greedy_budget(docs, budget, open_cost):
    """Greedy by fine score, paying open_cost the first time a document
    is touched; skip a chunk if it no longer fits."""
    flat = sorted(((docs[d][c][1], d, c) for d in range(len(docs))
                   for c in range(len(docs[d]))),
                  key=lambda t: (-t[0], t[1], t[2]))
    opened, spent, value = set(), 0, F(0)
    for _, d, c in flat:
        extra = 1 + (0 if d in opened else open_cost)
        if spent + extra <= budget:
            spent += extra
            opened.add(d)
            value += docs[d][c][0]
    return value


# ------------------------------------------------------- multi-hop census

def multihop_census(same_doc, k=4, g=1, agg="mean"):
    """Answer needs evidence pieces A and B (value 1, fine 5 each).
    Corpus 4 docs x 4 chunks; every other chunk is a distractor with
    fine in {0, 6} (census 2^14). A in doc 0; B in doc 0 if same_doc
    else doc 1. Returns P(complete), E[pieces], E[cost] for flat and
    hierarchical policies."""
    policies = {
        "flat": lambda docs: flat_topk(docs, k),
        f"hier_g{g}": lambda docs: hier(docs, g, k, agg),
        "hier_g2": lambda docs: hier(docs, 2, k, agg),
    }
    agg_res = {name: [F(0), F(0), F(0)] for name in policies}
    count = 0
    others = [(d, c) for d in range(4) for c in range(4)
              if not (d == 0 and c == 0)
              and not (c == 1 and d == (0 if same_doc else 1))]
    for mask in range(1 << len(others)):
        grid = [[(0, 0)] * 4 for _ in range(4)]
        grid[0][0] = (1, 5)
        grid[0 if same_doc else 1][1] = (1, 5)
        for i, (d, c) in enumerate(others):
            grid[d][c] = (0, 6 if (mask >> i) & 1 else 0)
        docs = tuple(tuple(row) for row in grid)
        for name, pol in policies.items():
            m = pol(docs)
            agg_res[name][0] += 1 if m["value"] == 2 else 0
            agg_res[name][1] += m["value"]
            agg_res[name][2] += m["cost"]
        count += 1
    return {name: tuple(v / count for v in vals)
            for name, vals in agg_res.items()} | {"count": count}


# ------------------------------------------------------------- verifier

def verifier_accuracy(n_distractors, q, gold_present=True, false_reject=F(0)):
    """Retrieved set: 1 gold (fine 2) + d distractors (fine 3).
    Verifier filters each distractor independently w.p. q and the gold
    w.p. false_reject. Synthesizer answers from the highest-fine
    unfiltered chunk; correct iff that chunk is the gold, i.e. gold
    present, unfiltered, and every distractor filtered."""
    if not gold_present:
        return F(0)
    return (1 - false_reject) * q ** n_distractors


# ------------------------------------------------- adaptive expansion

def adaptive(docs, k, stop, agg="mean"):
    """Open documents in coarse order one at a time; after each, check
    the fine top-k of opened docs. stop='looks' stops when some picked
    chunk has fine >= 3 (looks answered); stop='true' stops when a
    gold chunk is picked (oracle trigger); stop='never' opens all."""
    order = sorted(range(len(docs)),
                   key=lambda d: (-coarse_score(docs[d], agg), d))
    opened = []
    for d in order:
        opened.append(d)
        picked = _fine_topk_in(docs, sorted(opened), k)
        if stop == "looks" and any(docs[a][b][1] >= 3 for a, b in picked):
            break
        if stop == "true" and any(docs[a][b][0] > 0 for a, b in picked):
            break
    picked = _fine_topk_in(docs, sorted(opened), k)
    cost = len(docs) + sum(len(docs[d]) for d in opened)
    m = _metrics(docs, picked, cost)
    m["kept_docs"] = tuple(sorted(opened))
    return m


# ------------------------------------------- concentration / organisation

def concentration_census(n_docs=4, per_doc=4, n_gold=4, g=2, k=4):
    """Place n_gold gold chunks (value 1, fine 2) among n_docs*per_doc
    slots; the rest are mild distractors (value 0, fine 1), so coarse
    mean rises with gold count. Census over all placements: hier
    recall distribution, E[recall], P(recall=1), by partition type."""
    n = n_docs * per_doc
    dist = {}
    by_partition = {}
    total = 0
    for gold_slots in combinations(range(n), n_gold):
        gold = set(gold_slots)
        docs = tuple(
            tuple((1, 2) if d * per_doc + c in gold else (0, 1)
                  for c in range(per_doc))
            for d in range(n_docs))
        r = hier(docs, g, k, "mean")["recall"]
        dist[r] = dist.get(r, 0) + 1
        partition = tuple(sorted(
            (sum(1 for c in range(per_doc) if d * per_doc + c in gold)
             for d in range(n_docs)), reverse=True))
        s, cnt = by_partition.get(partition, (F(0), 0))
        by_partition[partition] = (s + r, cnt + 1)
        total += 1
    expected = sum(r * cnt for r, cnt in dist.items()) / total
    return {
        "dist": {r: F(cnt, total) for r, cnt in sorted(dist.items())},
        "expected": expected,
        "p_full": F(dist.get(F(1), 0), total),
        "by_partition": {p: s / cnt for p, (s, cnt)
                         in sorted(by_partition.items(), reverse=True)},
        "count": total,
    }


# ------------------------------------------------------------- scale law

def coarse_survival(n_docs, g, p):
    """Gold sits in one document; each other document's coarse score
    beats it independently w.p. p (ties broken adversarially).
    P(gold document survives a top-g coarse cut) exact binomial."""
    return sum(F(comb(n_docs - 1, i)) * p ** i * (1 - p) ** (n_docs - 1 - i)
               for i in range(min(g, n_docs)))


def query_error_recall(eps, recall_good, recall_wrong):
    """Query interpretation routes coarse stage to the wrong cluster
    w.p. eps; fine stage within opened documents still works."""
    return (1 - eps) * recall_good + eps * recall_wrong
