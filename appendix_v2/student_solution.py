"""Implement these three public contracts. AI assistance is allowed and disclosed.

Do not import instructor solutions, development labels, or the baseline as your
submission implementation. Generic tools/libraries and changed prompts are allowed.
The baseline notebook runs without this file; submission mode calls every contract.
"""
import re
from collections import Counter
from copy import deepcopy
from docassist.contracts import CacheRequest, fingerprint, render_evidence

class Cache:
    """Part 1: a version-aware embedding/retrieval cache.

    get(request) -> defensive copy or None; put(request,value); clear(kind=None).
    Track numeric hits and misses. Retrieval keys include corpus content identity,
    exact query, chunking and retrieval/encoder settings. Embedding keys identify
    exact encoded input, encoder ID/revision and encoding settings; an unrelated
    corpus edit must NOT invalidate an unchanged input vector. No answer caching.
    Return independent values: callers must not corrupt stored entries by mutation.
    """
    def __init__(self):
        self.entries = {"embedding": {}, "retrieval": {}}
        self.hits = self.misses = 0

    @staticmethod
    def _key(request):
        encoder = (request.encoder_id, request.encoder_revision, request.encoding)
        if request.kind == "embedding":
            # Other documents can change without affecting this input.
            return fingerprint((request.document_input_hash, encoder))
        return fingerprint((request.corpus_fingerprint, request.query,
                            request.chunking, request.retrieval_settings, encoder))

    def get(self, request: CacheRequest):
        bucket = self.entries[request.kind]
        key = self._key(request)
        if key not in bucket:
            self.misses += 1
            return None
        self.hits += 1
        return deepcopy(bucket[key])

    def put(self, request: CacheRequest, value):
        self.entries[request.kind][self._key(request)] = deepcopy(value)

    def clear(self, kind=None):
        for name in (self.entries if kind is None else [kind]):
            self.entries[name].clear()


def _overlaps(a, b):
    if a["doc_id"] != b["doc_id"] or a["version"] != b["version"]:
        return False
    left = max(a["start_word"], b["start_word"])
    right = min(a["end_word"], b["end_word"])
    shorter = min(x["end_word"] - x["start_word"] for x in (a, b))
    return shorter > 0 and right - left >= 0.6 * shorter


def _terms(text):
    stop = {"with", "this", "that", "what", "from", "does", "which", "compare",
            "transformers", "during", "when", "have", "will", "would", "should"}
    return set(re.findall(r"[a-z][a-z0-9_]{3,}", text.lower())) - stop


def pack_context(question, candidates, token_budget, count_tokens):
    """Prefer requested versions and reduce redundancy within the token limit."""
    if token_budget <= 0 or not candidates:
        return []
    versions = set(re.findall(r"\bv?(\d+\.\d+\.\d+)\b", question, re.I))
    # A version explicitly excluded by the question is not a target.
    positive = re.split(r"(?i)do not substitute|rather than|instead of", question)[0]
    versions = {v for v in versions if v in positive}
    query = _terms(question)
    names = {w.lower() for w in re.findall(r"\b[A-Za-z_]\w*", question)
             if re.search(r"[a-z][A-Z]|_", w)}
    pool, relevance = [], {}
    covered, features = set(), {}
    words = re.findall(r"[a-z0-9_]+", question.lower())
    pairs = {a+" "+b for a,b in zip(words, words[1:]) if (a in query or b in query) and len(a+b)>=6}
    for rank, item in enumerate(candidates):
        version = item["version"].lower().removeprefix("v")
        # In this corpus, v4.x snapshots belong to Transformers.
        if (version.startswith("4.") and version not in versions
                and any(v.startswith("4.") for v in versions)):
            continue
        # read() appends neighbors after the initial search. Reconsider them
        # on content, with a bounded preference for the original ranking.
        terms = _terms(item["title"] + " " + item["text"])
        # Retriever.read assigns 1.0 to the anchor and its immediate neighbors.
        # Treat this as a soft signal only (search scores can also equal 1).
        read_bonus = 4 if item.get("score") == 1.0 else 0
        relevance[rank] = (read_bonus + 4 / (rank + 1) + len(query & terms)
                           + 2 * len(names & terms) + 2 * (version in versions))
        # Score exact phrases, including identifiers separated by punctuation.
        haystack = " ".join(re.findall(r"[a-z0-9_]+", item["text"].lower()))
        relevance[rank] += 1.6 * sum(p in haystack for p in pairs)
        if item["doc_id"].startswith("labdesk:") and "labdesk" not in query and "ld-" not in question.lower():
            relevance[rank] -= 6
        # Select complementary aspects of a compound question.
        features[rank] = terms & (query | names)
        if version in versions:
            features[rank].add("version:" + version)
        relevance[rank] += 1.4 * len(query & _terms(item["title"]))
        pool.append((rank, item))

    chosen, texts, ids = [], set(), set()
    counts = Counter()

    def priority(pair):
        rank, item = pair
        novel = features[rank] - covered
        bonus = sum(4 if x.startswith("version:") else 1.45 for x in novel)
        return -relevance[rank] - bonus + 1.6 * counts[item["doc_id"]]

    while pool:
        pair = min(pool, key=priority)
        pool.remove(pair)
        index, item = pair
        text = " ".join(item["text"].split())
        if item["source_id"] in ids or text in texts:
            continue
        if any(_overlaps(item, old) for old in chosen):
            continue
        if count_tokens(render_evidence(chosen + [item])) > token_budget:
            continue
        covered.update(features[index])
        chosen.append(item)
        ids.add(item["source_id"])
        texts.add(text)
        counts[item["doc_id"]] += 1
    return chosen


def _abstain():
    return {"action": "finish", "abstain": True, "citations": [],
            "answer": "I cannot verify the requested information from the available passages within the remaining budget."}


def _policy(state, propose):
    """Retrieve once, then let the model decide how much more evidence it needs."""
    tools = state["remaining_tools"]
    calls = state["remaining_models"]
    previous = state["actions"]
    if calls <= 0:
        return _abstain()
    if not previous:
        if tools <= 0:
            return _abstain()
        return {"action": "search", "query": state["question"]}

    # The runner adds this turn's displayed IDs only inside propose().
    # Reject impossible IDs here; the runner checks actual visibility.
    known = set(state["allowed_source_ids"])
    retrieved = {c["source_id"] for c in state["evidence"]}
    known.update(retrieved)
    correction = "Correct the last validation error. " if state["errors"] else ""
    for left in range(calls, 0, -1):
        if tools <= 0 or left == 1:
            guidance = "Finish now. Cite supporting passages or abstain and explain what is missing."
        else:
            guidance = ("Finish if supported. For a specific gap, search with new terms "
                        "or read a relevant passage's neighbors. Never repeat an action.")
        try:
            action = propose(correction + guidance)
        except ValueError:
            correction = "Return one valid JSON action with exactly the required fields. "
            continue

        kind = action.get("action")
        if kind == "finish":
            refs = action.get("citations", [])
            if (action.get("answer", "").strip() and set(refs) <= known
                    and (refs or action.get("abstain") is True)):
                return action
            correction = "Use only displayed IDs and a nonempty answer. If unsupported, abstain. "
        elif not tools or left == 1:
            correction = "No further tools allowed. "
        elif action in previous:
            correction = "That action was already performed. Choose a different action. "
        elif kind == "read" and action.get("source_id") in retrieved:
            return action
        elif kind == "search" and action.get("query", "").strip():
            return action
        else:
            correction = "Invalid tool or source. Use a new search or finish. "
    return _abstain()


def choose_action(state, propose):
    compact = len(state["actions"]) + state["remaining_tools"] == 1
    def guided(hint):
        size = "Aim for 22-35 words." if compact else "Use up to 55 words."
        if not compact and state["remaining_tools"] and state["remaining_models"] > 1:
            hint += " If one side of a comparison lacks evidence, search specifically for that side using its product name and API."
        return propose(hint + " " + size +
            " Answer each part once. Combine facts from different passages and explain justified implications even when the exact question is not quoted."
            " For comparisons use one clause per option. Match versions and copy exact paths. Separate observations from hypotheses."
            " If a specific fact is unknowable, abstain and say what data is missing."
            " Every finish must include action, abstain, citations (use [] if none), answer.")
    return _policy(state, guided)
