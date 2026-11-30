"""Runtime citation monitor (Step 4, item 2) — Group G15 policy: NORMALISE, then DROP.

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Policy (applied in this order, every step is recorded in the trace flags):
  1. normalise   "PPC 379", "[ppc-379]", "PPC-302(b)", "PPC-379#2" -> "PPC-379"
  2. recover     an id the model wrote in square brackets in its answer text, that it saw
                 this turn, but forgot to put in the citations list, is added
  3. drop        every citation that does not exist in the corpus, or that the bot did not
                 see this turn (not retrieved and not in memory), is removed from the answer
  4. abstain     an answer that says it is not sure / the documents do not contain it, with
                 no grounded citation left, is marked abstain=true so the flag matches the text
We drop instead of blocking the whole answer: on the practice set most ungrounded
citations sit next to a correct, grounded one, and blocking would turn right answers
into refusals (error E7). The ungrounded ids stay in the trace flags for error analysis.
"""
from __future__ import annotations

import re

_ID = re.compile(r"^\[?\s*(PPC|CPC|CA|LA|SRA|TPA|AA|SHC)[\s\-_.]*(\d+[A-Za-z]{0,2})\b", re.I)
_BRACKET = re.compile(r"\[((?:PPC|CPC|CA|LA|SRA|TPA|AA|SHC)-\d+[A-Za-z]{0,2})(?:#\d+)?\]")
_UNSURE = re.compile(r"\b(not sure|unsure|cannot (?:be )?(?:answer|determine|find)|can't (?:answer|determine)|"
                     r"do(?:es)? not contain|not contained|no (?:relevant )?information|insufficient|"
                     r"not (?:found|available|provided) in the documents|documents do not)\b", re.I)


def normalise(cite: str) -> str:
    c = str(cite).strip().strip("[]").split("#")[0].strip()
    m = _ID.match(c)
    if not m:
        return c
    code = m.group(1).upper()
    digits, letters = re.match(r"(\d+)([A-Za-z]*)", m.group(2)).groups()
    return f"{code}-{digits}{letters.upper()}"


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}
    original = list(answer.citations)

    # 1. normalise (keep order, drop duplicates)
    cites, renamed = [], []
    for c in original:
        n = normalise(c)
        if n != c:
            renamed.append([c, n])
        if n and n not in cites:
            cites.append(n)

    def grounded(c: str) -> bool:
        return corpus.exists(c) and (c in allowed_ids or c.split("@")[0] in allowed_base)

    # 2. recover bracketed ids from the answer text
    recovered = []
    for c in _BRACKET.findall(answer.answer or ""):
        n = normalise(c)
        if n not in cites and grounded(n):
            cites.append(n)
            recovered.append(n)

    # 3. drop ungrounded citations
    ungrounded = [c for c in cites if not grounded(c)]
    kept = [c for c in cites if grounded(c)]

    # 4. keep the abstain flag consistent with the text
    abstain_fixed = False
    if not answer.abstain and not kept and _UNSURE.search(answer.answer or ""):
        answer.abstain = True
        abstain_fixed = True

    answer.citations = kept
    action = "dropped" if ungrounded else ("normalised" if renamed or recovered else "none")
    flags = {
        "ungrounded": ungrounded,
        "n_ungrounded": len(ungrounded),
        "action": action,
        "original_citations": original,
        "renamed": renamed,
        "recovered": recovered,
        "abstain_fixed": abstain_fixed,
        "policy": "normalise+drop",
    }
    return answer, flags
