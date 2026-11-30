"""M3: Temporal graph memory (Group G15).

One small graph per conversation, kept in plain Python dicts (no database needed):

    (matter) --occurred_on / fir_on / agreement_on / date_mentioned--> (date YYYY-MM-DD)
    (matter) --concerns-----> (law node, e.g. PPC-379)          user named a section or case
    (matter) --about--------> (topic "theft of a mobile phone")  user described the matter
    (matter) --involves-----> (party "neighbour")
    (matter) --stated-------> (statement, the user's own words)
    (matter) --asked_about--> (missing law, e.g. PPC-714 / "Motor Vehicles Ordinance")
    (law)    --amended_by---> (amendment note, year)            static law layer, law_graph.py
    (case)   --decided_on---> (date), --outcome--> ..., --cites--> (law)

Every edge carries the turn it was written in and a status (active / superseded). A
correction from the user ("sorry, it was 5 March, not 3 March") supersedes the old edge
of the same relation instead of deleting it, so the trace shows both and the prompt
shows only the corrected value (plus a one-line note that it was corrected).

write() stores ONLY what the user said (facts, dates, laws and cases they named). It
never stores the assistant's answers, retrieved documents or tool output.
read() links the new message to the graph, picks the relevant nodes, renders them as
compact text within the memory budget, and returns a retrieval hint (Act + section +
title, topic words, case title) so the fixed BM25 retriever finds the right section.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .base import Memory, MemoryRead
from .law_graph import ACT_NAMES, LawIndex, LawNode, find_dates, law_index, toks

CORRECTION = re.compile(
    r"\b(correction|correct that|actually|sorry|i meant|i mean|mistake|mistaken|not\s+\S+(?:\s+\S+){0,3},?\s+but|"
    r"instead|rather than|wrongly|wrong date|earlier i said|i said .* but|let me correct|update:|changed?)\b", re.I)
REMEMBER = re.compile(r"\b(remember|keep (?:this|it|that)? ?in mind|note (?:this|that)|for later|i will ask)\b", re.I)
PAST_REF = re.compile(r"\b(earlier|before|at the start|i told you|i mentioned|i asked you|remember|my matter|"
                      r"my case|this matter|that matter|previous|above|the rule|the provision|the section|"
                      r"this section|that section|same section|this provision|that provision|the case|this case|"
                      r"that case|it been amended|its amendment|the law i)\b", re.I)
SECTION_PRONOUN = re.compile(r"\b(this|that|the same|the|above|said)\s+(section|provision|rule|law)\b|"
                             r"\bsection i (?:mentioned|named|referred)|\bhas it been\b|\bwas it\b", re.I)
CASE_PRONOUN = re.compile(r"\b(this|that|the same|the above|said)\s+(case|judgment|judgement|appeal|decision)\b", re.I)
AMEND_Q = re.compile(r"amend|substitut|inserted|omitted|version|in force|changed|change|history|added by", re.I)
DATE_Q = re.compile(r"\b(when|date|time|in force|applied|applicable|at that time|on that day)\b", re.I)
TOPIC = re.compile(r"\b(?:about|regarding|concerning|related to|relating to|involving|in respect of)\s+(.+?)(?=[.?!;](?:\s|$)|$)",
                   re.I)
PARTY = re.compile(r"\b(?:involved is|it was|was done by|accused is|other party is|against|by)\s+(?:my|our|the|a|an)\s+"
                   r"((?:[a-z\-]+\s?){1,3}?)(?=[.,;!?]|\s+(?:who|and|on|in|at|from)\b|$)", re.I)
BAD_TOPIC = re.compile(r"^(its|it|this|that|these|those|the same|my file|the section)\b|amendment history|"
                       r"\b(later|earlier)\s*$", re.I)
DATE_REL = [("occurred_on", re.compile(r"happen|occur|incident|took place|stole|theft|took my|was taken|attack|injur|"
                                       r"killed|died|assault|broke|bounced|dishono|cheat|threat|beat|kidnap|"
                                       r"robbed|fraud|fight|accident", re.I)),
            ("fir_on", re.compile(r"\bFIR\b|police|complaint|report(ed)?\b", re.I)),
            ("agreement_on", re.compile(r"agreement|contract|signed|deal|sale deed|lease|mortgage|loan", re.I)),
            ("court_on", re.compile(r"court|hearing|decree|judgment|order|suit|filed", re.I))]
REL_TEXT = {"occurred_on": "date of the incident", "fir_on": "date of the FIR/complaint",
            "agreement_on": "date of the agreement", "court_on": "court date", "date_mentioned": "date mentioned"}


@dataclass
class Edge:
    rel: str
    dst: str
    turn: int
    status: str = "active"
    note: str = ""
    replaced: list = field(default_factory=list)    # values this edge superseded (for corrections)


class SessionGraph:
    def __init__(self):
        self.nodes: dict[str, dict] = {"matter": {"type": "matter"}}
        self.edges: list[Edge] = []

    def add(self, rel: str, dst: str, turn: int, attrs: dict | None = None, note: str = "") -> Edge:
        self.nodes.setdefault(dst, dict(attrs or {}))
        e = Edge(rel, dst, turn, note=note)
        self.edges.append(e)
        return e

    def active(self, *rels: str) -> list[Edge]:
        return [e for e in self.edges if e.status == "active" and (not rels or e.rel in rels)]

    def supersede(self, rels: tuple[str, ...], turn: int) -> list[str]:
        """Mark the latest active edge(s) of these relations superseded; return the old values."""
        cand = [e for e in self.edges if e.status == "active" and e.rel in rels and e.turn < turn]
        if not cand:
            return []
        last_turn = max(e.turn for e in cand)
        old = []
        for e in cand:
            if e.turn == last_turn:
                e.status = "superseded"
                old.append(e.dst)
        return old


class TemporalGraphMemory(Memory):
    code = "M3"
    backend = None
    seed = 13

    def __init__(self, law: LawIndex | None = None, show_all_amendments: bool = True,
                 variant: str | None = None, budget_cap: int | None = None):
        self.graphs: dict[str, SessionGraph] = {}
        self._law = law
        self.show_all_amendments = show_all_amendments
        # Step 5 memory experiment. Unset = the submitted M3. Experiment runs use a separate
        # --group id (G15exp) so they never mix with the submitted results.
        #   QA_M3_VARIANT=nolaw : keep only the user's own facts (no law-node attributes:
        #                         amendment timeline, case facts, "not in collection" notes)
        #   QA_M3_BUDGET=<n>    : use at most n memory tokens (smaller memory size)
        self.variant = (variant if variant is not None else os.environ.get("QA_M3_VARIANT", "full")).lower()
        cap = budget_cap if budget_cap is not None else os.environ.get("QA_M3_BUDGET")
        self.budget_cap = int(cap) if cap else None

    @property
    def law(self) -> LawIndex:
        if self._law is None:
            self._law = law_index()
        return self._law

    # ================================================================== helpers
    def _g(self, sid: str) -> SessionGraph:
        if sid not in self.graphs or self.graphs[sid] is None:
            self.graphs[sid] = SessionGraph()
        return self.graphs[sid]

    def _context_act(self, g: SessionGraph) -> str | None:
        for e in reversed(g.active("concerns")):
            node = self.law.nodes.get(e.dst)
            if node is not None and node.kind == "statute":
                return node.act
        return None

    def _link(self, text: str, g: SessionGraph) -> dict:
        """Entity linking of one user message against the law layer."""
        found, missing, unresolved = self.law.section_refs(text, self._context_act(g))
        cases = self.law.cases_in(text)
        outside = [] if found else self.law.outside_laws(text)
        topic = None
        m = TOPIC.search(text)
        words = toks(m.group(1)) if m else []
        if m and (len(words) >= 2 or (len(words) == 1 and len(words[0]) >= 5)) and not BAD_TOPIC.search(m.group(1)):
            topic = m.group(1).strip().rstrip(".")[:160]
        parties = [p.strip().lower() for p in PARTY.findall(text) if 2 < len(p.strip()) < 30]
        return {"laws": found, "missing": missing, "unresolved": unresolved, "cases": cases,
                "outside": outside, "topic": topic, "parties": parties, "dates": find_dates(text)}

    @staticmethod
    def _date_rel(text: str) -> str:
        for rel, rx in DATE_REL:
            if rx.search(text):
                return rel
        return "date_mentioned"

    # ================================================================== write
    def reset(self, session_id):
        self.graphs[session_id] = SessionGraph()

    def write(self, session_id, turn, user_msg, answer, state):
        g = self._g(session_id)
        link = self._link(user_msg, g)
        is_corr = bool(CORRECTION.search(user_msg))
        is_question = user_msg.strip().endswith("?")
        written: list[dict] = []

        # dated facts
        for d in link["dates"]:
            rel = self._date_rel(user_msg)
            old = []
            if is_corr:
                old = g.supersede((rel,), turn) or g.supersede(tuple(REL_TEXT), turn)
            elif rel != "date_mentioned" and any(e.dst != f"date:{d}" for e in g.active(rel)):
                # a second, different date for the same event without a correction: keep both,
                # the newer one is shown first and the trace records the conflict
                pass
            e = g.add(rel, f"date:{d}", turn, {"type": "date", "value": d})
            e.replaced = [o.split(":", 1)[1] for o in old]
            written.append({"edge": f"matter -{rel}-> {d}", "turn": turn, "replaces": e.replaced})

        # laws and cases the user named
        new_laws = list(dict.fromkeys(link["laws"] + link["cases"]))
        if new_laws and is_corr:
            old = g.supersede(("concerns",), turn)
            if old:
                written.append({"superseded": old, "turn": turn})
        for did in new_laws:
            if any(e.dst == did for e in g.active("concerns")):
                continue
            e = g.add("concerns", did, turn, {"type": self.law.nodes[did].kind})
            written.append({"edge": f"matter -concerns-> {did}", "turn": turn})
        for act, sec in link["missing"]:
            g.add("asked_about", f"missing:{act}-{sec}", turn, {"type": "missing", "act": act, "section": sec})
            written.append({"edge": f"matter -asked_about-> missing {act}-{sec}", "turn": turn})
        for name in link["outside"]:
            g.add("asked_about", f"outside:{name}", turn, {"type": "outside", "name": name})
            written.append({"edge": f"matter -asked_about-> outside law '{name}'", "turn": turn})

        # matter description, parties
        if link["topic"]:
            if is_corr:
                g.supersede(("about",), turn)
            g.add("about", f"topic:{link['topic']}", turn, {"type": "topic", "text": link["topic"]})
            written.append({"edge": f"matter -about-> '{link['topic']}'", "turn": turn})
        for p in link["parties"]:
            if is_corr:
                g.supersede(("involves",), turn)
            g.add("involves", f"party:{p}", turn, {"type": "party", "text": p})
            written.append({"edge": f"matter -involves-> {p}", "turn": turn})

        # the user's own statement: kept when it carries a fact or an explicit "remember" request.
        # Plain questions without legal entities (e.g. off-topic study questions) are not stored.
        has_fact = bool(link["dates"] or new_laws or link["topic"] or link["parties"] or is_corr)
        if (not is_question and (has_fact or len(toks(user_msg)) >= 4)) or REMEMBER.search(user_msg) \
                or (is_question and new_laws):
            if is_corr:
                for e in g.active("stated"):
                    if e.turn < turn:
                        e.note = "corrected later"
            g.add("stated", f"stmt:{turn}", turn, {"type": "statement", "text": user_msg.strip()[:400],
                                                   "remember": bool(REMEMBER.search(user_msg)),
                                                   "correction": is_corr, "question": is_question})
            written.append({"edge": f"matter -stated-> turn {turn}", "correction": is_corr})
        return written

    # ================================================================== read
    def _law_lines(self, node: LawNode, full: bool, matter_date: str | None) -> list[str]:
        if self.variant == "nolaw":          # experiment: the law node without its attributes
            return [f"[{node.doc_id}] {node.label()}."]
        if node.kind == "judgment":
            lines = [f"[{node.doc_id}] {node.title}; {node.court}; decided {node.date}."]
            if node.outcome:
                lines.append(f"  Recorded outcome of {node.doc_id}: {node.outcome}.")
            if node.cited:
                lines.append(f"  Provisions cited in {node.doc_id}: {', '.join(node.cited)}.")
            return lines
        lines = [f"[{node.doc_id}] {node.label()}."]
        if not full:
            return lines                    # plain statute question: the title is enough
        if not node.amendments:
            lines.append(f"  Amendment notes for {node.doc_id}: none in the official text.")
            return lines
        latest = node.latest_amendment
        if self.show_all_amendments and (len(node.amendments) > 1 or matter_date):
            dated = sorted([a for a in node.amendments if a.year], key=lambda a: a.year)
            undated = [a for a in node.amendments if not a.year]
            lines.append(f"  Amendment timeline of {node.doc_id} (oldest to newest):")
            for a in dated + undated:
                when = str(a.year) if a.year else "year not stated"
                rel = ""
                if matter_date and a.year:
                    rel = " (before your matter date)" if a.year <= int(matter_date[:4]) else " (after your matter date)"
                lines.append(f"   - {when}{rel}: {_short(a.note, 230)}")
        if latest:
            lines.append(f"  Most recent amendment of {node.doc_id}: year {latest.year}, by: {_short(latest.note, 260)}")
        else:
            lines.append(f"  Amendment notes of {node.doc_id} name no year: {_short(node.amendments[0].note, 200)}")
        return lines

    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        g = self._g(session_id)
        if self.budget_cap:
            budget_tokens = min(budget_tokens, self.budget_cap)
        link = self._link(query, g)
        if self.variant == "nolaw":
            link["missing"], link["outside"] = [], []
        refers_back = bool(PAST_REF.search(query))
        asks_amend = bool(AMEND_Q.search(query))
        items: list[dict] = []
        blocks: list[tuple[int, int, list[str]]] = []       # (priority, order, lines)
        doc_ids: list[str] = []
        hint: list[str] = []

        # ---------------- dated facts
        date_edges = g.active(*REL_TEXT)
        matter_date = None
        occ = [e for e in date_edges if e.rel == "occurred_on"] or date_edges
        if occ:
            matter_date = g.nodes[occ[-1].dst]["value"]
        fact_lines = []
        for e in date_edges:
            val = g.nodes[e.dst]["value"]
            corr = f" (corrected by the user in turn {e.turn}; earlier said {', '.join(e.replaced)})" if e.replaced else ""
            fact_lines.append(f"- {REL_TEXT[e.rel]}: {val} (turn {e.turn}){corr}")
            items.append({"type": "date", "rel": e.rel, "value": val, "turn": e.turn})
        for e in g.active("involves"):
            fact_lines.append(f"- other party: {g.nodes[e.dst]['text']} (turn {e.turn})")
            items.append({"type": "party", "value": g.nodes[e.dst]["text"], "turn": e.turn})

        # ---------------- topic of the matter, linked to a statute title
        q_acts = [c for _, c in self.law.acts_in(query)]
        for e in g.active("about"):
            topic = g.nodes[e.dst]["text"]
            did, score = self.law.match_topic(topic, q_acts[0] if q_acts else None)
            line = f"- the matter is about: \"{topic}\" (turn {e.turn})"
            if did and score >= 0.6:
                node = self.law.nodes[did]
                line += f"; this matches the title of [{did}] {node.label()}"
                doc_ids.append(did)
                hint.append(f"{ACT_NAMES.get(node.act, '')} section {node.section} {node.title}")
            hint.append(topic)
            fact_lines.append(line)
            items.append({"type": "topic", "value": topic, "linked": did if score >= 0.6 else None,
                          "score": round(score, 2), "turn": e.turn})

        # ---------------- the user's statements (ranked by relevance to the query, then recency)
        qt = set(toks(query))
        stmts = []
        for e in g.active("stated"):
            n = g.nodes[e.dst]
            rel = len({w[:5] for w in qt} & {w[:5] for w in toks(n["text"])})
            stmts.append((n.get("remember", False), n.get("correction", False), rel, e.turn, e, n))
        stmts.sort(key=lambda x: (x[0] or x[1], x[2], x[3]), reverse=True)
        stmt_lines = []
        topic_turns = {e.turn for e in g.active("about")}
        show = [x for x in stmts if x[0] or x[1] or (refers_back and x[2] > 0 and x[3] not in topic_turns)]
        if refers_back and not show and not topic_turns:
            show = stmts[:2]
        for remember, corr, rel, turn, e, n in show[:5]:
            tag = " [CORRECTION]" if corr else (" [asked to remember]" if remember else "")
            late = " [the user corrected this later]" if e.note else ""
            stmt_lines.append((turn, f"- turn {turn}{tag}{late}: \"{_short(n['text'], 300)}\""))
            items.append({"type": "statement", "turn": turn, "correction": corr, "remember": remember})
        stmt_lines = [s for _, s in sorted(stmt_lines)]

        # ---------------- law nodes in focus
        focus: list[str] = []
        focus += list(dict.fromkeys(link["laws"] + link["cases"]))
        past = [e.dst for e in g.active("concerns")]
        if not focus and past and (refers_back or SECTION_PRONOUN.search(query) or CASE_PRONOUN.search(query)
                                   or asks_amend or link["unresolved"]):
            want_case = bool(CASE_PRONOUN.search(query))
            pick = [d for d in past if (self.law.nodes[d].kind == "judgment") == want_case] or past
            focus.append(pick[-1])
        for d in past:                       # other laws of this conversation, shown briefly
            if d not in focus:
                focus.append(d)
        law_lines = []
        for i, did in enumerate(focus[:4]):
            node = self.law.nodes[did]
            primary = i == 0
            lines = self._law_lines(node, full=primary and (asks_amend or bool(DATE_Q.search(query))),
                                    matter_date=matter_date)
            if not primary:
                lines = lines[:1]
            law_lines.append((primary, lines))
            doc_ids.append(did)
            items.append({"type": node.kind, "id": did, "primary": primary})
            if primary or refers_back:
                if node.kind == "statute":
                    hint.append(f"{ACT_NAMES.get(node.act, '')} section {node.section} {node.title}")
                else:
                    hint.append(f"{node.title} {node.outcome_quote[:200]}")

        # ---------------- references that are not in the collection
        miss_lines = []
        for act, sec in link["missing"]:
            miss_lines.append(f"- section {sec} of the {ACT_NAMES.get(act, act)} is not in the document collection.")
            items.append({"type": "missing", "id": f"{act}-{sec}"})
        for name in link["outside"]:
            miss_lines.append(f"- \"{name}\" is not one of the Acts in the document collection "
                              f"(only: {', '.join(ACT_NAMES.values())}).")
            items.append({"type": "outside", "name": name})

        # ---------------- statements stand in for a topic when the user refers back
        if refers_back and not g.active("about") and not focus:
            for _, _, _, _, e, n in stmts[:2]:
                hint.append(n["text"][:200])

        # ---------------- assemble within the budget (priority 0 = most important)
        if miss_lines:
            blocks.append((0, 0, ["Law references in this message:"] + miss_lines))
        for k, (primary, lines) in enumerate(law_lines):
            blocks.append((1 if primary else 4, 1 + k, (["Laws and cases named by the user:"] if k == 0 else []) + lines))
        if fact_lines:
            blocks.append((2, 10, ["Facts of the user's matter (temporal graph):"] + fact_lines))
        if stmt_lines:
            blocks.append((3, 20, ["What the user said earlier:"] + stmt_lines))
        chosen, used = [], 0
        for prio, order, lines in sorted(blocks):
            text = "\n".join(lines)
            t = count_tokens(text) + 1
            if used + t > budget_tokens:
                # keep as many lines of this block as fit
                kept = []
                for ln in lines:
                    lt = count_tokens(ln) + 1
                    if used + lt > budget_tokens:
                        break
                    kept.append(ln)
                    used += lt
                if len(kept) > 1:
                    chosen.append((order, kept))
                continue
            chosen.append((order, lines))
            used += t
        text = "\n".join("\n".join(lines) for _, lines in sorted(chosen))
        doc_ids = [d for d in dict.fromkeys(doc_ids) if f"[{d}]" in text]
        return MemoryRead(text=text, doc_ids=doc_ids, items=items, retrieval_hint=" ".join(dict.fromkeys(hint)))


def _short(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3].rstrip() + "..."
