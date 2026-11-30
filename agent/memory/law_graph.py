"""Static law layer of the M3 temporal graph (Group G15).

The M3 memory keeps one small graph per conversation (see m3_temporal.py). Every
conversation graph links its facts to *law nodes* (statute sections and Sindh High
Court judgments). The attributes of those law nodes come from the corpus METADATA that
the instructor ships with the documents, never from retrieval results:

    statute node   PPC-489F  {act, section, title}
        --amended_by-->  amendment node {note, year}        (from meta["amended_by"])
    judgment node  SHC-138194 {title, court, case_no}
        --decided_on-->  date node 2019-04-09                (from meta["date"])
        --outcome----->  "dismissed"                          (from meta["outcome"])
        --cites------->  statute node PPC-302                 (from meta["cited_sections"])

This module also holds the entity linker that turns free text ("section 17 of the
Pakistan Penal Code", "PPC-34", "Abdul Rahim v. State (Cr.Acq.A. 73/2018)") into these
node ids. It is deterministic (no model calls), so memory costs no extra tokens.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from harness.common import Corpus

# --------------------------------------------------------------------------- acts
# Short code -> list of lower-case surface forms users write for that Act.
ACT_ALIASES: dict[str, list[str]] = {
    "PPC": ["pakistan penal code", "penal code", "p.p.c", "ppc"],
    "CPC": ["code of civil procedure", "civil procedure code", "c.p.c", "cpc"],
    "CA": ["contract act", "pakistan contract act"],
    "LA": ["limitation act"],
    "SRA": ["specific relief act"],
    "TPA": ["transfer of property act"],
    "AA": ["arms act"],
}
ACT_NAMES = {
    "PPC": "Pakistan Penal Code, 1860", "CPC": "Code of Civil Procedure, 1908", "CA": "Contract Act, 1872",
    "LA": "Limitation Act, 1908", "SRA": "Specific Relief Act, 1877", "TPA": "Transfer of Property Act, 1882",
    "AA": "Arms Act, 1878",
}
# Laws users often name that are NOT in the collection (also caught by the generic rule below).
_OUTSIDE_HINTS = ["code of criminal procedure", "cr.p.c", "crpc", "constitution", "qanun-e-shahadat",
                  "anti-terrorism act", "peca", "prevention of electronic crimes"]

_STOP = set("a an and are as at be by for from has have in is it its of on or that the this to was were "
            "which with what who whom whose shall any such may under section sections act code about "
            "deals deal my me i we you your our their there here not no".split())
_TOK = re.compile(r"[a-z0-9]+")
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], 1)}
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})
MONTHS["sept"] = 9


def toks(text: str) -> list[str]:
    return [t for t in _TOK.findall(text.lower().replace("’", "'")) if t not in _STOP]


# --------------------------------------------------------------------------- dates
_D_MY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?([A-Za-z]{3,9})\.?,?\s+(\d{4})\b")
_D_MDY = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")
_D_NUM = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")
_D_ISO = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_D_MONTH_YEAR = re.compile(r"\b([A-Za-z]{3,9})\s+(\d{4})\b")


def find_dates(text: str) -> list[str]:
    """All calendar dates in a message, normalised to YYYY-MM-DD (day-first for 03/04/2025,
    as written in Pakistan). A month and year alone becomes YYYY-MM-01."""
    out: list[tuple[int, str]] = []
    taken: list[tuple[int, int]] = []

    def add(m, y, mo, d):
        try:
            y, mo, d = int(y), int(mo), int(d)
        except ValueError:
            return
        if 1800 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
            if not any(a <= m.start() < b for a, b in taken):
                out.append((m.start(), f"{y:04d}-{mo:02d}-{d:02d}"))
                taken.append((m.start(), m.end()))

    for m in _D_ISO.finditer(text):
        add(m, m.group(1), m.group(2), m.group(3))
    for m in _D_MY.finditer(text):
        mo = MONTHS.get(m.group(2).lower())
        if mo:
            add(m, m.group(3), mo, m.group(1))
    for m in _D_MDY.finditer(text):
        mo = MONTHS.get(m.group(1).lower())
        if mo:
            add(m, m.group(3), mo, m.group(2))
    for m in _D_NUM.finditer(text):
        add(m, m.group(3), m.group(2), m.group(1))
    for m in _D_MONTH_YEAR.finditer(text):
        mo = MONTHS.get(m.group(1).lower())
        if mo:
            add(m, m.group(2), mo, 1)
    return [d for _, d in sorted(out)]


# --------------------------------------------------------------------------- amendments
_YEAR4 = re.compile(r"\b(1[89]\d\d|20[0-4]\d)\b")
_YEAR2 = re.compile(r"\bof\s+(\d{2})\b")


def note_years(note: str) -> list[int]:
    """Years named in one official amendment note. 'Act I of 05' -> 2005."""
    ys = [int(y) for y in _YEAR4.findall(note)]
    for y in _YEAR2.findall(note):
        y = int(y)
        ys.append(2000 + y if y <= 40 else 1900 + y)
    return ys


@dataclass
class Amendment:
    note: str
    year: int | None


@dataclass
class LawNode:
    doc_id: str
    kind: str                      # statute | judgment
    title: str
    act: str = ""                  # short code for statutes
    section: str = ""
    amendments: list[Amendment] = field(default_factory=list)
    # judgments
    court: str = ""
    date: str = ""
    case_no: str = ""
    outcome: str = ""
    outcome_quote: str = ""
    cited: list[str] = field(default_factory=list)

    @property
    def latest_amendment(self) -> Amendment | None:
        dated = [a for a in self.amendments if a.year]
        if not dated:
            return None
        return max(dated, key=lambda a: a.year)  # ties: first note in the official list

    def label(self) -> str:
        if self.kind == "statute":
            return f"{ACT_NAMES.get(self.act, self.act)}, section {self.section} ({self.title})"
        return self.title


class LawIndex:
    """The static law layer: every statute section and judgment as a node."""

    def __init__(self, corpus: Corpus | None = None):
        corpus = corpus or Corpus()
        self.nodes: dict[str, LawNode] = {}
        self.sections: dict[str, dict[str, str]] = {}      # act -> section(lower) -> doc_id
        self.title_toks: dict[str, set[str]] = {}
        self.judgments: list[LawNode] = []
        for d in corpus.docs.values():
            m = d.meta
            if d.kind == "statute":
                act = m.get("act_short") or d.doc_id.split("-")[0]
                notes = [n for n in (m.get("amended_by") or []) if str(n).strip()]
                amends = [Amendment(n.strip(), max(note_years(n)) if note_years(n) else None) for n in notes]
                node = LawNode(d.doc_id, "statute", d.title, act=act, section=str(m.get("section", "")),
                               amendments=amends)
                self.sections.setdefault(act, {})[node.section.lower()] = d.doc_id
            else:
                node = LawNode(d.doc_id, "judgment", d.title, court=m.get("court", ""), date=m.get("date", ""),
                               case_no=m.get("case_no", ""), outcome=m.get("outcome", ""),
                               outcome_quote=m.get("outcome_quote", ""), cited=list(m.get("cited_sections") or []))
                self.judgments.append(node)
            self.nodes[d.doc_id] = node
            self.title_toks[d.doc_id] = set(toks(d.title))

    # ------------------------------------------------------------------ linking
    def acts_in(self, text: str) -> list[tuple[int, str]]:
        low = " " + text.lower() + " "
        found = []
        for code, aliases in ACT_ALIASES.items():
            for al in aliases:
                for m in re.finditer(r"(?<![a-z])" + re.escape(al) + r"(?![a-z])", low):
                    found.append((m.start(), code))
        # keep one hit per position (e.g. "pakistan penal code" also contains "penal code")
        found.sort()
        out, last_end = [], -1
        for pos, code in found:
            if pos > last_end:
                out.append((pos, code))
                last_end = pos + 12
        return out

    def outside_laws(self, text: str) -> list[str]:
        """Names of laws in the message that are not one of the seven Acts."""
        low = text.lower()
        names = []
        for m in re.finditer(r"((?:[A-Z][\w'().&-]*\s+){0,6}?(?:[A-Z][\w'().&-]*\s+)"
                             r"(?:Act|Ordinance|Order|Rules|Regulations|Code)(?:,?\s+\d{4})?)", text):
            name = m.group(1).strip()
            if not self.acts_in(name):
                names.append(name)
        for h in _OUTSIDE_HINTS:
            if h in low and not any(h in n.lower() for n in names):
                names.append(h.title() if "." not in h else h.upper())
        return names

    def section_refs(self, text: str, default_act: str | None = None) -> tuple[list[str], list[tuple[str, str]], list[str]]:
        """Return (doc_ids found, [(act, section)] refs that do not exist, unresolved section numbers)."""
        found, missing, unresolved = [], [], []
        for m in re.finditer(r"\b(PPC|CPC|CA|LA|SRA|TPA|AA|SHC)-(\d+[A-Z]*)\b", text):
            did = f"{m.group(1)}-{m.group(2)}"
            if did in self.nodes:
                found.append(did)
            elif m.group(1) != "SHC":
                missing.append((m.group(1), m.group(2)))
        acts = self.acts_in(text)
        for m in re.finditer(r"\b(?:section|sec\.?|s\.)\s*(\d+[A-Za-z]{0,2})\b", text, flags=re.I):
            sec = m.group(1)
            # Act named right after the section ("section 17 of the PPC") wins, else before it,
            # else the Act already in the conversation.
            after = [c for p, c in acts if m.start() <= p <= m.end() + 60]
            before = [c for p, c in acts if p < m.start()]
            if not after and self.outside_laws(text[m.end(): m.end() + 100]):
                continue                     # "section 5 of the Motor Vehicles Ordinance": not ours
            act = after[0] if after else (before[-1] if before else default_act)
            if not act:
                unresolved.append(sec)
                continue
            did = self.sections.get(act, {}).get(sec.lower())
            if did:
                if did not in found:
                    found.append(did)
            elif after or before:              # only claim "missing" when the Act was named explicitly
                missing.append((act, sec))
        return found, missing, unresolved

    def cases_in(self, text: str) -> list[str]:
        """Judgments named in the text: by SHC id, or by party names plus case number."""
        out = [f"SHC-{x}" for x in re.findall(r"\bSHC-(\d+)\b", text) if f"SHC-{x}" in self.nodes]
        if " v. " not in text and " v " not in text and " vs" not in text.lower() and not re.search(r"\d+/\d{4}", text):
            return out
        qt = set(toks(text))
        nums = set(re.findall(r"\b(\d+/\d{4})\b", text))
        best, best_s = None, 0.0
        for j in self.judgments:
            tt = self.title_toks[j.doc_id]
            if not tt:
                continue
            overlap = len(tt & qt) / len(tt)
            jn = set(re.findall(r"\b(\d+/\d{4})\b", j.title + " " + j.case_no))
            s = overlap + (0.6 if nums & jn else 0.0)
            if s > best_s:
                best, best_s = j, s
        if best is not None and best_s >= 0.75 and best.doc_id not in out:
            out.append(best.doc_id)
        return out

    def match_topic(self, topic: str, act: str | None = None) -> tuple[str | None, float]:
        """Best statute whose title matches a topic phrase, with a 0..1 confidence."""
        tt = set(toks(topic))
        if not tt:
            return None, 0.0
        best, best_s = None, 0.0
        for did, node in self.nodes.items():
            if node.kind != "statute" or (act and node.act != act):
                continue
            nt = self.title_toks[did]
            if not nt:
                continue
            inter = len(tt & nt)
            s = 2 * inter / (len(tt) + len(nt))       # Dice similarity of title words
            if s > best_s:
                best, best_s = did, s
        return best, best_s


@lru_cache(maxsize=1)
def law_index() -> LawIndex:
    return LawIndex()
