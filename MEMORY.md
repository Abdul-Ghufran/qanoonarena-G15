# MEMORY.md — Group G15, memory type M3 (temporal graph memory)

Code: [agent/memory/m3_temporal.py](agent/memory/m3_temporal.py) (conversation graph, read/write nodes) and
[agent/memory/law_graph.py](agent/memory/law_graph.py) (static law layer and entity linker). The memory is
switched with `--memory M3` / `--memory M0`; nothing else in the agent changes.

## 1. What our memory stores
One small graph per conversation (plain Python dicts, reset at the start of every session), linked to a
static **law layer** that is built once from the corpus *metadata* (not from retrieval results).

| Node | Example | Edge from `matter` | Edge attributes |
| --- | --- | --- | --- |
| date | `2025-03-05` | `occurred_on`, `fir_on`, `agreement_on`, `court_on`, `date_mentioned` | turn, status (active / superseded), the values it replaced |
| law (statute) | `PPC-489F` | `concerns` | turn, status |
| law (judgment) | `SHC-138194` | `concerns` | turn, status |
| topic | "offence requiring a particular intent ..." | `about` | turn, linked statute + match score |
| party | "neighbour" | `involves` | turn, status |
| statement | the user's own words (max 400 chars) | `stated` | turn, `remember` / `correction` flags |
| missing law | `PPC-714`, "Motor Vehicles Ordinance, 1965" | `asked_about` | turn |

Static law layer (from `harness/corpus` metadata): statute `--amended_by-->` amendment note with its **year**
(e.g. `PPC-489F --amended_by--> "Ins. by Ord. 85 of 2002" (2002)`), judgment `--decided_on-->` date,
`--outcome-->` recorded outcome, `--cites-->` statutes. Years are parsed from the official notes
(`Act I of 05` → 2005); the "most recent amendment" is the note with the latest year.

## 2. Write policy (`memory_write` node, after the answer)
| Question | Our rule |
| --- | --- |
| What is written to memory? | Only what the **user** said: dates (normalised to YYYY-MM-DD and typed by the words around them), laws and cases the user named (linked to node ids), the topic of the matter, other parties, and the user's own statement when it carries a fact or an explicit "remember this". |
| When is it written? | Every turn, but only when the turn contains at least one of these facts. |
| What is never written? | The assistant's answers and citations (they may be wrong, error E4), retrieved documents, tool output, prompts, and off-topic questions without legal content (e.g. "what is a compiler?"). |
| How is a new item scored before it is kept? | Rule-based: an item is kept only if the linker finds a typed entity (date / law id / case / topic of ≥1 content word / party) or the user asks to remember; plain questions are dropped. |
| What happens when the user corrects an earlier fact? | Correction cues ("sorry", "actually", "I meant", "not X but Y", "mistake") make the new edge **supersede** the latest edge of the same relation. The old edge is kept with `status=superseded` (visible in the trace); the prompt shows only the new value plus "corrected in turn n; earlier said X". Earlier statements are tagged "the user corrected this later". |

## 3. Read policy (`memory_read` node, before retrieval)
| Question | Our rule |
| --- | --- |
| What is read back for a new message? | The new message is linked first. Then: (a) "not in the collection" notes for sections/Acts that do not exist; (b) the law node in focus: named in this message, or, for "this section / the case / I mentioned earlier", the latest law the user named; its amendment timeline (with before/after the matter date) only when the question is about amendments or dates; case facts (date, outcome, cited sections) for judgments; (c) dated facts, parties and the topic (with its best-matching statute title); (d) the user's statements, only those marked remember/correction or relevant to a back-reference. |
| How is it ordered or ranked? | Priority: missing-law notes > law in focus > matter facts > statements > other laws. Statements are ranked by remember/correction flag, then word overlap with the question, then recency. |
| What is dropped first when it does not fit `memory_budget_tokens`? | Lowest priority blocks first (other laws, then statements); a block that does not fit is cut line by line. Typical use is 81 tokens per turn in the real practice-set runs (dashboard), far below the 768 budget. |
| What do we add to `retrieval_hint`, and why? | Act name + "section N" + title of the law in focus, the topic words, and for cases the title plus the judgment's outcome sentence. The fixed BM25 retriever then finds the right section even when the question only says "this section" (dev: gold document retrieved or in memory for 98.8% of gold turns vs 48.7% with M0). |

## 4. State versus memory
Retrieved documents, the raw model output, token counts and citation-check flags stay in the LangGraph
turn state and in the trace only. Memory holds deliberate, typed facts from the user plus links into the
law layer, so it stays small (81 tokens per turn on average) and never repeats a wrong answer back to the model.

## 5. Three example conversations
The memory text below is copied from the `memory_read` spans of our traces
(`traces/G15_M3+A0_*`); the final answers come from the `generate` span of the same turn.

### Example 1: memory working normally (dev session DEV-T4-0061)
Turns: (1) "I am preparing a case note on section 17 of the Pakistan Penal Code, 1860." (2) "Please keep your
answer short." (3) "I also need the exact citation for my file." (4) "Has this section been amended? Which law
made the most recent change, and in which year?"

* After turn 1, `memory_write`: `matter -concerns-> PPC-17`, `matter -stated-> turn 1`.
* Turns 2 and 3 add only statements (no new facts). The M0 window has already lost turn 1 at turn 4.
* `memory_read` at turn 4 ("this section" → latest law the user named):
```
Laws and cases named by the user:
[PPC-17] Pakistan Penal Code, 1860, section 17 ("Government").
  Most recent amendment of PPC-17: year 1960, by: The original words "any part of British India" have successively been amended by A. O., 1949, Sch., and the Central Laws (Statute Reform) Ordinance, 1960 (21 of 1960), s. 3 and 2nd Sch. (w.e.f. 14th October, 1955), to read as above.
```
  retrieval_hint: `Pakistan Penal Code, 1860 section 17 "Government"` → PPC-17 is retrieved.
* Real trace (`traces/G15_M3+A0_dev_s13_*`): retrieved `PPC-17, PPC-462O, PPC-14, CA-17, PPC-21`; answer:
  "Yes, section 17 has been amended. The most recent amendment was made by the Central Laws (Statute Reform)
  Ordinance, 1960 (21 of 1960) ..." citing `[PPC-17]` → correct.
* The same session with **M0** (`traces/G15_M0+A0_dev_s13_*`): the 2-turn window holds only turns 2–3, the
  retrieval query has no section, BM25 returns five unrelated judgments and the bot abstains:
  "The documents do not contain information regarding amendments to Section 17 ..." (error E3/E7).

### Example 2: the user corrects an earlier fact
Turns: (1) "Someone took my mobile phone from my shop on 3 March 2025." (2) "I know who did it. It was my
neighbour." (3) "Sorry, I made a mistake: it actually happened on 5 March 2025, not 3 March." (4) "We tried to
settle it ourselves." (5) "On what date did the theft happen, and which section of the Pakistan Penal Code
sets the punishment for theft?"

* Turn 1 writes `matter -occurred_on-> 2025-03-03`. Turn 2 writes `matter -involves-> neighbour`.
* Turn 3 is a correction: the turn-1 date edge becomes `superseded`; a new edge `occurred_on 2025-03-05` records `replaces: [2025-03-03]`.
* `memory_read` at turn 5:
```
Facts of the user's matter (temporal graph):
- date of the incident: 2025-03-05 (turn 3) (corrected by the user in turn 3; earlier said 2025-03-03)
- other party: neighbour (turn 2)
What the user said earlier:
- turn 3 [CORRECTION]: "Sorry, I made a mistake: it actually happened on 5 March 2025, not 3 March."
```
* Only the corrected date reaches the model; the old one is visible in the trace only.

### Example 3: where our memory still fails, and why
DEV-T1-0002 (real trace, M3+A0, all seeds): "Which section of the Transfer of Property Act, 1882 deals with
accession to mortgaged property?" The outside-law detector matched the substring "Property Act, 1882" and
`memory_read` wrote a wrong note: *"Property Act, 1882" is not one of the Acts in the document collection*.
The model ignored it, but cited TPA-70 instead of TPA-63 (wrong section; E5). The fix (skip a match that lies
inside a known Act name) is noted but not applied, because the submitted runs must be reproducible from this
code. Earlier, during development, DEV-T3-0053/0054 ("a matter about defamation") were missed because a topic
needed two content words; that was fixed before any real run. Other known failures: (a) a topic phrased in the user's own words ("my phone was snatched at gunpoint") does not match a
section title, so memory gives only the topic words to the retriever; (b) a correction without a cue word
("It was 5 March.") is stored as a second date and both are shown, newest first; (c) "this section" after the
user named two sections resolves to the latest one, which may not be the one they meant.
