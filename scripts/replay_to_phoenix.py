"""Send recorded QanoonArena traces to Arize Phoenix (Group G15, Step 4).

The GPU runs happen on Kaggle, where no dashboard can be reached, so every span is written to
traces/<run_id>.jsonl (the harness tracer). This script replays those files into a local Phoenix
server over OpenTelemetry (OTLP/HTTP) with their ORIGINAL timestamps, ids nested as recorded, and
OpenInference attributes so Phoenix shows the turn as a chain, retrieval as a retriever span and
generation as an LLM span with token counts. One Phoenix project per version (e.g. "G15 M3+A1 dev").

    phoenix serve                                   # http://localhost:6006
    python scripts/replay_to_phoenix.py --group G15 --split dev [--limit-turns 300]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KIND = {"turn": "CHAIN", "memory_read": "TOOL", "retrieve": "RETRIEVER", "generate": "LLM",
        "cite_check": "GUARDRAIL", "memory_write": "TOOL"}


def flat(v):
    if isinstance(v, (str, bool, int, float)):
        return v
    return json.dumps(v, ensure_ascii=False)[:8000]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="G15")
    p.add_argument("--split", default="dev")
    p.add_argument("--endpoint", default="http://localhost:6006/v1/traces")
    p.add_argument("--limit-turns", type=int, default=0, help="per run; 0 = all")
    a = p.parse_args()
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    files = sorted((ROOT / "traces").glob(f"{a.group}_*_{a.split}_s*.jsonl"))
    if not files:
        sys.exit("no trace files")
    providers = {}
    n = 0
    for fp in files:
        spans = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
        cfg = fp.name[len(a.group) + 1:].split("_")[0]
        project = f"{a.group} {cfg} {a.split}"
        if project not in providers:
            prov = TracerProvider(resource=Resource.create({"service.name": "qanoonarena",
                                                            "openinference.project.name": project}))
            prov.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=a.endpoint), max_queue_size=200000))
            providers[project] = prov
        tracer = providers[project].get_tracer("qanoonarena-replay")
        by_trace = defaultdict(list)
        for s in spans:
            by_trace[s["trace_id"]].append(s)
        for k, (tid, group) in enumerate(by_trace.items()):
            if a.limit_turns and k >= a.limit_turns:
                break
            root = next((s for s in group if s["parent_id"] is None), None)
            if root is None:
                continue
            ra = root["attributes"]
            rs = tracer.start_span("turn", start_time=root["start_ms"] * 1_000_000)
            rs.set_attribute("openinference.span.kind", "CHAIN")
            rs.set_attribute("input.value", str(ra.get("user_msg", "")))
            rs.set_attribute("output.value", flat(ra.get("answer", {})))
            for key, v in ra.items():
                rs.set_attribute(f"qa.{key}", flat(v))
            ctx = trace.set_span_in_context(rs)
            for s in sorted((x for x in group if x is not root), key=lambda x: x["start_ms"]):
                at = s["attributes"]
                cs = tracer.start_span(s["name"], context=ctx, start_time=s["start_ms"] * 1_000_000)
                cs.set_attribute("openinference.span.kind", KIND.get(s["name"], "CHAIN"))
                for key, v in at.items():
                    cs.set_attribute(f"qa.{key}", flat(v))
                if s["name"] == "generate":
                    cs.set_attribute("llm.model_name", "Qwen/Qwen3-4B-Instruct-2507")
                    cs.set_attribute("llm.token_count.prompt", int(at.get("tokens_in", 0)))
                    cs.set_attribute("llm.token_count.completion", int(at.get("tokens_out", 0)))
                    cs.set_attribute("llm.token_count.total", int(at.get("tokens_in", 0)) + int(at.get("tokens_out", 0)))
                    cs.set_attribute("output.value", str(at.get("raw_output", "")))
                elif s["name"] == "retrieve":
                    cs.set_attribute("input.value", str(at.get("query", "")))
                    for i, (d, sc) in enumerate(zip(at.get("doc_ids", []), at.get("scores", []))):
                        cs.set_attribute(f"retrieval.documents.{i}.document.id", d)
                        cs.set_attribute(f"retrieval.documents.{i}.document.score", float(sc))
                elif s["name"] == "memory_read":
                    cs.set_attribute("output.value", str(at.get("text", "")))
                elif s["name"] == "cite_check":
                    cs.set_attribute("output.value", flat({"action": at.get("action"), "ungrounded": at.get("ungrounded")}))
                cs.end(end_time=s["end_ms"] * 1_000_000)
            rs.end(end_time=root["end_ms"] * 1_000_000)
            n += 1
        print(f"{fp.name}: replayed", flush=True)
    for prov in providers.values():
        prov.force_flush()
        prov.shutdown()
    print(f"replayed {n} turns into {len(providers)} Phoenix projects at {a.endpoint}")


if __name__ == "__main__":
    main()
