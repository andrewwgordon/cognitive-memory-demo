"""
Minimal Demo: Cognitive / Neuroscience-Inspired AI Agent Memory System
              === with LLM Inference · Temporal Reasoning · Forgetting ===

Retain Flow:  Episodic ──→ Semantic ──→ Consolidation ──→ Beliefs
Recall Flow:  (LLM expand) → Beliefs ──→ Semantic ──→ Episodic

New Capabilities:
  ⏳ TEMPORAL REASONING  — before/after/during queries, recency weighting,
                            temporal-pattern detection, "last week" resolution
  🧠 MEMORY FORGETTING   — Ebbinghaus exponential decay, spaced-repetition
                            half-life dynamics, reactivation on recall,
                            type-specific decay rates, forgetting-curve viz

Requirements:
  pip install requests

Environment:
  OPENROUTER_API_KEY  – your OpenRouter API key
  OPENROUTER_MODEL    – model name (default: "openrouter/auto")
"""

import os
import json
import math
import time as time_module
import sys
import getpass
import textwrap
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import defaultdict
from typing import Optional

import requests


# ═══════════════════════════════════════════════════════════════════════════════
#  Virtual Clock — decoupled from wall-clock so we can simulate time passage
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class VirtualClock:
    """
    A controllable clock.  All memory timestamps are in *virtual* minutes.
    Call `advance(hours)` to simulate time passing without waiting.
    """
    now: datetime = field(default_factory=datetime.now)

    def timestamp(self) -> datetime:
        return self.now

    def advance(self, hours: float = 0.0, minutes: float = 0.0) -> datetime:
        delta = timedelta(hours=hours, minutes=minutes)
        self.now += delta
        return self.now

    def elapsed_since(self, dt: datetime) -> float:
        """Return elapsed hours since `dt`."""
        return (self.now - dt).total_seconds() / 3600.0

    def set(self, dt: datetime) -> None:
        self.now = dt


# ═══════════════════════════════════════════════════════════════════════════════
#  Forgetting Model  (Ebbinghaus exponential decay + spaced-repetition dynamics)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ForgettingModel:
    """
    Implements exponential decay with spaced-repetition half-life dynamics.

    Core equation:
        retention(t) = R₀ · exp( −t · ln(2) / half_life )

    where half-life grows with each reinforcement (spacing effect):
        half_life = base_half_life · 2^(gain_per_reinforcement · n_reinforcements)

    Different memory types have different base half-lives and decay profiles.
    """

    # Base half-lives in hours (before any reinforcement)
    EPISODIC_BASE_HL:   float = 4.0    # raw experiences decay fast
    SEMANTIC_BASE_HL:   float = 48.0   # extracted facts last longer
    BELIEF_BASE_HL:     float = 720.0  # consolidated beliefs are very stable (~30 days)

    # Gain per reinforcement (each reactivation multiplies half-life)
    EPISODIC_GAIN:      float = 0.35   # modest spacing benefit for raw episodes
    SEMANTIC_GAIN:      float = 0.50   # stronger spacing for structured knowledge
    BELIEF_GAIN:        float = 0.25   # beliefs are already stable; small gain

    # Emotional modulation — high-arousal memories decay slower
    EMOTIONAL_BOOST:    dict = field(default_factory=lambda: {
        "positive": 1.5,
        "negative": 1.8,   # negative memories persist longer (negativity bias)
        "neutral":  1.0,
    })

    def half_life(self, base_hours: float, gain: float,
                  n_reinforcements: int, emotional_tag: str = "neutral") -> float:
        """Compute current half-life in hours given reinforcement history."""
        boost = self.EMOTIONAL_BOOST.get(emotional_tag, 1.0)
        hl = base_hours * (2.0 ** (gain * n_reinforcements)) * boost
        return max(0.016, hl)  # floor at ~1 minute

    def retention(self, hours_elapsed: float, initial_strength: float,
                  half_life_hours: float) -> float:
        """
        Compute current retention (0–1) given elapsed time.
        R(t) = R₀ · 2^(−t / half_life)
        """
        if half_life_hours <= 0:
            return 0.0
        return initial_strength * (2.0 ** (-hours_elapsed / half_life_hours))

    def episodic_retention(self, episode: "Episode", clock: VirtualClock) -> float:
        """Compute current retention for an episodic memory."""
        hl = self.half_life(
            self.EPISODIC_BASE_HL, self.EPISODIC_GAIN,
            episode.access_count, episode.emotional_tag)
        hours = clock.elapsed_since(episode.last_accessed)
        return self.retention(hours, 1.0, hl)

    def semantic_retention(self, fact: "SemanticFact", clock: VirtualClock) -> float:
        """Compute current retention for a semantic fact."""
        hl = self.half_life(
            self.SEMANTIC_BASE_HL, self.SEMANTIC_GAIN,
            fact.reinforcement_count)
        hours = clock.elapsed_since(fact.last_reinforced)
        return self.retention(hours, fact.confidence, hl)

    def belief_retention(self, belief: "Belief", clock: VirtualClock) -> float:
        """Compute current retention for a belief."""
        hl = self.half_life(
            self.BELIEF_BASE_HL, self.BELIEF_GAIN,
            belief.reinforcement_count)
        hours = clock.elapsed_since(belief.last_reinforced)
        return self.retention(hours, belief.strength, hl)


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Structures  (augmented with temporal + forgetting fields)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Episode:
    id: str
    timestamp: datetime              # when the experience occurred (virtual clock)
    content: str
    emotional_tag: str               # 'positive', 'negative', 'neutral'
    source: str = ""
    # ── Forgetting & temporal fields ──
    last_accessed: datetime = field(default_factory=datetime.now)
    access_count: int = 0            # how many times recalled (spacing effect)
    retention: float = 1.0           # current computed retention (0–1)


@dataclass
class SemanticFact:
    subject: str
    predicate: str
    object: str
    confidence: float                # 0.0–1.0
    supporting_episodes: list[str] = field(default_factory=list)
    # ── Forgetting & temporal fields ──
    created_at: datetime = field(default_factory=datetime.now)
    last_reinforced: datetime = field(default_factory=datetime.now)
    reinforcement_count: int = 0
    retention: float = 1.0
    temporal_relations: list["TemporalRelation"] = field(default_factory=list)


@dataclass
class Belief:
    statement: str
    strength: float                  # 0.0–1.0
    rationale: str = ""
    # ── Forgetting & temporal fields ──
    created_at: datetime = field(default_factory=datetime.now)
    last_reinforced: datetime = field(default_factory=datetime.now)
    reinforcement_count: int = 0
    retention: float = 1.0
    last_updated: datetime = field(default_factory=datetime.now)


@dataclass
class TemporalRelation:
    """A relationship between two facts in time."""
    relation_type: str               # 'before', 'after', 'during', 'sequence', 'periodic'
    fact_a_subject: str
    fact_a_predicate: str
    fact_b_subject: str
    fact_b_predicate: str
    description: str                 # e.g. "hiking occurs every weekend"
    confidence: float = 0.7


# ═══════════════════════════════════════════════════════════════════════════════
#  Memory Stores
# ═══════════════════════════════════════════════════════════════════════════════

class EpisodicStore:
    def __init__(self):
        self._episodes: list[Episode] = []

    def store(self, episode: Episode) -> None:
        self._episodes.append(episode)

    def all(self) -> list[Episode]:
        return list(self._episodes)

    def retrieve(self, query: str | None = None, *,
                 limit: int = 20, min_retention: float = 0.0,
                 after: datetime | None = None,
                 before: datetime | None = None) -> list[Episode]:
        """Keyword + retention + temporal-range filtered retrieval."""
        results: list[Episode] = []
        for ep in self._episodes:
            # Retention threshold (forgetting gate)
            if ep.retention < min_retention:
                continue
            # Temporal range filter
            if after is not None and ep.timestamp < after:
                continue
            if before is not None and ep.timestamp > before:
                continue
            # Keyword filter
            if query is None or query.lower() in ep.content.lower():
                results.append(ep)
        # Sort by recency (most recent first), return up to limit
        results.sort(key=lambda e: e.timestamp, reverse=True)
        return results[:limit]

    def temporal_range(self, after: datetime | None = None,
                       before: datetime | None = None) -> list[Episode]:
        """Return episodes within a time window."""
        return self.retrieve(after=after, before=before, limit=1000)


class SemanticStore:
    def __init__(self):
        self._facts: list[SemanticFact] = []

    def store(self, fact: SemanticFact) -> None:
        for existing in self._facts:
            if (existing.subject == fact.subject and
                existing.predicate == fact.predicate and
                existing.object == fact.object):
                existing.confidence = max(existing.confidence, fact.confidence)
                existing.supporting_episodes = list(
                    set(existing.supporting_episodes + fact.supporting_episodes))
                existing.reinforcement_count += 1
                existing.last_reinforced = fact.last_reinforced
                return
        self._facts.append(fact)

    def retrieve(self, subject: str | None = None,
                 predicate: str | None = None, *,
                 min_retention: float = 0.0) -> list[SemanticFact]:
        results = self._facts
        if subject:
            results = [f for f in results if subject.lower() in f.subject.lower()]
        if predicate:
            results = [f for f in results if predicate.lower() in f.predicate.lower()]
        return [f for f in results if f.retention >= min_retention]

    def all(self) -> list[SemanticFact]:
        return list(self._facts)


class BeliefStore:
    def __init__(self):
        self._beliefs: dict[str, Belief] = {}

    def store(self, belief: Belief) -> None:
        key = belief.statement.lower()
        if key in self._beliefs:
            existing = self._beliefs[key]
            existing.strength = min(1.0, existing.strength + belief.strength * 0.3)
            existing.reinforcement_count += 1
            existing.last_reinforced = belief.last_reinforced
            existing.last_updated = belief.last_updated
            existing.rationale = belief.rationale or existing.rationale
        else:
            self._beliefs[key] = belief

    def retrieve(self, statement_hint: str | None = None, *,
                 min_retention: float = 0.0) -> list[Belief]:
        results = list(self._beliefs.values())
        if statement_hint:
            results = [b for b in results
                       if statement_hint.lower() in b.statement.lower()]
        return [b for b in results if b.retention >= min_retention]

    def all(self) -> list[Belief]:
        return list(self._beliefs.values())


# ═══════════════════════════════════════════════════════════════════════════════
#  OpenRouter LLM Client
# ═══════════════════════════════════════════════════════════════════════════════

class OpenRouterClient:
    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key: Optional[str] = None,
                 model: Optional[str] = None,
                 max_retries: int = 2, timeout: int = 45):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("Missing OPENROUTER_API_KEY")
        self.model = model or os.environ.get("OPENROUTER_MODEL", "openrouter/auto")
        self.max_retries = max_retries
        self.timeout = timeout
        self.call_count = 0

    def complete(self, system_prompt: str, user_prompt: str, *,
                 temperature: float = 0.3, max_tokens: int = 800,
                 json_mode: bool = True) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ]
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/cognitive-memory-demo",
        }

        last_error = None
        for attempt in range(1 + self.max_retries):
            try:
                resp = requests.post(self.BASE_URL, headers=headers,
                                     json=payload, timeout=self.timeout)
                if resp.status_code == 200:
                    body = resp.json()
                    self.call_count += 1
                    return body["choices"][0]["message"]["content"]
                elif resp.status_code == 429:
                    wait = min(2 ** attempt, 8)
                    time_module.sleep(wait)
                    last_error = "429 rate-limited"
                else:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    break
            except requests.exceptions.Timeout:
                last_error = "timeout"
                time_module.sleep(1)
            except requests.exceptions.ConnectionError as e:
                last_error = f"connection error: {e}"
                time_module.sleep(1)
        raise RuntimeError(f"OpenRouter request failed: {last_error}")


# ═══════════════════════════════════════════════════════════════════════════════
#  LLM-Powered Consolidation Engine  (with temporal reasoning prompts added)
# ═══════════════════════════════════════════════════════════════════════════════

class LLMConsolidationEngine:
    """LLM-powered extraction, consolidation, belief formation, and temporal reasoning."""

    # ── Prompt templates ──────────────────────────────────────────────────

    EXTRACT_TRIPLES_SYSTEM = """\
You are a precise knowledge-extraction system. Read a raw experience and extract
all (subject, predicate, object) triples that capture factual claims.

Rules:
- subject: the entity the fact is about
- predicate: verb/relationship (likes, works_as, feels, said, visited, is, etc.)
- object: the target or value
- confidence: 0.0–1.0 based on how explicitly stated
Return ONLY valid JSON."""

    EXTRACT_TRIPLES_USER = """\
Extract all (subject, predicate, object) triples from this episode:

\"\"\"
{content}
\"\"\"

Emotional tone: {emotional_tag}
Timestamp: {timestamp}

Return JSON:
{{"triples": [{{"subject": "...", "predicate": "...", "object": "...", "confidence": 0.X}}]}}"""

    CONSOLIDATE_SYSTEM = """\
You are a memory consolidation system. Given semantic facts, you:
1. Merge near-duplicate facts into canonical facts with boosted confidence.
2. Identify patterns (preferences, traits, recurring themes).
3. Detect TEMPORAL patterns: sequences (A before B), periodicities ("every weekend"),
   and temporal relationships between facts.
Return ONLY valid JSON."""

    CONSOLIDATE_USER = """\
Consolidate these facts. Merge duplicates, note patterns, detect temporal relations.

Facts:
{facts_json}

Return JSON:
{{"consolidated_facts": [{{"subject": "...", "predicate": "...", "object": "...", "confidence": 0.X, "supporting_indices": [0,2]}}], "patterns": ["..."], "temporal_relations": [{{"relation_type": "before|after|during|sequence|periodic", "fact_a_subject": "...", "fact_a_predicate": "...", "fact_b_subject": "...", "fact_b_predicate": "...", "description": "...", "confidence": 0.X}}]}}"""

    BELIEFS_SYSTEM = """\
You are a belief-formation system. Abstract consolidated facts into high-level
beliefs — stable convictions an AI agent holds about the world.

Rules:
- A belief is a generalised statement about an entity.
- Base on ≥2 supporting facts when possible.
- Strength 0.0–1.0 reflecting support level.
- Provide a brief rationale.
Return ONLY valid JSON."""

    BELIEFS_USER = """\
Form beliefs from these consolidated facts:

Facts:
{facts_json}

Patterns observed:
{patterns_json}

Temporal relations:
{temporal_json}

Return JSON:
{{"beliefs": [{{"statement": "...", "strength": 0.X, "rationale": "..."}}]}}"""

    RECALL_SYSTEM = """\
You are a memory-retrieval assistant. Given a recall query, generate search terms
and temporal parameters for spreading activation across a cognitive memory system.

Rules:
- Extract literal search terms
- Expand to broader concepts
- Detect temporal intent: does the query ask about "last week", "before X", "after Y",
  "recently", "first", "what happened next"? If so, include temporal hints.
Return ONLY valid JSON."""

    RECALL_USER = """\
Generate search terms + temporal hints for:

\"{query}\"

Current virtual time: {now}

Return JSON:
{{"search_terms": ["term1", ...], "concepts": ["broader concept", ...], "temporal_intent": {{"has_temporal": true|false, "direction": "before|after|around|recent|none", "reference_point": "...", "time_window_hours": null or number}}}}"""

    # ── Constructor ───────────────────────────────────────────────────────

    def __init__(self, llm: OpenRouterClient, use_llm: bool = True):
        self.llm = llm
        self.use_llm = use_llm

    # ── Stage 1: Episodic → Semantic ──────────────────────────────────────

    def episodic_to_semantic(self, episode: Episode,
                             clock: VirtualClock) -> list[SemanticFact]:
        if not self.use_llm:
            return self._heuristic_extract(episode, clock)

        print("    🤖 LLM: extracting triples …", end=" ", flush=True)
        try:
            raw = self.llm.complete(
                system_prompt=self.EXTRACT_TRIPLES_SYSTEM,
                user_prompt=self.EXTRACT_TRIPLES_USER.format(
                    content=episode.content,
                    emotional_tag=episode.emotional_tag,
                    timestamp=episode.timestamp.isoformat(),
                ),
                temperature=0.2, max_tokens=400, json_mode=True,
            )
            data = json.loads(raw)
            triples = data.get("triples", [])
        except (json.JSONDecodeError, KeyError, RuntimeError) as e:
            print(f"⚠️  LLM failed ({e}), fallback to heuristics")
            return self._heuristic_extract(episode, clock)

        print(f"✓ ({len(triples)} triple(s))")
        facts = []
        now = clock.timestamp()
        for t in triples:
            facts.append(SemanticFact(
                subject=t.get("subject", "?").strip().lower(),
                predicate=t.get("predicate", "?").strip().lower(),
                object=t.get("object", "?").strip().lower(),
                confidence=float(t.get("confidence", 0.5)),
                supporting_episodes=[episode.id],
                created_at=now,
                last_reinforced=now,
                reinforcement_count=0,
            ))
        return facts

    # ── Stage 2: Consolidation ────────────────────────────────────────────

    def consolidate_facts(self, facts: list[SemanticFact],
                          clock: VirtualClock) -> tuple[list[SemanticFact], list[str], list[TemporalRelation]]:
        if not facts:
            return facts, [], []

        if not self.use_llm:
            return self._heuristic_consolidate(facts)

        print("    🤖 LLM: consolidating facts …", end=" ", flush=True)
        facts_dicts = [
            {"idx": i, "subject": f.subject, "predicate": f.predicate,
             "object": f.object, "confidence": f.confidence}
            for i, f in enumerate(facts)
        ]
        try:
            raw = self.llm.complete(
                system_prompt=self.CONSOLIDATE_SYSTEM,
                user_prompt=self.CONSOLIDATE_USER.format(
                    facts_json=json.dumps(facts_dicts, indent=2)),
                temperature=0.2, max_tokens=800, json_mode=True,
            )
            data = json.loads(raw)
            consolidated = data.get("consolidated_facts", [])
            patterns = data.get("patterns", [])
            temp_rels_raw = data.get("temporal_relations", [])
        except (json.JSONDecodeError, KeyError, RuntimeError) as e:
            print(f"⚠️  LLM failed ({e}), fallback to heuristics")
            return self._heuristic_consolidate(facts)

        print(f"✓ ({len(consolidated)} consolidated, {len(patterns)} patterns, {len(temp_rels_raw)} temporal)")
        if patterns:
            for p in patterns:
                print(f"      📌 pattern: {p}")

        temporal_relations: list[TemporalRelation] = []
        for tr in temp_rels_raw:
            temporal_relations.append(TemporalRelation(
                relation_type=tr.get("relation_type", "sequence"),
                fact_a_subject=tr.get("fact_a_subject", ""),
                fact_a_predicate=tr.get("fact_a_predicate", ""),
                fact_b_subject=tr.get("fact_b_subject", ""),
                fact_b_predicate=tr.get("fact_b_predicate", ""),
                description=tr.get("description", ""),
                confidence=float(tr.get("confidence", 0.7)),
            ))
        if temporal_relations:
            print(f"      ⏳ temporal relations detected:")
            for tr in temporal_relations:
                print(f"         · {tr.description} ({tr.relation_type}, conf={tr.confidence:.2f})")

        now = clock.timestamp()
        result = []
        for c in consolidated:
            indices = c.get("supporting_indices", [])
            ep_ids = []
            for idx in indices:
                if 0 <= idx < len(facts):
                    ep_ids.extend(facts[idx].supporting_episodes)
            result.append(SemanticFact(
                subject=c.get("subject", "?").strip().lower(),
                predicate=c.get("predicate", "?").strip().lower(),
                object=c.get("object", "?").strip().lower(),
                confidence=min(1.0, float(c.get("confidence", 0.5))),
                supporting_episodes=list(set(ep_ids)),
                created_at=now,
                last_reinforced=now,
                reinforcement_count=0,
            ))
        return result, patterns, temporal_relations

    # ── Stage 3: Semantic → Beliefs ───────────────────────────────────────

    def semantic_to_beliefs(self, facts: list[SemanticFact],
                            patterns: list[str],
                            temporal_relations: list[TemporalRelation]) -> list[Belief]:
        if not facts:
            return []

        if not self.use_llm:
            return self._heuristic_beliefs(facts)

        print("    🤖 LLM: forming beliefs …", end=" ", flush=True)
        facts_dicts = [
            {"subject": f.subject, "predicate": f.predicate,
             "object": f.object, "confidence": f.confidence}
            for f in facts
        ]
        temporal_json = [
            {"type": tr.relation_type, "description": tr.description,
             "confidence": tr.confidence}
            for tr in temporal_relations
        ]
        try:
            raw = self.llm.complete(
                system_prompt=self.BELIEFS_SYSTEM,
                user_prompt=self.BELIEFS_USER.format(
                    facts_json=json.dumps(facts_dicts, indent=2),
                    patterns_json=json.dumps(patterns, indent=2),
                    temporal_json=json.dumps(temporal_json, indent=2),
                ),
                temperature=0.3, max_tokens=600, json_mode=True,
            )
            data = json.loads(raw)
            belief_dicts = data.get("beliefs", [])
        except (json.JSONDecodeError, KeyError, RuntimeError) as e:
            print(f"⚠️  LLM failed ({e}), fallback to heuristics")
            return self._heuristic_beliefs(facts)

        print(f"✓ ({len(belief_dicts)} belief(s))")
        now = datetime.now()
        beliefs = []
        for b in belief_dicts:
            beliefs.append(Belief(
                statement=b.get("statement", "?"),
                strength=min(1.0, max(0.0, float(b.get("strength", 0.5)))),
                rationale=b.get("rationale", ""),
                created_at=now,
                last_reinforced=now,
                last_updated=now,
            ))
        return beliefs

    # ── Stage 4: Recall Query Expansion (with temporal intent) ────────────

    def expand_query(self, query: str, clock: VirtualClock) -> dict:
        """
        Returns dict with keys: search_terms, concepts, temporal_intent
        """
        if not self.use_llm:
            terms = [w.strip().lower() for w in query.split() if len(w.strip()) > 2]
            return {"search_terms": terms, "concepts": [],
                    "temporal_intent": self._heuristic_temporal_intent(query, clock)}

        print("    🤖 LLM: expanding recall query …", end=" ", flush=True)
        try:
            raw = self.llm.complete(
                system_prompt=self.RECALL_SYSTEM,
                user_prompt=self.RECALL_USER.format(
                    query=query,
                    now=clock.timestamp().isoformat(),
                ),
                temperature=0.3, max_tokens=400, json_mode=True,
            )
            data = json.loads(raw)
        except (json.JSONDecodeError, KeyError, RuntimeError) as e:
            print(f"⚠️  LLM failed ({e}), using naive")
            terms = [w.strip().lower() for w in query.split() if len(w.strip()) > 2]
            return {"search_terms": terms, "concepts": [],
                    "temporal_intent": self._heuristic_temporal_intent(query, clock)}

        ti = data.get("temporal_intent", {})
        print(f"✓ (terms={data.get('search_terms', [])}, temporal={ti.get('has_temporal', False)})")
        return data

    @staticmethod
    def _heuristic_temporal_intent(query: str, clock: VirtualClock) -> dict:
        """Simple keyword-based temporal intent detection."""
        q = query.lower()
        hours = None
        direction = "none"
        ref = ""
        has_temp = False
        if any(w in q for w in ["last week", "past week", "previous week"]):
            hours = 24 * 7
            direction = "before"
            ref = "one week ago"
            has_temp = True
        elif any(w in q for w in ["yesterday", "last day", "past day"]):
            hours = 24
            direction = "before"
            ref = "yesterday"
            has_temp = True
        elif any(w in q for w in ["recently", "lately", "last few days"]):
            hours = 24 * 3
            direction = "recent"
            ref = "recent"
            has_temp = True
        elif any(w in q for w in ["before", "prior to", "earlier"]):
            direction = "before"
            has_temp = True
        elif any(w in q for w in ["after", "since", "following"]):
            direction = "after"
            has_temp = True
        elif any(w in q for w in ["first", "initial", "beginning"]):
            direction = "before"
            has_temp = True
        elif any(w in q for w in ["next", "then", "subsequently", "later"]):
            direction = "after"
            has_temp = True
        return {"has_temporal": has_temp, "direction": direction,
                "reference_point": ref, "time_window_hours": hours}

    # ── Heuristic fallbacks ───────────────────────────────────────────────

    @staticmethod
    def _heuristic_extract(episode: Episode, clock: VirtualClock) -> list[SemanticFact]:
        facts: list[SemanticFact] = []
        text = episode.content
        now = clock.timestamp()
        for verb in ["likes", "loves", "enjoys"]:
            if verb in text.lower():
                parts = text.lower().split(verb, 1)
                if len(parts) == 2:
                    subj = parts[0].strip().rstrip(",").strip('"')
                    obj = parts[1].strip().rstrip(".").strip('"')
                    if subj and obj:
                        facts.append(SemanticFact(
                            subject=subj, predicate=verb, object=obj,
                            confidence=0.6, supporting_episodes=[episode.id],
                            created_at=now, last_reinforced=now))
        for copula in [" is ", " feels ", " seems "]:
            if copula in text.lower():
                parts = text.lower().split(copula, 1)
                if len(parts) == 2:
                    subj = parts[0].strip().rstrip(",").strip('"')
                    obj = parts[1].strip().rstrip(".").strip('"')
                    if subj and obj:
                        facts.append(SemanticFact(
                            subject=subj, predicate=copula.strip(),
                            object=obj, confidence=0.5,
                            supporting_episodes=[episode.id],
                            created_at=now, last_reinforced=now))
        for verb in ["said", "mentioned", "told", "reported", "works"]:
            if verb in text.lower():
                parts = text.lower().split(verb, 1)
                if len(parts) == 2:
                    subj = parts[0].strip().rstrip(",").strip('"')
                    obj = parts[1].strip().rstrip(".").strip('"')
                    if subj and obj:
                        facts.append(SemanticFact(
                            subject=subj, predicate=verb, object=obj,
                            confidence=0.55, supporting_episodes=[episode.id],
                            created_at=now, last_reinforced=now))
        return facts

    @staticmethod
    def _heuristic_consolidate(facts: list[SemanticFact]) -> tuple[list[SemanticFact], list[str], list[TemporalRelation]]:
        for f in facts:
            if len(f.supporting_episodes) >= 2:
                f.confidence = min(1.0, f.confidence + 0.2 * len(f.supporting_episodes))
        return facts, [], []

    @staticmethod
    def _heuristic_beliefs(facts: list[SemanticFact]) -> list[Belief]:
        beliefs: list[Belief] = []
        by_subject: dict[str, list[SemanticFact]] = defaultdict(list)
        for f in facts:
            by_subject[f.subject].append(f)
        now = datetime.now()
        for subject, subj_facts in by_subject.items():
            likes = [f for f in subj_facts if f.predicate in ("likes", "loves", "enjoys")]
            if len(likes) >= 2:
                objects = [f.object for f in likes]
                beliefs.append(Belief(
                    statement=f"{subject} has a strong preference for {', '.join(objects)}",
                    strength=min(0.9, 0.4 + 0.15 * len(likes)),
                    rationale=f"based on {len(likes)} positive-affect mentions",
                    created_at=now, last_reinforced=now, last_updated=now))
            traits = [f for f in subj_facts if f.predicate in ("is", "feels", "seems")]
            if len(traits) >= 2:
                trait_objs = [f.object for f in traits]
                beliefs.append(Belief(
                    statement=f"{subject} tends to be {', '.join(trait_objs)}",
                    strength=min(0.85, 0.35 + 0.12 * len(traits)),
                    rationale=f"based on {len(traits)} trait-describing facts",
                    created_at=now, last_reinforced=now, last_updated=now))
        return beliefs


# ═══════════════════════════════════════════════════════════════════════════════
#  Forgetting-Curve Visualiser
# ═══════════════════════════════════════════════════════════════════════════════

def plot_forgetting_curve(
    forgetting: ForgettingModel,
    base_hours: float,
    gain: float,
    n_reinforcements_list: list[int],
    emotional_tag: str = "neutral",
    max_hours: float = 168.0,   # 1 week
    width: int = 50,
    height: int = 15,
) -> str:
    """
    ASCII plot of retention over time for different reinforcement counts.
    Shows the spacing effect: more reviews → slower forgetting.
    """
    lines: list[str] = []
    lines.append(f"  Forgetting Curve (base HL={base_hours}h, gain={gain}, {emotional_tag})")
    lines.append(f"  {'─' * width}")

    # Compute curves
    curves: dict[int, list[float]] = {}
    time_points = [max_hours * i / width for i in range(width + 1)]
    for n in n_reinforcements_list:
        hl = forgetting.half_life(base_hours, gain, n, emotional_tag)
        curves[n] = [forgetting.retention(t, 1.0, hl) for t in time_points]

    # Y-axis labels
    for row in range(height - 1, -1, -1):
        retention_level = row / (height - 1)
        line = ""
        for col in range(width + 1):
            # Find which curve to display (highest n that's visible)
            char = " "
            for n in sorted(n_reinforcements_list):
                if curves[n][col] >= retention_level - 0.02:
                    char = str(min(n, 9))
                    break
            if retention_level <= 0.01:
                char = "▀" if col % 2 == 0 else " "
            line += char
        label = f"{retention_level:.1f}│" if row % 3 == 0 else "  │"
        lines.append(f"  {label}{line}")

    # X-axis
    lines.append(f"  └{'─' * width}")
    # Time labels
    x_label = "0h"
    for i in [width // 4, width // 2, 3 * width // 4, width]:
        x_label += f"{max_hours * i / width:>8.0f}h"
    lines.append(f"   {x_label}")

    lines.append(f"\n  Reinforcement counts (digits 0–9):")
    for n in n_reinforcements_list:
        hl = forgetting.half_life(base_hours, gain, n, emotional_tag)
        lines.append(f"    n={n}  half-life={hl:.1f}h  retention@24h={curves[n][int(24/max_hours*width)]:.2%}")
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
#  Orchestrator
# ═══════════════════════════════════════════════════════════════════════════════

class CognitiveMemorySystem:
    """Full memory architecture with temporal reasoning and forgetting."""

    def __init__(self, llm_client: OpenRouterClient, use_llm: bool = True):
        self.clock = VirtualClock()
        self.forgetting = ForgettingModel()
        self.episodic = EpisodicStore()
        self.semantic = SemanticStore()
        self.beliefs = BeliefStore()
        self.engine = LLMConsolidationEngine(llm_client, use_llm=use_llm)
        self._ep_counter = 0
        self._patterns: list[str] = []
        self._temporal_relations: list[TemporalRelation] = []

    # ── Forgetting update ─────────────────────────────────────────────────

    def _update_all_retentions(self) -> None:
        """Recalculate retention for every stored item."""
        for ep in self.episodic.all():
            ep.retention = self.forgetting.episodic_retention(ep, self.clock)
        for f in self.semantic.all():
            f.retention = self.forgetting.semantic_retention(f, self.clock)
        for b in self.beliefs.all():
            b.retention = self.forgetting.belief_retention(b, self.clock)

    def _reactivate_episode(self, ep: Episode) -> None:
        """Mark an episode as accessed — resets its decay clock."""
        ep.last_accessed = self.clock.timestamp()
        ep.access_count += 1
        ep.retention = self.forgetting.episodic_retention(ep, self.clock)

    def _reactivate_fact(self, fact: SemanticFact) -> None:
        fact.last_reinforced = self.clock.timestamp()
        fact.reinforcement_count += 1
        fact.retention = self.forgetting.semantic_retention(fact, self.clock)

    def _reactivate_belief(self, belief: Belief) -> None:
        belief.last_reinforced = self.clock.timestamp()
        belief.reinforcement_count += 1

    # ── Time simulation ───────────────────────────────────────────────────

    def simulate_time_passage(self, hours: float,
                              show_decay: bool = True) -> None:
        """
        Advance the virtual clock and apply forgetting to all memories.
        This is the core "forgetting" mechanism.
        """
        self.clock.advance(hours=hours)
        self._update_all_retentions()

        if show_decay:
            print(f"\n  ⏰ TIME PASSES: {hours:.0f} hour(s)")
            print(f"  📅 Virtual clock now: {self.clock.timestamp().strftime('%Y-%m-%d %H:%M')}")
            # Show what's been forgotten
            forgotten_eps = [e for e in self.episodic.all() if e.retention < 0.3]
            forgotten_facts = [f for f in self.semantic.all() if f.retention < 0.3]
            if forgotten_eps:
                print(f"  💤 Episodic memories fading: {len(forgotten_eps)} below 30% retention")
                for ep in forgotten_eps[:2]:
                    print(f"      · [{ep.id}] \"{ep.content[:45]}…\" retention={ep.retention:.2%}")
            if forgotten_facts:
                print(f"  💤 Semantic facts fading: {len(forgotten_facts)} below 30% retention")

    # ── RETAIN ────────────────────────────────────────────────────────────

    def perceive(self, content: str, emotional_tag: str = "neutral",
                 source: str = "user") -> Episode:
        """Step 1: Encode raw experience → episodic store."""
        self._ep_counter += 1
        ts = self.clock.timestamp()
        ep = Episode(
            id=f"ep-{self._ep_counter:03d}",
            timestamp=ts,
            content=content,
            emotional_tag=emotional_tag,
            source=source,
            last_accessed=ts,
            access_count=0,
            retention=1.0,
        )
        self.episodic.store(ep)
        print(f'  [Episodic]  Encoded: "{content[:55]}{"…" if len(content)>55 else ""}"  ({emotional_tag})  [{ts.strftime("%H:%M")}]')
        return ep

    def extract_semantics(self, episode: Episode) -> list[SemanticFact]:
        """Step 2: LLM extracts triples → semantic store."""
        facts = self.engine.episodic_to_semantic(episode, self.clock)
        for f in facts:
            self.semantic.store(f)
        if facts:
            print(f"  [Semantic]  Stored {len(facts)} fact(s):")
            for f in facts:
                print(f"      • {f.subject} {f.predicate} {f.object}  (conf={f.confidence:.2f})")
        return facts

    def run_consolidation(self) -> list[Belief]:
        """Steps 3 & 4: LLM consolidates facts, then forms beliefs."""
        print("\n── Consolidation Cycle (LLM) ──")
        all_facts = self.semantic.all()

        consolidated, patterns, temp_rels = self.engine.consolidate_facts(
            all_facts, self.clock)
        self._patterns = patterns
        self._temporal_relations = temp_rels

        # Replace semantic store with consolidated facts
        self.semantic = SemanticStore()
        for f in consolidated:
            self.semantic.store(f)
        high_conf = [f for f in consolidated if f.confidence >= 0.7]
        if high_conf:
            print(f"  ✓ {len(high_conf)} high-confidence facts after consolidation")

        # Form beliefs
        new_beliefs = self.engine.semantic_to_beliefs(
            consolidated, patterns, temp_rels)
        for b in new_beliefs:
            self.beliefs.store(b)
        if new_beliefs:
            print(f"  ✓ Formed/updated {len(new_beliefs)} belief(s):")
            for b in new_beliefs:
                print(f'      🧠 "{b.statement}"  (strength={b.strength:.2f})')
                if b.rationale:
                    print(f'         └─ {b.rationale}')
        return new_beliefs

    # ── RECALL (with temporal reasoning) ──────────────────────────────────

    def recall(self, query: str, verbose: bool = True) -> dict:
        """
        Top-down recall with temporal reasoning and reactivation:
          Query → (LLM expand + temporal intent) → Beliefs → Semantic → Episodic
        Recalled items get reactivated (spacing effect).
        """
        if verbose:
            print(f'\n── Recall: "{query}" ──')

        # Stage 4: LLM query expansion + temporal intent detection
        expansion = self.engine.expand_query(query, self.clock)
        all_terms = set(expansion.get("search_terms", []) +
                        expansion.get("concepts", []) +
                        [query.lower()])
        temporal_intent = expansion.get("temporal_intent", {})

        # ── Temporal window calculation ──
        after_dt: datetime | None = None
        before_dt: datetime | None = None
        if temporal_intent.get("has_temporal"):
            tw_hours = temporal_intent.get("time_window_hours")
            direction = temporal_intent.get("direction", "none")
            now = self.clock.timestamp()
            if tw_hours is not None:
                if direction in ("before", "recent"):
                    after_dt = now - timedelta(hours=tw_hours)
                    before_dt = now
                elif direction == "after":
                    after_dt = now
                    before_dt = now + timedelta(hours=tw_hours)
                elif direction == "around":
                    after_dt = now - timedelta(hours=tw_hours / 2)
                    before_dt = now + timedelta(hours=tw_hours / 2)
            if verbose and after_dt:
                print(f"  ⏳ Temporal filter: {direction}, window={tw_hours}h")

        # Level 1: Activate relevant beliefs
        relevant_beliefs: list[Belief] = []
        for t in all_terms:
            relevant_beliefs.extend(self.beliefs.retrieve(t))
        seen_b = set()
        unique_beliefs: list[Belief] = []
        for b in relevant_beliefs:
            if b.statement not in seen_b:
                seen_b.add(b.statement)
                unique_beliefs.append(b)
                self._reactivate_belief(b)   # ← reactivation

        # Sort by retention * strength (forgetting-aware ranking)
        unique_beliefs.sort(key=lambda b: b.retention * b.strength, reverse=True)

        if verbose and unique_beliefs:
            print(f"  [Beliefs]   Activated {len(unique_beliefs)} belief(s):")
            for b in unique_beliefs:
                retention_bar = _retention_bar(b.retention)
                print(f'      {retention_bar} "{b.statement}" (strength={b.strength:.2f}, retention={b.retention:.0%})')

        # Level 2: Spread to semantic facts
        semantic_results: list[SemanticFact] = []
        for t in all_terms:
            semantic_results.extend(self.semantic.retrieve(subject=t))
            semantic_results.extend(self.semantic.retrieve(predicate=t))
        seen_s = set()
        unique_sem: list[SemanticFact] = []
        for f in semantic_results:
            key = (f.subject, f.predicate, f.object)
            if key not in seen_s:
                seen_s.add(key)
                unique_sem.append(f)
                self._reactivate_fact(f)     # ← reactivation

        unique_sem.sort(key=lambda f: f.retention * f.confidence, reverse=True)

        if verbose and unique_sem:
            print(f"  [Semantic]  Retrieved {len(unique_sem)} fact(s):")
            for f in unique_sem:
                retention_bar = _retention_bar(f.retention)
                print(f"      {retention_bar} {f.subject} {f.predicate} {f.object}  (conf={f.confidence:.2f}, retention={f.retention:.0%})")

        # Level 3: Surface supporting episodes (with temporal filtering)
        episodic_results: list[Episode] = []
        for f in unique_sem:
            for ep_id in f.supporting_episodes:
                for ep in self.episodic.all():
                    if ep.id == ep_id and ep not in episodic_results:
                        # Apply temporal filter
                        if after_dt and ep.timestamp < after_dt:
                            continue
                        if before_dt and ep.timestamp > before_dt:
                            continue
                        episodic_results.append(ep)
                        self._reactivate_episode(ep)  # ← reactivation

        # Also search directly for episodes matching the query
        for ep in self.episodic.retrieve(
            query, limit=10, min_retention=0.05,
            after=after_dt, before=before_dt):
            if ep not in episodic_results:
                episodic_results.append(ep)
                self._reactivate_episode(ep)

        episodic_results.sort(key=lambda e: (e.retention, e.timestamp), reverse=True)

        if verbose and episodic_results:
            print(f"  [Episodic]  Surfaced {len(episodic_results)} episode(s):")
            for ep in episodic_results:
                retention_bar = _retention_bar(ep.retention)
                print(f'      {retention_bar} [{ep.timestamp.strftime("%H:%M")}] "{ep.content[:50]}…" (retention={ep.retention:.0%})')

        # If temporal relations match, highlight them
        if self._temporal_relations and verbose:
            matching_trs = [
                tr for tr in self._temporal_relations
                if any(t in tr.description.lower() or
                       t in tr.fact_a_subject.lower() or
                       t in tr.fact_b_subject.lower()
                       for t in all_terms)
            ]
            if matching_trs:
                print(f"  ⏳ [Temporal]  {len(matching_trs)} relevant temporal relation(s):")
                for tr in matching_trs:
                    print(f"      · {tr.description}")

        return {
            "beliefs": unique_beliefs,
            "semantic": unique_sem,
            "episodic": episodic_results,
            "temporal_intent": temporal_intent,
        }

    # ── Temporal-specific query methods ───────────────────────────────────

    def recall_before(self, reference_event: str, verbose: bool = True) -> dict:
        """Recall events that happened before a reference point."""
        return self.recall(f"before {reference_event}", verbose)

    def recall_after(self, reference_event: str, verbose: bool = True) -> dict:
        """Recall events that happened after a reference point."""
        return self.recall(f"after {reference_event}", verbose)

    def recall_recent(self, verbose: bool = True) -> dict:
        """Recall recent events."""
        return self.recall("recently", verbose)

    def recall_sequence(self, subject: str, verbose: bool = True) -> dict:
        """Recall the temporal sequence of events for a subject."""
        return self.recall(f"what happened with {subject} in order", verbose)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _retention_bar(retention: float, width: int = 5) -> str:
    """Mini retention bar for inline display."""
    filled = int(retention * width)
    if retention > 0.7:
        bar = "█" * filled + "░" * (width - filled)
    elif retention > 0.3:
        bar = "▓" * filled + "░" * (width - filled)
    else:
        bar = "▒" * filled + "░" * (width - filled)
    return f"[{bar}]"


# ═══════════════════════════════════════════════════════════════════════════════
#  Demo
# ═══════════════════════════════════════════════════════════════════════════════

def run_demo(use_llm: bool = True):
    mode = "LLM (OpenRouter)" if use_llm else "Heuristic (no LLM)"
    print("=" * 72)
    print("  COGNITIVE MEMORY SYSTEM — with Temporal Reasoning & Forgetting")
    print(f"  Mode: {mode}")
    print("=" * 72)

    # ── Initialise ──
    try:
        llm = OpenRouterClient() if use_llm else None
    except ValueError as e:
        print(f"\n⚠️  {e}")
        print("   Falling back to heuristic mode.\n")
        use_llm = False
        llm = None

    if use_llm:
        print(f"  Model: {llm.model}")

    agent = CognitiveMemorySystem(llm, use_llm=use_llm)

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 1: EXPERIENCING
    # ═══════════════════════════════════════════════════════════════════════

    print("\n▶ PHASE 1: Experiencing (Episodic → Semantic Encoding)")
    print("-" * 56)

    interactions = [
        ("Alice said she loves hiking in the mountains every weekend",
         "positive", "user"),
        ("Alice mentioned she works as a data scientist at a startup",
         "neutral", "user"),
        ("Alice feels anxious about public speaking at conferences",
         "negative", "user"),
        ("Alice loves hiking and told me about her recent trip to the Alps",
         "positive", "user"),
        ("Alice said she enjoys quiet mornings with coffee and a book",
         "positive", "user"),
    ]

    for content, tag, src in interactions:
        ep = agent.perceive(content, tag, src)
        agent.extract_semantics(ep)

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 2: CONSOLIDATION
    # ═══════════════════════════════════════════════════════════════════════

    print("\n▶ PHASE 2: Consolidation (Semantic → Beliefs)")
    print("-" * 56)
    agent.run_consolidation()

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 3: IMMEDIATE RECALL (fresh memories — high retention)
    # ═══════════════════════════════════════════════════════════════════════

    print("\n▶ PHASE 3: Immediate Recall (fresh memories)")
    print("-" * 56)

    agent.recall("hiking")
    agent.recall("work")

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 4: TIME PASSES — FORGETTING
    # ═══════════════════════════════════════════════════════════════════════

    print("\n▶ PHASE 4: Time Passage & Forgetting")
    print("-" * 56)

    # Show the forgetting curve before time passes
    print(plot_forgetting_curve(
        agent.forgetting,
        base_hours=ForgettingModel.EPISODIC_BASE_HL,
        gain=ForgettingModel.EPISODIC_GAIN,
        n_reinforcements_list=[0, 1, 3, 6],
        emotional_tag="neutral",
        max_hours=72.0,
    ))

    # Simulate 12 hours passing (overnight)
    agent.simulate_time_passage(12.0)

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 5: RECALL AFTER FORGETTING
    # ═══════════════════════════════════════════════════════════════════════

    print("\n▶ PHASE 5: Recall After 12 Hours (some decay)")
    print("-" * 56)

    agent.recall("hiking")
    agent.recall("anxious")

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 6: MORE TIME — DEEPER FORGETTING
    # ═══════════════════════════════════════════════════════════════════════

    agent.simulate_time_passage(48.0)   # 2 more days

    print("\n▶ PHASE 6: Recall After 60 Hours (significant decay)")
    print("-" * 56)

    agent.recall("coffee")

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 7: TEMPORAL REASONING QUERIES
    # ═══════════════════════════════════════════════════════════════════════

    print("\n▶ PHASE 7: Temporal Reasoning Queries")
    print("-" * 56)

    agent.recall("what did Alice do recently")
    agent.recall("what happened first with Alice")

    # ═══════════════════════════════════════════════════════════════════════
    #  PHASE 8: REACTIVATION — REPEATED RECALL STRENGTHENS
    # ═══════════════════════════════════════════════════════════════════════

    print("\n▶ PHASE 8: Repeated Recall (Spacing Effect — Reactivation)")
    print("-" * 56)

    # Repeatedly recall "hiking" — each recall reactivates and strengthens
    for i in range(3):
        print(f"\n  ── Recall attempt {i+1} ──")
        agent.recall("hiking", verbose=(i < 2))  # verbose only first 2

    # ═══════════════════════════════════════════════════════════════════════
    #  FINAL STATE
    # ═══════════════════════════════════════════════════════════════════════

    print("\n" + "=" * 72)
    print("  FINAL MEMORY STATE")
    print("=" * 72)

    print(f"\n📖 Episodic Store:  {len(agent.episodic.all())} episodes")
    for ep in sorted(agent.episodic.all(), key=lambda e: -e.retention):
        bar = _retention_bar(ep.retention)
        print(f"  {bar} [{ep.id}] \"{ep.content[:50]}…\" (acc={ep.access_count}, ret={ep.retention:.0%})")

    print(f"\n📚 Semantic Store:  {len(agent.semantic.all())} facts")
    for f in sorted(agent.semantic.all(), key=lambda f: -f.retention):
        bar = _retention_bar(f.retention)
        print(f"  {bar} {f.subject} {f.predicate} {f.object} (conf={f.confidence:.2f}, ret={f.retention:.0%})")

    beliefs = agent.beliefs.all()
    print(f"\n🧠 Belief Store:    {len(beliefs)} beliefs")
    for b in sorted(beliefs, key=lambda b: -b.retention * b.strength):
        bar = _retention_bar(b.retention)
        print(f'  {bar} "{b.statement}" (strength={b.strength:.2f}, ret={b.retention:.0%})')

    if use_llm and llm:
        print(f"\n  📊 LLM calls made: {llm.call_count}")

    print("\n" + "-" * 56)
    print("  Flow summary:")
    print("    Retain:   Episodic → Semantic → Consolidation → Beliefs  ✓")
    print("    Recall:   Query → (LLM+Temp) → Beliefs → Semantic → Episodic  ✓")
    print("    Temporal: before/after/recent queries, pattern detection  ✓")
    print("    Forgetting: Ebbinghaus decay, spacing effect, reactivation  ✓")
    print("-" * 56)


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    use_llm = "--no-llm" not in sys.argv

    if use_llm and "OPENROUTER_API_KEY" not in os.environ:
        os.environ["OPENROUTER_API_KEY"] = getpass.getpass("Enter API Key: ")
    if use_llm and "OPENROUTER_MODEL" not in os.environ:
        os.environ["OPENROUTER_MODEL"] = input("Enter Model: ")

    run_demo(use_llm=use_llm)