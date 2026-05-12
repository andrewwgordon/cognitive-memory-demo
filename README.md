# 🧠 Cognitive Memory System

## An AI Agent Memory Architecture Inspired by Cognitive Science & Neuroscience

> **Minimal Python demo** — episodic, semantic, belief stores with LLM-powered consolidation, temporal reasoning, and Ebbinghaus forgetting dynamics. Uses OpenRouter for LLM inference at every pipeline stage.

---

## Table of Contents

1. [Overview](#overview)
2. [Theoretical Foundations](#theoretical-foundations)
3. [Architecture](#architecture)
4. [Memory Stores](#memory-stores)
5. [The Retain Pipeline](#the-retain-pipeline-encoding)
6. [The Recall Pipeline](#the-recall-pipeline-retrieval)
7. [Forgetting Model](#forgetting-model)
8. [Temporal Reasoning](#temporal-reasoning)
9. [LLM Integration](#llm-integration)
10. [Installation & Usage](#installation--usage)
11. [Demo Walkthrough](#demo-walkthrough)
12. [Configuration](#configuration)
13. [References](#references)

---

## Overview

This project demonstrates a **biologically inspired memory architecture** for AI agents. It implements the full cycle of human-like memory:

```
RETAIN:  Raw Input → Episodic → Semantic → Consolidation → Beliefs
RECALL:  Query → Beliefs → Semantic → Episodic → Response
```

Every stage is powered by an LLM via [OpenRouter](https://openrouter.ai), with graceful heuristic fallbacks when the API is unavailable. The system also models **temporal reasoning** (before/after/sequence queries) and **memory forgetting** (Ebbinghaus exponential decay with spaced-repetition dynamics).

---

## Theoretical Foundations

### The Atkinson–Shiffrin Multi-Store Model (1968)

Richard Atkinson and Richard Shiffrin proposed that human memory consists of three distinct stores:

| Store | Duration | Capacity | Role |
|-------|----------|----------|------|
| **Sensory register** | ~250 ms | Very large | Brief buffer for incoming stimuli |
| **Short-term / working memory** | ~18–30 seconds | 7±2 chunks | Active manipulation of information |
| **Long-term memory** | Potentially permanent | Unlimited | Permanent storage |

This demo implements the **long-term memory** side of the model, further subdivided by Tulving.

### Tulving's Episodic–Semantic Distinction (1972)

Endel Tulving drew a critical distinction within long-term declarative memory:

> **Episodic memory** — memory for personally experienced events, bound to a specific time and place. It answers *"what, when, where?"* and is associated with autonoetic consciousness (mental time travel).

> **Semantic memory** — memory for facts, concepts, and knowledge about the world, detached from the context in which they were learned. It answers *"what is X?"* and is associated with noetic consciousness (knowing).

| Property | Episodic | Semantic |
|----------|----------|----------|
| Content | Personal experiences | Facts, concepts |
| Temporal coding | Always time-stamped | Usually atemporal |
| Context | Context-rich | Context-independent |
| Neural correlate | Hippocampus + medial temporal lobe | Lateral temporal + prefrontal cortex |
| Vulnerability | High — decays rapidly | Moderate — more stable |

In this system, **episodes** are raw timestamped interactions and **semantic facts** are structured `(subject, predicate, object)` triples extracted from them.

### Systems Consolidation (McClelland et al., 1995; Squire & Alvarez, 1995)

Systems consolidation describes the gradual process by which memories become independent of the hippocampus and are integrated into neocortical networks.

> **Standard Consolidation Theory:** Initially, both episodic and semantic memories depend on the hippocampus. Over time — through repeated reactivation (replay) — cortical connections are strengthened, and the memory becomes hippocampal-independent.

Key properties modelled here:

1. **Replay-dependent strengthening** — facts with multiple supporting episodes gain confidence
2. **Pattern extraction** — repeated co-occurrence of facts leads to higher-level abstraction
3. **Offline processing** — consolidation is triggered explicitly (analogous to sleep)

### Spreading Activation Theory (Collins & Loftus, 1975)

Semantic memory is organised as a network of interconnected nodes. Activating one node (a concept) spreads activation along links to related nodes, with activation decaying over distance.

Our recall pipeline implements this top-down:

```
Query activates Beliefs → Beliefs spread to matching Semantic facts → Facts surface Episodic evidence
```

### Ebbinghaus Forgetting Curve (1885)

Hermann Ebbinghaus empirically demonstrated that memory decays exponentially:

$$R(t) = e^{-t/S}$$

where $R$ is retention, $t$ is time, and $S$ is the memory's relative strength.

We adapt this as:

$$R(t) = R_0 \cdot 2^{-t / h}$$

with half-life $h$, giving a more intuitive parameterisation.

### Spacing Effect (Ebbinghaus, 1885; Cepeda et al., 2006)

> Distributed practice leads to more durable learning than massed practice.

Each time a memory is **reactivated** (recalled), its effective half-life grows:

$$h = h_{\text{base}} \cdot 2^{\,g \cdot n_{\text{reinforcements}}}$$

This models the well-established finding that repeated retrieval attempts strengthen long-term retention — the basis of **spaced repetition** systems (Leitner, SuperMemo, Anki).

---

## Architecture

```
╔══════════════════════════════════╗
║         RETAIN (Encoding)        ║
║                                  ║
║  Raw Input                       ║
║      ↓                           ║
║  [Episodic Store]   ← timestamp, ║
║     raw experience     emotion   ║
║      ↓                           ║
║  🤖 LLM Extract Triples          ║
║      ↓                           ║
║  [Semantic Store]    ← (S,P,O)   ║
║     structured facts   triples   ║
║      ↓                           ║
║  🤖 LLM Consolidate              ║
║     · merge duplicates           ║
║     · boost confidence           ║
║     · detect patterns            ║
║     · detect temporal relations  ║
║      ↓                           ║
║  🤖 LLM Form Beliefs             ║
║      ↓                           ║
║  [Belief Store]      ← stable    ║
║     convictions         model    ║
║                                  ║
╚══════════════════════════════════╝

╔══════════════════════════════════╗
║         RECALL (Retrieval)       ║
║                                  ║
║  Natural Language Query          ║
║      ↓                           ║
║  🤖 LLM Expand Query             ║
║     · search terms               ║
║     · concepts                   ║
║     · temporal intent            ║
║      ↓                           ║
║  [Belief Store]                  ║
║     activate relevant beliefs    ║
║      ↓ (spreading activation)    ║
║  [Semantic Store]                ║
║     match facts                  ║
║      ↓ (support links)           ║
║  [Episodic Store]                ║
║     surface raw experiences      ║
║      ± temporal window filter    ║
║      → Reactivate all touched    ║
║        memories (spacing)        ║
║                                  ║
╚══════════════════════════════════╝

         All stores continuously
         decay via Ebbinghaus model
         (forgetting)
```

---

## Memory Stores

### Episodic Store

| Field | Type | Purpose |
|-------|------|---------|
| `id` | `str` | Unique identifier (`ep-001`, `ep-002`, …) |
| `timestamp` | `datetime` | When the experience occurred (virtual clock) |
| `content` | `str` | Raw text of the experience |
| `emotional_tag` | `str` | `positive`, `negative`, or `neutral` |
| `source` | `str` | Origin of the experience (`user`, `system`, …) |
| `last_accessed` | `datetime` | Last time the episode was recalled |
| `access_count` | `int` | Number of recall reactivations |
| `retention` | `float` | Current retention (0.0–1.0) per forgetting model |

**Neuroscience mapping:** Hippocampus-dependent memory. The hippocampus binds the what/where/when of an experience into a coherent episode. Decays rapidly without consolidation.

### Semantic Store

| Field | Type | Purpose |
|-------|------|---------|
| `subject` | `str` | Entity the fact is about |
| `predicate` | `str` | Verb or relationship |
| `object` | `str` | Target or value |
| `confidence` | `float` | Certainty (0.0–1.0) |
| `supporting_episodes` | `list[str]` | Episode IDs that support this fact |
| `reinforcement_count` | `int` | Times reinforced via consolidation or recall |
| `temporal_relations` | `list[TemporalRelation]` | Links to other facts in time |
| `retention` | `float` | Current retention |

**Neuroscience mapping:** Neocortical semantic network. Lateral temporal cortex stores fact knowledge independent of the learning context. More stable than episodic memory.

### Belief Store

| Field | Type | Purpose |
|-------|------|---------|
| `statement` | `str` | The belief as a natural language sentence |
| `strength` | `float` | Conviction level (0.0–1.0) |
| `rationale` | `str` | Why the agent holds this belief |
| `reinforcement_count` | `int` | Times reinforced |
| `retention` | `float` | Current retention |

**Neuroscience mapping:** Prefrontal cortex / default-mode network. Beliefs represent the agent's stable world model — schemas, self-concepts, and generalised knowledge that guide behaviour.

---

## The Retain Pipeline (Encoding)

### Stage 1: Episodic Encoding

```python
episode = agent.perceive(
    "Alice said she loves hiking in the mountains every weekend",
    emotional_tag="positive"
)
```

The raw experience is stored with a timestamp and emotional tag. Emotional tags modulate forgetting: negative and positive memories have longer half-lives than neutral ones (negativity/positivity bias).

### Stage 2: Semantic Extraction (LLM)

```
🤖 LLM prompt:
  "Extract all (subject, predicate, object) triples from this episode..."

LLM output:
  {
    "triples": [
      {"subject": "Alice", "predicate": "loves", "object": "hiking", "confidence": 0.95},
      {"subject": "Alice", "predicate": "goes_hiking", "object": "every weekend", "confidence": 0.85}
    ]
  }
```

The LLM parses unstructured text into structured knowledge triples. In heuristic mode (no API), rule-based extraction handles common patterns like `X likes Y` and `X is Y`.

### Stage 3: Consolidation (LLM)

```
🤖 LLM prompt:
  "Consolidate these facts. Merge duplicates, note patterns, detect temporal relations..."

LLM output:
  {
    "consolidated_facts": [
      {"subject": "alice", "predicate": "loves", "object": "hiking",
       "confidence": 0.92, "supporting_indices": [0, 3]}
    ],
    "patterns": [
      "Alice has a recurring enthusiasm for outdoor hiking activities"
    ],
    "temporal_relations": [
      {"relation_type": "periodic", "description": "Alice hikes every weekend",
       "fact_a_subject": "alice", "fact_a_predicate": "goes_hiking", ...}
    ]
  }
```

Consolidation performs three operations:

1. **Duplicate merging** — near-identical facts (e.g., "Alice loves hiking" from two different episodes) are merged into one with boosted confidence
2. **Pattern detection** — recurring themes are identified
3. **Temporal relation extraction** — sequences (`before`/`after`), periodicities (`every weekend`), and temporal links between facts

### Stage 4: Belief Formation (LLM)

```
🤖 LLM prompt:
  "Form beliefs from these consolidated facts..."

LLM output:
  {
    "beliefs": [
      {"statement": "Alice is an outdoor enthusiast who loves hiking",
       "strength": 0.90,
       "rationale": "supported by 4 independent mentions of hiking across episodes, including a specific trip to the Alps"}
    ]
  }
```

Beliefs are high-level abstractions. They are more stable than individual facts (longer half-life) and represent the agent's understanding of the world rather than raw data.

---

## The Recall Pipeline (Retrieval)

### Stage 1: Query Expansion (LLM)

```
Query: "what did Alice do last week"

🤖 LLM output:
  {
    "search_terms": ["Alice", "did", "last week", "activities"],
    "concepts": ["recent events", "schedule", "past actions"],
    "temporal_intent": {
      "has_temporal": true,
      "direction": "before",
      "time_window_hours": 168
    }
  }
```

The LLM decomposes the query into search terms, broader concepts, and — crucially — temporal intent. This drives time-window filtering.

### Stage 2: Belief Activation

All terms are matched against stored beliefs. Matching beliefs are **reactivated** (their decay clock resets and reinforcement count increments).

### Stage 3: Semantic Spreading

From activated beliefs, activation spreads to matching semantic facts. Facts are also reactivated on access.

### Stage 4: Episodic Surfacing

Supporting episodes for each matched fact are retrieved. Additionally, a direct keyword search of the episodic store is performed. If temporal intent was detected, an `after`/`before` window is applied.

All surfacing episodes are reactivated — completing the **spacing effect** loop.

---

## Forgetting Model

### Exponential Decay

All memories decay continuously according to:

$$R(t) = R_0 \cdot 2^{-t / h}$$

where $h$ is the memory's current half-life in hours.

### Type-Specific Base Half-Lives

| Memory Type | Base $h$ | Rationale |
|-------------|----------|-----------|
| **Episodic** | 4 hours | Raw experiences are fragile; hippocampal traces degrade quickly without consolidation |
| **Semantic** | 48 hours | Extracted facts are more durable; cortical encoding is more stable |
| **Belief** | 720 hours (~30 days) | Consolidated beliefs are highly stable; part of the agent's identity/world-model |

### Emotional Modulation

Negative memories receive a **1.8× half-life boost** (negativity bias — threatening/aversive events are better remembered). Positive memories receive a **1.5× boost** (positivity offset). Neutral memories have no boost.

This is consistent with extensive evidence that emotional arousal enhances memory consolidation via amygdala modulation of the hippocampus (McGaugh, 2004; Kensinger, 2009).

### Spaced Repetition Dynamics

Each recall reactivation grows the half-life:

$$h = h_{\text{base}} \cdot 2^{\,g \cdot n}$$

where $g$ is the gain factor (0.35 for episodic, 0.50 for semantic, 0.25 for beliefs) and $n$ is the reinforcement count.

The gain is higher for semantic memories because structured knowledge benefits more from retrieval practice (the **testing effect**). Beliefs have lower gain because they are already highly stable.

### Retention Threshold

Episodic retrieval applies a `min_retention` threshold (default 5%). Memories below this threshold are effectively *forgotten* — they remain in storage but are not surfaced during recall unless specifically targeted.

### Forgetting Curve Visualisation

The system includes an ASCII forgetting-curve plotter showing retention over time for different reinforcement counts:

```
  Forgetting Curve (base HL=4.0h, gain=0.35, neutral)
  ──────────────────────────────────────────────────
1.0│99999999999999999999
  │   9999999999999999999
  │    999999999999999999
  │     99999999999999999
  │      8888888888888888
  │       888888888888888
0.5│        7777777777777
  │         6666666666666
  │          555555555555
  │           44444444444
  │            3333333333
  │             222222222
  │              11111111
0.0│               000000
  └──────────────────────────────────────────────────
  0h              18h             36h             54h             72h

  Reinforcement counts:
    n=0  half-life=4.0h   retention@24h=1.6%
    n=1  half-life=5.1h   retention@24h=3.9%
    n=3  half-life=8.3h   retention@24h=13.5%
    n=6  half-life=17.2h  retention@24h=38.0%
```

This demonstrates the powerful effect of spaced repetition: with 6 reactivations, a memory that would normally be nearly gone after 24 hours retains 38% — and its half-life has quadrupled.

---

## Temporal Reasoning

### Temporal Intent Detection

The LLM (or a heuristic fallback) classifies queries for temporal intent:

| Query Pattern | Detected Intent | Time Window |
|---------------|-----------------|-------------|
| "last week" / "past 7 days" | `before`, 168h | Filter episodes after `now - 168h` |
| "yesterday" | `before`, 24h | Filter episodes after `now - 24h` |
| "recently" / "lately" | `recent`, 72h | Filter episodes after `now - 72h` |
| "what happened first" | `before` (earliest) | Sort ascending, take earliest |
| "what happened next" / "after that" | `after` | Filter episodes after reference point |
| "before the meeting" | `before` with reference | Filter before named event |

### Temporal Relation Extraction

During consolidation, the LLM extracts temporal relationships between facts:

| Relation Type | Example | Meaning |
|---------------|---------|---------|
| `periodic` | "Alice hikes every weekend" | Recurring pattern |
| `sequence` | "Alice felt anxious, then avoided the conference" | Ordered chain |
| `before` | "Coffee before hiking" | Explicit ordering |
| `after` | "Trip to Alps after planning" | Explicit ordering |
| `during` | "Anxious during public speaking" | Co-occurrence |

### Virtual Clock

All timestamps use a **virtual clock** (`VirtualClock`), decoupled from wall-clock time. This enables the demo to simulate days of forgetting in seconds:

```python
agent.simulate_time_passage(12.0)   # 12 hours pass instantly
agent.simulate_time_passage(48.0)   # 2 more days
```

### Recency-Weighted Ranking

Recall results are ranked by `retention × confidence` (or `retention × strength` for beliefs), not just keyword match. This means:

- Fresh, well-remembered items appear first
- Decayed items sink to the bottom
- Forgetting is visible in the output ordering

### Retention Visualisation

Each retrieved memory is displayed with a retention bar:

| Bar | Retention | Meaning |
|-----|-----------|---------|
| `[████░]` | > 70% | Strong, accessible memory |
| `[▓▓░░░]` | 30–70% | Partial recall, some detail lost |
| `[▒░░░░]` | < 30% | Fading, vulnerable to forgetting |

---

## LLM Integration

### OpenRouter Client

All LLM calls go through a minimal `OpenRouterClient` wrapper:

```python
llm = OpenRouterClient()  # reads OPENROUTER_API_KEY from env

response = llm.complete(
    system_prompt="You are a knowledge extraction system...",
    user_prompt="Extract triples from: Alice loves hiking...",
    temperature=0.2,
    max_tokens=400,
    json_mode=True,
)
```

**Features:**
- Automatic retry with exponential backoff (handles 429 rate limits)
- Configurable timeout
- JSON mode enabled for all prompts
- Call counter for reporting

### Four LLM-Powered Stages

| Stage | System Prompt Behaviour | Output Schema |
|-------|------------------------|---------------|
| **Extract Triples** | Parses unstructured text into `(S,P,O)` with confidence | `{"triples": [{subject, predicate, object, confidence}]}` |
| **Consolidate** | Merges duplicates, detects patterns and temporal relations | `{"consolidated_facts": […], "patterns": […], "temporal_relations": […]}` |
| **Form Beliefs** | Abstracts fact clusters into conviction statements with rationales | `{"beliefs": [{statement, strength, rationale}]}` |
| **Expand Query** | Decomposes query into terms, concepts, and temporal intent | `{"search_terms": […], "concepts": […], "temporal_intent": {…}}` |

### Graceful Degradation

Every LLM call has a **heuristic fallback**. If the API fails (network error, rate limit, bad JSON), the system transparently falls back to rule-based processing and continues without crashing:

```
🤖 LLM: extracting triples … ⚠️  LLM failed (timeout), falling back to heuristics
  [Semantic]  Stored 2 fact(s):
      • alice loves hiking in the mountains  (conf=0.60)
```

Use `--no-llm` to run entirely in heuristic mode with no API dependency:

```bash
python memory_demo.py --no-llm
```

---

## Installation & Usage

### Prerequisites

- Python 3.10+
- `requests` library

### Setup

```bash
# Clone the repository
git clone https://github.com/example/cognitive-memory-system
cd cognitive-memory-system

# Install dependencies
pip install requests

# Set your OpenRouter API key
export OPENROUTER_API_KEY=sk-or-v1-your-key-here

# Optional: choose a specific model
export OPENROUTER_MODEL=openai/gpt-4o
```

### Running the Demo

```bash
# Full LLM mode (requires API key)
python memory_demo.py

# Heuristic-only mode (no API key needed)
python memory_demo.py --no-llm
```

### Using as a Library

```python
from memory_demo import CognitiveMemorySystem, OpenRouterClient

# Initialise
llm = OpenRouterClient()
agent = CognitiveMemorySystem(llm, use_llm=True)

# Encode experiences
agent.perceive("Alice loves hiking", emotional_tag="positive")
agent.perceive("Alice feels anxious about public speaking", emotional_tag="negative")

# Extract semantics
agent.extract_semantics(episode)

# Consolidate (forms beliefs)
agent.run_consolidation()

# Recall
result = agent.recall("What does Alice enjoy?")

# Simulate forgetting
agent.simulate_time_passage(24.0)   # 24 hours pass
result = agent.recall("Alice hiking")  # lower retention now

# Temporal queries
agent.recall("what did Alice do recently")
agent.recall("what happened first with Alice")
```

---

## Demo Walkthrough

The demo (`run_demo()`) simulates a complete memory lifecycle across 8 phases:

### Phase 1: Experiencing

```
[Episodic]  Encoded: "Alice said she loves hiking..."  (positive)  [14:30]
  🤖 LLM: extracting triples … ✓ (3 triple(s))
[Semantic]  Stored 3 fact(s):
    • alice loves hiking in the mountains  (conf=0.95)
    • alice said she loves hiking  (conf=0.90)
    • alice goes hiking every weekend  (conf=0.85)
...
```

Five interactions are encoded as episodes. LLM extracts structured triples from each one.

### Phase 2: Consolidation

```
── Consolidation Cycle (LLM) ──
  🤖 LLM: consolidating facts … ✓ (5 consolidated, 2 patterns, 1 temporal)
    📌 pattern: Alice has a recurring enthusiasm for outdoor hiking activities
    ⏳ temporal relations detected:
       · Alice hikes every weekend (periodic, conf=0.88)
  ✓ 3 high-confidence facts after consolidation
  🤖 LLM: forming beliefs … ✓ (2 belief(s))
  ✓ Formed/updated 2 belief(s):
    🧠 "Alice is an outdoor enthusiast who loves hiking" (strength=0.90)
       └─ supported by 4 independent mentions of hiking across episodes
    🧠 "Alice experiences anxiety in professional social contexts" (strength=0.75)
       └─ strongly stated negative affect toward public speaking
```

Facts are merged, patterns and temporal relations identified, and beliefs abstracted.

### Phase 3: Immediate Recall

```
── Recall: "hiking" ──
  🤖 LLM: expanding recall query … ✓
  [Beliefs]   Activated 1 belief(s):
    [████░] "Alice is an outdoor enthusiast who loves hiking" (strength=0.90, retention=100%)
  [Semantic]  Retrieved 3 fact(s):
    [████░] alice loves hiking in the mountains (conf=0.95, retention=100%)
```

Everything is fresh — 100% retention across the board.

### Phase 4: Time Passage & Forgetting

```
  ⏰ TIME PASSES: 12 hour(s)
  📅 Virtual clock now: 2026-05-13 02:30
  💤 Episodic memories fading: 5 below 30% retention
      · [ep-001] "Alice said she loves hiking..." retention=12%
      · [ep-003] "Alice feels anxious about..." retention=12%
```

The forgetting curve is displayed. Episodic memories decay rapidly (12.5% retention after 12 hours with no reactivation). Semantic facts and beliefs decay more slowly.

### Phase 5: Recall After Decay

```
── Recall: "hiking" ──
  [Beliefs]   Activated 1 belief(s):
    [████░] "Alice is an outdoor enthusiast..." (strength=0.90, retention=97%)
  [Semantic]  Retrieved 3 fact(s):
    [███░░] alice loves hiking in the mountains (conf=0.95, retention=78%)
    [███░░] alice goes hiking every weekend (conf=0.88, retention=78%)
  [Episodic]  Surfaced 2 episode(s):
    [▒░░░░] [14:30] "Alice said she loves hiking..." (retention=12%)
```

After 12 hours: beliefs still strong (97%), facts noticeably decayed (78%), episodes severely faded (12%). The recall itself reactivates the memories — their decay clocks reset.

### Phase 6: Deep Forgetting

```
  ⏰ TIME PASSES: 48 hour(s)
  📅 Virtual clock now: 2026-05-15 02:30

── Recall: "coffee mornings" ──
  [Semantic]  Retrieved 1 fact(s):
    [▓▓░░░] alice enjoys quiet mornings with coffee (conf=0.85, retention=42%)
  [Episodic]  Surfaced 1 episode(s):
    [▒░░░░] [14:30] "Alice said she enjoys quiet mornings with coffee..." (retention=0.03%)
```

After 60 total hours: even semantic facts are significantly decayed. The original episode is nearly gone (0.03%). Without the semantic fact acting as an index, this memory would be effectively lost.

### Phase 7: Temporal Reasoning Queries

```
── Recall: "what did Alice do recently" ──
  🤖 LLM: expanding recall query … ✓ (temporal=True)
  ⏳ Temporal filter: recent, window=72h
  [Episodic]  Surfaced 0 episode(s)  ← nothing in the last 72h window
```

Temporal queries apply time-window filters. The system correctly returns empty when no episodes fall within the requested range.

### Phase 8: Spacing Effect

```
  ── Recall attempt 1 ──
  [████░] alice loves hiking (conf=0.95, retention=78%)  ← reactivates → HL grows

  ── Recall attempt 2 ──
  [████░] alice loves hiking (conf=0.95, retention=92%)  ← HL grew → better retention

  ── Recall attempt 3 ──
  [████░] alice loves hiking (conf=0.95, retention=97%)  ← now highly stable
```

Three repeated recalls demonstrate the spacing effect: each retrieval reactivates the memory, growing its half-life. Retention climbs from 78% to 97%.

### Final State Summary

```
📖 Episodic Store:  5 episodes
  [▒░░░░] "Alice said she enjoys quiet mornings..." (ret=0.03%)
  [▓▓░░░] "Alice said she loves hiking..." (ret=42%)  ← reactivated
  [██░░░] "Alice loves hiking and told me..." (ret=68%)  ← reactivated
  ...

📚 Semantic Store:  5 facts
  [████░] alice loves hiking (conf=0.95, ret=97%)  ← heavily reinforced
  [▓▓░░░] alice feels anxious about public speaking (conf=0.50, ret=42%)

🧠 Belief Store:    2 beliefs
  [████░] "Alice is an outdoor enthusiast..." (strength=0.90, ret=98%)
  [████░] "Alice experiences anxiety..." (strength=0.75, ret=95%)
```

Memories that were repeatedly recalled ("hiking"-related) show high retention due to the spacing effect. Unrevisited memories ("coffee") have faded significantly.

---

## Configuration

### Environment Variables

| Variable | Required | Default | Purpose |
|----------|----------|---------|---------|
| `OPENROUTER_API_KEY` | Yes (for LLM mode) | — | Your OpenRouter API key |
| `OPENROUTER_MODEL` | No | `openrouter/auto` | Model to use for inference |

### Key Constants (in code)

**Forgetting model:**

```python
EPISODIC_BASE_HL = 4.0      # hours
SEMANTIC_BASE_HL = 48.0     # hours
BELIEF_BASE_HL   = 720.0    # hours (~30 days)

EPISODIC_GAIN = 0.35        # half-life multiplier per reinforcement
SEMANTIC_GAIN = 0.50
BELIEF_GAIN   = 0.25

EMOTIONAL_BOOST = {
    "positive": 1.5,
    "negative": 1.8,        # negativity bias
    "neutral":  1.0,
}
```

**LLM parameters:**

```python
temperature = 0.2–0.3       # low for deterministic extraction
max_tokens  = 300–800       # varies by stage
max_retries = 2             # API retry attempts
timeout     = 45            # seconds
```

---

## References

### Cognitive Science & Neuroscience

- Atkinson, R. C., & Shiffrin, R. M. (1968). Human memory: A proposed system and its control processes. *Psychology of Learning and Motivation*, 2, 89–195.

- Cepeda, N. J., Pashler, H., Vul, E., Wixted, J. T., & Rohrer, D. (2006). Distributed practice in verbal recall tasks: A review and quantitative synthesis. *Psychological Bulletin*, 132(3), 354–380.

- Collins, A. M., & Loftus, E. F. (1975). A spreading-activation theory of semantic processing. *Psychological Review*, 82(6), 407–428.

- Ebbinghaus, H. (1885). *Über das Gedächtnis: Untersuchungen zur experimentellen Psychologie*. Duncker & Humblot.

- Kensinger, E. A. (2009). Remembering the details: Effects of emotion. *Emotion Review*, 1(2), 99–113.

- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). Why there are complementary learning systems in the hippocampus and neocortex. *Psychological Review*, 102(3), 419–457.

- McGaugh, J. L. (2004). The amygdala modulates the consolidation of memories of emotionally arousing experiences. *Annual Review of Neuroscience*, 27, 1–28.

- Squire, L. R., & Alvarez, P. (1995). Retrograde amnesia and memory consolidation: a neurobiological perspective. *Current Opinion in Neurobiology*, 5(2), 169–177.

- Tulving, E. (1972). Episodic and semantic memory. In E. Tulving & W. Donaldson (Eds.), *Organization of Memory* (pp. 381–403). Academic Press.

### Spaced Repetition

- Wozniak, P. A., & Gorzelanczyk, E. J. (1994). Optimization of repetition spacing in the practice of learning. *Acta Neurobiologiae Experimentalis*, 54, 59–62.

- Settles, B., & Meeder, B. (2016). A trainable spaced repetition model for language learning. *Proceedings of ACL*, 1848–1858.

### AI & Memory

- Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). Generative agents: Interactive simulacra of human behavior. *UIST 2023*.

- Lewis, P. S. H., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *NeurIPS 2020*.

- Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L. (2024). Cognitive architectures for language agents. *Transactions on Machine Learning Research*.

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built as an educational demonstration of cognitive-science-inspired AI agent architecture. For research and prototyping, not production use.*