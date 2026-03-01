# InterviewBot — Implementation Plan
**Version:** 1.0  
**Scope:** CV Evaluator · Q&A Evaluator · Candidate Evaluator (Final Verdict)  
**LLM Backend:** OpenAI-compatible HTTP interface (Replicate by default → Ollama swap later)  
**Config Format:** YAML  
**Parallelism:** `asyncio` + `httpx`

---

## Table of Contents

1. [Goals & Non-Goals](#1-goals--non-goals)
2. [Architecture Overview](#2-architecture-overview)
3. [Repository Structure](#3-repository-structure)
4. [Configuration System](#4-configuration-system)
5. [Data Models](#5-data-models)
6. [Component Specifications](#6-component-specifications)
7. [LLM Infrastructure](#7-llm-infrastructure)
8. [Prompt Specifications](#8-prompt-specifications)
9. [Edge Cases & Handling](#9-edge-cases--handling)
10. [Testing Strategy](#10-testing-strategy)
11. [Commit-by-Commit Plan](#11-commit-by-commit-plan)

---

## 1. Goals & Non-Goals

### In Scope
- `cv_evaluator` — extract candidate profile from raw CV text; evaluate CV against JD across configurable dimensions
- `qa_evaluator` — evaluate each question/answer pair across configurable dimensions using parallel per-dimension LLM calls
- `candidate_evaluator` — compile all evaluations into a final `CandidateEvaluation` with deterministic scoring and LLM-generated qualitative summary
- `shared` — enums, models, scoring logic, config loading
- `llm` — async OpenAI-compatible HTTP client, prompt loader, JSON response parser with retry
- `configs/` — YAML-driven dimension definitions, weights, scoring thresholds
- `prompts/` — versioned prompt files, one per dimension + profile + summary
- Unit tests (mocked LLM) + integration test skeleton (live API)
- CLI script to run a full session evaluation from a JSON file

### Out of Scope (for this plan)
- Question DB (Component 1 in the architecture doc)
- Session Manager and adaptive question selection
- Web / Voice interfaces
- Auth & context loader
- Report Generator (PDF/dashboard)
- Calibration set tooling

---

## 2. Architecture Overview

### 2.1 Full Component Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUTS                                   │
│                                                                 │
│   cv: CVDocument          jd: JobDescription                    │
│   questions: list[QuestionInput]   config_path: str             │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   CONFIG + INFRA LAYER                          │
│                                                                 │
│   EvalConfig ◄── load_config(config_path)                       │
│       │                                                         │
│       ├── LLMConfig ──► LLMClient (async httpx)                 │
│       ├── cv_dimensions: list[DimensionConfig]                  │
│       ├── qa_dimensions: list[DimensionConfig]                  │
│       └── scoring: ScoringConfig                                │
│                                                                 │
│   PromptLoader ◄── prompts/index.json + prompts/v1/*.md         │
└───────┬───────────────────────────────────────────────────────--┘
        │ (config, client, prompt_loader injected into all below)
        │
        ├──────────────────────────────────────────────┐
        │                                              │
        ▼                                              ▼
┌───────────────────────┐              ┌───────────────────────────┐
│    CV EVALUATOR       │              │      QA EVALUATOR         │
│                       │              │                           │
│  extract_profile()    │              │  evaluate_question()      │
│  ┌─────────────────┐  │              │  ┌─────────────────────┐  │
│  │ 1 LLM call      │  │              │  │ N parallel LLM calls│  │
│  │ → CandidateProf │  │              │  │ (one per dimension) │  │
│  └─────────────────┘  │              │  └─────────────────────┘  │
│                       │              │  ┌─────────────────────┐  │
│  evaluate_cv()        │              │  │ score_assembler     │  │
│  ┌─────────────────┐  │              │  │ → QuestionEvaluation│  │
│  │ N parallel LLM  │  │              │  └─────────────────────┘  │
│  │ calls (per dim) │  │              └──────────────┬────────────┘
│  └─────────────────┘  │                             │
│  ┌─────────────────┐  │              list[QuestionEvaluation]
│  │ score_assembler │  │                             │
│  │ → CVEvaluation  │  │                             │
│  └─────────────────┘  │                             │
└──────────┬────────────┘                             │
           │ CVEvaluation                             │
           │ CandidateProfile                         │
           └──────────────────────┬───────────────────┘
                                  │
                                  ▼
               ┌────────────────────────────────────────┐
               │        CANDIDATE EVALUATOR             │
               │                                        │
               │  compile_evaluation()                  │
               │  ┌──────────────────────────────────┐  │
               │  │ 1. Compute weighted CV score      │  │
               │  │ 2. Compute weighted Q&A score     │  │
               │  │ 3. Compute overall score          │  │
               │  │ 4. Apply floor checks             │  │
               │  │ 5. Resolve Recommendation (deter.)│  │
               │  │ 6. LLM call → qualitative summary │  │
               │  └──────────────────────────────────┘  │
               └───────────────────┬────────────────────┘
                                   │
                                   ▼
               ┌────────────────────────────────────────┐
               │         CandidateEvaluation            │
               │  (drives report generation, out-of-    │
               │   scope — consumed by Report Generator)│
               └────────────────────────────────────────┘
```

### 2.2 CV Evaluator Internals

```
cv_evaluator.runner.evaluate_cv(cv, jd, config, client, prompt_loader)
│
├── asyncio.gather(
│     evaluate_dimension("experience", cv, jd, ...),
│     evaluate_dimension("skills",     cv, jd, ...),
│     evaluate_dimension("education",  cv, jd, ...),
│     ...any custom dims from config...
│   )
│     │
│     └── For each dimension:
│           1. Load system prompt  ← prompt_loader.load(dim.prompt_key)
│           2. Build user prompt   ← f"JD:\n{jd}\n\nCV:\n{cv}"
│           3. client.complete()  (async httpx POST)
│           4. parse_json_response() → dict
│           5. parse_rating() → Rating enum
│           6. validate_justification()
│           ├── On parse failure: retry once with STRICT_SUFFIX appended
│           └── On second failure: DimensionScore(all_valid=False, best_effort)
│
└── assemble_cv_evaluation(dimension_scores, config)
      → CVEvaluation(dimension_scores, weighted_score, all_valid)
```

### 2.3 Q&A Evaluator Internals

```
qa_evaluator.runner.evaluate_question(question_input, config, client, prompt_loader)
│
├── asyncio.gather(
│     evaluate_qa_dimension("knowledge",     q_input, ...),
│     evaluate_qa_dimension("reasoning",     q_input, ...),
│     evaluate_qa_dimension("communication", q_input, ...),
│     ...any custom dims from config...
│   )
│     │
│     └── For each dimension:
│           1. Load system prompt  ← prompt_loader.load(dim.prompt_key)
│           2. Build user prompt:
│              f"Question:\n{q}\n\nReference Answer:\n{ref}\n\nCandidate Answer:\n{ans}"
│           3. client.complete()
│           4. parse_json_response() → dict
│           5. parse_rating() → Rating enum
│           6. validate_justification()
│           ├── On failure: retry once with STRICT_SUFFIX
│           └── On second failure: DimensionScore(all_valid=False)
│
└── assemble_question_evaluation(question_input, dim_scores, config)
      → QuestionEvaluation(weighted_score, all_valid)
```

### 2.4 LLM Retry Flow

```
client.complete(system_prompt, user_prompt)
│
├── Attempt 1
│   ├── POST /chat/completions (httpx, timeout=config.timeout_seconds)
│   ├── response.raise_for_status()
│   ├── parse_json_response(content)
│   │   ├── strip_code_fences()
│   │   ├── json.loads()            ──► LLMParseError if invalid JSON
│   │   ├── parse_rating()          ──► LLMParseError if unknown rating
│   │   └── validate_justification()──► LLMParseError if empty string
│   └── SUCCESS → return DimensionScore
│
├── On LLMParseError OR HTTP error:
│   └── Attempt 2 (user_prompt += STRICT_JSON_SUFFIX)
│       ├── POST /chat/completions
│       ├── parse_json_response(content)
│       └── SUCCESS → return DimensionScore(all_valid=True)
│
└── On second failure:
    └── return DimensionScore(all_valid=False, rating=ABSENT, justification="[parse_error]")
        NOTE: does NOT raise; caller's all_valid becomes False
```

### 2.5 Config Loading & Validation

```
load_config(path: str) → EvalConfig
│
├── yaml.safe_load(open(path))
├── Build EvalConfig dataclass tree
└── validate_config(config)
    ├── cv dimension weights sum to 1.0 ± 0.001  → ValueError if not
    ├── qa dimension weights sum to 1.0 ± 0.001  → ValueError if not
    ├── scoring.cv_weight + scoring.qa_weight == 1.0 ± 0.001  → ValueError if not
    ├── each dimension.id is unique within its list → ValueError if not
    ├── each dimension.prompt_key exists in prompts/index.json → ValueError if not
    └── floor scores are in [1.0, 5.0] range → ValueError if not
```

---

## 3. Repository Structure

```
interviewbot/
│
├── configs/
│   └── default.yaml                ← default dimension/weight/threshold config
│
├── cv_evaluator/
│   ├── __init__.py                 ← public API: extract_profile, evaluate_cv
│   ├── models.py                   ← CVEvaluation (see §5)
│   ├── profile_extractor.py        ← extract_profile()
│   ├── dimension_evaluator.py      ← evaluate_dimension() for a single CV dim
│   └── runner.py                   ← evaluate_cv() parallel orchestration
│
├── qa_evaluator/
│   ├── __init__.py                 ← public API: evaluate_question, evaluate_all_questions
│   ├── models.py                   ← QuestionInput, QuestionEvaluation (see §5)
│   ├── dimension_evaluator.py      ← evaluate_qa_dimension() for a single Q&A dim
│   └── runner.py                   ← evaluate_question() + evaluate_all_questions()
│
├── candidate_evaluator/
│   ├── __init__.py                 ← public API: compile_evaluation
│   ├── models.py                   ← CandidateEvaluation (see §5)
│   └── compiler.py                 ← compile_evaluation()
│
├── shared/
│   ├── __init__.py
│   ├── enums.py                    ← Rating, Recommendation
│   ├── models.py                   ← DimensionScore (shared by cv + qa evaluators)
│   ├── scoring.py                  ← weighted_average(), resolve_recommendation()
│   └── config.py                   ← all config dataclasses + load_config() + validate_config()
│
├── llm/
│   ├── __init__.py
│   ├── client.py                   ← LLMClient (async httpx, OpenAI-compatible)
│   ├── response_parser.py          ← strip_code_fences, parse_json, parse_rating,
│   │                               │  validate_justification, LLMParseError
│   └── prompt_loader.py            ← PromptLoader (reads index.json + .md files)
│
├── prompts/
│   ├── index.json                  ← maps prompt_key → versioned file path
│   └── v1/
│       ├── cv_profile.md           ← system prompt for profile extraction
│       ├── cv_experience.md        ← system prompt for experience dimension
│       ├── cv_skills.md
│       ├── cv_education.md
│       ├── qa_knowledge.md         ← system prompt for knowledge dimension
│       ├── qa_reasoning.md
│       ├── qa_communication.md
│       └── candidate_summary.md    ← system prompt for final qualitative summary
│
├── data/
│   └── sample_session.json         ← sample CV + JD + 5 Q&A pairs for CLI smoke test
│
├── scripts/
│   └── evaluate_session.py         ← CLI: load sample_session.json → run pipeline → print
│
├── tests/
│   ├── conftest.py                 ← shared fixtures (mock LLMClient, sample data)
│   ├── fixtures/
│   │   ├── sample_cv.txt
│   │   ├── sample_jd.txt
│   │   ├── mock_llm_responses.json ← canned LLM JSON responses keyed by prompt_key
│   │   └── expected_evaluations.json ← expected output shapes for assertions
│   │
│   ├── shared/
│   │   ├── test_enums.py
│   │   ├── test_models.py
│   │   ├── test_scoring.py
│   │   └── test_config.py          ← includes validation edge cases
│   │
│   ├── llm/
│   │   ├── test_response_parser.py ← all parse/retry edge cases
│   │   ├── test_client.py          ← mocked httpx transport
│   │   └── test_prompt_loader.py
│   │
│   ├── cv_evaluator/
│   │   ├── test_profile_extractor.py
│   │   ├── test_dimension_evaluator.py
│   │   └── test_runner.py          ← parallel execution, all_valid propagation
│   │
│   ├── qa_evaluator/
│   │   ├── test_dimension_evaluator.py
│   │   └── test_runner.py
│   │
│   ├── candidate_evaluator/
│   │   ├── test_models.py
│   │   └── test_compiler.py        ← scoring, floor checks, recommendation logic
│   │
│   └── integration/
│       ├── README.md               ← instructions: set REPLICATE_API_KEY, run with -m integration
│       └── test_full_pipeline.py   ← @pytest.mark.integration, hits real Replicate API
│
├── .env.example                    ← REPLICATE_API_KEY=<your key>
├── .gitignore
├── requirements.txt
├── requirements-dev.txt            ← pytest, pytest-asyncio, pytest-mock, httpx[test]
└── README.md
```

---

## 4. Configuration System

### 4.1 `configs/default.yaml` — Full Schema

```yaml
profile_name: "default"

llm:
  provider: "replicate"                    # informational; does not change client behavior
  model: "openai/gpt-4.1-mini"            # passed as model field in /chat/completions body
  base_url: "https://api.replicate.com/v1" # OpenAI-compatible base; /chat/completions appended
  max_tokens: 2000
  timeout_seconds: 30
  max_retries: 2                           # total attempts per LLM call (1 initial + 1 retry)

cv_dimensions:
  - id: "experience"
    label: "Experience"
    prompt_key: "cv_experience"            # must exist in prompts/index.json
    weight: 0.40
  - id: "skills"
    label: "Skills"
    prompt_key: "cv_skills"
    weight: 0.40
  - id: "education"
    label: "Education"
    prompt_key: "cv_education"
    weight: 0.20
  # weights must sum to 1.0

qa_dimensions:
  - id: "knowledge"
    label: "Knowledge"
    prompt_key: "qa_knowledge"
    weight: 0.40
  - id: "reasoning"
    label: "Reasoning"
    prompt_key: "qa_reasoning"
    weight: 0.35
  - id: "communication"
    label: "Communication"
    prompt_key: "qa_communication"
    weight: 0.25
  # weights must sum to 1.0

scoring:
  cv_weight: 0.40           # fraction of overall score coming from CV
  qa_weight: 0.60           # fraction of overall score coming from Q&A
                            # cv_weight + qa_weight must equal 1.0

  recommendation_thresholds:
    strong_proceed: 4.5     # overall_score >= 4.5 → STRONG_PROCEED
    proceed: 3.5            # overall_score >= 3.5 → PROCEED
    hold: 2.5               # overall_score >= 2.5 → HOLD
    # below hold threshold  →                         REJECT

  component_floor_scores:
    cv_minimum: 2.0         # if weighted CV score < 2.0 → force REJECT regardless of overall
    qa_minimum: 2.0         # if weighted Q&A score < 2.0 → force REJECT regardless of overall
```

### 4.2 Custom Client Config Example

A client deploying for a technical leadership role might use this config, overriding dimension weights and adding a custom dimension:

```yaml
profile_name: "tech_lead_v1"

llm:
  provider: "replicate"
  model: "openai/gpt-4.1-mini"
  base_url: "https://api.replicate.com/v1"
  max_tokens: 2000
  timeout_seconds: 30
  max_retries: 2

cv_dimensions:
  - id: "experience"
    label: "Experience"
    prompt_key: "cv_experience"
    weight: 0.50
  - id: "skills"
    label: "Skills"
    prompt_key: "cv_skills"
    weight: 0.30
  - id: "education"
    label: "Education"
    prompt_key: "cv_education"
    weight: 0.20

qa_dimensions:
  - id: "knowledge"
    label: "Knowledge"
    prompt_key: "qa_knowledge"
    weight: 0.30
  - id: "reasoning"
    label: "Reasoning"
    prompt_key: "qa_reasoning"
    weight: 0.30
  - id: "communication"
    label: "Communication"
    prompt_key: "qa_communication"
    weight: 0.20
  - id: "leadership"
    label: "Leadership & Mentorship"
    prompt_key: "qa_leadership"       # points to a client-provided prompt file
    weight: 0.20

scoring:
  cv_weight: 0.35
  qa_weight: 0.65
  recommendation_thresholds:
    strong_proceed: 4.2
    proceed: 3.3
    hold: 2.5
  component_floor_scores:
    cv_minimum: 2.5
    qa_minimum: 3.0
```

### 4.3 `prompts/index.json` — Full Schema

```json
{
  "active_version": "v1",
  "v1": {
    "cv_profile":         "v1/cv_profile.md",
    "cv_experience":      "v1/cv_experience.md",
    "cv_skills":          "v1/cv_skills.md",
    "cv_education":       "v1/cv_education.md",
    "qa_knowledge":       "v1/qa_knowledge.md",
    "qa_reasoning":       "v1/qa_reasoning.md",
    "qa_communication":   "v1/qa_communication.md",
    "candidate_summary":  "v1/candidate_summary.md"
  }
}
```

The `active_version` key tells `PromptLoader` which version to use by default.  
To add a v2 prompt, add a `"v2"` block and bump `active_version`. Old evaluations retain their version in `CandidateEvaluation.prompt_version` for audit purposes.

---

## 5. Data Models

All models use Python `dataclasses`. No ORM, no Pydantic in this plan (can be swapped later). Fields marked `# computed` are set by the assembler, not by the LLM caller.

### 5.1 `shared/enums.py`

```python
from enum import Enum

class Rating(Enum):
    EXCEEDS     = 5
    MEETS       = 4
    APPROACHING = 3
    BELOW       = 2
    ABSENT      = 1

RATING_MAP: dict[str, Rating] = {r.name: r for r in Rating}
# Usage: RATING_MAP["MEETS"] → Rating.MEETS

class Recommendation(Enum):
    STRONG_PROCEED = "strong_proceed"
    PROCEED        = "proceed"
    HOLD           = "hold"
    REJECT         = "reject"
```

### 5.2 `shared/models.py`

```python
from dataclasses import dataclass
from shared.enums import Rating

@dataclass
class DimensionScore:
    dimension_id:  str      # e.g. "knowledge", "experience"
    label:         str      # human-readable, from DimensionConfig.label
    rating:        Rating   # the enum value from the LLM response
    justification: str      # LLM-produced explanation text
    weight:        float    # weight as configured (stored for audit trail)
    all_valid:     bool     # False if retry failed; best-effort data
```

### 5.3 `shared/config.py`

```python
from dataclasses import dataclass, field
from typing import Optional
import yaml

@dataclass
class LLMConfig:
    provider:         str    # "replicate" | "ollama" | etc. (informational)
    model:            str    # passed in /chat/completions body
    base_url:         str    # base URL; client appends /chat/completions
    max_tokens:       int    # default: 2000
    timeout_seconds:  int    # default: 30
    max_retries:      int    # default: 2 (1 initial + 1 retry)

@dataclass
class DimensionConfig:
    id:          str    # unique within cv_dimensions or qa_dimensions
    label:       str    # human-readable label
    prompt_key:  str    # key in prompts/index.json
    weight:      float  # must be in (0, 1]; all weights in list must sum to 1.0

@dataclass
class RecommendationThresholds:
    strong_proceed: float   # default: 4.5
    proceed:        float   # default: 3.5
    hold:           float   # default: 2.5
    # below hold → REJECT

@dataclass
class ComponentFloorScores:
    cv_minimum: float   # default: 2.0
    qa_minimum: float   # default: 2.0

@dataclass
class ScoringConfig:
    cv_weight:                  float
    qa_weight:                  float
    recommendation_thresholds:  RecommendationThresholds
    component_floor_scores:     ComponentFloorScores

@dataclass
class EvalConfig:
    profile_name:   str
    llm:            LLMConfig
    cv_dimensions:  list[DimensionConfig]
    qa_dimensions:  list[DimensionConfig]
    scoring:        ScoringConfig


def load_config(path: str) -> EvalConfig:
    """Load and validate a YAML config file. Raises ValueError on invalid config."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    config = _build_config(raw)
    validate_config(config)
    return config


def validate_config(config: EvalConfig) -> None:
    """
    Raises ValueError with a descriptive message if config is invalid.
    Called automatically by load_config().
    """
    # 1. cv dimension weights sum to 1.0
    cv_sum = sum(d.weight for d in config.cv_dimensions)
    if abs(cv_sum - 1.0) > 0.001:
        raise ValueError(
            f"cv_dimensions weights must sum to 1.0, got {cv_sum:.4f}"
        )
    # 2. qa dimension weights sum to 1.0
    qa_sum = sum(d.weight for d in config.qa_dimensions)
    if abs(qa_sum - 1.0) > 0.001:
        raise ValueError(
            f"qa_dimensions weights must sum to 1.0, got {qa_sum:.4f}"
        )
    # 3. cv_weight + qa_weight == 1.0
    split_sum = config.scoring.cv_weight + config.scoring.qa_weight
    if abs(split_sum - 1.0) > 0.001:
        raise ValueError(
            f"scoring.cv_weight + scoring.qa_weight must equal 1.0, got {split_sum:.4f}"
        )
    # 4. unique dimension IDs
    cv_ids = [d.id for d in config.cv_dimensions]
    if len(cv_ids) != len(set(cv_ids)):
        raise ValueError(f"Duplicate cv_dimension ids: {cv_ids}")
    qa_ids = [d.id for d in config.qa_dimensions]
    if len(qa_ids) != len(set(qa_ids)):
        raise ValueError(f"Duplicate qa_dimension ids: {qa_ids}")
    # 5. floor scores in valid range [1.0, 5.0]
    floors = config.scoring.component_floor_scores
    for name, val in [("cv_minimum", floors.cv_minimum), ("qa_minimum", floors.qa_minimum)]:
        if not (1.0 <= val <= 5.0):
            raise ValueError(f"component_floor_scores.{name} must be in [1.0, 5.0], got {val}")
```

### 5.4 `cv_evaluator/models.py`

```python
from dataclasses import dataclass, field
from shared.models import DimensionScore

@dataclass
class CVDocument:
    content: str    # raw text of the CV

@dataclass
class JobDescription:
    content: str    # raw text of the JD

@dataclass
class CandidateProfile:
    name:                str
    current_job_title:   str
    years_of_experience: float
    skills:              list[str]
    resume_summary:      str
    email:               str | None = None
    phone:               str | None = None

@dataclass
class CVEvaluation:
    dimension_scores: list[DimensionScore]
    weighted_score:   float   # computed: sum(d.weight * rating_to_score(d.rating))
    all_valid:        bool    # False if ANY dimension had a parse failure

    def score_by_id(self) -> dict[str, DimensionScore]:
        """Convenience accessor. Returns dict keyed by dimension_id."""
        return {d.dimension_id: d for d in self.dimension_scores}
```

### 5.5 `qa_evaluator/models.py`

```python
from dataclasses import dataclass
from shared.models import DimensionScore

@dataclass
class QuestionInput:
    question_id:      str    # opaque ID, for correlation in output
    question_text:    str
    reference_answer: str    # the "perfect" answer
    candidate_answer: str

@dataclass
class QuestionEvaluation:
    question_id:      str
    question_text:    str
    reference_answer: str    # embedded for audit/transparency
    candidate_answer: str    # embedded for audit/transparency
    dimension_scores: list[DimensionScore]
    weighted_score:   float  # computed
    all_valid:        bool

    def score_by_id(self) -> dict[str, DimensionScore]:
        return {d.dimension_id: d for d in self.dimension_scores}
```

### 5.6 `candidate_evaluator/models.py`

```python
from dataclasses import dataclass, field
from datetime import datetime, timezone
from shared.enums import Recommendation
from cv_evaluator.models import CandidateProfile, CVDocument, JobDescription, CVEvaluation
from qa_evaluator.models import QuestionEvaluation

@dataclass
class CandidateEvaluation:
    # --- Input passthrough (for self-describing output) ---
    candidate_profile:     CandidateProfile
    cv:                    CVDocument
    job_description:       JobDescription

    # --- Component evaluations ---
    cv_evaluation:         CVEvaluation
    question_evaluations:  list[QuestionEvaluation]

    # --- Computed scores (deterministic, not LLM-produced) ---
    cv_score:              float        # weighted average of CV dimension scores
    qa_score:              float        # weighted average of Q&A weighted scores
    overall_score:         float        # cv_weight*cv_score + qa_weight*qa_score
    recommendation:        Recommendation

    # --- LLM-produced qualitative fields ---
    strengths:             list[str]
    areas_for_growth:      list[str]
    flags:                 list[str]

    # --- Session metadata ---
    is_complete_session:   bool         # True if len(question_evaluations) == 5
    all_valid:             bool         # True only if ALL component all_valid flags are True
    prompt_version:        str          # e.g. "v1"
    config_profile_name:   str          # e.g. "default"
    evaluated_at:          str          # ISO 8601 UTC timestamp
```

---

## 6. Component Specifications

### 6.1 `cv_evaluator/profile_extractor.py`

**Public function:**
```python
async def extract_profile(
    cv: CVDocument,
    client: LLMClient,
    prompt_loader: PromptLoader,
) -> CandidateProfile:
```

**Behavior:**
- System prompt: `prompt_loader.load("cv_profile")`
- User prompt: `f"CV:\n{cv.content}"`
- Expected LLM JSON schema:
  ```json
  {
    "name": "string",
    "current_job_title": "string",
    "years_of_experience": 6.0,
    "skills": ["Python", "Django"],
    "resume_summary": "string",
    "email": "string or null",
    "phone": "string or null"
  }
  ```
- `years_of_experience` must be coerced to `float(data["years_of_experience"])`
- `email` and `phone` default to `None` if key absent or value is `null`
- Retry logic (via `LLMClient`): one retry with strict suffix on any parse error
- On second failure: raise `LLMParseError` (profile is not recoverable)

### 6.2 `cv_evaluator/dimension_evaluator.py`

**Public function:**
```python
async def evaluate_cv_dimension(
    dimension: DimensionConfig,
    cv: CVDocument,
    jd: JobDescription,
    client: LLMClient,
    prompt_loader: PromptLoader,
) -> DimensionScore:
```

**Behavior:**
- System prompt: `prompt_loader.load(dimension.prompt_key)`
- User prompt: `f"Job Description:\n{jd.content}\n\nCandidate CV:\n{cv.content}"`
- Expected LLM JSON schema (per-dimension call):
  ```json
  {
    "score": "MEETS",
    "justification": "string (non-empty)"
  }
  ```
- Parse using `parse_json_response()` → `parse_rating()` → `validate_justification()`
- On first parse failure: retry once with `STRICT_JSON_SUFFIX` appended to user prompt
- On second failure: return `DimensionScore(all_valid=False, rating=Rating.ABSENT, justification="[parse_error: <msg>]", ...)`
- `weight` field on `DimensionScore` is populated from `dimension.weight`

### 6.3 `cv_evaluator/runner.py`

**Public function:**
```python
async def evaluate_cv(
    cv: CVDocument,
    jd: JobDescription,
    config: EvalConfig,
    client: LLMClient,
    prompt_loader: PromptLoader,
) -> CVEvaluation:
```

**Behavior:**
- Launches one `evaluate_cv_dimension()` coroutine per `config.cv_dimensions` entry
- Uses `asyncio.gather(*coroutines)` — all run concurrently
- Calls `_assemble_cv_evaluation(dimension_scores, config)` to build `CVEvaluation`
- `weighted_score = sum(rating_to_score(d.rating) * d.weight for d in dimension_scores)`
  (weights are already normalized to 1.0 by `validate_config`, so no denominator needed)
- `all_valid = all(d.all_valid for d in dimension_scores)`

### 6.4 `qa_evaluator/dimension_evaluator.py`

**Public function:**
```python
async def evaluate_qa_dimension(
    dimension: DimensionConfig,
    question_input: QuestionInput,
    client: LLMClient,
    prompt_loader: PromptLoader,
) -> DimensionScore:
```

**Behavior:**
- System prompt: `prompt_loader.load(dimension.prompt_key)`
- User prompt:
  ```
  Question:
  {question_input.question_text}

  Reference (Perfect) Answer:
  {question_input.reference_answer}

  Candidate's Answer:
  {question_input.candidate_answer}
  ```
- Same JSON schema as CV dimension: `{"score": "MEETS", "justification": "string"}`
- Same retry and fallback behavior as `evaluate_cv_dimension`

### 6.5 `qa_evaluator/runner.py`

**Public functions:**
```python
async def evaluate_question(
    question_input: QuestionInput,
    config: EvalConfig,
    client: LLMClient,
    prompt_loader: PromptLoader,
) -> QuestionEvaluation:

async def evaluate_all_questions(
    questions: list[QuestionInput],
    config: EvalConfig,
    client: LLMClient,
    prompt_loader: PromptLoader,
) -> list[QuestionEvaluation]:
```

**Behavior of `evaluate_question`:**
- Launches one `evaluate_qa_dimension()` per `config.qa_dimensions` concurrently
- `weighted_score = sum(rating_to_score(d.rating) * d.weight for d in dimension_scores)`
- `all_valid = all(d.all_valid for d in dimension_scores)`

**Behavior of `evaluate_all_questions`:**
- Calls `evaluate_question()` for each question **sequentially** (not concurrently)
- Rationale: avoids rate-limit issues with external APIs; within each question the per-dimension calls are still parallel
- Returns list preserving input order

### 6.6 `candidate_evaluator/compiler.py`

**Public function:**
```python
async def compile_evaluation(
    profile: CandidateProfile,
    cv: CVDocument,
    jd: JobDescription,
    cv_evaluation: CVEvaluation,
    question_evaluations: list[QuestionEvaluation],
    config: EvalConfig,
    client: LLMClient,
    prompt_loader: PromptLoader,
) -> CandidateEvaluation:
```

**Behavior — Step 1: Compute scores (deterministic):**
```
cv_score   = cv_evaluation.weighted_score
qa_score   = mean(q.weighted_score for q in question_evaluations)
overall    = config.scoring.cv_weight * cv_score
           + config.scoring.qa_weight * qa_score
overall    = round(overall, 4)
```

**Step 2: Resolve recommendation (deterministic):**
```python
def resolve_recommendation(
    overall_score: float,
    cv_score: float,
    qa_score: float,
    config: ScoringConfig,
) -> Recommendation:
    floors = config.component_floor_scores
    thresholds = config.recommendation_thresholds
    # Floor check takes priority over overall score
    if cv_score < floors.cv_minimum or qa_score < floors.qa_minimum:
        return Recommendation.REJECT
    # Threshold check
    if overall_score >= thresholds.strong_proceed:
        return Recommendation.STRONG_PROCEED
    if overall_score >= thresholds.proceed:
        return Recommendation.PROCEED
    if overall_score >= thresholds.hold:
        return Recommendation.HOLD
    return Recommendation.REJECT
```

**Step 3: LLM call for qualitative summary:**
- System prompt: `prompt_loader.load("candidate_summary")`
- User prompt: structured JSON blob of all scores + profile + Q&A summary text (see §8)
- Expected LLM JSON schema:
  ```json
  {
    "strengths":        ["string", ...],
    "areas_for_growth": ["string", ...],
    "flags":            ["string", ...]
  }
  ```
- Retry logic applies; on second failure: use empty lists + set `all_valid=False`

**Step 4: Assemble `CandidateEvaluation`:**
- `is_complete_session = len(question_evaluations) == 5`
- `all_valid = cv_evaluation.all_valid and all(q.all_valid for q in question_evaluations)`
- `evaluated_at = datetime.now(tz=timezone.utc).isoformat()`
- `prompt_version = prompt_loader.active_version()`
- `config_profile_name = config.profile_name`

---

## 7. LLM Infrastructure

### 7.1 `llm/client.py`

```python
import httpx
from dataclasses import dataclass
from shared.config import LLMConfig
from llm.response_parser import LLMParseError, parse_json_response, STRICT_JSON_SUFFIX

@dataclass
class LLMResponse:
    content:           str
    model:             str
    prompt_tokens:     int | None
    completion_tokens: int | None
    latency_ms:        float

class LLMClient:
    def __init__(self, config: LLMConfig, api_key: str):
        self._config = config
        self._api_key = api_key
        self._base_url = config.base_url.rstrip("/")

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """
        Makes an async OpenAI-compatible /chat/completions call.
        Returns the assistant message content string.
        Raises RuntimeError after max_retries exhausted.
        """
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self._config.model,
            "max_tokens": self._config.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=self._config.timeout_seconds) as http:
            for attempt in range(self._config.max_retries):
                try:
                    resp = await http.post(url, json=body, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]
                except (httpx.HTTPStatusError, httpx.RequestError) as e:
                    if attempt == self._config.max_retries - 1:
                        raise RuntimeError(
                            f"LLM unreachable after {self._config.max_retries} attempts: {e}"
                        ) from e
                    # else: loop continues to next attempt
```

**Note on Replicate compatibility:** Replicate's OpenAI-compatible endpoint at `https://api.replicate.com/v1` accepts standard `/chat/completions` bodies. If Replicate returns a streaming response, set `"stream": False` in the body. The client should add `"stream": False` to the body by default.

### 7.2 `llm/response_parser.py`

```python
import json
from shared.enums import Rating, RATING_MAP

STRICT_JSON_SUFFIX = (
    "\n\nCRITICAL: Respond with ONLY a valid JSON object. "
    "No markdown code fences, no explanation text, no preamble. "
    "Your response must start with '{' and end with '}'."
)

class LLMParseError(Exception):
    """Raised when an LLM response cannot be parsed into the expected structure."""
    pass


def strip_code_fences(raw: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrapping from an LLM response."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
    if cleaned.endswith("```"):
        cleaned = cleaned.rsplit("```", 1)[0]
    return cleaned.strip()


def parse_json_response(raw: str) -> dict:
    """
    Strip code fences and parse JSON.
    Raises LLMParseError on invalid JSON.
    """
    try:
        return json.loads(strip_code_fences(raw))
    except json.JSONDecodeError as e:
        raise LLMParseError(f"Invalid JSON from LLM: {e}. Raw: {raw[:200]!r}") from e


def parse_rating(value: str) -> Rating:
    """
    Convert a string like "MEETS" to Rating.MEETS.
    Raises LLMParseError if value is not in RATING_MAP.
    """
    upper = str(value).strip().upper()
    if upper not in RATING_MAP:
        raise LLMParseError(
            f"Unknown rating: {value!r}. Expected one of {list(RATING_MAP.keys())}"
        )
    return RATING_MAP[upper]


def validate_justification(value: str) -> str:
    """
    Returns the justification string if non-empty.
    Raises LLMParseError if empty or whitespace-only.
    """
    if not str(value).strip():
        raise LLMParseError("LLM returned empty justification field.")
    return str(value).strip()


def parse_dimension_response(raw: str) -> tuple[Rating, str]:
    """
    Parse a standard dimension response {"score": "...", "justification": "..."}.
    Returns (rating, justification).
    Raises LLMParseError on any failure.
    """
    data = parse_json_response(raw)
    if "score" not in data:
        raise LLMParseError(f"Missing 'score' field. Got keys: {list(data.keys())}")
    if "justification" not in data:
        raise LLMParseError(f"Missing 'justification' field. Got keys: {list(data.keys())}")
    rating = parse_rating(data["score"])
    justification = validate_justification(data["justification"])
    return rating, justification
```

### 7.3 `llm/prompt_loader.py`

```python
import json
import os
from pathlib import Path

class PromptLoader:
    def __init__(self, prompts_dir: str, index_filename: str = "index.json"):
        self._dir = Path(prompts_dir)
        index_path = self._dir / index_filename
        with open(index_path) as f:
            self._index = json.load(f)
        self._active_version = self._index["active_version"]

    def active_version(self) -> str:
        return self._active_version

    def load(self, key: str, version: str | None = None) -> str:
        """
        Load a prompt by key from the active (or specified) version.
        Raises KeyError if key not found in index.
        Raises FileNotFoundError if the .md file is missing.
        """
        v = version or self._active_version
        if v not in self._index:
            raise KeyError(f"Prompt version {v!r} not in index.")
        version_map = self._index[v]
        if key not in version_map:
            raise KeyError(f"Prompt key {key!r} not found in version {v!r}.")
        rel_path = version_map[key]
        full_path = self._dir / rel_path
        return full_path.read_text(encoding="utf-8")
```

---

## 8. Prompt Specifications

All prompts are system prompts. The user prompt is always constructed by the caller (see §6). Each `.md` file contains ONLY the system prompt text — no filename, no headers, no metadata.

### 8.1 `prompts/v1/cv_profile.md`

```
You are an expert HR assistant. Extract structured profile information from a candidate CV.

Respond ONLY with a valid JSON object — no markdown, no explanation, no code fences.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "name": "Full name as written on CV",
  "current_job_title": "Most recent job title",
  "years_of_experience": 6.0,
  "skills": ["skill1", "skill2"],
  "resume_summary": "2-3 sentence professional summary you write based on the CV",
  "email": "email@example.com or null if not present",
  "phone": "+1-555-0100 or null if not present"
}

Rules:
- years_of_experience must be a number (float), not a string
- skills must be a JSON array of strings
- If email or phone is absent from the CV, use JSON null (not the string "null")
- resume_summary should be written in third person
```

### 8.2 `prompts/v1/cv_experience.md`

```
You are an expert technical recruiter evaluating candidate experience against a job description.

Score the candidate's EXPERIENCE dimension only. Do not consider skills or education.

Rating scale (use the exact string value):
- EXCEEDS:     Candidate clearly surpasses the experience requirement
- MEETS:       Candidate satisfies the experience requirement
- APPROACHING: Candidate is close but not fully there
- BELOW:       Candidate has some relevant experience but falls short
- ABSENT:      No relevant experience found

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "score": "ONE_OF_THE_FIVE_RATING_VALUES",
  "justification": "2-4 sentence explanation citing specific evidence from the CV"
}

The justification must be non-empty and reference specific details from the CV and JD.
```

### 8.3 `prompts/v1/cv_skills.md`

```
You are an expert technical recruiter evaluating candidate skills against a job description.

Score the candidate's SKILLS dimension only. Do not consider experience duration or education.

Rating scale (use the exact string value):
- EXCEEDS:     Candidate demonstrates skills clearly beyond what is required
- MEETS:       Candidate demonstrates the required skills
- APPROACHING: Candidate has some required skills but is missing key ones
- BELOW:       Candidate has few relevant skills
- ABSENT:      No relevant skills found

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "score": "ONE_OF_THE_FIVE_RATING_VALUES",
  "justification": "2-4 sentence explanation citing specific skills from the CV versus JD requirements"
}
```

### 8.4 `prompts/v1/cv_education.md`

```
You are an expert technical recruiter evaluating candidate education against a job description.

Score the candidate's EDUCATION dimension only. Do not consider skills or experience.

Rating scale (use the exact string value):
- EXCEEDS:     Candidate's education clearly surpasses requirements (e.g. PhD when BSc required)
- MEETS:       Candidate meets the education requirement
- APPROACHING: Candidate's education is close but not fully aligned
- BELOW:       Candidate has some relevant education but falls short
- ABSENT:      No relevant educational qualification found

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "score": "ONE_OF_THE_FIVE_RATING_VALUES",
  "justification": "1-3 sentence explanation citing the specific degree/institution from the CV"
}

If the job description has no explicit education requirement, score as MEETS unless
the candidate has clearly no post-secondary education (then APPROACHING).
```

### 8.5 `prompts/v1/qa_knowledge.md`

```
You are an expert technical interviewer evaluating a candidate's factual and technical knowledge.

Score the KNOWLEDGE dimension only — does the candidate demonstrate accurate technical
understanding of the subject matter? Do not evaluate communication style or logical reasoning here.

Rating scale (use the exact string value):
- EXCEEDS:     Demonstrates knowledge beyond what the reference answer covers
- MEETS:       Demonstrates the key technical knowledge in the reference answer
- APPROACHING: Demonstrates some relevant knowledge with notable gaps
- BELOW:       Demonstrates limited knowledge; significant gaps present
- ABSENT:      No relevant technical knowledge demonstrated

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "score": "ONE_OF_THE_FIVE_RATING_VALUES",
  "justification": "2-4 sentence explanation comparing candidate's technical claims to the reference answer"
}
```

### 8.6 `prompts/v1/qa_reasoning.md`

```
You are an expert technical interviewer evaluating a candidate's reasoning quality.

Score the REASONING dimension only — does the candidate demonstrate logical thinking,
problem decomposition, consideration of trade-offs, and sound judgment? Do not evaluate
factual accuracy or communication style here.

Rating scale (use the exact string value):
- EXCEEDS:     Demonstrates structured reasoning, explicitly considers trade-offs, anticipates edge cases
- MEETS:       Demonstrates logical thinking and reasonable judgment
- APPROACHING: Shows some logical structure but misses important considerations
- BELOW:       Reasoning is weak or mostly absent
- ABSENT:      No logical reasoning demonstrated

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "score": "ONE_OF_THE_FIVE_RATING_VALUES",
  "justification": "2-4 sentence explanation of the reasoning quality observed"
}
```

### 8.7 `prompts/v1/qa_communication.md`

```
You are an expert technical interviewer evaluating a candidate's communication quality.

Score the COMMUNICATION dimension only — is the answer clear, well-structured, appropriately
concise, and easy to follow? Do not evaluate factual accuracy or reasoning quality here.

Rating scale (use the exact string value):
- EXCEEDS:     Exceptionally clear, well-structured, uses examples effectively
- MEETS:       Clear and easy to follow; reasonably structured
- APPROACHING: Generally understandable but could be clearer or better organized
- BELOW:       Difficult to follow; poorly organized
- ABSENT:      Answer is incoherent or effectively blank

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "score": "ONE_OF_THE_FIVE_RATING_VALUES",
  "justification": "1-3 sentence observation on clarity and structure"
}
```

### 8.8 `prompts/v1/candidate_summary.md`

```
You are a senior hiring manager producing a holistic candidate assessment.

You will receive a structured JSON object containing:
- The candidate's profile (name, title, experience, skills)
- Their CV evaluation scores with justifications
- Their Q&A evaluation scores with justifications per question
- Their overall score and recommendation (computed externally — do not change these)

Your task is to produce qualitative synthesis: strengths, areas for growth, and flags.

Definitions:
- strengths: specific evidence-backed positive observations (not generic praise)
- areas_for_growth: specific, constructive gaps the candidate should address
- flags: factual concerns such as employment gaps, inconsistent claims, overqualification,
  partial experience in critical requirement areas

Respond ONLY with a valid JSON object — no markdown, no code fences, no explanation.
Your response must start with '{' and end with '}'.

Required JSON schema:
{
  "strengths":        ["string (at least 2, at most 7)"],
  "areas_for_growth": ["string (at least 1, at most 5)"],
  "flags":            ["string (0 or more; empty array if none)"]
}

Each item must be a complete sentence. Be specific — cite the candidate's name, specific
skills, questions, or answers where relevant. Do not repeat information across lists.
```

---

## 9. Edge Cases & Handling

| Scenario | Where caught | Handling | `all_valid` effect |
|---|---|---|---|
| LLM returns invalid JSON (e.g. truncated, markdown fenced) | `parse_json_response()` in `response_parser.py` | Retry once with `STRICT_JSON_SUFFIX` appended to user prompt | `False` on second failure |
| LLM returns unknown rating string (e.g. "GOOD", "3/5") | `parse_rating()` | Triggers retry same as above | `False` on second failure |
| LLM returns empty `justification` field | `validate_justification()` | Triggers retry | `False` on second failure |
| LLM `score` key missing from response JSON | `parse_dimension_response()` | Raises `LLMParseError`; triggers retry | `False` on second failure |
| `cv_dimensions` weights don't sum to 1.0 | `validate_config()` at load time | `ValueError` with message: `"cv_dimensions weights must sum to 1.0, got X.XXXX"` | Config fails to load; no eval runs |
| `qa_dimensions` weights don't sum to 1.0 | `validate_config()` at load time | `ValueError` with same pattern | Config fails to load |
| `cv_weight + qa_weight != 1.0` | `validate_config()` | `ValueError` | Config fails to load |
| Duplicate dimension IDs in same list | `validate_config()` | `ValueError: "Duplicate cv_dimension ids: [...]"` | Config fails to load |
| `component_floor_scores` value out of [1.0, 5.0] | `validate_config()` | `ValueError` | Config fails to load |
| LLM host unreachable / DNS failure | `httpx.RequestError` in `client.py` | `RuntimeError` after `max_retries` exhausted; message: `"LLM unreachable after N attempts: <original error>"` | Surfaces to caller; CLI prints actionable message |
| HTTP 4xx/5xx from LLM API | `httpx.HTTPStatusError` | Same as above | Same |
| Request timeout | `httpx.TimeoutException` | Same as above | Same |
| Partial session (< 5 questions) | `compile_evaluation()` in `compiler.py` | `is_complete_session = False`; evaluation proceeds normally; recommendation logic unchanged | `all_valid` unaffected |
| 0 questions passed to `compile_evaluation` | `compiler.py` guard | `ValueError: "question_evaluations must not be empty"` | Raises before any computation |
| Profile extraction fails on second retry | `profile_extractor.py` | Re-raise `LLMParseError` with message; pipeline must abort (profile is required for output) | N/A — hard failure |
| Summary LLM call fails on second retry | `compiler.py` | Use `strengths=[]`, `areas_for_growth=[]`, `flags=["[summary generation failed]"]`; set `all_valid=False` | `False` |
| `years_of_experience` is a string in LLM response | `profile_extractor.py` | `float(data["years_of_experience"])` — coerces `"6"` → `6.0`; `ValueError` triggers retry |  |
| `skills` is not a list in LLM profile response | `profile_extractor.py` | Check `isinstance(data["skills"], list)`; on failure, `LLMParseError` → retry | Hard failure on second |
| prompt_key in config not found in index.json | `validate_config()` + `prompt_loader.load()` | `KeyError` at load time | Config fails to load |
| Prompt `.md` file missing from disk | `prompt_loader.load()` | `FileNotFoundError` | Hard failure at startup |
| `asyncio.gather` — one dimension task raises | `runner.py` | `asyncio.gather(return_exceptions=True)` used; exceptions converted to `all_valid=False` `DimensionScore` | Partial `all_valid=False` |
| `evaluate_all_questions` receives empty list | `runner.py` | Returns `[]` immediately; `compile_evaluation` handles the 0-question error case | N/A |

---

## 10. Testing Strategy

### 10.1 Unit Tests (default, no API key required)

All LLM calls are mocked. The mock is a pytest fixture in `tests/conftest.py` that wraps `LLMClient.complete()` with `unittest.mock.AsyncMock`.

**`tests/conftest.py` key fixtures:**
```python
@pytest.fixture
def mock_llm_responses():
    """Load canned responses from tests/fixtures/mock_llm_responses.json"""

@pytest.fixture
def mock_client(mock_llm_responses):
    """Return LLMClient with complete() replaced by AsyncMock returning canned responses"""

@pytest.fixture
def default_config():
    """Load configs/default.yaml and return EvalConfig"""

@pytest.fixture
def prompt_loader():
    """Return PromptLoader pointed at prompts/ directory"""

@pytest.fixture
def sample_cv():
    """Return CVDocument loaded from tests/fixtures/sample_cv.txt"""

@pytest.fixture
def sample_jd():
    """Return JobDescription loaded from tests/fixtures/sample_jd.txt"""
```

**`tests/fixtures/mock_llm_responses.json` schema:**
```json
{
  "cv_experience": "{\"score\": \"MEETS\", \"justification\": \"Candidate has 6 years...\"}",
  "cv_skills":     "{\"score\": \"APPROACHING\", \"justification\": \"Strong Python...\"}",
  "cv_education":  "{\"score\": \"MEETS\", \"justification\": \"BSc Computer Science...\"}",
  "cv_profile":    "{\"name\": \"Jane Doe\", \"current_job_title\": \"...\", ...}",
  "qa_knowledge":  "{\"score\": \"MEETS\", \"justification\": \"Demonstrates...\"}",
  "qa_reasoning":  "{\"score\": \"APPROACHES\", \"justification\": \"Shows some...\"}",
  "qa_communication": "{\"score\": \"MEETS\", \"justification\": \"Clear...\"}",
  "candidate_summary": "{\"strengths\": [...], \"areas_for_growth\": [...], \"flags\": [...]}"
}
```

The mock client uses the `prompt_key` (passed via the system prompt content) to look up which canned response to return, making it easy to test different per-dimension responses independently.

### 10.2 Key Test Cases Per Module

**`tests/llm/test_response_parser.py`:**
- `strip_code_fences`: strips ` ```json `, ` ``` `, whitespace; no-op on clean JSON
- `parse_json_response`: valid JSON → dict; invalid → `LLMParseError`
- `parse_rating`: each of 5 valid values; lowercase input; unknown string → `LLMParseError`
- `validate_justification`: non-empty string → returns it; `""` → `LLMParseError`; `"   "` → `LLMParseError`
- `parse_dimension_response`: missing `score` key; missing `justification` key; valid round-trip

**`tests/shared/test_config.py`:**
- `load_config`: valid default.yaml loads without error
- `validate_config`: cv weights summing to 0.99 → `ValueError`; cv weights summing to 1.001 → `ValueError`; weights summing to exactly 1.0 → no error
- Duplicate IDs → `ValueError`; floor out of range → `ValueError`; `cv_weight + qa_weight = 0.95` → `ValueError`

**`tests/shared/test_scoring.py`:**
- `weighted_average`: known inputs → expected float; all `MEETS` (4.0) → `4.0`
- `resolve_recommendation`: overall=4.6, no floor breach → `STRONG_PROCEED`; overall=4.6 but cv_score=1.5 (below floor) → `REJECT`; overall=3.6 → `PROCEED`; overall=1.0 → `REJECT`

**`tests/cv_evaluator/test_dimension_evaluator.py`:**
- Happy path → `DimensionScore` with correct fields
- First parse failure → retry called; second success → `all_valid=True`
- Both parse failures → `all_valid=False`; `rating=Rating.ABSENT`; `justification` starts with `"[parse_error"`
- `asyncio.gather` exception isolation tested in `test_runner.py`

**`tests/qa_evaluator/test_runner.py`:**
- `evaluate_question` with 3 dimensions: all succeed → `weighted_score` correct
- One dimension fails both retries → `all_valid=False` on the `QuestionEvaluation`
- `evaluate_all_questions` with 2 questions: returns list of 2 in correct order

**`tests/candidate_evaluator/test_compiler.py`:**
- Deterministic scoring: given known `cv_score=3.0`, `qa_score=4.0`, `cv_weight=0.4` → `overall_score=3.6`
- Floor check: cv_score=1.8, floor=2.0 → `Recommendation.REJECT` regardless of overall
- `is_complete_session`: `len(q_evals)==5` → `True`; `len==3` → `False`
- `all_valid`: all components valid → `True`; one `DimensionScore.all_valid=False` → `False`
- Empty question list → `ValueError`
- Summary LLM failure → `flags=["[summary generation failed]"]`, `all_valid=False`
- `evaluated_at`: is valid ISO 8601 UTC string

### 10.3 Integration Tests

Located in `tests/integration/`. Marked with `@pytest.mark.integration`. Skipped by default:
```ini
# pytest.ini or pyproject.toml
[pytest]
markers =
    integration: mark test as requiring live API access (deselected by default)
addopts = -m "not integration"
```

Run integration tests with: `pytest -m integration --env-file .env`

`tests/integration/test_full_pipeline.py` tests:
1. Full pipeline from `sample_session.json` → `CandidateEvaluation` (validates shape only, not values)
2. `LLMClient.complete()` reachability test (single call)
3. Retry behavior test (uses a mock HTTP server that returns bad JSON on first call)

---

## 11. Commit-by-Commit Plan

Each commit is small, self-contained, and leaves the repository in a testable state. Commits are ordered so that each one builds only on code already committed.

---

### Commit 01 — Repository Scaffold

**Message:** `chore: initialize repository structure and tooling`

**Description:** Create all empty `__init__.py` files, directory structure, `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `.env.example`, and a skeleton `README.md`. No logic yet.

**Files touched:**
```
.gitignore
.env.example
README.md
requirements.txt
requirements-dev.txt
configs/           (empty dir, add .gitkeep)
cv_evaluator/__init__.py
qa_evaluator/__init__.py
candidate_evaluator/__init__.py
shared/__init__.py
llm/__init__.py
prompts/           (empty dir)
data/              (empty dir)
scripts/           (empty dir)
tests/__init__.py
tests/conftest.py  (empty for now)
tests/shared/
tests/llm/
tests/cv_evaluator/
tests/qa_evaluator/
tests/candidate_evaluator/
tests/integration/
tests/fixtures/
```

**`requirements.txt`:**
```
httpx>=0.27.0
pyyaml>=6.0.1
```

**`requirements-dev.txt`:**
```
pytest>=8.0
pytest-asyncio>=0.23
pytest-mock>=3.14
httpx[test]>=0.27.0   # httpx MockTransport
```

**Verification:** `python -c "import cv_evaluator, qa_evaluator, candidate_evaluator, shared, llm"` succeeds (all empty packages importable).

---

### Commit 02 — Shared Enums

**Message:** `feat(shared): add Rating and Recommendation enums`

**Description:** Implement `shared/enums.py` with `Rating`, `RATING_MAP`, and `Recommendation` exactly as specified in §5.1. Add `tests/shared/test_enums.py`.

**Files touched:**
```
shared/enums.py
tests/shared/__init__.py
tests/shared/test_enums.py
```

**Test cases in `test_enums.py`:**
- `Rating.EXCEEDS.value == 5`
- `Rating.ABSENT.value == 1`
- `RATING_MAP["MEETS"] is Rating.MEETS` for all 5 members
- `Recommendation.REJECT.value == "reject"`
- All 4 `Recommendation` members present

**Verification:** `pytest tests/shared/test_enums.py -v` — all pass.

---

### Commit 03 — Shared DimensionScore Model

**Message:** `feat(shared): add DimensionScore dataclass`

**Description:** Implement `shared/models.py` with just `DimensionScore` as specified in §5.2. Add `tests/shared/test_models.py`.

**Files touched:**
```
shared/models.py
tests/shared/test_models.py
```

**Test cases:**
- `DimensionScore` can be constructed with all required fields
- `all_valid=True` default vs explicit `all_valid=False`
- Dataclass `__eq__` works (two instances with same values are equal)

**Verification:** `pytest tests/shared/test_models.py -v`

---

### Commit 04 — Shared Config Dataclasses

**Message:** `feat(shared): add config dataclasses, load_config, and validate_config`

**Description:** Implement `shared/config.py` with all config dataclasses, `load_config()`, and `validate_config()` as specified in §5.3. Add `configs/default.yaml`. Add `tests/shared/test_config.py`.

**Files touched:**
```
shared/config.py
configs/default.yaml
tests/shared/test_config.py
```

**Test cases (all edge cases from §9 relevant to config):**
- `load_config("configs/default.yaml")` → returns `EvalConfig` with correct values
- `validate_config`: cv weights sum = 0.99 → `ValueError` containing "cv_dimensions weights"
- `validate_config`: qa weights sum = 1.01 → `ValueError`
- `validate_config`: `cv_weight=0.5`, `qa_weight=0.6` → `ValueError` containing "scoring.cv_weight"
- `validate_config`: duplicate cv dimension IDs → `ValueError`
- `validate_config`: `cv_minimum=0.5` → `ValueError`
- `validate_config`: valid config → no exception
- `LLMConfig` fields loaded correctly from YAML
- `DimensionConfig` list length matches YAML

**Verification:** `pytest tests/shared/test_config.py -v`

---

### Commit 05 — Shared Scoring Functions

**Message:** `feat(shared): add scoring helpers weighted_average and resolve_recommendation`

**Description:** Implement `shared/scoring.py` with `rating_to_score()`, `weighted_average()`, and `resolve_recommendation()` as specified in §6.6. Add `tests/shared/test_scoring.py`.

**Files touched:**
```
shared/scoring.py
tests/shared/test_scoring.py
```

**`shared/scoring.py` public API:**
```python
def rating_to_score(rating: Rating) -> float:
    return float(rating.value)

def weighted_average(scores: list[DimensionScore]) -> float:
    """
    Computes sum(rating_to_score(d.rating) * d.weight for d in scores).
    Assumes weights already sum to 1.0 (enforced by validate_config).
    """

def resolve_recommendation(
    overall_score: float,
    cv_score: float,
    qa_score: float,
    scoring_config: ScoringConfig,
) -> Recommendation:
    """Floor checks first, then threshold ladder."""
```

**Test cases:**
- `rating_to_score(Rating.EXCEEDS) == 5.0`
- `weighted_average` with known weights: `[DimensionScore(rating=MEETS, weight=0.6), DimensionScore(rating=EXCEEDS, weight=0.4)]` → `4.0*0.6 + 5.0*0.4 = 4.4`
- `resolve_recommendation`: overall=4.6, no floor breach → `STRONG_PROCEED`
- `resolve_recommendation`: overall=3.8, no floor breach → `PROCEED`
- `resolve_recommendation`: overall=2.8, no floor breach → `HOLD`
- `resolve_recommendation`: overall=2.0, no floor breach → `REJECT`
- `resolve_recommendation`: overall=4.6, cv_score=1.9 (below cv_minimum=2.0) → `REJECT`
- `resolve_recommendation`: overall=4.6, qa_score=1.9 → `REJECT`
- Both floors OK, overall at exact boundary (e.g. exactly 3.5) → `PROCEED`

**Verification:** `pytest tests/shared/test_scoring.py -v`

---

### Commit 06 — LLM Response Parser

**Message:** `feat(llm): add response_parser with LLMParseError and parsing utilities`

**Description:** Implement `llm/response_parser.py` as specified in §7.2. This is pure Python with no I/O — very unit-testable. Add `tests/llm/test_response_parser.py` with thorough coverage including all edge cases.

**Files touched:**
```
llm/response_parser.py
tests/llm/__init__.py
tests/llm/test_response_parser.py
```

**Test cases (comprehensive):**
- `strip_code_fences`: ` ```json\n{...}\n``` ` → `{...}`
- `strip_code_fences`: ` ```\n{...}\n``` ` → `{...}`
- `strip_code_fences`: `{...}` (no fences) → `{...}` unchanged
- `strip_code_fences`: mixed leading/trailing whitespace
- `parse_json_response`: valid JSON string → dict
- `parse_json_response`: invalid JSON → `LLMParseError`
- `parse_json_response`: JSON wrapped in code fences → parses successfully
- `parse_json_response`: truncated JSON `{"score": "MEE` → `LLMParseError`
- `parse_rating`: `"MEETS"` → `Rating.MEETS` (all 5)
- `parse_rating`: `"meets"` (lowercase) → `Rating.MEETS` (case-insensitive)
- `parse_rating`: `"GOOD"` → `LLMParseError` with helpful message listing valid values
- `parse_rating`: `"4"` (numeric string) → `LLMParseError`
- `validate_justification`: non-empty string → returns string
- `validate_justification`: `""` → `LLMParseError`
- `validate_justification`: `"   "` → `LLMParseError`
- `parse_dimension_response`: valid input → `(Rating, str)` tuple
- `parse_dimension_response`: missing `score` key → `LLMParseError`
- `parse_dimension_response`: missing `justification` key → `LLMParseError`
- `STRICT_JSON_SUFFIX` is a non-empty string starting with `"\n\n"`

**Verification:** `pytest tests/llm/test_response_parser.py -v`

---

### Commit 07 — Prompt Files v1

**Message:** `feat(prompts): add v1 system prompt files and index`

**Description:** Create `prompts/index.json` and all 8 prompt `.md` files as specified in §8. No code changes.

**Files touched:**
```
prompts/index.json
prompts/v1/cv_profile.md
prompts/v1/cv_experience.md
prompts/v1/cv_skills.md
prompts/v1/cv_education.md
prompts/v1/qa_knowledge.md
prompts/v1/qa_reasoning.md
prompts/v1/qa_communication.md
prompts/v1/candidate_summary.md
```

**Verification:** Manual: each file is non-empty and contains the word "JSON". No tests for raw content — this is author responsibility.

---

### Commit 08 — Prompt Loader

**Message:** `feat(llm): add PromptLoader`

**Description:** Implement `llm/prompt_loader.py` as specified in §7.3. Add `tests/llm/test_prompt_loader.py`.

**Files touched:**
```
llm/prompt_loader.py
tests/llm/test_prompt_loader.py
```

**Test cases:**
- `PromptLoader.__init__`: loads index.json, sets active_version from index
- `active_version()`: returns correct version string
- `load("cv_experience")`: returns non-empty string (content of the .md file)
- `load("cv_experience", version="v1")`: same result as default
- `load("nonexistent_key")`: raises `KeyError`
- `load("cv_experience", version="v99")`: raises `KeyError` (version not in index)
- Prompt content contains expected keywords (e.g. "MEETS", "JSON") as a sanity check

**Verification:** `pytest tests/llm/test_prompt_loader.py -v`

---

### Commit 09 — LLM Client (Async httpx)

**Message:** `feat(llm): add async LLMClient with OpenAI-compatible interface`

**Description:** Implement `llm/client.py` as specified in §7.1. Uses `httpx.AsyncClient`. Tests use `httpx.MockTransport` to avoid real HTTP calls.

**Files touched:**
```
llm/client.py
tests/llm/test_client.py
```

**Test cases (all using `httpx.MockTransport` or `respx` mock):**
- Happy path: mock returns valid 200 with `{"choices": [{"message": {"content": "..."}}]}` → returns content string
- `raise_for_status`: 500 response → retries; on second 500 → raises `RuntimeError` with "LLM unreachable"
- `raise_for_status`: 401 response → same retry behavior
- `httpx.ConnectError` → `RuntimeError` after retries
- `httpx.TimeoutException` → `RuntimeError` after retries
- `max_retries=2`: assert exactly 2 HTTP calls made on repeated failure
- `max_retries=1`: only 1 call attempted before raising
- Request body: verify `model`, `max_tokens`, `messages`, `stream=False` fields present
- Authorization header: `"Bearer <api_key>"` format

**Note:** `LLMClient.complete()` is `async`. Tests must be decorated with `@pytest.mark.asyncio`.

**Verification:** `pytest tests/llm/test_client.py -v`

---

### Commit 10 — Test Fixtures

**Message:** `test: add shared test fixtures and conftest.py`

**Description:** Create `tests/fixtures/` files (sample CV, sample JD, mock LLM responses, expected evaluations) and flesh out `tests/conftest.py` with the shared fixtures described in §10.1. This commit has no logic but enables all subsequent test commits to be self-contained.

**Files touched:**
```
tests/conftest.py
tests/fixtures/sample_cv.txt         ← Jane Doe CV from PoC notebook
tests/fixtures/sample_jd.txt         ← Senior Backend Engineer JD from PoC notebook
tests/fixtures/mock_llm_responses.json
tests/fixtures/expected_evaluations.json
```

**`mock_llm_responses.json`** must contain keyed canned responses for all 8 prompt keys. Each value is a valid JSON string that the mock client returns.

**`conftest.py`** contents:
```python
import pytest
import json
from pathlib import Path
from unittest.mock import AsyncMock
from llm.client import LLMClient
from llm.prompt_loader import PromptLoader
from shared.config import load_config
from cv_evaluator.models import CVDocument, JobDescription

FIXTURES_DIR = Path(__file__).parent / "fixtures"

@pytest.fixture(scope="session")
def mock_llm_responses():
    return json.loads((FIXTURES_DIR / "mock_llm_responses.json").read_text())

@pytest.fixture
def mock_client(mock_llm_responses):
    client = AsyncMock(spec=LLMClient)
    # Return canned response based on which system prompt is used
    # (keyed by prompt content substring matching prompt_key)
    def side_effect(system_prompt, user_prompt):
        for key, response in mock_llm_responses.items():
            if key.replace("_", " ") in system_prompt.lower() or key in system_prompt:
                return response
        return mock_llm_responses["qa_knowledge"]  # fallback
    client.complete.side_effect = side_effect
    return client

@pytest.fixture(scope="session")
def default_config():
    return load_config("configs/default.yaml")

@pytest.fixture(scope="session")
def prompt_loader():
    return PromptLoader("prompts")

@pytest.fixture(scope="session")
def sample_cv():
    return CVDocument(content=(FIXTURES_DIR / "sample_cv.txt").read_text())

@pytest.fixture(scope="session")
def sample_jd():
    return JobDescription(content=(FIXTURES_DIR / "sample_jd.txt").read_text())
```

**Verification:** `pytest tests/ --collect-only` — all test files collect without error.

---

### Commit 11 — CV Evaluator Models

**Message:** `feat(cv_evaluator): add CVDocument, JobDescription, CandidateProfile, CVEvaluation models`

**Description:** Implement `cv_evaluator/models.py` as specified in §5.4. Update `cv_evaluator/__init__.py` to export these. Add `tests/cv_evaluator/test_models.py`.

**Files touched:**
```
cv_evaluator/models.py
cv_evaluator/__init__.py
tests/cv_evaluator/__init__.py
tests/cv_evaluator/test_models.py
```

**Test cases:**
- Construct each dataclass with valid data
- `CVEvaluation.score_by_id()` returns dict keyed by `dimension_id`
- `CVEvaluation.all_valid=False` when constructed with `False`

**Verification:** `pytest tests/cv_evaluator/test_models.py -v`

---

### Commit 12 — CV Profile Extractor

**Message:** `feat(cv_evaluator): add profile_extractor with retry logic`

**Description:** Implement `cv_evaluator/profile_extractor.py` as specified in §6.1. This is the first component that actually uses `LLMClient` and `PromptLoader`. Add `tests/cv_evaluator/test_profile_extractor.py`.

**Files touched:**
```
cv_evaluator/profile_extractor.py
tests/cv_evaluator/test_profile_extractor.py
```

**`profile_extractor.py` internals:**
```python
async def extract_profile(cv, client, prompt_loader) -> CandidateProfile:
    system = prompt_loader.load("cv_profile")
    user = f"CV:\n{cv.content}"
    for attempt in range(2):
        raw = await client.complete(system, user if attempt == 0 else user + STRICT_JSON_SUFFIX)
        try:
            data = parse_json_response(raw)
            # Validate required fields
            return CandidateProfile(
                name=data["name"],
                current_job_title=data["current_job_title"],
                years_of_experience=float(data["years_of_experience"]),
                skills=_validate_skills_list(data["skills"]),
                resume_summary=validate_justification(data["resume_summary"]),
                email=data.get("email"),
                phone=data.get("phone"),
            )
        except (LLMParseError, KeyError, ValueError, TypeError) as e:
            if attempt == 1:
                raise LLMParseError(f"Profile extraction failed after 2 attempts: {e}") from e
```

**Test cases:**
- Happy path: mock returns valid profile JSON → `CandidateProfile` with correct fields
- `years_of_experience` as string `"6"` → coerced to `6.0`
- `email` key absent → `email=None`
- `skills` not a list → `LLMParseError` on both retries → raises `LLMParseError`
- First response invalid JSON, second response valid → succeeds; `client.complete` called twice
- Both responses invalid → raises `LLMParseError`
- `resume_summary` is empty string → retry; second attempt empty → raises `LLMParseError`

**Verification:** `pytest tests/cv_evaluator/test_profile_extractor.py -v`

---

### Commit 13 — CV Dimension Evaluator

**Message:** `feat(cv_evaluator): add dimension_evaluator with retry and fallback`

**Description:** Implement `cv_evaluator/dimension_evaluator.py` as specified in §6.2. Add `tests/cv_evaluator/test_dimension_evaluator.py`.

**Files touched:**
```
cv_evaluator/dimension_evaluator.py
tests/cv_evaluator/test_dimension_evaluator.py
```

**`dimension_evaluator.py` internals:**
```python
async def evaluate_cv_dimension(dimension, cv, jd, client, prompt_loader) -> DimensionScore:
    system = prompt_loader.load(dimension.prompt_key)
    user = f"Job Description:\n{jd.content}\n\nCandidate CV:\n{cv.content}"
    for attempt in range(2):
        raw = await client.complete(
            system,
            user if attempt == 0 else user + STRICT_JSON_SUFFIX
        )
        try:
            rating, justification = parse_dimension_response(raw)
            return DimensionScore(
                dimension_id=dimension.id,
                label=dimension.label,
                rating=rating,
                justification=justification,
                weight=dimension.weight,
                all_valid=True,
            )
        except LLMParseError:
            if attempt == 1:
                return DimensionScore(
                    dimension_id=dimension.id,
                    label=dimension.label,
                    rating=Rating.ABSENT,
                    justification=f"[parse_error: see logs]",
                    weight=dimension.weight,
                    all_valid=False,
                )
```

**Test cases:**
- Happy path: returns `DimensionScore` with `all_valid=True`, correct `rating` and `justification`
- `weight` field matches `dimension.weight`
- First response bad, second good: `all_valid=True`, called twice
- Both responses bad: `all_valid=False`, `rating=Rating.ABSENT`, justification starts with `"[parse_error"`
- Unknown rating string (first failure triggers retry)
- Empty justification (triggers retry)

**Verification:** `pytest tests/cv_evaluator/test_dimension_evaluator.py -v`

---

### Commit 14 — CV Runner (Parallel Orchestration)

**Message:** `feat(cv_evaluator): add runner with parallel asyncio.gather orchestration`

**Description:** Implement `cv_evaluator/runner.py` as specified in §6.3. Update `cv_evaluator/__init__.py` exports. Add `tests/cv_evaluator/test_runner.py`.

**Files touched:**
```
cv_evaluator/runner.py
cv_evaluator/__init__.py
tests/cv_evaluator/test_runner.py
```

**`runner.py` internals:**
```python
async def evaluate_cv(cv, jd, config, client, prompt_loader) -> CVEvaluation:
    tasks = [
        evaluate_cv_dimension(dim, cv, jd, client, prompt_loader)
        for dim in config.cv_dimensions
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    dimension_scores = []
    all_valid = True
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            dim = config.cv_dimensions[i]
            dimension_scores.append(DimensionScore(
                dimension_id=dim.id, label=dim.label,
                rating=Rating.ABSENT, justification=f"[exception: {result}]",
                weight=dim.weight, all_valid=False,
            ))
            all_valid = False
        else:
            dimension_scores.append(result)
            if not result.all_valid:
                all_valid = False
    weighted_score = weighted_average(dimension_scores)
    return CVEvaluation(
        dimension_scores=dimension_scores,
        weighted_score=weighted_score,
        all_valid=all_valid,
    )
```

**Test cases:**
- All 3 (default) dimensions succeed → `CVEvaluation.all_valid=True`, `weighted_score` correct
- One dimension fails both retries → `all_valid=False`
- One dimension task raises an unexpected `Exception` → caught by `return_exceptions=True` → `all_valid=False`
- `weighted_score` computed correctly given known mock ratings and weights
- `score_by_id()` returns dict with 3 entries keyed by dimension ID

**Verification:** `pytest tests/cv_evaluator/test_runner.py -v`

---

### Commit 15 — QA Evaluator Models

**Message:** `feat(qa_evaluator): add QuestionInput and QuestionEvaluation models`

**Description:** Implement `qa_evaluator/models.py` as specified in §5.5. Add `tests/qa_evaluator/test_models.py`.

**Files touched:**
```
qa_evaluator/models.py
qa_evaluator/__init__.py
tests/qa_evaluator/__init__.py
tests/qa_evaluator/test_models.py
```

**Test cases:** Same pattern as CV models — construction, `score_by_id()`, `all_valid` flag.

**Verification:** `pytest tests/qa_evaluator/test_models.py -v`

---

### Commit 16 — QA Dimension Evaluator

**Message:** `feat(qa_evaluator): add dimension_evaluator`

**Description:** Implement `qa_evaluator/dimension_evaluator.py` as specified in §6.4. It is nearly identical to the CV dimension evaluator but uses `QuestionInput` instead of `cv` + `jd`. Add `tests/qa_evaluator/test_dimension_evaluator.py`.

**Files touched:**
```
qa_evaluator/dimension_evaluator.py
tests/qa_evaluator/test_dimension_evaluator.py
```

**User prompt construction:**
```python
user = (
    f"Question:\n{question_input.question_text}\n\n"
    f"Reference (Perfect) Answer:\n{question_input.reference_answer}\n\n"
    f"Candidate's Answer:\n{question_input.candidate_answer}"
)
```

**Test cases:** Same pattern as CV dimension evaluator. Additionally test that `question_id` is not present in the prompt (it's only in `QuestionEvaluation` output, not sent to LLM).

**Verification:** `pytest tests/qa_evaluator/test_dimension_evaluator.py -v`

---

### Commit 17 — QA Runner

**Message:** `feat(qa_evaluator): add runner with evaluate_question and evaluate_all_questions`

**Description:** Implement `qa_evaluator/runner.py` as specified in §6.5. Update `qa_evaluator/__init__.py`. Add `tests/qa_evaluator/test_runner.py`.

**Files touched:**
```
qa_evaluator/runner.py
qa_evaluator/__init__.py
tests/qa_evaluator/test_runner.py
```

**Test cases:**
- `evaluate_question`: 3 dimensions → `QuestionEvaluation` with correct `question_id`, `weighted_score`, `all_valid`
- One dimension fails → `all_valid=False` on the `QuestionEvaluation`
- `evaluate_all_questions` with 2 `QuestionInput` objects → returns 2 `QuestionEvaluation` in input order
- `evaluate_all_questions` with empty list → returns `[]`
- `question_text`, `reference_answer`, `candidate_answer` embedded in output

**Verification:** `pytest tests/qa_evaluator/test_runner.py -v`

---

### Commit 18 — Candidate Evaluator Models

**Message:** `feat(candidate_evaluator): add CandidateEvaluation model`

**Description:** Implement `candidate_evaluator/models.py` as specified in §5.6. Add `tests/candidate_evaluator/test_models.py`.

**Files touched:**
```
candidate_evaluator/models.py
candidate_evaluator/__init__.py
tests/candidate_evaluator/__init__.py
tests/candidate_evaluator/test_models.py
```

**Test cases:**
- Construct with valid data including all nested models
- `is_complete_session` field stores correctly
- `evaluated_at` field accepts ISO string

**Verification:** `pytest tests/candidate_evaluator/test_models.py -v`

---

### Commit 19 — Candidate Compiler

**Message:** `feat(candidate_evaluator): add compile_evaluation with deterministic scoring and LLM summary`

**Description:** Implement `candidate_evaluator/compiler.py` as specified in §6.6. This is the final and most complex component. Add `tests/candidate_evaluator/test_compiler.py` with comprehensive coverage.

**Files touched:**
```
candidate_evaluator/compiler.py
candidate_evaluator/__init__.py
tests/candidate_evaluator/test_compiler.py
```

**Test cases (all using mock fixtures from conftest.py):**
- **Deterministic scoring:**
  - Given `cv_score=3.0`, `qa_score=4.0`, `cv_weight=0.4` → `overall_score=3.60`
  - Given `cv_score=5.0`, `qa_score=5.0` → `overall_score=5.00`
  - `qa_score` is mean of `[q.weighted_score for q in question_evaluations]`
- **Recommendation — threshold ladder:**
  - `overall=4.6` → `STRONG_PROCEED`
  - `overall=3.8` → `PROCEED`
  - `overall=2.8` → `HOLD`
  - `overall=2.0` → `REJECT`
- **Recommendation — floor override:**
  - `overall=4.9`, `cv_score=1.9` → `REJECT`
  - `overall=4.9`, `qa_score=1.9` → `REJECT`
  - `overall=4.9`, both above floor → `STRONG_PROCEED`
- **Metadata:**
  - `is_complete_session=True` when 5 questions
  - `is_complete_session=False` when 3 questions
  - `all_valid=True` when all components valid
  - `all_valid=False` when any CV dimension `all_valid=False`
  - `all_valid=False` when any QA dimension `all_valid=False`
  - `evaluated_at` is valid ISO 8601 string containing `"Z"` or `"+00:00"`
  - `prompt_version` matches `prompt_loader.active_version()`
  - `config_profile_name` matches `config.profile_name`
- **Summary LLM call:**
  - Mock returns valid summary JSON → `strengths`, `areas_for_growth`, `flags` populated
  - Summary LLM call fails both retries → `strengths=[]`, `areas_for_growth=[]`, `flags=["[summary generation failed]"]`, `all_valid=False`
- **Guard:**
  - Empty `question_evaluations` → `ValueError`

**Verification:** `pytest tests/candidate_evaluator/test_compiler.py -v`

---

### Commit 20 — Sample Data

**Message:** `data: add sample_session.json with Jane Doe CV, JD, and 5 Q&A pairs`

**Description:** Create `data/sample_session.json` with the full sample data from the PoC notebook. This is the input format for the CLI script.

**Files touched:**
```
data/sample_session.json
```

**`sample_session.json` schema:**
```json
{
  "cv": "...raw CV text...",
  "job_description": "...raw JD text...",
  "questions": [
    {
      "question_id": "q1",
      "question_text": "Can you describe a time you designed...",
      "reference_answer": "A strong answer should cover...",
      "candidate_answer": "I designed a Kafka-based..."
    }
  ]
}
```

**Verification:** `python -c "import json; json.load(open('data/sample_session.json'))"` — no error.

---

### Commit 21 — CLI Script

**Message:** `feat(scripts): add evaluate_session.py CLI`

**Description:** Implement `scripts/evaluate_session.py`. Loads `sample_session.json`, runs the full pipeline, prints formatted output. Uses `asyncio.run()` as entry point. Handles `RuntimeError` (LLM unreachable) and `LLMParseError` with actionable error messages to stderr.

**Files touched:**
```
scripts/evaluate_session.py
```

**Usage:**
```bash
REPLICATE_API_KEY=r8_xxx python scripts/evaluate_session.py data/sample_session.json
REPLICATE_API_KEY=r8_xxx python scripts/evaluate_session.py data/sample_session.json --config configs/default.yaml
```

**Script structure:**
```python
import asyncio
import argparse
import json
import os
import sys
from pathlib import Path

# Add parent dir to sys.path so modules are importable
sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.config import load_config
from llm.client import LLMClient
from llm.prompt_loader import PromptLoader
from cv_evaluator.models import CVDocument, JobDescription
from cv_evaluator.profile_extractor import extract_profile
from cv_evaluator.runner import evaluate_cv
from qa_evaluator.models import QuestionInput
from qa_evaluator.runner import evaluate_all_questions
from candidate_evaluator.compiler import compile_evaluation

async def main(session_path: str, config_path: str):
    api_key = os.environ.get("REPLICATE_API_KEY")
    if not api_key:
        print("ERROR: REPLICATE_API_KEY environment variable not set.", file=sys.stderr)
        sys.exit(1)

    session = json.loads(Path(session_path).read_text())
    config = load_config(config_path)
    client = LLMClient(config.llm, api_key)
    prompt_loader = PromptLoader("prompts")
    cv = CVDocument(session["cv"])
    jd = JobDescription(session["job_description"])
    questions = [QuestionInput(**q) for q in session["questions"]]

    try:
        profile = await extract_profile(cv, client, prompt_loader)
        cv_eval = await evaluate_cv(cv, jd, config, client, prompt_loader)
        qa_evals = await evaluate_all_questions(questions, config, client, prompt_loader)
        result = await compile_evaluation(
            profile, cv, jd, cv_eval, qa_evals, config, client, prompt_loader
        )
    except RuntimeError as e:
        print(f"\nERROR: Could not reach LLM. Check your API key and network connection.\nDetail: {e}", file=sys.stderr)
        sys.exit(1)

    _print_result(result)

def _print_result(result): ...  # formatted console output

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", help="Path to session JSON file")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    asyncio.run(main(args.session, args.config))
```

**Verification:** Runs without crashing when `REPLICATE_API_KEY` is missing (prints error and exits 1). Full output verified manually with live key.

---

### Commit 22 — Integration Test Skeleton

**Message:** `test(integration): add integration test skeleton with full pipeline smoke test`

**Description:** Add `tests/integration/README.md` and `tests/integration/test_full_pipeline.py` with `@pytest.mark.integration` tests. These are skipped by default (see `pytest.ini` / `pyproject.toml` configuration added in this commit).

**Files touched:**
```
tests/integration/__init__.py
tests/integration/README.md
tests/integration/test_full_pipeline.py
pytest.ini                         ← add markers config and default deselection
```

**`test_full_pipeline.py` tests:**
1. **Reachability:** single `LLMClient.complete()` call → asserts response is non-empty string
2. **Full pipeline smoke:** load `data/sample_session.json` → run pipeline → assert `CandidateEvaluation` shape:
   - `recommendation` is a `Recommendation` enum member
   - `overall_score` is float in `[1.0, 5.0]`
   - `len(question_evaluations) == 5`
   - `is_complete_session == True`
   - `candidate_profile.name` is non-empty string
   - `len(strengths) >= 1`
3. **Retry smoke:** uses `httpx.MockTransport` returning bad JSON on first call, valid on second → verifies retry mechanism works end-to-end with real parse logic

**`pytest.ini`:**
```ini
[pytest]
asyncio_mode = auto
markers =
    integration: tests requiring live API access (deselected by default)
addopts = -m "not integration"
```

**Verification:** `pytest tests/` passes all unit tests. `pytest -m integration` (with `REPLICATE_API_KEY` set) passes integration tests.

---

### Commit 23 — Full Unit Test Pass & Coverage Config

**Message:** `test: ensure full unit test suite passes; add coverage configuration`

**Description:** Final cleanup commit. Fix any import or fixture issues found by running `pytest tests/` in full. Add `pyproject.toml` or `.coveragerc` for coverage reporting. Assert minimum 90% coverage on all non-integration code.

**Files touched:**
```
pyproject.toml (or .coveragerc)
```

**`pyproject.toml` additions:**
```toml
[tool.coverage.run]
source = ["cv_evaluator", "qa_evaluator", "candidate_evaluator", "shared", "llm"]
omit = ["tests/*", "scripts/*"]

[tool.coverage.report]
fail_under = 90
```

**Verification:**
```bash
pytest tests/ --cov --cov-report=term-missing
# All unit tests pass
# Coverage >= 90%
```

---

## Appendix — Replicate → Ollama Migration Path

When ready to switch from Replicate to a locally hosted Ollama container, only one file and one config change are needed:

1. **`configs/ollama.yaml`** — copy `default.yaml`, change:
   ```yaml
   llm:
     provider: "ollama"
     model: "llama3.2"          # or whichever model is pulled
     base_url: "http://localhost:11434/v1"
     max_tokens: 2000
     timeout_seconds: 60        # local models may be slower
     max_retries: 2
   ```

2. **No code changes required.** Ollama's OpenAI-compatible `/v1/chat/completions` endpoint accepts the same request format. `LLMClient` works unchanged.

3. **Run:** `python scripts/evaluate_session.py data/sample_session.json --config configs/ollama.yaml`
   (No API key needed — remove the key check or use a dummy value for Ollama.)
