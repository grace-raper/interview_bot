# InterviewBot

**Automated, LLM-powered candidate evaluation system** that scores candidates across CV match, Q&A performance, and produces a final hiring recommendation with qualitative feedback.

---

## TLDR (For Engineers)

### Quick Start

```bash
# Setup
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env  # Add your REPLICATE_API_KEY

# Run sample evaluation
make eval

# Run tests
make tests          # Unit tests only
make coverage       # Unit tests with coverage report (90% threshold)
make integration    # Integration tests (requires REPLICATE_API_KEY)
make all-test       # All tests including integration
```

### Makefile Commands

| Command | Description |
|---------|-------------|
| `make eval` | Run sample evaluation on `data/sample_session.json` (requires `REPLICATE_API_KEY`) |
| `make tests` | Run unit test suite (integration deselected by default) |
| `make coverage` | Run unit tests with coverage report (90% minimum enforced) |
| `make integration` | Run integration tests only (requires `REPLICATE_API_KEY`) |
| `make all-test` | Run all tests including integration |
| `make consistency` | Run LLM consistency/drift testing (requires `REPLICATE_API_KEY`) |

### Repository Structure

```
interviewbot/
├── cv_evaluator/          # CV profile extraction & dimension scoring
├── qa_evaluator/          # Q&A dimension scoring
├── candidate_evaluator/   # Final compilation & recommendation logic
├── llm/                   # LLM client (OpenAI/Replicate), prompt loader, response parser
├── shared/                # Config, enums, models, scoring utilities
├── prompts/v1/            # Versioned prompt templates
├── configs/               # YAML config files (dimensions, weights, thresholds)
├── scripts/               # CLI tools (evaluate_session.py)
├── data/                  # Sample data (sample_session.json)
└── tests/                 # Unit & integration tests
```

---

## For Non-Technical Stakeholders

### What is InterviewBot?

InterviewBot is an **AI-powered hiring assistant** that evaluates candidates by:

1. **Analyzing their CV** against the job description
2. **Scoring their interview Q&A responses** across multiple dimensions
3. **Producing a final recommendation** (Strong Yes, Proceed, Hold, or No) with detailed feedback

The system is designed to be **transparent, configurable, and auditable**—ensuring hiring decisions are both data-driven and explainable.

---

### Architecture Overview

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
               ┌─────────────────────────────────────────┐
               │        CANDIDATE EVALUATOR              │
               │                                         │
               │  compile_evaluation()                   │
               │  ┌───────────────────────────────────┐  │
               │  │ 1. Compute weighted CV score      │  │
               │  │ 2. Compute weighted Q&A score     │  │
               │  │ 3. Compute overall score          │  │
               │  │ 4. Apply floor checks             │  │
               │  │ 5. Resolve Recommendation (deter.)│  │
               │  │ 6. LLM call → qualitative summary │  │
               │  └───────────────────────────────────┘  │
               └───────────────────┬─────────────────────┘
                                   │
                                   ▼
               ┌────────────────────────────────────────┐
               │         CandidateEvaluation            │
               │  (drives report generation, consumed   │
               │   by downstream reporting systems)     │
               └────────────────────────────────────────┘
```

---

### Key Design Decisions

#### 1. **Configuration-Driven Evaluation**

**Why it matters:** Different roles require different evaluation criteria.

- **Software Engineer:** Emphasize technical skills, problem-solving, and system design knowledge
- **Salesperson:** Prioritize communication, persuasion, and relationship-building
- **Senior vs. Entry-Level:** Senior roles weight knowledge/experience higher; entry-level roles emphasize reasoning and learning potential

**How we do it:** All evaluation dimensions, weights, and thresholds are defined in `configs/default.yaml`. You can create role-specific configs (e.g., `configs/senior_engineer.yaml`) without changing any code.

**Example:**
```yaml
cv_dimensions:
  - label: "Experience"
    weight: 0.4  # 40% of CV score for senior roles
  - label: "Skills"
    weight: 0.5  # 50% of CV score
  - label: "Education"
    weight: 0.1  # 10% of CV score

qa_dimensions:
  - label: "Knowledge"
    weight: 0.5  # Senior: 50% knowledge
  - label: "Reasoning"
    weight: 0.3  # Senior: 30% reasoning
  - label: "Communication"
    weight: 0.2  # Senior: 20% communication
```

For entry-level roles, you might flip the weights:
```yaml
qa_dimensions:
  - label: "Knowledge"
    weight: 0.2  # Entry: 20% knowledge (less critical)
  - label: "Reasoning"
    weight: 0.5  # Entry: 50% reasoning (more critical)
  - label: "Communication"
    weight: 0.3  # Entry: 30% communication
```

#### 2. **Async LLM Invocation**

**Why it matters:** Speed and cost efficiency.

- Evaluating a candidate requires **10+ LLM calls** (CV profile extraction, 3 CV dimensions, 5 Q&A × 3 dimensions each, final summary)
- **Sequential calls** would take 30-60 seconds per candidate
- **Parallel async calls** reduce this to 5-10 seconds

**How we do it:** All LLM calls use Python's `asyncio` with `httpx.AsyncClient`, allowing independent evaluations (e.g., all Q&A dimensions for a single question) to run concurrently.

#### 3. **Deterministic + LLM-Augmented Scoring**

**Why it matters:** Trust and auditability.

- **Deterministic logic** handles all score aggregation, weighting, and recommendation thresholds
- **LLM calls** only provide dimension-level ratings (EXCEEDS, MEETS, APPROACHING, BELOW) and justifications
- **Final recommendation** (Strong Yes / Proceed / Hold / No) is computed via transparent rules in `shared/scoring.py`

**Example flow:**
1. LLM rates "Knowledge" dimension as MEETS (→ 4.0/5)
2. LLM rates "Reasoning" dimension as APPROACHING (→ 3.0/5)
3. LLM rates "Communication" dimension as EXCEEDS (→ 5.0/5)
4. **Deterministic weighted average:** `(0.5×4.0 + 0.3×3.0 + 0.2×5.0) = 3.9/5`
5. **Deterministic recommendation:** If overall score ≥ 4.0 → "Strong Yes"; if ≥ 3.5 → "Proceed"; if ≥ 3.0 → "Hold"; else → "No"

This ensures **no black-box decision-making**—every score is traceable to specific dimension ratings and weights.

#### 4. **Versioned Prompts**

**Why it matters:** Reproducibility and A/B testing.

- All prompts live in `prompts/v1/*.md` and are indexed in `prompts/index.json`
- You can create `prompts/v2/` to test new prompt strategies without affecting production
- Evaluations reference a specific prompt version, ensuring results are reproducible

#### 5. **Comprehensive Testing**

**Why it matters:** Reliability in production.

- **90% code coverage** enforced via `pyproject.toml`
- **Unit tests** mock all LLM calls for fast, deterministic testing
- **Integration tests** verify live API connectivity and end-to-end pipeline
- **Separation of concerns:** Unit tests run in <1s; integration tests (requiring API keys) are opt-in

#### 6. **LLM Consistency & Drift Testing**

**Why it matters:** Production reliability and prompt quality assurance.

LLMs are non-deterministic by nature. Even with identical inputs, responses can vary between calls. While some variation is expected and acceptable, excessive drift indicates:
- **Prompt ambiguity** — Unclear instructions lead to inconsistent interpretations
- **Temperature/sampling issues** — Model settings may be too high
- **Model updates** — Provider-side model changes can shift behavior
- **Production risk** — Unreliable scoring undermines trust in the system

**How we test it:** The `scripts/test_consistency.py` script runs multiple evaluation trials on the same candidate data and measures variance:

```bash
# Run 3 trials with max 15% coefficient of variation
make consistency TRIALS=3

# Custom variance threshold
make consistency TRIALS=5 MAX_VARIANCE=0.10
```

**What we measure:**
- **Overall Score Variance:** Coefficient of variation (std dev / mean) must stay below threshold
- **Recommendation Consistency:** How often the same recommendation is produced
- **Score Ranges:** Min/max bounds across trials

**Example output:**
```
Overall Score:
  Mean:              3.870
  Std Dev:           0.000
  Coefficient of Var: 0.000 (max: 0.15)
  Range:             [3.87, 3.87]

Recommendations:
  proceed     : 3/3 (100.0%)

✓ PASS: Variance 0.000 is within acceptable bounds (0.15)
```

**Using this for prompt engineering:**
- **Good prompts** produce consistent results (low variance)
- **Bad prompts** produce high variance, indicating ambiguity
- Run consistency tests after prompt changes to validate improvements
- Track variance over time to detect model drift

**Best practices:**
- Run consistency tests before deploying new prompts to production
- Set up automated consistency checks in CI/CD pipelines
- If variance exceeds threshold, review prompts for clarity and specificity
- Consider lowering LLM temperature if variance is consistently high

---

### Scoring Model

#### Rating Scale

Each dimension is rated on a 4-point scale:

| Rating | Score | Meaning |
|--------|-------|----------|
| **EXCEEDS** | 5.0 | Candidate significantly exceeds expectations |
| **MEETS** | 4.0 | Candidate meets expectations |
| **APPROACHING** | 3.0 | Candidate is approaching expectations but has gaps |
| **BELOW** | 1.0 | Candidate is below expectations |

#### Score Aggregation

1. **CV Score:** Weighted average of CV dimensions (Experience, Skills, Education)
2. **Q&A Score:** Weighted average of all Q&A evaluations (each question has 3 dimensions: Knowledge, Reasoning, Communication)
3. **Overall Score:** `0.4 × CV Score + 0.6 × Q&A Score` (configurable via `configs/default.yaml`)

#### Recommendation Thresholds

| Overall Score | Recommendation |
|---------------|----------------|
| ≥ 4.0 | **Strong Yes** – Hire immediately |
| ≥ 3.5 | **Proceed** – Move to next round |
| ≥ 3.0 | **Hold** – Needs more evaluation |
| < 3.0 | **No** – Do not proceed |

**Floor checks:** If any single dimension scores BELOW (1.0), the candidate is automatically flagged for review, even if the overall score is high.

---

### Example Evaluation

See `data/sample_session.json` for a full example. Running `make eval` produces:

```
======================================================================
CANDIDATE PROFILE
======================================================================
Name:        Jane Doe
Title:       Senior Backend Engineer
Experience:  6.0 years
Skills:      Kafka, Go, Python, PostgreSQL, Redis, AWS...

======================================================================
CV MATCH EVALUATION
======================================================================
Dimension      | Rating       | Justification
---------------+--------------+---------------------------------------------
Experience     | MEETS        | 6 years as Senior Backend Engineer...
Skills         | EXCEEDS      | Demonstrates all core technical skills...
Education      | APPROACHING  | No formal education listed...
----------------------------------------------------------------------
CV SCORE: 4.20/5

======================================================================
Q&A EVALUATIONS
======================================================================
Q1: Explain event-driven architecture...
  Knowledge      | APPROACHING  | Correctly mentions Kafka, producers...
  Reasoning      | APPROACHING  | Identifies key components...
  Communication  | APPROACHING  | Generally understandable...
 Q1 SCORE: 3.00/5

[... 4 more questions ...]

QA Weighted Score: 3.58/5

======================================================================
EVALUATION SUMMARY
======================================================================
Overall Score:   3.83/5
Recommendation:  Proceed

Strengths:
 - Strong technical skills (Go, Python, Kafka, PostgreSQL, Redis)
 - Solid 6 years of experience in distributed systems
 - Clear communication in most responses

Areas for Growth:
 - Improve depth in explaining event-driven architecture
 - Enhance reasoning detail for rate limiter design
 - Broaden knowledge on SQL vs. NoSQL tradeoffs
```

---

### Trust and Transparency

#### How We Ensure Fairness

1. **Explicit Criteria:** All evaluation dimensions and weights are documented in config files
2. **Justifications Required:** Every rating includes a text justification explaining the score
3. **Deterministic Aggregation:** Final scores and recommendations follow transparent mathematical rules
4. **Audit Trail:** Full evaluation JSON is saved for every candidate, including raw LLM responses
5. **Human Oversight:** System produces recommendations, not final decisions—hiring managers review all outputs

#### Limitations

- **LLM Bias:** Language models may inherit biases from training data. We mitigate this by:
  - Using structured prompts that focus on job-relevant criteria
  - Requiring explicit justifications for all ratings
  - Enabling human review of all evaluations
- **Context Windows:** Very long CVs or verbose answers may be truncated by LLM context limits
- **Prompt Sensitivity:** Small changes to prompts can affect ratings. We version prompts to track this.

---

### Next Steps

1. **Customize configs** for your specific roles (see `configs/default.yaml`)
2. **Run evaluations** on real candidate data using `scripts/evaluate_session.py`
3. **Review outputs** and tune weights/thresholds based on hiring outcomes
4. **Integrate** with your ATS or reporting system (outputs are JSON-serializable)

---

## Technical Documentation

### Setup

Recommended Python: **3.11** (stable for asyncio/httpx; 3.12 also works).

Create and activate a virtualenv:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

Copy `.env.example` to `.env` and add your `REPLICATE_API_KEY`:

```bash
cp .env.example .env
# Edit .env and add: REPLICATE_API_KEY="r8_..."
```

### Running Evaluations

```bash
# Using Makefile
make eval

# Or directly
python scripts/evaluate_session.py data/sample_session.json

# With custom config
python scripts/evaluate_session.py data/sample_session.json --config configs/senior_engineer.yaml
```

### Testing

```bash
# Unit tests only (fast, no API key required)
make tests

# Unit tests with coverage report
make coverage

# Integration tests (requires REPLICATE_API_KEY in .env)
make integration

# All tests including integration
make all-test

# LLM consistency/drift testing (requires REPLICATE_API_KEY in .env)
make consistency TRIALS=3 MAX_VARIANCE=0.15
```

**Consistency Testing:** Runs multiple evaluation trials on the same data to measure LLM response variance. This is critical for:
- Detecting prompt ambiguity (high variance = unclear prompts)
- Validating prompt changes before production deployment
- Monitoring model drift over time
- Ensuring reliable, reproducible evaluations

See the "LLM Consistency & Drift Testing" section above for detailed explanation.

### Project Structure

- **`cv_evaluator/`** — CV profile extraction and dimension scoring
- **`qa_evaluator/`** — Q&A dimension scoring
- **`candidate_evaluator/`** — Final score compilation and recommendation logic
- **`llm/`** — LLM client (supports OpenAI and Replicate), prompt loader, response parser
- **`shared/`** — Shared config, enums, models, and scoring utilities
- **`prompts/v1/`** — Versioned prompt templates (Markdown)
- **`configs/`** — YAML configuration files (dimensions, weights, thresholds)
- **`scripts/`** — CLI tools (`evaluate_session.py`)
- **`data/`** — Sample data (`sample_session.json`)
- **`tests/`** — Unit and integration tests

### Configuration

All evaluation behavior is controlled via YAML config files in `configs/`. See `configs/default.yaml` for the full schema.

Key sections:
- **`llm`** — Model, API endpoint, timeout, retries
- **`cv_dimensions`** — Dimensions for CV evaluation (label, weight, prompt_key)
- **`qa_dimensions`** — Dimensions for Q&A evaluation (label, weight, prompt_key)
- **`scoring`** — CV/QA weights, recommendation thresholds, floor checks

### Extending the System

#### Adding a New Dimension

1. Add dimension to `configs/default.yaml`:
   ```yaml
   cv_dimensions:
     - label: "Leadership"
       weight: 0.15
       prompt_key: "cv_leadership"
   ```

2. Create prompt template in `prompts/v1/cv_leadership.md`

3. Register prompt in `prompts/index.json`:
   ```json
   {
     "cv_leadership": "v1/cv_leadership.md"
   }
   ```

4. Run tests to verify: `make tests`

#### Creating a Role-Specific Config

1. Copy `configs/default.yaml` to `configs/senior_engineer.yaml`
2. Adjust weights and thresholds
3. Run evaluation with custom config:
   ```bash
   python scripts/evaluate_session.py data/sample_session.json --config configs/senior_engineer.yaml
   ```

---

## License

MIT
