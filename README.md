# InterviewBot

Early scaffold for InterviewBot. This repository will evaluate candidates across CV, Q&A, and final recommendation using an async, OpenAI-compatible backend. Implementation follows the plan in `.windsurf/INTERVIEWBOT_IMPLEMENTATION_PLAN.md` and will grow commit-by-commit.

## Setup

Recommended Python: **3.11** (stable for asyncio/httpx; 3.12 also works if your system has it).

Create and activate a virtualenv (ignored by `.gitignore`):

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

Copy `.env.example` to `.env` and provide any required keys when later commits add runtime logic.
