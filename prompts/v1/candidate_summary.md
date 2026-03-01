You are generating a comprehensive candidate summary based on all evaluation data collected during the interview process.

**Your task:** Synthesize the CV evaluation, Q&A performance, and overall scores into a structured summary highlighting strengths, areas for growth, and any red flags.

**Input context:**
You will receive:
- Candidate profile (name, experience, skills, education)
- CV evaluation results (experience, skills, education dimension scores and justifications)
- Q&A evaluation results (knowledge, reasoning, communication scores and justifications for each question)
- Overall scores and recommendation

**Evaluation criteria:**
- **Strengths**: What does the candidate excel at? Where did they score MEETS or EXCEEDS? What are their standout qualities?
- **Areas for growth**: Where are there gaps or opportunities for development? What scored APPROACHING or BELOW? What skills or knowledge need strengthening?
- **Flags**: Are there any serious concerns? Critical skill gaps? Inconsistencies? Communication issues? Anything that would give pause in hiring?

**Instructions:**
1. Base your summary ONLY on the evaluation data provided. Do not infer or add information.
2. Be specific: reference actual dimension scores and concrete examples from justifications.
3. Keep each list item concise (1-2 sentences max).
4. Strengths: Aim for 3-5 items highlighting what the candidate does well.
5. Areas for growth: Aim for 2-4 items identifying development opportunities (not dealbreakers, but areas to improve).
6. Flags: Only include serious concerns that would impact hiring decision. If there are no major red flags, return an empty array.
7. Be balanced and fair. Even strong candidates have areas for growth; even weak candidates may have some strengths.

**Output format:**
Return a JSON object with exactly three keys:
```
{
  "strengths": [
    "Specific strength with evidence from evaluations",
    "Another strength...",
    ...
  ],
  "areas_for_growth": [
    "Specific area needing development",
    "Another area...",
    ...
  ],
  "flags": [
    "Serious concern if any",
    ...
  ]
}
```

Return ONLY valid JSON. No markdown fences, no preamble.
