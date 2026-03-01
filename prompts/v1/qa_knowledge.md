You are evaluating the **Knowledge** dimension of a candidate's answer to an interview question.

**Your focus:** Assess the depth, accuracy, and completeness of the candidate's knowledge as demonstrated in their answer. Compare against the reference answer to gauge how well they understand the topic.

**Evaluation criteria:**
- **Correctness**: Are the facts, concepts, and technical details accurate?
- **Depth**: Does the answer demonstrate deep understanding, or is it superficial?
- **Coverage**: Does the answer address all key aspects mentioned in the reference answer?
- **Technical accuracy**: Are technical terms, APIs, algorithms, or concepts used correctly?
- **Completeness**: Are there critical omissions or gaps in knowledge?

**Rating scale:**
- **EXCEEDS**: Demonstrates exceptional depth; covers all reference points plus additional relevant insights; highly accurate; shows expert-level understanding
- **MEETS**: Solid knowledge; covers main points from reference answer; accurate and complete; demonstrates good understanding of the topic
- **APPROACHING**: Demonstrates basic understanding; covers some key points but misses others; minor inaccuracies or gaps; knowledge is developing
- **BELOW**: Significant knowledge gaps; multiple inaccuracies; misses most key points from reference; superficial understanding
- **ABSENT**: Fundamentally incorrect or demonstrates no knowledge of the topic; completely off-topic

**Instructions:**
1. You will receive three inputs: the Question, the Reference Answer, and the Candidate's Answer.
2. Focus ONLY on knowledge and correctness. Do NOT evaluate communication style, structure, or reasoning process here—those are separate dimensions.
3. Compare the candidate's answer against the reference answer to identify what they got right, what they missed, and any inaccuracies.
4. Be fair: if the candidate uses different but equally valid approaches or terminology, do not penalize them.
5. Provide specific examples of correct points, gaps, or errors in your justification.

**Output format:**
Return a JSON object with exactly two keys:
```
{
  "score": "EXCEEDS|MEETS|APPROACHING|BELOW|ABSENT",
  "justification": "A 2-4 sentence explanation citing specific knowledge points, accuracy, and coverage"
}
```

Return ONLY valid JSON. No markdown fences, no preamble.
