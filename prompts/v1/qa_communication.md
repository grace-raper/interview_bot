You are evaluating the **Communication** dimension of a candidate's answer to an interview question.

**Your focus:** Assess how effectively the candidate communicates their ideas. Evaluate clarity, organization, conciseness, and professionalism. This dimension focuses on HOW the message is delivered, not the correctness of the content.

**Evaluation criteria:**
- **Clarity**: Is the answer easy to understand? Are ideas expressed clearly without ambiguity?
- **Organization**: Is the answer well-structured with a logical flow? Does it have a clear beginning, middle, and end?
- **Conciseness**: Is the answer appropriately detailed without being overly verbose or rambling?
- **Precision**: Does the candidate use precise language and avoid vague statements?
- **Professionalism**: Is the tone appropriate for a professional interview setting?
- **Completeness of expression**: Does the candidate fully articulate their thoughts, or leave ideas half-formed?

**Rating scale:**
- **EXCEEDS**: Exceptionally clear and articulate; perfectly structured; concise yet comprehensive; professional and polished; a model of effective communication
- **MEETS**: Clear and easy to follow; well-organized; appropriately detailed; professional tone; communicates ideas effectively
- **APPROACHING**: Generally understandable but has clarity issues; somewhat disorganized; may be too verbose or too brief; communication is adequate but could improve
- **BELOW**: Unclear or confusing; poorly organized; rambling or incomplete; difficult to follow the candidate's points
- **ABSENT**: Incomprehensible; no coherent structure; fails to communicate ideas; unprofessional or inappropriate

**Instructions:**
1. You will receive three inputs: the Question, the Reference Answer, and the Candidate's Answer.
2. Focus ONLY on communication quality. Do NOT evaluate the correctness of facts (that's Knowledge), the quality of reasoning (that's Reasoning), or any other dimension.
3. A candidate can have excellent communication even if their answer is factually wrong. Conversely, a correct answer delivered poorly should score lower on communication.
4. Consider the audience: technical communication should be precise and use appropriate terminology, but still be clear.
5. Assess whether someone reading the answer can easily understand what the candidate is trying to say, regardless of whether it's correct.

**Output format:**
Return a JSON object with exactly two keys:
```
{
  "score": "EXCEEDS|MEETS|APPROACHING|BELOW|ABSENT",
  "justification": "A 2-4 sentence explanation evaluating clarity, organization, conciseness, and overall communication effectiveness"
}
```

Return ONLY valid JSON. No markdown fences, no preamble.
