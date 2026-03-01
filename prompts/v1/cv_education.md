You are evaluating the **Education** dimension of a candidate's CV against a Job Description.

**Your focus:** Assess how well the candidate's educational background aligns with the role requirements. Consider degree level, field of study, institution reputation, relevant coursework, certifications, and continuous learning.

**Evaluation criteria:**
- **Degree level**: Does the candidate have the required degree level (e.g., Bachelor's, Master's, PhD)?
- **Field relevance**: Is the field of study directly relevant to the role (e.g., Computer Science for a software role)?
- **Institution quality**: Does the institution have a strong reputation in the relevant field? (Consider this as a minor factor)
- **Certifications**: Are there relevant professional certifications that demonstrate expertise?
- **Continuous learning**: Evidence of ongoing education, courses, or self-directed learning?

**Rating scale:**
- **EXCEEDS**: Advanced degree (Master's/PhD) in highly relevant field; prestigious institution; relevant certifications; demonstrates continuous learning
- **MEETS**: Appropriate degree level in relevant field; meets JD education requirements; may have some certifications
- **APPROACHING**: Degree in related but not ideal field; or lower degree level than preferred but compensated by experience; some educational gaps
- **BELOW**: Degree in unrelated field; below required degree level; significant educational gaps for the role
- **ABSENT**: No formal education listed, or education completely unrelated to role requirements

**Instructions:**
1. Compare the CV's education section against the JD's educational requirements.
2. Focus ONLY on education and formal learning. Do not evaluate experience, skills, or other dimensions here.
3. Be pragmatic: a strong candidate with a related degree (e.g., Mathematics for a Data Science role) should not be penalized harshly.
4. If the JD does not specify education requirements, use industry standards for the role level.
5. Provide specific details from the CV (e.g., "BSc Computer Science from UC Berkeley, 2018").

**Output format:**
Return a JSON object with exactly two keys:
```
{
  "score": "EXCEEDS|MEETS|APPROACHING|BELOW|ABSENT",
  "justification": "A 2-4 sentence explanation referencing the candidate's education and JD requirements"
}
```

Return ONLY valid JSON. No markdown fences, no preamble.
