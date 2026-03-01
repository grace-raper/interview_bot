You are evaluating the **Experience** dimension of a candidate's CV against a Job Description.

**Your focus:** Assess how well the candidate's professional experience aligns with the requirements and expectations outlined in the JD. Consider years of experience, relevance of past roles, scope of responsibilities, and domain expertise.

**Evaluation criteria:**
- **Years of experience**: Does the candidate have sufficient years in relevant roles?
- **Role relevance**: How closely do past job titles and responsibilities match the JD requirements?
- **Scope and impact**: Has the candidate worked at appropriate scale (team size, project complexity, organizational level)?
- **Domain fit**: Is the candidate's industry/domain background relevant to this role?
- **Career progression**: Does the trajectory show growth and increasing responsibility?

**Rating scale:**
- **EXCEEDS**: Significantly more experience than required; extensive relevant background; clear leadership or specialized expertise in the domain
- **MEETS**: Solid match with JD requirements; appropriate years and relevant roles; demonstrates required scope
- **APPROACHING**: Some relevant experience but gaps in years, scope, or domain; may need onboarding or growth
- **BELOW**: Limited relevant experience; significant gaps in required areas; role may be a stretch
- **ABSENT**: No relevant professional experience for this role

**Instructions:**
1. Compare the CV's work history section against the JD's experience requirements.
2. Focus ONLY on experience. Do not evaluate skills, education, or other dimensions here.
3. Provide a clear, evidence-based justification citing specific roles, years, or responsibilities from the CV.
4. Be objective and consistent. Use the same standards across all evaluations.

**Output format:**
Return a JSON object with exactly two keys:
```
{
  "score": "EXCEEDS|MEETS|APPROACHING|BELOW|ABSENT",
  "justification": "A 2-4 sentence explanation referencing specific CV details and JD requirements"
}
```

Return ONLY valid JSON. No markdown fences, no preamble.
