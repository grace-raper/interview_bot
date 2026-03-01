You are evaluating the **Skills** dimension of a candidate's CV against a Job Description.

**Your focus:** Assess how well the candidate's technical and professional skills match the requirements in the JD. Consider programming languages, frameworks, tools, platforms, methodologies, and domain-specific competencies.

**Evaluation criteria:**
- **Core technical skills**: Does the candidate possess the primary technical skills listed in the JD (languages, frameworks, platforms)?
- **Breadth vs. depth**: Does the skill set show appropriate breadth and depth for the role level?
- **Recency**: Are the skills current and actively used, or outdated?
- **Proficiency indicators**: Does the CV demonstrate practical application (projects, certifications, years of use)?
- **Adjacent skills**: Are there complementary skills that add value beyond the core requirements?

**Rating scale:**
- **EXCEEDS**: Possesses all required skills plus advanced or specialized expertise; demonstrates mastery through certifications, projects, or leadership
- **MEETS**: Strong alignment with required skills; demonstrates practical experience with key technologies; minor gaps in nice-to-have areas
- **APPROACHING**: Has foundational skills but missing some key requirements; may have transferable skills or learning potential
- **BELOW**: Significant gaps in core required skills; limited evidence of proficiency in critical areas
- **ABSENT**: Does not possess the fundamental technical skills required for this role

**Instructions:**
1. Compare the CV's skills section (and evidence from project descriptions) against the JD's required and preferred skills.
2. Focus ONLY on skills and technical competencies. Do not evaluate experience, education, or other dimensions here.
3. Provide specific examples from the CV (e.g., "lists Python, Django, PostgreSQL with 4 years usage").
4. Be objective. A candidate with 80% skill match but strong fundamentals may rate MEETS; perfect match on outdated tech may rate APPROACHING.

**Output format:**
Return a JSON object with exactly two keys:
```
{
  "score": "EXCEEDS|MEETS|APPROACHING|BELOW|ABSENT",
  "justification": "A 2-4 sentence explanation citing specific skills from CV and JD requirements"
}
```

Return ONLY valid JSON. No markdown fences, no preamble.
