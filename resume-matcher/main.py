from matcher import calculate_match_percentage, evaluate_resume
from parser import parse_resume


def get_jd_from_terminal() -> str:
    """Read a multi-line job description from stdin until the user types END."""
    print("\nPaste the Job Description below.")
    print("When finished, type END on a new line and press Enter:\n")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        lines.append(line)

    jd_text = "\n".join(lines).strip()
    if len(jd_text) < 50:
        raise ValueError("Job description is too short or empty.")
    return jd_text


def main() -> None:
    resume_path = input("Enter resume file path (.pdf or .docx): ").strip().strip('"')
    resume_text = parse_resume(resume_path)
    jd_text = get_jd_from_terminal()

    print(f"\nResume extracted: {len(resume_text)} characters")
    print(f"Job description captured: {len(jd_text)} characters")
    print("\nAnalyzing resume against job description...")

    result = evaluate_resume(resume_text, jd_text)
    score_pct = calculate_match_percentage(result)

    print(f"\n=== ATS Match Score: {score_pct}% ===")
    print(
        f"Skills: {result.required_skills_score}/10 | "
        f"Experience: {result.experience_relevance_score}/10 | "
        f"Seniority: {result.seniority_score}/10 | "
        f"Education: {result.education_cert_score}/10"
    )
    print("\nMatched Skills:", ", ".join(result.matched_skills) or "None")
    print("Missing Skills:", ", ".join(result.missing_skills) or "None")

    print("\nStrengths:")
    for item in result.strengths:
        print(f" + {item}")

    print("\nImprovement Tips:")
    for tip in result.improvement_tips:
        print(f" - {tip}")


if __name__ == "__main__":
    main()
