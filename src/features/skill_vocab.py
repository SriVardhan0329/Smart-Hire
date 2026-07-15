"""
Extracts known skills from free-text resume content by matching against a
curated vocabulary. The naukri/LinkedIn `skills` columns are too noisy
(concatenated phrases, malformed list-literal strings) to build a reliable
vocabulary from automatically, so this list is hand-curated and covers
common frontend/backend/data/cloud/mobile/testing/devops terms.

Extend SKILL_VOCAB as needed — matching is case-insensitive and uses word
boundaries, so multi-word entries like "REST API" work too.
"""
import re

SKILL_VOCAB = [
    # Frontend
    "HTML5", "HTML", "CSS3", "CSS", "JavaScript", "TypeScript", "React.js", "React",
    "Next.js", "Vue.js", "Angular", "Tailwind CSS", "Bootstrap", "Material UI", "MUI",
    "Sass", "SCSS", "Flexbox", "CSS Grid", "Responsive Design", "Responsive Web Design",
    "Redux", "Redux Toolkit", "Zustand", "Context API",
    # APIs / backend
    "REST API", "REST APIs", "GraphQL", "Axios", "Fetch API", "JSON", "Node.js",
    "Express.js", "Django", "Flask", "FastAPI", "Spring Boot", "Java", "Python",
    ".NET", "C#", "PHP", "Ruby on Rails",
    # Data / ML
    "SQL", "MySQL", "PostgreSQL", "MongoDB", "Firebase", "Pandas", "NumPy",
    "Scikit-learn", "TensorFlow", "PyTorch", "Machine Learning", "Data Analysis",
    "Data Visualization", "R", "Power BI", "Tableau",
    # Cloud / DevOps
    "AWS", "Azure", "GCP", "Docker", "Kubernetes", "CI/CD", "Jenkins", "Git", "GitHub",
    "GitLab", "Linux", "Terraform", "Ansible",
    # Mobile
    "Kotlin", "Swift", "Jetpack Compose", "React Native", "Flutter", "Android", "iOS",
    # Build tools / testing
    "Vite", "Webpack", "npm", "Yarn", "Jest", "React Testing Library", "Selenium",
    "Postman", "Cypress",
    # Design / UX
    "Figma", "UI/UX", "Accessibility", "WCAG", "Cross Browser Compatibility",
    "Mobile First Design", "Adobe XD", "Sketch",
    # Soft / general
    "Agile", "Scrum", "Problem Solving", "Team Collaboration", "Communication",
    "Leadership", "Critical Thinking",
]

# Longest-first so multi-word phrases (e.g. "REST APIs") match before their
# shorter substrings would otherwise get a chance to.
_SORTED_VOCAB = sorted(SKILL_VOCAB, key=len, reverse=True)
_PATTERNS = [
    (skill, re.compile(r"(?<![\w.])" + re.escape(skill) + r"(?![\w])", re.IGNORECASE))
    for skill in _SORTED_VOCAB
]


def extract_skills(text: str) -> list[str]:
    """Returns the vocab skills (canonical casing) found in `text`, deduped, in vocab order."""
    if not text:
        return []
    found = []
    seen = set()
    for skill, pattern in _PATTERNS:
        if skill.lower() in seen:
            continue
        if pattern.search(text):
            found.append(skill)
            seen.add(skill.lower())
    return found
