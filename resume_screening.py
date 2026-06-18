from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Read resume
with open("resumes/sample_resume.txt", "r") as file:
    resume = file.read()

# Read job description
with open("job_description.txt", "r") as file:
    job = file.read()

# Similarity Score
documents = [resume, job]

vectorizer = CountVectorizer()
matrix = vectorizer.fit_transform(documents)

similarity = cosine_similarity(matrix)

score = similarity[0][1] * 100

print("\n========== AI RESUME SCREENING ==========")
print(f"\nResume Match Score: {round(score,2)} %")

# Skills List
resume_skills = {
    "python",
    "sql",
    "html",
    "css",
    "git"
}

job_skills = {
    "python",
    "machine learning",
    "sql",
    "git",
    "data analysis",
    "research"
}

matched = resume_skills.intersection(job_skills)
missing = job_skills - resume_skills

print("\nMatched Skills:")
for skill in matched:
    print("✓", skill)

print("\nMissing Skills:")
for skill in missing:
    print("✗", skill)

print("\n========================================")