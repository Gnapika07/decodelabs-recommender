# ============================================================
# PROJECT  : AI Recommendation Logic — Tech Stack Recommender
# AUTHOR   : [Your Name]
# BATCH    : DecodeLabs 2026
# PURPOSE  : Recommend career paths based on user skills
#            using TF-IDF vectorization and Cosine Similarity.
#            Content-Based Filtering approach.
# ============================================================

# --- Imports ---
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# ============================================================
# THE DATASET — Job Roles with Required Skills
# ============================================================
# Each job role has a list of skills as a text string.
# This is what TF-IDF will convert into vectors.

job_roles = [
    {
        "title": "Data Scientist",
        "skills": "python machine learning statistics data analysis numpy pandas scikit-learn sql visualization deep learning"
    },
    {
        "title": "Machine Learning Engineer",
        "skills": "python machine learning deep learning tensorflow pytorch algorithms optimization model deployment docker"
    },
    {
        "title": "AI Researcher",
        "skills": "python deep learning research neural networks mathematics statistics tensorflow pytorch algorithms"
    },
    {
        "title": "Data Analyst",
        "skills": "sql excel data analysis statistics visualization python pandas tableau power bi reporting"
    },
    {
        "title": "Backend Developer",
        "skills": "python java sql apis rest django flask databases docker git server"
      },
    {
        "title": "Frontend Developer",
        "skills": "html css javascript react nodejs typescript ui ux design git responsive"
    },
    {
        "title": "DevOps Engineer",
        "skills": "docker kubernetes aws cloud linux git ci cd automation bash shell scripting"
    },
    {
        "title": "Cloud Architect",
        "skills": "aws azure cloud docker kubernetes terraform networking security linux automation devops"
    },
    {
        "title": "Cybersecurity Analyst",
        "skills": "networking security linux python ethical hacking firewalls encryption protocols risk assessment"
    },
    {
        "title": "Full Stack Developer",
        "skills": "html css javascript react python django sql git docker rest apis nodejs"
    },
    {
        "title": "Data Engineer",
        "skills": "python sql spark hadoop etl pipelines databases cloud aws airflow kafka big data"
    },
    {
        "title": "NLP Engineer",
        "skills": "python nlp natural language processing transformers bert gpt tensorflow pytorch text classification"
    },
    {
        "title": "Computer Vision Engineer",
        "skills": "python opencv deep learning cnn image processing tensorflow pytorch yolo object detection"
    },
    {
        "title": "Business Intelligence Developer",
        "skills": "sql tableau power bi data visualization excel reporting statistics databases business analysis"
    },
    {
        "title": "Automation Test Engineer",
        "skills": "python selenium java testing automation git ci cd apis performance testing quality assurance"
    },
]
# ============================================================
# PHASE 1: BUILD THE TF-IDF ENGINE
# ============================================================

def build_engine(job_roles):
    """
    Convert all job skill descriptions into TF-IDF vectors.
    This is the 'training' phase of the recommender.
    """
    print("=" * 58)
    print("     DecoBot Tech Stack Recommender  ")
    print("   Powered by TF-IDF + Cosine Similarity")
    print("=" * 58)
    print()
    print("  Building recommendation engine...")

    # Extract just the skills text from each job role
    skill_texts = [job["skills"] for job in job_roles]

    # Create TF-IDF Vectorizer
    # This converts skill text into weighted numerical vectors
    vectorizer = TfidfVectorizer()

    # Fit and transform — learn vocabulary + create vectors
    job_vectors = vectorizer.fit_transform(skill_texts)

    print(f"    Engine ready!")
    print(f"    Job roles loaded  : {len(job_roles)}")
    print(f"    Unique skills     : {len(vectorizer.vocabulary_)}")
    print()

    return vectorizer, job_vectors
# ============================================================
# PHASE 2: GET USER SKILLS (INGESTION)
# ============================================================

def get_user_skills():
    """
    Ask the user to enter at least 3 skills.
    This is the INGESTION step of the pipeline.
    """
    print("=" * 58)
    print("     TELL ME ABOUT YOUR SKILLS")
    print("=" * 58)
    print()
    print("   Enter your skills separated by commas.")
    print("   Example: python, machine learning, sql")
    print()
    print("   Available skills include:")
    print("   python, java, sql, machine learning, deep learning,")
    print("   html, css, javascript, react, docker, aws, cloud,")
    print("   data analysis, statistics, git, tensorflow, nlp,")
    print("   networking, security, automation, and many more!")
    print()

    while True:
        user_input = input("   Your skills: ").strip()

        # Convert input to list of skills
        skills = [s.strip().lower() for s in user_input.split(",")]

        # Remove empty strings
        skills = [s for s in skills if s]

        # Check minimum 3 skills (as required by the project doc)
        if len(skills) < 3:
            print()
            print("     Please enter at least 3 skills for")
            print("       accurate matching. Try again!")
            print()
            continue

        print()
        print(f"    Skills captured: {skills}")
        print()
        return skills
# ============================================================
# PHASE 3: CALCULATE SIMILARITY (SCORING + SORTING)
# ============================================================

def get_recommendations(skills, vectorizer, job_vectors, job_roles, top_n=3):
    """
    Convert user skills to TF-IDF vector, calculate cosine
    similarity against all job roles, return Top-N matches.
    """

    # Convert user skills list to a single text string
    user_text = " ".join(skills)

    # Transform user skills using the SAME vectorizer
    # (must use transform, NOT fit_transform — same vocabulary!)
    user_vector = vectorizer.transform([user_text])

    # Calculate cosine similarity between user and ALL jobs
    similarity_scores = cosine_similarity(user_vector, job_vectors)

    # similarity_scores is a 2D array — get the first row
    scores = similarity_scores[0]

    # Create a list of (score, job_title) pairs
    scored_jobs = []
    for i, score in enumerate(scores):
        scored_jobs.append({
            "title"  : job_roles[i]["title"],
            "score"  : score,
            "skills" : job_roles[i]["skills"]
        })

    # Sort by score — highest first (descending)
    scored_jobs.sort(key=lambda x: x["score"], reverse=True)

    # Return only Top-N results (filtering step)
    return scored_jobs[:top_n]
# ============================================================
# PHASE 4: DISPLAY RECOMMENDATIONS (OUTPUT)
# ============================================================

def display_recommendations(recommendations, user_skills):
    """Display the Top-N recommendations beautifully."""

    medals = ["1", "2", "3"]

    print("=" * 58)
    print("     YOUR PERSONALIZED CAREER RECOMMENDATIONS")
    print("=" * 58)
    print(f"   Based on your skills: {', '.join(user_skills)}")
    print()

    for i, job in enumerate(recommendations):
        score_percent = job["score"] * 100
        medal = medals[i] if i < 3 else "  "

        # Visual score bar
        bar_length = int(score_percent / 5)
        bar = "█" * bar_length + "░" * (20 - bar_length)


        print(f"   {medal} #{i+1}  {job['title']}")
        print(f"       Match Score : {score_percent:.1f}%")
        print(f"       [{bar}]")
        print()

    print("=" * 58)
    print()

    # Skill gap analysis
    print("    SKILL GAP ANALYSIS — Top Match")
    top_job = recommendations[0]
    top_skills = set(top_job["skills"].split())
    user_set   = set(user_skills)

    # Skills user has that match
    matching = user_set.intersection(top_skills)

    # Skills to learn for top job
    to_learn = top_skills - user_set
    to_learn_list = list(to_learn)[:5]  # show only 5

    print(f"   Your top match: {top_job['title']}")
    print()
    if matching:
        print(f"    Matching skills : {', '.join(matching)}")
    print(f"    Skills to add  : {', '.join(to_learn_list)}")
    print()
    print("=" * 58)
# ============================================================
# PHASE 5: MAIN ENGINE
# ============================================================

def main():
    """Run the complete recommendation pipeline."""

    # Build the engine once
    vectorizer, job_vectors = build_engine(job_roles)

    while True:
        # Get user skills (ingestion)
        user_skills = get_user_skills()

        # Get recommendations (scoring + sorting + filtering)
        recommendations = get_recommendations(
            user_skills, vectorizer, job_vectors, job_roles, top_n=3
        )

        # Display results (output)
        display_recommendations(recommendations, user_skills)

        # Ask if user wants to try again
        print("     Would you like to try different skills?")
        again = input("   Type 'yes' to try again or 'no' to exit: ").strip().lower()
        print()

        if again != "yes":
            print("=" * 58)
            print("     Thanks for using DecoBot Recommender!")
            print("     Good luck with your career journey!")
            print("=" * 58)
            break


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================
main()
