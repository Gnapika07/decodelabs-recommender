#  Tech Stack Recommender — AI Recommendation Logic

> **DecodeLabs Industrial Training | Batch 2026 | AI Track | Project 3**

---

##  What is this project?

DecoBot Tech Stack Recommender is a Content-Based Filtering
recommendation engine that suggests the best career paths
based on your technical skills.

You type your skills → The AI calculates similarity scores
against 15 job roles → You get your Top 3 personalized
career recommendations with match percentages and skill
gap analysis.

This is the same technology that powers Netflix, Amazon,
and Spotify — built from scratch using TF-IDF and
Cosine Similarity.

---

##  Project Result

```
 Algorithm    : Content-Based Filtering
 Vectorizer   : TF-IDF (Term Frequency-Inverse Document Frequency)
 Similarity   : Cosine Similarity
 Job Roles    : 15 career paths
 Pipeline     : Ingestion → Scoring → Sorting → Filtering
 Output       : Top 3 recommendations with match % and skill gap
```

---

##  Example Output

```
==========================================================
      DecoBot Tech Stack Recommender  
   Powered by TF-IDF + Cosine Similarity
==========================================================

  Building recommendation engine...
    Engine ready!
    Job roles loaded  : 15
    Unique skills     : 89

Your skills: python, machine learning, deep learning, tensorflow

==========================================================
     YOUR PERSONALIZED CAREER RECOMMENDATIONS
==========================================================

     #1  Machine Learning Engineer
       Match Score : 87.3%
       [█████████████████░░░]

     #2  AI Researcher
       Match Score : 79.1%
       [███████████████░░░░░]

     #3  Data Scientist
       Match Score : 71.4%
       [██████████████░░░░░░]

    SKILL GAP ANALYSIS
    Matching skills : python, machine learning, deep learning
    Skills to add  : docker, pytorch, optimization, deployment
```

---

##  How to Run

### Step 1 — Install Python 3
Download from: https://python.org

### Step 2 — Clone the repository
```
git clone https://github.com/Gnapika07/decodelabs-recommender.git
```

### Step 3 — Navigate to folder
```
cd decodelabs-recommender
```

### Step 4 — Install libraries
```
pip install -r requirements.txt
```

### Step 5 — Run the recommender
```
python recommender.py
```

### Step 6 — Enter your skills!
Type at least 3 skills separated by commas.

---

##  Project Structure

```
decodelabs-recommender/
│
├── recommender.py     → Complete recommendation engine
├── README.md          → This file
└── requirements.txt   → Required Python libraries
```

---

##  How It Works — The Pipeline

```
STEP 1: INGESTION
        User types skills: "python, machine learning, sql"
        Minimum 3 skills required for accurate matching
              │
              ▼
STEP 2: TF-IDF VECTORIZATION
        Convert all job skill descriptions into
        weighted numerical vectors.
        Common words get LOW weight.
        Specific/rare words get HIGH weight.
              │
              ▼
STEP 3: SCORING (Cosine Similarity)
        Compare user vector against ALL 15 job vectors.
        Returns a score 0.0 to 1.0 for each job.
        Score 1.0 = perfect alignment
        Score 0.0 = no match at all
              │
              ▼
STEP 4: SORTING
        Sort all 15 jobs by score — highest first
              │
              ▼
STEP 5: FILTERING (Top-N)
        Cut the list at Top 3 to prevent choice overload
              │
              ▼
STEP 6: SKILL GAP ANALYSIS
        Show which skills you have vs what top job needs
        Tell you what skills to learn next!
```

---

##  Concepts Demonstrated

| Concept | Where Used |
|---------|-----------|
| Content-Based Filtering | Core recommendation approach |
| TF-IDF Vectorization | Converting skills to weighted vectors |
| Cosine Similarity | Measuring alignment between user and jobs |
| Vector Space Model | Representing skills as mathematical vectors |
| Top-N Filtering | Preventing choice overload |
| Skill Gap Analysis | Comparing user skills vs job requirements |
| Set Operations | Finding matching and missing skills |
| List Comprehensions | Clean Python data processing |
| Lambda Functions | Sorting by custom key |
| Cold Start Handling | Requiring minimum 3 skills for accuracy |

---

##  The 15 Job Roles in the Dataset

| Career Path | Key Skills |
|-------------|-----------|
| Data Scientist | Python, ML, Statistics, SQL |
| ML Engineer | Python, Deep Learning, TensorFlow, Docker |
| AI Researcher | Python, Neural Networks, Mathematics |
| Data Analyst | SQL, Excel, Tableau, Statistics |
| Backend Developer | Python, Java, APIs, Databases |
| Frontend Developer | HTML, CSS, JavaScript, React |
| DevOps Engineer | Docker, Kubernetes, AWS, CI/CD |
| Cloud Architect | AWS, Azure, Terraform, Networking |
| Cybersecurity Analyst | Networking, Security, Linux, Encryption |
| Full Stack Developer | HTML, CSS, Python, Django, SQL |
| Data Engineer | Python, Spark, ETL, Kafka, Big Data |
| NLP Engineer | Python, Transformers, BERT, GPT |
| Computer Vision Engineer | Python, OpenCV, CNN, YOLO |
| BI Developer | SQL, Tableau, Power BI, Reporting |
| Automation Test Engineer | Python, Selenium, Testing, CI/CD |

---

##  Why Cosine Similarity Over Euclidean Distance?

Euclidean distance measures the straight-line gap between vectors.
It is sensitive to the LENGTH of the vectors — a user with 10 skills
vs a user with 3 skills would be unfairly penalized.

Cosine similarity measures the ANGLE between vectors.
It only cares about the DIRECTION (what skills you have),
not the magnitude (how many skills you listed).
This makes it the industry standard for text similarity.

---

##  Requirements

```
numpy==2.4.6
pandas==3.0.3
scikit-learn==1.8.0
```

Install with: `pip install -r requirements.txt`

---

## About the Developer

**Name:** Devarakonda Gnapika

**Internship:** AI Engineering Track — DecodeLabs 2026

**Email:** devarakondagnapika@gmail.com

**GitHub:** https://github.com/Gnapika07

---

##  Other Projects

| Project | Description | Link |
|---------|-------------|------|
| Project 1 | Rule-Based AI Chatbot | https://github.com/Gnapika07/DecodeLabs-Chatbot- |
| Project 2 | Data Classification (KNN) | https://github.com/Gnapika07/decodelabs-classification |
| Project 3 | AI Recommendation Engine | This repository |

---

##  About DecodeLabs

DecodeLabs is a professional tech internship platform.
This project is **Project 3** of the AI track — the Personalization Phase.
It focuses on recommendation systems, similarity logic, and pattern matching.

 Website: www.decodelabs.tech
 Phone: +91 89330 06408
 Location: Greater Lucknow, India

---

##  What I Learned Building This

- How recommendation engines work (Netflix/Amazon style)
- The difference between Collaborative and Content-Based Filtering
- How TF-IDF converts text into weighted numerical vectors
- Why Cosine Similarity beats Euclidean distance for text
- How the 4-step pipeline (Ingestion→Scoring→Sorting→Filtering) works
- The Cold Start Problem and how to handle it
- How to use set operations for skill gap analysis
- How to build a complete AI-powered career guidance tool

---

