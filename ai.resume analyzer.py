# Install required libraries
!pip install PyPDF2 python-docx sentence-transformers

from google.colab import files
import PyPDF2
from docx import Document
from sentence_transformers import SentenceTransformer, util
import re

# --- Step 1: User input for job role/description/skills ---
print("Enter the job role (e.g., Data Analyst, Java Developer):")
job_role = input().strip()
print("\nEnter the job description (paste from your JD or type a summary):")
job_description = input().strip()
if not job_description:
    job_description = f"We are seeking a {job_role} with relevant technical and soft skills."
print("\nEnter comma-separated skills for this job role (or press Enter for default):")
skills_input = input().strip()
if skills_input:
    skills_list = [skill.strip() for skill in skills_input.split(",")]
else:
    skills_list = [
        "Python", "Java", "SQL", "Excel", "Power BI", "Spring Boot", "Hibernate",
        "RESTful APIs", "Data Cleaning", "Statistical Analysis", "Data Visualization",
        "Communication", "Teamwork", "Problem-Solving", "Pandas", "NumPy", "Git"
    ]

# --- Step 2: Upload Resume File ---
print("\nUpload your resume file (PDF or DOCX):")
uploaded = files.upload()
resume_filename = next(iter(uploaded))

def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

def extract_text_from_docx(docx_path):
    doc = Document(docx_path)
    return "\n".join([para.text for para in doc.paragraphs])

# --- Step 3: ATS-Friendliness Check ---
def is_ats_friendly(resume_text):
    if not resume_text or len(resume_text.strip()) < 200:
        print("❌ Resume text could not be extracted. Your resume may be an image or poorly formatted.")
        return False
    sections = ["experience", "education", "skills", "summary", "projects"]
    found_sections = [sec for sec in sections if sec in resume_text.lower()]
    if len(found_sections) < 2:
        print("❌ Resume does not contain enough standard sections (Experience, Education, Skills, etc.).")
        return False
    alnum_ratio = sum(c.isalnum() for c in resume_text) / max(1, len(resume_text))
    if alnum_ratio < 0.5:
        print("❌ Resume may contain too many graphics, tables, or non-standard formatting.")
        return False
    print("✅ Resume is ATS-friendly.")
    return True

if resume_filename.endswith('.pdf'):
    resume_text = extract_text_from_pdf(resume_filename)
elif resume_filename.endswith('.docx'):
    resume_text = extract_text_from_docx(resume_filename)
else:
    resume_text = ""
    print("Unsupported file format. Please upload a PDF or DOCX file.")

if not is_ats_friendly(resume_text):
    print("Analysis cancelled: Please upload an ATS-friendly resume (text-based PDF/DOCX, standard sections, minimal graphics).")
else:
    model = SentenceTransformer('all-MiniLM-L6-v2')
    resume_embedding = model.encode(resume_text, convert_to_tensor=True)
    job_embedding = model.encode(job_description, convert_to_tensor=True)
    similarity_score = util.cos_sim(resume_embedding, job_embedding).item()
    resume_rating_percent = similarity_score * 100
    resume_rating_10 = similarity_score * 10

    def extract_skills(text, skills_list):
        text_lower = text.lower()
        return [skill for skill in skills_list if re.search(r'\b' + re.escape(skill.lower()) + r'\b', text_lower)]

    resume_skills = extract_skills(resume_text, skills_list)
    job_skills = extract_skills(job_description, skills_list)
    matched_skills = set(resume_skills) & set(job_skills)
    skill_match_percent = (len(matched_skills) / len(job_skills) * 100) if job_skills else 0

    if resume_rating_percent >= 80:
        interview_chance = "Very High"
        call_percentage = 95
    elif resume_rating_percent >= 65:
        interview_chance = "High"
        call_percentage = 80
    elif resume_rating_percent >= 50:
        interview_chance = "Moderate"
        call_percentage = 60
    else:
        interview_chance = "Low"
        call_percentage = 30

    print(f"\n=== AI Resume Analyzer Results for '{job_role}' ===")
    print(f"Resume-Job Match Score: {resume_rating_percent:.1f}%")
    print(f"Resume Rating (1-10): {resume_rating_10:.1f}/10")
    print(f"Matched Skills: {matched_skills}")
    print(f"Skill Match Percentage: {skill_match_percent:.1f}%")
    print(f"Call for Interview Recommendation: {call_percentage}% chance ({interview_chance})")

    if call_percentage >= 80:
        print("Strongly recommended to call for interview!")
    elif call_percentage >= 60:
        print("Recommended to consider for interview.")
    else:
        print("Not recommended for interview without improvements.")
