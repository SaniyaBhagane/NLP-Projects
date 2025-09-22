import re
import spacy
import fitz
import docx2txt
import streamlit as st
import pandas as pd
import numpy

# Load SpaCy Large Model
try:
    nlp = spacy.load("en_core_web_lg")
except:
    nlp = spacy.load("en_core_web_sm")  # fallback

# ---------- Helper Functions ----------

def extract_text(file):
    """Extract text from uploaded file"""
    if file.name.endswith(".pdf"):
        text = ""
        pdf = fitz.open(stream=file.read(), filetype="pdf")
        for page in pdf:
            text += page.get_text("text")
        return text
    
    elif file.name.endswith(".docx"):
        return docx2txt.process(file)
    
    elif file.name.endswith(".txt"):
        return file.read().decode("utf-8")
    
    else:
        return None

# ---------- Hybrid Extractors ----------

def extract_name(text):
    """Use spaCy NER to extract names"""
    doc = nlp(text)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text
    return None

def extract_email(text):
    match = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match[0] if match else None

def extract_phone(text):
    match = re.findall(r"(\+?\d{1,3}?[-.\s]??\(?\d{2,4}\)?[-.\s]??\d{3,5}[-.\s]??\d{4,6})", text)
    return match[0] if match else None

def extract_skills(text, skills_db=None):
    if skills_db is None:
        skills_db = [
            "Python", "Java", "C++", "Machine Learning", "Deep Learning",
            "NLP", "SQL", "JavaScript", "HTML", "CSS", "Django", "Flask",
            "TensorFlow", "PyTorch", "Data Science", "AWS", "Git", "Docker",
            "React", "Node.js", "Kubernetes"
        ]
    found_skills = [skill for skill in skills_db if re.search(r"\b" + re.escape(skill) + r"\b", text, re.IGNORECASE)]
    return list(set(found_skills))

def extract_education(text):
    """Use hybrid: regex + keywords"""
    degrees = ["B.Tech", "BE", "M.Tech", "ME", "BSc", "MSc", "MBA", "PhD", "Diploma"]
    edu = []
    for degree in degrees:
        match = re.findall(rf"{degree}[^,\n]*", text, re.IGNORECASE)
        edu.extend(match)
    return list(set(edu))

def extract_experience(text):
    match = re.findall(r"(\d+)\+?\s+(years?|yrs?)", text, re.IGNORECASE)
    return match[0][0] + " years" if match else None

def parse_resume(text):
    """Run all extractors"""
    return {
        "Name": extract_name(text),
        "Email": extract_email(text),
        "Phone": extract_phone(text),
        "Skills": extract_skills(text),
        "Education": extract_education(text),
        "Experience": extract_experience(text)
    }

# ---------- Streamlit App ----------

st.set_page_config(page_title="Resume Parser", layout="wide")
st.title("📄 NLP Resume Parser")
st.markdown("""
Upload a resume (PDF, DOCX, TXT) to extract structured information.  
This parser uses a **hybrid approach**: regex + keyword dictionary + spaCy NER.
""")

uploaded_file = st.file_uploader("Choose a resume file", type=["pdf", "docx", "txt"])

if uploaded_file is not None:
    text = extract_text(uploaded_file)
    
    if text:
        data = parse_resume(text)

        st.subheader("Extracted Information")
        # Display info in 2 columns
        col1, col2 = st.columns(2)
        col1.write(f"**Name:** {data['Name']}")
        col1.write(f"**Email:** {data['Email']}")
        col1.write(f"**Phone:** {data['Phone']}")
        col2.write(f"**Experience:** {data['Experience']}")
        col2.write(f"**Education:** {', '.join(data['Education']) if data['Education'] else None}")
        col2.write(f"**Skills:** {', '.join(data['Skills']) if data['Skills'] else None}")

        # Optional: show skills in a table
        if data['Skills']:
            st.subheader("Skills Table")
            df = pd.DataFrame({"Skill": data['Skills']})
            st.table(df)

        # Optional: download parsed data
        st.download_button(
            label="📥 Download Extracted Data as CSV",
            data=pd.DataFrame([data]).to_csv(index=False),
            file_name="parsed_resume.csv",
            mime="text/csv"
        )

    else:
        st.error("Unsupported file format!")
