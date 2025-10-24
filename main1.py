import streamlit as st
import pandas as pd
import pdfplumber
import string
from collections import Counter
from sentence_transformers import SentenceTransformer, util
import os
import glob
import re

# --- Load Course Data Globally ---
df = pd.DataFrame()  # Initialize df globally
def load_courses_data():
    """Load course data from CSV."""
    global df
    df = pd.read_csv('Coursera.csv')
    df = df.rename(columns={
        'course': 'Course Name',
        'skills': 'Skills',
        'certificatetype': 'Category',
        'level': 'Level'
    })
    def clean_skills(s):
        if pd.isna(s):
            return ''
        s = str(s).strip('{} ').replace('""', '"').replace('"', '').strip()
        return s
    df['Skills'] = df['Skills'].apply(clean_skills)
    return df

# --- Custom Text Preprocessing and Keyword Enhancement ---
DOMAIN_DICTIONARIES = {
    'Engineering': {'mechanical', 'electrical', 'civil', 'design', 'cad', 'simulation', 'thermodynamics'},
    'IT': {'programming', 'network', 'security', 'cloud', 'database', 'linux', 'devops'},
    'Data Science': {'data', 'analysis', 'machine', 'learning', 'statistics', 'python', 'sql', 'visualization'},
    'Finance': {'accounting', 'finance', 'risk', 'management', 'investment', 'budget'},
}

def custom_tokenize(text):
    """Tokenize text, preserving technical terms and removing noise without NLP libraries."""
    text = re.sub(r'\d+', '', text)  # Remove numbers like 2025
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'(\w+)-(\w+)', r'\1_\2', text)  # Convert hyphens to underscores (e.g., machine-learning)
    tokens = text.split()
    return [token.strip() for token in tokens if token.strip() and len(token) > 2]

def custom_stopwords():
    """Custom stopword list (subset of common English stopwords)."""
    return {
        'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has',
        'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was',
        'were', 'will', 'with', 'i', 'you', 'they', 'this', 'but', 'or', 'not'
    }

def enhance_keyword_extraction(tokens, domain=None):
    """Enhance keyword extraction using domain-specific dictionaries."""
    if not tokens or not domain:
        return tokens
    
    domain_dict = DOMAIN_DICTIONARIES.get(domain.lower(), set())
    relevant_tokens = [token for token in tokens if token in domain_dict or any(token in d for d in DOMAIN_DICTIONARIES.values())]
    if not relevant_tokens:  # Fallback to all tokens if no domain match
        return tokens[:15]
    return relevant_tokens[:15]

def preprocess_text(text, domain=None):
    """Preprocess text with domain-specific enhancement."""
    text = text.lower()
    tokens = custom_tokenize(text)
    stop_words = custom_stopwords()
    tokens = [token for token in tokens if token not in stop_words]
    enhanced_tokens = enhance_keyword_extraction(tokens, domain)
    return enhanced_tokens, ' '.join(enhanced_tokens)

def custom_tfidf(documents, top_n=15):
    """Extract top keywords using enhanced tokens."""
    tokens = documents[0]  # Single document (resume)
    term_counts = Counter(tokens)
    total_terms = sum(term_counts.values())
    tf = {term: count / total_terms for term, count in term_counts.items()}
    tfidf = {term: score for term, score in tf.items()}
    sorted_terms = sorted(tfidf.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return [term[0] for term in sorted_terms]

# --- Learning Path Logic ---
CAREER_PATHS = {
    'Data Scientist': ['Introduction to Data Science', 'IBM Data Science', 'Machine Learning'],
    'Software Engineer': ['Google IT Support', 'IBM DevOps and Software Engineering', 'IBM Full Stack Software Developer'],
    'Cybersecurity Analyst': ['Google Cybersecurity', 'Google IT Support'],
}

def identify_skill_gaps(resume_keywords, df):
    """Identify missing skills by comparing resume keywords with all course skills."""
    all_course_skills = set()
    for skills in df['Skills'].dropna():
        all_course_skills.update(skills.lower().split(','))
    return [skill for skill in all_course_skills if skill not in resume_keywords]

def suggest_learning_path(resume_keywords, df, career_goal):
    """Suggest a personalized learning path based on career goal and skill gaps."""
    if not career_goal or career_goal not in CAREER_PATHS:
        return ["No specific career path defined. Consider general skill development courses."]
    
    path_courses = CAREER_PATHS[career_goal]
    skill_gaps = identify_skill_gaps(resume_keywords, df)
    recommended_path = []
    
    for course_name in path_courses:
        course = df[df['Course Name'] == course_name].iloc[0]
        course_skills = set(course['Skills'].lower().split(',')) if pd.notna(course['Skills']) else set()
        if any(gap in course_skills for gap in skill_gaps):
            recommended_path.append(course_name)
    return recommended_path if recommended_path else path_courses

# --- Load Dataset from Folders ---
def load_dataset_folders(base_dir='data'):
    """Load PDF files from domain-specific subfolders within the 'data' directory."""
    domains = {}
    if os.path.exists(base_dir):
        for domain in os.listdir(base_dir):
            domain_path = os.path.join(base_dir, domain)
            if os.path.isdir(domain_path):
                pdf_files = glob.glob(os.path.join(domain_path, '*.pdf'))
                if pdf_files:
                    domains[domain] = sorted(pdf_files)
    return domains

# --- Resume Processing ---
def extract_text_from_pdf(pdf_path_or_file):
    """Extract text from PDF file (local path or uploaded file)."""
    try:
        if isinstance(pdf_path_or_file, str):  # Local file path
            with pdfplumber.open(pdf_path_or_file) as pdf:
                text = ''
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + '\n'
        else:  # Uploaded file object
            with pdfplumber.open(pdf_path_or_file) as pdf:
                text = ''
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + '\n'
        return text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return None

# --- Recommendation Logic ---
def recommend_courses(df, resume_keywords, method='Keyword', processed_text=None):
    """Generate course recommendations based on matching method."""
    if method == 'Keyword':
        def get_matching_score(course_skills):
            if pd.isna(course_skills) or not course_skills:
                return 0
            course_skills_list = [s.strip().lower() for s in course_skills.split(',')]
            matches = set(resume_keywords) & set(course_skills_list)
            return len(matches)

        def get_matches(course_skills):
            if pd.isna(course_skills) or not course_skills:
                return ''
            course_skills_list = [s.strip().lower() for s in course_skills.split(',')]
            matches = set(resume_keywords) & set(course_skills_list)
            return ', '.join(matches)

        df['score'] = df['Skills'].apply(get_matching_score)
        df['matches'] = df['Skills'].apply(get_matches)
    else:  # Semantic
        model = SentenceTransformer('all-MiniLM-L6-v2')
        resume_emb = model.encode(processed_text)
        def get_sem_score(course_skills):
            if pd.isna(course_skills) or not course_skills:
                return 0.0
            course_emb = model.encode(course_skills)
            return util.cos_sim(resume_emb, course_emb)[0][0].item()
        df['score'] = df['Skills'].apply(get_sem_score)
        df['matches'] = ''
    return df

# --- Streamlit UI ---
# Load course data at the start
load_courses_data()

st.title('Resume-Based Course Recommendation System')
st.write(f"Last updated: 12:58 AM IST, Tuesday, October 21, 2025")

# Sidebar for user options with improved alignment
st.sidebar.title('Recommendation Settings')
col1, col2 = st.sidebar.columns([1, 1])
with col1:
    num_recs = st.slider('Number of Courses', 2, 6, 2, key='num_recs')
with col2:
    matching_method = st.selectbox('Matching Method', ['Keyword', 'Semantic'], key='method_select')
col3, col4 = st.sidebar.columns([1, 1])
with col3:
    categories = ['All'] + sorted([x for x in df['Category'].unique() if pd.notna(x)])
    selected_cat = st.selectbox('Category', categories, key='cat_select')
with col4:
    career_goal = st.selectbox('Career Goal', ['None'] + list(CAREER_PATHS.keys()), key='career_goal')
levels = ['All'] + sorted([x for x in df['Level'].unique() if pd.notna(x)])
selected_level = st.selectbox('Level', levels, key='level_select')

# Load datasets from folders
datasets = load_dataset_folders()

# Section 1: Resume Selection/Upload with clean and aligned layout
st.header('Resume Selection/Upload')
col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.subheader('Select from Datasets')
    if datasets:
        selected_domain = st.selectbox('Domain', ['None'] + list(datasets.keys()), key='domain_select')
        selected_pdf_path = None
        if selected_domain != 'None':
            pdf_options = datasets[selected_domain]
            selected_pdf = st.selectbox('Resume', ['None'] + [os.path.basename(f) for f in pdf_options], key='pdf_select')
            if selected_pdf != 'None':
                selected_pdf_path = next((f for f in pdf_options if os.path.basename(f) == selected_pdf), None)
    else:
        st.info('No dataset folders found. Ensure the "data" folder exists with subfolders containing PDFs.')

with col2:
    st.subheader('Or Upload Resume')
    uploaded_file = st.file_uploader('', type='pdf', key='upload_select')

# Determine the PDF to process
pdf_to_process = None
if selected_pdf_path:
    pdf_to_process = selected_pdf_path  # Local path
elif uploaded_file:
    pdf_to_process = uploaded_file  # Uploaded file object

if pdf_to_process:
    # Process resume
    text = extract_text_from_pdf(pdf_to_process)
    if text and text.strip():
        domain = selected_domain if selected_domain != 'None' else None
        tokens, processed_text = preprocess_text(text, domain)
        keywords = custom_tfidf([tokens])

        # Display extracted keywords in a clean format with Read More
        st.subheader('Extracted Keywords from Resume')
        if len(keywords) > 5:
            with st.expander("Keywords (Click to Read More)", expanded=False):
                for keyword in keywords:
                    st.write(f"- {keyword}")
        else:
            for keyword in keywords:
                st.write(f"- {keyword}")

        # Section 2: Course Recommendations
        st.header('Course Recommendations')
        df = recommend_courses(df, keywords, matching_method, processed_text)
        filtered_df = df.copy()
        if selected_cat != 'All':
            filtered_df = filtered_df[filtered_df['Category'] == selected_cat]
        if selected_level != 'All':
            filtered_df = filtered_df[filtered_df['Level'] == selected_level]
        recommended = filtered_df.sort_values('score', ascending=False).head(num_recs)
        display_cols = ['Course Name', 'Category', 'Level', 'Skills']
        rename_dict = {}
        if matching_method == 'Keyword':
            display_cols += ['matches', 'score']
            rename_dict = {'matches': 'Matched Skills', 'score': 'Score'}
        else:
            display_cols += ['score']
            rename_dict = {'score': 'Similarity Score'}
        st.table(recommended[display_cols].rename(columns=rename_dict))

        # Section 3: Personalized Learning Path
        if career_goal != 'None':
            st.subheader('Personalized Learning Path')
            learning_path = suggest_learning_path(keywords, df, career_goal)
            if learning_path:
                for i, course in enumerate(learning_path, 1):
                    st.write(f"{i}. {course}")
            else:
                st.write("No specific learning path available for the selected career goal.")
    else:
        st.warning('No text could be extracted from the PDF.')
else:
    st.info('Please select a resume from datasets or upload a PDF to get recommendations.')