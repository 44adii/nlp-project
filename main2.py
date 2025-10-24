import streamlit as st
import pandas as pd
import pdfplumber
import math
import re
from collections import Counter, defaultdict

# --- Load Courses ---
@st.cache_data
def load_courses_data():
    csv_files = ['Coursera.csv', 'edx.csv']
    combined_df = pd.DataFrame()
    for file in csv_files:
        temp_df = pd.read_csv(file)
        if 'course' in temp_df.columns:
            temp_df = temp_df.rename(columns={'course':'Course Name', 'skills':'Skills', 'category':'Category', 'level':'Level'})
        elif 'title' in temp_df.columns:
            temp_df = temp_df.rename(columns={'title':'Course Name', 'associatedskills':'Skills', 'subject':'Category', 'level':'Level'})
        for col in ['Course Name', 'Skills', 'Category', 'Level']:
            if col not in temp_df.columns:
                temp_df[col] = ''
        temp_df['Skills'] = temp_df['Skills'].fillna('').apply(lambda x: re.sub(r'[{}"\']', '', str(x).lower()))
        combined_df = pd.concat([combined_df, temp_df], ignore_index=True)
    return combined_df

# --- Extract and tokenize from resume ---
def extract_text_from_pdf(pdf_file):
    text = ''
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            txt = page.extract_text()
            if txt:
                text += txt.lower() + ' '
    return text

def custom_tokenize(text):
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    tokens = text.split()
    stopwords = set(['a','an','the','and','or','to','in','of','on','for','with','is','are','at','by'])
    return [t for t in tokens if t not in stopwords and len(t) > 2]

# --- TF, IDF and Cosine Similarity ---
def compute_tf(doc_tokens):
    term_counts = Counter(doc_tokens)
    total_terms = sum(term_counts.values())
    tf = {term: count/total_terms for term, count in term_counts.items()}
    return tf

def compute_idf(documents):
    N = len(documents)
    df_counts = defaultdict(int)
    for doc_tokens in documents:
        unique_terms = set(doc_tokens)
        for term in unique_terms:
            df_counts[term] += 1
    idf = {term: math.log((N+1)/(df_counts[term]+1)) + 1 for term in df_counts}
    return idf

def compute_tfidf(tf, idf):
    tfidf = {term: tf.get(term,0)*idf.get(term,0) for term in idf}
    return tfidf

def cosine_similarity(vec1, vec2):
    common_terms = set(vec1.keys()) & set(vec2.keys())
    numerator = sum(vec1[t]*vec2[t] for t in common_terms)
    sum1 = sum(v**2 for v in vec1.values())
    sum2 = sum(v**2 for v in vec2.values())
    denominator = math.sqrt(sum1)*math.sqrt(sum2)
    if denominator == 0:
        return 0.0
    return numerator/denominator

# --- Apply on courses and resume ---
def prepare_course_vectors(df):
    all_course_tokens = [custom_tokenize(row) for row in df['Skills']]
    idf = compute_idf(all_course_tokens + [resume_tokens])
    course_vectors = []
    for tokens in all_course_tokens:
        tf = compute_tf(tokens)
        tfidf = compute_tfidf(tf, idf)
        course_vectors.append(tfidf)
    return course_vectors, idf

def recommend(df, course_vectors, idf, resume_tokens, top_n=5):
    resume_tf = compute_tf(resume_tokens)
    resume_tfidf = compute_tfidf(resume_tf, idf)
    scores = []
    for i, course_vec in enumerate(course_vectors):
        score = cosine_similarity(resume_tfidf, course_vec)
        scores.append((score, i))
    scores.sort(reverse=True)
    recommended_indices = [i for _, i in scores[:top_n]]
    return df.iloc[recommended_indices]

# --- Streamlit App ---
st.title("Resume-based Course Recommendation (Using Manual TF-IDF + Cosine Similarity)")

df = load_courses_data()

uploaded_file = st.file_uploader("Upload your Resume PDF", type=['pdf'])
if uploaded_file:
    resume_text = extract_text_from_pdf(uploaded_file)
    resume_tokens = custom_tokenize(resume_text)

    if not resume_tokens:
        st.error("Cannot extract meaningful tokens from resume.")
    else:
        df['Skills'] = df['Skills'].fillna('')
        course_vectors, idf = prepare_course_vectors(df)
        recommended_df = recommend(df, course_vectors, idf, resume_tokens)

        st.subheader("Top Recommended Courses:")
        for _, row in recommended_df.iterrows():
            st.markdown(f"**{row['Course Name']}**")
            st.markdown(f"Category: {row['Category']}  |  Level: {row['Level']}")
            skills = ", ".join([s.strip() for s in row['Skills'].split(',') if s.strip()])
            st.markdown(f"Skills: {skills}")
            st.markdown("---")

else:
    st.info("Please upload a resume to get recommendations.")
