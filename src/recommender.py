import pandas as pd
from src.preprocessing import preprocess_text
from src.feature_extraction import compute_tfidf
from src.semantic_matching import cosine_similarity

def cosine_similarity(vec1, vec2):
    common = set(vec1.keys()) & set(vec2.keys())
    num = sum(vec1[x] * vec2[x] for x in common)
    denom1 = math.sqrt(sum(v ** 2 for v in vec1.values()))
    denom2 = math.sqrt(sum(v ** 2 for v in vec2.values()))
    if denom1 == 0 or denom2 == 0:
        return 0.0
    return num / (denom1 * denom2)

def recommend_courses(resume_text, course_df):
    resume_tokens = preprocess_text(resume_text)
    resume_vector = compute_tfidf([resume_tokens])[0]

    scores = []
    for _, row in course_df.iterrows():
        course_tokens = preprocess_text(row['skills'])
        course_vector = compute_tfidf([course_tokens])[0]
        sim = cosine_similarity(resume_vector, course_vector)
        scores.append((row['course_name'], sim))
    
    ranked = sorted(scores, key=lambda x: x[1], reverse=True)
    return ranked[:5]