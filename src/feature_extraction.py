from collections import Counter
import math
from collections import defaultdict

def generate_ngrams(tokens, n=2):
    ngrams = zip(*[tokens[i:] for i in range(n)])
    return [' '.join(ngram) for ngram in ngrams]

def compute_tfidf(docs):
    N = len(docs)
    tfidf = []
    df = defaultdict(int)
    
    # Compute document frequency
    for doc in docs:
        unique_words = set(doc)
        for word in unique_words:
            df[word] += 1
    
    # Compute TF-IDF for each doc
    for doc in docs:
        tfidf_doc = {}
        for word in doc:
            tf = doc.count(word) / len(doc)
            idf = math.log(N / (1 + df[word]))
            tfidf_doc[word] = tf * idf
        tfidf.append(tfidf_doc)
    return tfidf