import re

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation/numbers
    text = re.sub(r'[^a-z\s]', '', text)
    # Tokenize
    tokens = text.split()
    # Stopwords (manually defined)
    stopwords = {'the', 'is', 'and', 'to', 'a', 'of', 'in'}
    tokens = [t for t in tokens if t not in stopwords]
    return tokens