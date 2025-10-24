import random

states = ['AI', 'Web', 'Analytics']
skills_to_states = {
    'python': 'AI',
    'tensorflow': 'AI',
    'html': 'Web',
    'javascript': 'Web',
    'tableau': 'Analytics'
}

def hmm_predict(skill):
    if skill in skills_to_states:
        return skills_to_states[skill]
    else:
        return random.choice(states)

def lesk_algorithm(word, context):
    definitions = {
        'java': ['programming', 'language', 'backend', 'oop'],
        'python': ['language', 'machine', 'learning', 'scripting'],
        'spark': ['data', 'processing', 'analytics']
    }
    if word not in definitions:
        return None
    
    best_sense = None
    max_overlap = 0
    for sense in definitions[word]:
        overlap = len(set(definitions[word]).intersection(set(context)))
        if overlap > max_overlap:
            best_sense = sense
            max_overlap = overlap
    return best_sense