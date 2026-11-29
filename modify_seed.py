import re

with open('seed_clinical_rag.py', 'r') as f:
    content = f.read()

# Find the tuple closing and insert new documents before it
# The pattern is: last '),\\n' followed by 'def main'
# Replace the closing '),\\n' with the new documents plus ')',\\n

new_docs = '''
    (
        "study_modma_vocal_biomarkers.txt",
        "STUDY: ModMA Vocal Biomarkers in Major Depressive Disorder (MDD)",
        {
            "category": "medical_study",
            "subcategory": "vocal_biomarkers",
        }
    ),
    (
        "study_facs_masked_affect.txt",
        "STUDY: FACS Analysis of Masked Affect in Depression and Anxiety",
        {
            "category": "medical_study",
            "subcategory": "facs_masked_affect",
        }
    ),
    (
        "study_psycholinguistics_pronouns_absolutism.txt",
        "STUDY: Psycholinguistic findings on first-person singular pronoun self-focus and absolutist word density in depressive rumination and panic.",
        {
            "category": "medical_study",
            "subcategory": "psycholinguistics",
        }
    ),
    (
        "study_prevention_cbt_behavioral_activation.txt",
        "PREVENTIVE STEPPED-CARE PROTOCOLS: CBT, Behavioral Activation, and Relapse Prevention for University Students",
        {
            "category": "prevention_protocol",
        }
    ),
)"""

# Replace the tuple closing pattern
pattern = r'(\s*\),?\n\s*def main'
replacement = new_docs + '\n\ndef main'

new_content = re.sub(pattern, replacement, content)

if new_content == content:
    print("Pattern not found, trying alternative...")
    # Try simpler approach - find the last '),'
    idx = new_content.rfind('),')
    if idx > 0:
        # Check if followed by def main
        after = new_content[idx:idx+20]
        print(f"Found '),' at index {idx}, after text: {repr(after)}")
    else:
        print("Could not find'),'")
else:
    print("Pattern replaced successfully")
    with open('seed_clinical_rag.py', 'w') as f:
        f.write(new_content)
    print("File written successfully")