"""
Test the trained spam detection models
"""

import joblib
import re
import string

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = ' '.join(text.split())
    return text

def main():
    print("=" * 60)
    print("SPAM DETECTION - TESTING")
    print("=" * 60)
    
    # Load models
    print("\nLoading models...")
    try:
        model_cv = joblib.load('spam_model_cv.pkl')
        model_tfidf = joblib.load('spam_model_tfidf.pkl')
        print("Models loaded successfully!")
    except:
        print("ERROR: Models not found. Please run train_spam_model.py first.")
        return
    
    print("\nEnter messages to check (type 'quit' to exit):")
    
    while True:
        message = input("\nEnter message: ")
        if message.lower() == 'quit':
            break
        
        if not message.strip():
            print("Please enter a message.")
            continue
        
        cleaned = clean_text(message)
        pred_cv = model_cv.predict([cleaned])[0]
        pred_tfidf = model_tfidf.predict([cleaned])[0]
        
        print(f"\nResults:")
        print(f"  CountVectorizer: {'🔴 SPAM' if pred_cv == 1 else '✅ HAM'}")
        print(f"  TF-IDF:          {'🔴 SPAM' if pred_tfidf == 1 else '✅ HAM'}")

if __name__ == "__main__":
    main()