"""
SMS Spam Detection - Model Training
This script trains two spam detection models and saves them
"""

import pandas as pd
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

def clean_text(text):
    """Clean text by removing punctuation, numbers, and extra spaces"""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = ' '.join(text.split())
    return text

def main():
    print("=" * 60)
    print("SMS SPAM DETECTION - TRAINING")
    print("=" * 60)
    
    # Load dataset
    print("\n[1] Loading dataset...")
    df = pd.read_csv('spam.csv', encoding='latin-1')
    
    # Keep only first two columns
    df = df.iloc[:, :2]
    df.columns = ['label', 'message']
    
    # Remove duplicates
    df = df.drop_duplicates(subset=['message'])
    
    print(f"Total messages: {len(df)}")
    print(f"Spam: {df[df['label']=='spam'].shape[0]}")
    print(f"Ham: {df[df['label']=='ham'].shape[0]}")
    
    # Convert labels to binary
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Clean messages
    print("\n[2] Cleaning messages...")
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['cleaned_message'], 
        df['label'], 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Train CountVectorizer model
    print("\n[3] Training CountVectorizer model...")
    model_cv = Pipeline([
        ('vectorizer', CountVectorizer(max_features=5000)),
        ('classifier', MultinomialNB())
    ])
    model_cv.fit(X_train, y_train)
    
    # Train TF-IDF model
    print("[4] Training TF-IDF model...")
    model_tfidf = Pipeline([
        ('vectorizer', TfidfVectorizer(max_features=5000)),
        ('classifier', MultinomialNB())
    ])
    model_tfidf.fit(X_train, y_train)
    
    # Evaluate models
    print("\n[5] Evaluating models...")
    
    # CountVectorizer results
    y_pred_cv = model_cv.predict(X_test)
    acc_cv = accuracy_score(y_test, y_pred_cv)
    print(f"\nCountVectorizer Accuracy: {acc_cv:.4f}")
    print(classification_report(y_test, y_pred_cv, target_names=['Ham', 'Spam']))
    
    # TF-IDF results
    y_pred_tfidf = model_tfidf.predict(X_test)
    acc_tfidf = accuracy_score(y_test, y_pred_tfidf)
    print(f"\nTF-IDF Accuracy: {acc_tfidf:.4f}")
    print(classification_report(y_test, y_pred_tfidf, target_names=['Ham', 'Spam']))
    
    # Save models
    print("\n[6] Saving models...")
    joblib.dump(model_cv, 'spam_model_cv.pkl')
    joblib.dump(model_tfidf, 'spam_model_tfidf.pkl')
    print("Models saved as:")
    print("  - spam_model_cv.pkl")
    print("  - spam_model_tfidf.pkl")
    
    # Test with examples
    print("\n[7] Testing with sample messages...")
    test_messages = [
        "Hey, how are you doing today?",
        "CONGRATULATIONS! You have won $1000!",
        "Can we meet tomorrow at 3pm?",
        "URGENT! Your account has been compromised!"
    ]
    
    for msg in test_messages:
        cleaned = clean_text(msg)
        pred_cv = model_cv.predict([cleaned])[0]
        pred_tfidf = model_tfidf.predict([cleaned])[0]
        
        print(f"\nMessage: '{msg}'")
        print(f"  CountVectorizer: {'SPAM' if pred_cv == 1 else 'HAM'}")
        print(f"  TF-IDF:          {'SPAM' if pred_tfidf == 1 else 'HAM'}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETED!")
    print("=" * 60)

if __name__ == "__main__":
    main()