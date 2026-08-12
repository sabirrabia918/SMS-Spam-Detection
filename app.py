"""
SMS Spam Detection - Web Interface
"""

from flask import Flask, request, jsonify, render_template
import joblib
import re
import string

app = Flask(__name__)

# Load models
print("Loading spam detection models...")
try:
    model_cv = joblib.load('spam_model_cv.pkl')
    model_tfidf = joblib.load('spam_model_tfidf.pkl')
    print("Models loaded successfully!")
except:
    print("ERROR: Models not found. Please run train_spam_model.py first.")
    exit()

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = ' '.join(text.split())
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    message = data.get('message', '')
    
    if not message:
        return jsonify({'error': 'No message provided'}), 400
    
    # Clean and predict
    cleaned = clean_text(message)
    pred_cv = model_cv.predict([cleaned])[0]
    pred_tfidf = model_tfidf.predict([cleaned])[0]
    
    # Get probabilities
    prob_cv = model_cv.predict_proba([cleaned])[0]
    prob_tfidf = model_tfidf.predict_proba([cleaned])[0]
    
    return jsonify({
        'message': message,
        'count_vectorizer': {
            'prediction': 'SPAM' if pred_cv == 1 else 'HAM',
            'confidence': f"{max(prob_cv) * 100:.2f}%"
        },
        'tfidf_vectorizer': {
            'prediction': 'SPAM' if pred_tfidf == 1 else 'HAM',
            'confidence': f"{max(prob_tfidf) * 100:.2f}%"
        }
    })

if __name__ == '__main__':
    print("STARTING SPAM DETECTION WEB APP")
    print("Go to: http://localhost:5000")
    print("Press CTRL+C to stop")

    app.run(debug=True)