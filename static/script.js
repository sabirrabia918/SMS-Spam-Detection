function checkSpam() {
    const message = document.getElementById('messageInput').value.trim();
    
    if (!message) {
        alert('Please enter a message to check.');
        return;
    }
    
    // Show loading state
    document.getElementById('cvResult').textContent = '⏳ Checking...';
    document.getElementById('cvResult').className = 'result-badge pending';
    document.getElementById('tfidfResult').textContent = '⏳ Checking...';
    document.getElementById('tfidfResult').className = 'result-badge pending';
    
    // Send request to backend
    fetch('/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ message: message })
    })
    .then(response => response.json())
    .then(data => {
        // Display results
        document.getElementById('resultSection').style.display = 'block';
        document.getElementById('messageDisplay').textContent = `"${data.message}"`;
        
        // CountVectorizer result
        const cvResult = data.count_vectorizer;
        document.getElementById('cvResult').textContent = cvResult.prediction;
        document.getElementById('cvResult').className = `result-badge ${cvResult.prediction.toLowerCase()}`;
        document.getElementById('cvConfidence').textContent = `Confidence: ${cvResult.confidence}`;
        
        // TF-IDF result
        const tfidfResult = data.tfidf_vectorizer;
        document.getElementById('tfidfResult').textContent = tfidfResult.prediction;
        document.getElementById('tfidfResult').className = `result-badge ${tfidfResult.prediction.toLowerCase()}`;
        document.getElementById('tfidfConfidence').textContent = `Confidence: ${tfidfResult.confidence}`;
    })
    .catch(error => {
        alert('Error: Could not connect to server. Please make sure the Flask app is running.');
        console.error('Error:', error);
    });
}

function clearAll() {
    document.getElementById('messageInput').value = '';
    document.getElementById('resultSection').style.display = 'none';
    document.getElementById('cvResult').textContent = '—';
    document.getElementById('cvResult').className = 'result-badge pending';
    document.getElementById('tfidfResult').textContent = '—';
    document.getElementById('tfidfResult').className = 'result-badge pending';
    document.getElementById('cvConfidence').textContent = '';
    document.getElementById('tfidfConfidence').textContent = '';
}

// Allow Enter key to submit
document.addEventListener('DOMContentLoaded', function() {
    document.getElementById('messageInput').addEventListener('keydown', function(e) {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            checkSpam();
        }
    });
});