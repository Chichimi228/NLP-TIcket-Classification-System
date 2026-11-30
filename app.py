from pathlib import Path
from flask import Flask, render_template, request, jsonify
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = Flask(__name__)
model_path = Path(__file__).parent / 'ticket_classifier_adapted'
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).to(device)
model.eval()

@app.get('/')
def home():
    return render_template('index.html')

@app.post('/predict')
def predict():
    data = request.get_json(silent=True) or {}
    subject = data.get('subject', '')
    description = data.get('description', data.get('body', ''))
    if not isinstance(subject, str) or not isinstance(description, str):
        return jsonify(error='Invalid input'), 400
    text = ' '.join((subject + ' ' + description).split())
    if not text:
        return jsonify(error='Enter a subject or description.'), 400
    inputs = tokenizer(text, truncation=True, max_length=256, return_tensors='pt').to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits, dim=1)[0].cpu().tolist()
    scores = sorted([
        {'category': model.config.id2label[i], 'confidence': p}
        for i, p in enumerate(probabilities)
    ], key=lambda x: x['confidence'], reverse=True)
    return jsonify(category=scores[0]['category'], confidence=scores[0]['confidence'], scores=scores)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000)
