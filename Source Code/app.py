import os
import joblib
import numpy as np
import librosa
from flask import Flask, request, jsonify

app = Flask(__name__)

# Load model artifacts
MODEL_PATH = 'rf_model.joblib'
ENCODER_PATH = 'label_encoder.joblib'

try:
    model = joblib.load(MODEL_PATH)
    le = joblib.load(ENCODER_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please run 'train_model.py' first to generate the model files.")
    model = None
    le = None

# Feature extraction parameters (must match training)
n_mfcc = 40
n_fft = 1024
hop_length = 10 * 16
win_length = 25 * 16
window = 'hann'
n_chroma = 12
n_mels = 128
n_bands = 7
fmin = 100

def extract_features(file_path):
    try:
        y, sr = librosa.load(file_path, sr=16000)
        
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, 
                                            hop_length=hop_length, win_length=win_length, window=window).T, axis=0)
        mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, 
                                                     hop_length=hop_length, win_length=win_length, window='hann', n_mels=n_mels).T, axis=0)
        stft = np.abs(librosa.stft(y))
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, y=y, sr=sr).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(S=stft, y=y, sr=sr, n_fft=n_fft,
                                                             hop_length=hop_length, win_length=win_length,
                                                             n_bands=n_bands, fmin=fmin).T, axis=0)
        tonnetz = np.mean(librosa.feature.tonnetz(y=y, sr=sr).T, axis=0)
        
        return np.concatenate((mfcc, chroma, mel, contrast, tonnetz))
    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Please train the model first.'}), 500

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    try:
        # Save temp file
        temp_path = "temp_audio.wav"
        file.save(temp_path)
        
        # Process
        features = extract_features(temp_path)
        
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)

        if features is None:
            return jsonify({'error': 'Could not extract features from audio'}), 400

        # Predict
        features = features.reshape(1, -1)
        prediction_idx = model.predict(features)[0]
        prediction_label = le.inverse_transform([prediction_idx])[0]
        
        # Confidence
        probs = model.predict_proba(features)[0]
        confidence = probs[prediction_idx]

        return jsonify({
            'prediction': prediction_label,
            'confidence': float(confidence),
            'all_probabilities': {label: float(prob) for label, prob in zip(le.classes_, probs)}
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
