import os
import argparse
import librosa
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Feature extraction parameters (matching the notebook)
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
        
        # MFCC
        mfcc = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, 
                                            hop_length=hop_length, win_length=win_length, window=window).T, axis=0)
        
        # Mel Spectrogram
        mel = np.mean(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, 
                                                     hop_length=hop_length, win_length=win_length, window='hann', n_mels=n_mels).T, axis=0)
        
        # Chroma and Spectral Contrast (requires STFT)
        stft = np.abs(librosa.stft(y))
        chroma = np.mean(librosa.feature.chroma_stft(S=stft, y=y, sr=sr).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(S=stft, y=y, sr=sr, n_fft=n_fft,
                                                             hop_length=hop_length, win_length=win_length,
                                                             n_bands=n_bands, fmin=fmin).T, axis=0)
        
        # Tonnetz
        tonnetz = np.mean(librosa.feature.tonnetz(y=y, sr=sr).T, axis=0)
        
        return np.concatenate((mfcc, chroma, mel, contrast, tonnetz))
    except Exception as e:
        print(f"Error extracting features from {file_path}: {e}")
        return None

def main(dataset_path):
    features = []
    labels = []

    print(f"Scanning dataset at: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print("Error: Dataset directory not found!")
        return

    for label in os.listdir(dataset_path):
        label_dir = os.path.join(dataset_path, label)
        if not os.path.isdir(label_dir):
            continue
            
        print(f"Processing '{label}'...")
        for file_name in os.listdir(label_dir):
            if not file_name.lower().endswith(('.wav', '.mp3')):
                continue
                
            file_path = os.path.join(label_dir, file_name)
            feature = extract_features(file_path)
            
            if feature is not None:
                features.append(feature)
                labels.append(label)

    if not features:
        print("No audio files processed. Exiting.")
        return

    print(f"Processed {len(features)} audio files.")

    # Prepare data
    X = np.array(features)
    y = np.array(labels)

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.25, random_state=42)

    # Train Random Forest
    print("Training Random Forest model...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    # Evaluate
    y_pred = rf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.4f}")

    # Save artifacts
    print("Saving model and label encoder...")
    joblib.dump(rf, 'rf_model.joblib')
    joblib.dump(le, 'label_encoder.joblib')
    print("Done! Files saved: 'rf_model.joblib', 'label_encoder.joblib'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CryMLClassifier Model")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the dataset directory containing class folders")
    args = parser.parse_args()
    
    main(args.dataset_path)
