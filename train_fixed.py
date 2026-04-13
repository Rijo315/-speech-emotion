"""
FIXED TRAINING SCRIPT - Saves emotion names correctly
"""

import numpy as np
import librosa
import os
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("🎭 FIXED EMOTION DETECTOR - TRAINING")
print("=" * 60)

def extract_features(audio_path):
    try:
        audio, sr = librosa.load(audio_path, duration=3.0, sr=16000)
        
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        pitch_values = pitches[pitches > 0]
        pitch_mean = np.mean(pitch_values) if len(pitch_values) > 0 else 0
        
        rms = librosa.feature.rms(y=audio)
        energy = np.mean(rms)
        
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        centroid = np.mean(spectral_centroid)
        
        zcr = librosa.feature.zero_crossing_rate(audio)
        zcr_mean = np.mean(zcr)
        
        features = np.concatenate([
            mfcc_mean[:13], mfcc_std[:8],
            [pitch_mean], [energy], [centroid], [zcr_mean]
        ])
        
        if len(features) < 32:
            features = np.pad(features, (0, 32 - len(features)))
        return features[:32]
    except Exception as e:
        return None

# Collect ALL training data
X_train = []
y_train = []

# 1. Load YOUR voice recordings
print("\n🎤 Loading your voice recordings...")
emotions = ['happy', 'sad', 'angry', 'fearful', 'calm']
emotion_labels = {
    'happy': 'happy',
    'sad': 'sad',
    'angry': 'angry',
    'fearful': 'fearful',
    'calm': 'calm'
}

for emotion in emotions:
    filename = f"{emotion}.wav"
    if os.path.exists(filename):
        features = extract_features(filename)
        if features is not None:
            X_train.append(features)
            y_train.append(emotion_labels[emotion])
            print(f"   ✅ Loaded: {filename} -> {emotion}")
        else:
            print(f"   ⚠️ Could not process: {filename}")
    else:
        print(f"   ❌ Not found: {filename} (please record this)")

# 2. Load test tones
print("\n🎵 Loading test tones...")
test_files = [
    ('test_happy.wav', 'happy'),
    ('test_sad.wav', 'sad'),
    ('test_angry.wav', 'angry'),
    ('test_calm.wav', 'calm')
]

for filename, emotion in test_files:
    if os.path.exists(filename):
        features = extract_features(filename)
        if features is not None:
            X_train.append(features)
            y_train.append(emotion)
            print(f"   ✅ Loaded: {filename} -> {emotion}")

# 3. Create synthetic data
print("\n💻 Creating synthetic data...")
for emotion in emotions:
    for i in range(100):
        features = np.random.randn(32) * 0.5
        
        if emotion == 'happy':
            features[0:5] += 0.8
        elif emotion == 'sad':
            features[0:5] -= 0.7
        elif emotion == 'angry':
            features[0:5] += 1.0
        elif emotion == 'fearful':
            features[5:10] += 0.7
        elif emotion == 'calm':
            features[0:5] -= 0.3
        
        X_train.append(features)
        y_train.append(emotion)

print(f"   Created 500 synthetic samples")

# Convert to numpy arrays
X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"\n📊 Total training samples: {len(X_train)}")
print(f"📊 Feature size: {X_train.shape[1]} features")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_train)

print(f"\n🎭 Emotions trained:")
for i, emotion in enumerate(label_encoder.classes_):
    count = sum(1 for y in y_train if y == emotion)
    print(f"   {i}. {emotion} ({count} samples)")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)

# Train model
print("\n🤖 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_scaled, y_encoded)

# Calculate accuracy
accuracy = model.score(X_scaled, y_encoded)
print(f"\n📈 Training Accuracy: {accuracy:.2%}")

# Save model
os.makedirs('models/saved_models', exist_ok=True)
joblib.dump(model, 'models/saved_models/best_model.pkl')
joblib.dump(scaler, 'models/saved_models/best_scaler.pkl')
joblib.dump(label_encoder, 'models/saved_models/best_label_encoder.pkl')

print("\n✅ Model saved successfully!")
print("   Location: models/saved_models/")
print("\n🎉 TRAINING COMPLETE!")
print("=" * 60)
print("\nNow run: streamlit run app_fixed.py")