import streamlit as st
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import joblib
import os
import tempfile
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Emotion Detector", page_icon="🎯")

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

st.title("Speech Emotion Recognition")
st.markdown("---")

model = None
scaler = None
label_encoder = None

try:
    model = joblib.load('models/saved_models/best_model.pkl')
    scaler = joblib.load('models/saved_models/best_scaler.pkl')
    label_encoder = joblib.load('models/saved_models/best_label_encoder.pkl')
    st.success("Model loaded successfully!")
except:
    st.warning("Model not trained yet. Run: python train_fixed.py")
    st.stop()

audio_file = st.file_uploader("Choose an audio file", type=['wav', 'mp3', 'm4a'])

if audio_file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
        tmp_file.write(audio_file.getvalue())
        temp_path = tmp_file.name
    
    st.audio(audio_file, format='audio/wav')
    
    if st.button("Analyze Emotion", type="primary"):
        with st.spinner("Analyzing..."):
            features = extract_features(temp_path)
            
            if features is not None:
                features = features.reshape(1, -1)
                features_scaled = scaler.transform(features)
                
                prediction = model.predict(features_scaled)[0]
                probabilities = model.predict_proba(features_scaled)[0]
                
                emotion = label_encoder.inverse_transform([prediction])[0]
                confidence = probabilities[prediction]
                
                st.success("Analysis Complete!")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### Detected Emotion")
                    icons = {
                        'happy': '😊', 'sad': '😢', 'angry': '😠',
                        'fearful': '😨', 'calm': '😌', 'neutral': '😐'
                    }
                    icon = icons.get(str(emotion).lower(), '🎭')
                    st.markdown(f"## {icon} {str(emotion).upper()}")
                
                with col2:
                    st.markdown("### Confidence")
                    st.progress(confidence)
                    st.markdown(f"## {confidence:.1%}")
                
                if confidence > 0.7:
                    st.balloons()
                elif confidence > 0.5:
                    st.info("Good detection!")
                else:
                    st.warning("Low confidence. Try speaking more clearly.")
                
                st.markdown("---")
                st.markdown("### All Emotion Probabilities")
                
                prob_df = pd.DataFrame({
                    'Emotion': label_encoder.classes_,
                    'Probability': probabilities
                })
                prob_df = prob_df.sort_values('Probability', ascending=True)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                bars = ax.barh(prob_df['Emotion'], prob_df['Probability'], color='lightblue')
                ax.set_xlabel('Probability')
                ax.set_title('Emotion Distribution')
                ax.set_xlim(0, 1)
                
                for i, (bar, prob) in enumerate(zip(bars, prob_df['Probability'])):
                    ax.text(prob + 0.02, bar.get_y() + bar.get_height()/2, 
                           f'{prob:.1%}', va='center')
                
                st.pyplot(fig)
            else:
                st.error("Could not process audio file.")
    
    os.unlink(temp_path)

with st.expander("Tips"):
    st.markdown("""
    1. Speak clearly and naturally
    2. Record in a quiet room
    3. Speak for 2-3 seconds
    """)