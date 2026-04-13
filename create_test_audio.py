import numpy as np
import soundfile as sf

def create_tone(frequency, duration=2, sample_rate=16000):
    t = np.linspace(0, duration, int(sample_rate * duration))
    tone = 0.5 * np.sin(2 * np.pi * frequency * t)
    return tone

print("=" * 50)
print("Creating Test Audio Files")
print("=" * 50)

emotions = {
    'happy': 300,
    'sad': 100,
    'angry': 400,
    'calm': 200
}

for emotion, freq in emotions.items():
    audio = create_tone(freq)
    filename = f"test_{emotion}.wav"
    sf.write(filename, audio, 16000)
    print(f"Created: {filename} (frequency: {freq} Hz)")

print("\n" + "=" * 50)
print("Test files created successfully!")
print("=" * 50)