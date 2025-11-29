import numpy as np
import soundfile as sf

# 440 Hz beep
sr = 44100
duration = 0.15

t = np.linspace(0, duration, int(sr * duration), False)
sound = 0.5 * np.sin(2 * np.pi * 440 * t)

sf.write("ding.wav", sound, sr)
print("ding.wav CREATED!")
