import numpy as np
import wave
import struct

# Parameters for beep
duration = 1  # seconds
freq = 440  # Hz (A4 note)
sample_rate = 44100
amplitude = 16000

t = np.linspace(0, duration, int(sample_rate * duration))
waveform = amplitude * np.sin(2 * np.pi * freq * t)

with wave.open('alarm.wav', 'w') as wav_file:
    wav_file.setparams((1, 2, sample_rate, 0, 'NONE', 'not compressed'))
    for sample in waveform:
        wav_file.writeframes(struct.pack('h', int(sample)))
