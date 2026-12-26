
from voice_assistant import generate_voice_audio

audio = generate_voice_audio("plastic", "English")

with open("voice_test.mp3", "wb") as file:
    file.write(audio)

print("Voice assistant test successful!")
