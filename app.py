import os
import gradio as gr
from groq import Groq

# Initialize Groq client (API key must be set as environment variable)
client = Groq()

def voice_to_text(audio_path):
    """
    Convert voice/audio file to text using Groq Whisper model
    """
    with open(audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            file=audio_file,
            model="whisper-large-v3"
        )
    return transcription.text


# Gradio Web Interface
app = gr.Interface(
    fn=voice_to_text,
    inputs=gr.Audio(type="filepath", label="🎙️ Record or Upload Audio"),
    outputs=gr.Textbox(label="📝 Converted Text"),
    title="🎤 Voice to Text Web Application",
    description="Record or upload audio to convert speech into text using Groq Whisper 🚀"
)

if __name__ == "__main__":
    app.launch()
