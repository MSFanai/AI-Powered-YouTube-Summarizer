# transcribe_whisper.py
import whisper

def transcribe_local_whisper(audio_path, model_name="base"):
    """
    Uses openai-whisper local model to transcribe audio_path.
    Saves transcript to 'transcript.txt' and returns text.
    """
    model = whisper.load_model(model_name)
    # Use model.transcribe (handles many formats)
    result = model.transcribe(audio_path)
    text = result.get("text", "")
    with open("transcript.txt", "w", encoding="utf-8") as f:
        f.write(text)
    return text
