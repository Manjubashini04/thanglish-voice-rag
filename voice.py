
import os
import asyncio
import tempfile
import edge_tts

from faster_whisper import WhisperModel

# Load speech recognition model
whisper_model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

VOICES = {
    "Indian Female - Pallavi": "ta-IN-PallaviNeural",
    "Indian Male - Valluvar": "ta-IN-ValluvarNeural",
    "Malaysian Female - Kani": "ta-MY-KaniNeural",
    "Malaysian Male - Surya": "ta-MY-SuryaNeural",
    "Sri Lankan Female - Saranya": "ta-LK-SaranyaNeural",
    "Sri Lankan Male - Kumar": "ta-LK-KumarNeural"
}


def speech_to_text(audio_file):
    segments, info = whisper_model.transcribe(
        audio_file,
        beam_size=5
    )

    text = " ".join(
        segment.text for segment in segments
    )

    return text


async def generate_audio(text, voice):
    communicate = edge_tts.Communicate(
        text,
        voice
    )

    output_file = tempfile.NamedTemporaryFile(
        suffix=".mp3",
        delete=False
    )

    output_file.close()

    await communicate.save(output_file.name)

    return output_file.name


def text_to_speech(text, voice):
    return asyncio.run(
        generate_audio(text, voice)
    )
