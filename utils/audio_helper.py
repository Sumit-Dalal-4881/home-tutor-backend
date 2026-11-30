"""
Facilitates main app with audio helper functions.
"""
import os, uuid
from pydantic import BaseModel, Field
from typing import List
from pathlib import Path
from dotenv import load_dotenv, dotenv_values
from gtts import gTTS # Primary online TTS
import io
import time
from groq import Groq
import asyncio
import edge_tts
from fastapi import HTTPException

# from pprint import pprint
# import numpy as np
# import sounddevice as sd
# from scipy.io import wavfile
# import pyttsx3 # Secoundary offline TTS
# from faster_whisper import WhisperModel # Secoundary offline STT
# import speech_recognition as sr # Primary online STT

groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# Loading the .env file
load_dotenv()

# ==========================================
# Text to Audio - cloud
# ==========================================

ACCENT_VOICE_MAP = {
    "en-in": "en-IN-NeerjaNeural",
    "in": "en-IN-NeerjaNeural",
    "india": "en-IN-NeerjaNeural",
    "en-in-male": "en-IN-PrabhatNeural",
    "hi-in": "hi-IN-SwaraNeural",
    "en-gb": "en-GB-SoniaNeural",
    "uk": "en-GB-SoniaNeural",
    "en-us": "en-US-AriaNeural",
    "us": "en-US-AriaNeural",
}

async def synthesize_speech_mp3(
    text: str,
    voice: str | None = None,
    accent: str | None = None,
    rate: str | None = None,
    pitch: str | None = None,
) -> bytes:
    """
    Function to synthesis audio as per accent and voice needed - can be controlled by params.
    In React(NOT ADDED), you can optionally pass accent: navigator.language (e.g. "en-IN") in the POST /api/speak payload, and if omitted, it automatically uses TTS_VOICE from your environment variables.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text for speech cannot be empty")

    chosen_voice = _resolve_voice(voice=voice, accent=accent)
    chosen_rate = (rate or os.getenv("TTS_RATE", "-5%")).strip()
    chosen_pitch = (pitch or os.getenv("TTS_PITCH", "+0Hz")).strip()
    gtts_lang = os.getenv("GTTS_LANG", "hi" if chosen_voice.startswith("hi-") else "en").strip()
    gtts_tld = os.getenv("GTTS_TLD", "co.in").strip()

    try:
        edge_buf = io.BytesIO()
        communicate = edge_tts.Communicate(
            text=clean_text,
            voice=chosen_voice,
            rate=chosen_rate,
            pitch=chosen_pitch,
        )
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                edge_buf.write(chunk["data"])

        mp3_bytes = edge_buf.getvalue()
        if mp3_bytes:
            return mp3_bytes
        print(f"[TTS] edge-tts ({chosen_voice}) returned empty audio; falling back to gTTS...")
    except Exception as edge_err:
        print(f"[TTS] edge-tts ({chosen_voice}) failed ({edge_err}); falling back to gTTS...")

    try:
        fallback_bytes = await asyncio.to_thread(
            _synthesize_gtts_bytes,
            clean_text,
            gtts_lang,
            gtts_tld,
        )
        if not fallback_bytes:
            raise RuntimeError("gTTS returned empty audio")
        return fallback_bytes
    except Exception as gtts_err:
        raise HTTPException(
            status_code=502,
            detail=f"TTS failed on both edge-tts and gTTS: {gtts_err}",
        )

def _resolve_voice(voice: str | None = None, accent: str | None = None) -> str:
    if voice and voice.strip():
        return voice.strip()
    if accent and accent.strip():
        mapped = ACCENT_VOICE_MAP.get(accent.strip().lower())
        if mapped:
            return mapped
    return os.getenv("TTS_VOICE", "en-IN-NeerjaNeural").strip()


def _synthesize_gtts_bytes(text: str, lang: str, tld: str) -> bytes:
    buf = io.BytesIO()
    gTTS(text=text, lang=lang, tld=tld).write_to_fp(buf)
    return buf.getvalue()


# ==========================================
# AUDIO TRANSCRIPTION (Groq Whisper)
# ==========================================
def transcribe_audio_bytes(audio_bytes: bytes, filename: str = "question.webm") -> str:
    """Transcribes browser .webm audio blob using Groq's Whisper-large-v3-turbo. - for online deployment - light weight"""
    audio_file = io.BytesIO(audio_bytes)
    audio_file.name = filename

    transcription = groq_client.audio.transcriptions.create(
        file=(filename, audio_file.read()),
        model="whisper-large-v3-turbo",
        response_format="json",
        language="en",
    )
    return transcription.text.strip(), "Cloud"

def speak_text(text):
    """
    Speaks back using a natural human voice when online, falling back to system voice offline.
    """
    print(f"Bot says: '{text}'")
    temp_speech_file = os.getenv('TEMP_SPEECH_FILE')
    
    try:
        # Try generating a natural human voice via Google TTS
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(temp_speech_file)
        
        # Initialize pygame audio mixer silently in the background
        pygame.mixer.init()
        pygame.mixer.music.load(temp_speech_file)
        pygame.mixer.music.play()
        
        # Keep Python waiting only until the audio finishes playing
        while pygame.mixer.music.get_busy():
            time.sleep(0.1)
        # Unload and clean up the audio file from the laptop hard drive
        pygame.mixer.quit()

        # if os.path.exists(temp_speech_file):
        #     os.remove(temp_speech_file)
            
    except Exception as e:
        print(f"Got Exception {e}, hence offline text to audio")
        # Offline Fallback: If no internet, use the local robotic system voice so it still works
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)
        engine.say(text)
        engine.runAndWait()

def text_2_audio(text, temp_speech_file):
    """
    Creating audio 4 txt using a natural human voice when online, falling back to system voice offline.
    """
    print(f"Creating Audio for text : '{text}'")
    
    try:
        # Try generating a natural human voice via Google TTS
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(temp_speech_file)

    except Exception as e:
        print(f"Got Exception {e}, hence offline text to audio")
        # Offline Fallback: If no internet, use the local robotic system voice so it still works
        engine = pyttsx3.init()
        engine.setProperty('rate', 160)
        engine.save_to_file(text, temp_speech_file)
        engine.runAndWait()
        engine.stop()

def record_helper():
    """Method to help with recording of audio and calling undelying methods"""
    duration = int(os.getenv('SPEAK_DURATION'))  # seconds to record
    print(f"\n[ Recording for {duration} seconds... Speak into your mic now! ]")
    
    # Captures raw audio from the default system microphone
    audio_raw = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='int16')
    sd.wait()  # Wait until the 5 seconds are completely finished
    
    print(f"[ Saving audio data locally to '{temp_wav_file}'... ]")
    wavfile.write(temp_wav_file, SAMPLE_RATE, audio_raw)

    # 3. Use Whisper to read and decode the physical file offline
    print("[ Processing the file using Hybrid approach ... ]")
    transcribed_text, mode_used = decode_audio_to_text_hybrid(temp_wav_file)

    return transcribed_text, mode_used


def decode_audio_to_text_hybrid(filename):
    """
    Tries Cloud transcription first. Falls back to offline Whisper if it fails.
    Function more favourable to local laptop based trail
    """
    print("[ Loading offline Whisper AI model onto your laptop... ]")
    # "tiny" is the smallest, fastest model—ideal for real-time response on a laptop CPU.
    # We explicitly tell it to run on the CPU.
    offline_model = WhisperModel(os.getenv('WHISPER_OFFLINE_MODEL'), device="cpu", compute_type="int8")
    print("[ Model loaded successfully! ]\n")

    # print("Debug point 1.1 -- Audio filename = ", filename)
    recognizer = sr.Recognizer()
    
    # --- STRATEGY 1: TRY CLOUD FIRST ---
    try:
        with sr.AudioFile(filename) as source:
            audio_data = recognizer.record(source)
        
        print("[ Internet detected: Transcribing via Cloud for high precision... ]")
        # Lightweight network ping to get highly accurate cloud text
        #cloud_text = recognizer.recognize_whisper_api(audio_data)
        cloud_text = recognizer.recognize_google(audio_data)
        
        if cloud_text.strip():
            return cloud_text, "Cloud"
        else:
            return "[could not understand the audio clearly, please come again]", "Cloud"
            
    except (sr.RequestError, Exception):
        # RequestError happens when internet is disconnected or times out
        print("[ Connection issue or no internet. Switching to local offline mode... ]")
        
    # --- STRATEGY 2: FALLBACK TO OFFLINE WHISPER ---
    print("[ Processing audio locally on your laptop CPU using Whisper... ]")
    segments, info = offline_model.transcribe(filename, beam_size=5)
    text_pieces = [segment.text for segment in segments]
    offline_text = " ".join(text_pieces).strip()
    
    if offline_text:
            return offline_text, "Offline"
    else:
        return "[could not understand the audio clearly, please come again]", "Offline"

def test_audio_io():
    """Function to receive Audio from receiver on laptop"""

    # We store the recorded audio arrays in this list
    recorded_clips = []
    recorded_text = []
    
    print("--- Actual Microphone Voice Recorder ---")
    print("Instructions:")
    print("1. Type 'record' to record a new 5-second audio clip.")
    print("2. Type 'listen' to play back all clips sequentially.")
    print("3. Type 'exit' to quit.")
    print("-" * 40)

    while True:
        user_input = input("\nEnter command (record / listen / exit): ").strip().lower()

        if user_input == "exit":
            print("Goodbye!")
            break

        elif user_input == "record":
            transcribed_text, mode_used = record_helper()
            if transcribed_text.startswith("["):
                speak_text("Sorry, I didn't catch that. Could you please try recording again?")
                continue
            
            recorded_text.append(transcribed_text)
            print("Recording saved successfully! -- \n recording as of now")
            print(recorded_text)

        elif user_input == "listen":
            if not recorded_text:
                print("No voice messages recorded yet!")
            else:
                print(f"\nPlaying back {len(recorded_text)} recorded clip(s)...")
                for idx, audio_text in enumerate(recorded_text, 1):
                    print(f" Playing clip {idx}...")
                    
                    # Plays the audio data back out through your laptop speakers
                    speak_text(audio_text)
                    #sd.play(audio_data, SAMPLE_RATE)
                    #sd.wait()  # Wait until this clip finishes playing before moving to the next
                    time.sleep(0.5) # Short pause between clips
                print("Playback finished!")
        
        else:
            print("Unknown command. Please use 'record', 'listen', or 'exit'.")
