import os
import time
from datetime import datetime

import torch
import pyttsx3
from pydub import AudioSegment
from pydub.playback import play
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.image_utils import load_image
from RealtimeSTT import AudioToTextRecorder

# ====================================================
# Settings
# ====================================================
SILENCE_TIMEOUT = 2.0
MAX_NEW_TOKENS = 300
device = "cuda" if torch.cuda.is_available() else "cpu"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ====================================================
# Helpers
# ====================================================
def extract_assistant_text(text: str) -> str:
    if "Assistant:" in text:
        return text.split("Assistant:", 1)[1].strip()
    return text.strip()


# ====================================================
# MAIN (Windows multiprocessing-safe)
# ====================================================
if __name__ == "__main__":
    print("\n=== PROGRAM STARTED ===")

    # ----------------------------
    # Load VLA
    # ----------------------------
    print("[INIT] Loading VLA processor...")
    processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-Instruct")

    print("[INIT] Loading VLA model...")
    model = AutoModelForImageTextToText.from_pretrained(
        "HuggingFaceTB/SmolVLM-Instruct",
        dtype=torch.float16,
        device_map=device
    )
    print("[INIT] VLA loaded successfully")

    img = load_image(
        "https://images.pexels.com/photos/1108099/pexels-photo-1108099.jpeg"
    )

    # ----------------------------
    # Init TTS
    # ----------------------------
    print("[INIT] Initializing TTS engine...")
    tts_engine = pyttsx3.init()
    tts_engine.setProperty("rate", 150)
    tts_engine.setProperty("volume", 0.9)
    print("[INIT] TTS ready")

    os.makedirs("audio_outputs", exist_ok=True)

    # ----------------------------
    # Init STT
    # ----------------------------
    print("[INIT] Initializing STT recorder...")
    recorder = AudioToTextRecorder(
        spinner=False,
        model="tiny.en",
        silero_sensitivity=0.4,
        webrtc_sensitivity=2,
        post_speech_silence_duration=SILENCE_TIMEOUT,
        min_length_of_recording=0.5,
        min_gap_between_recordings=0,
        enable_realtime_transcription=True,
        realtime_processing_pause=0.2,
        on_recording_stop=lambda: print("[STT] Recording stopped")
    )
    print("[INIT] STT recorder ready")

    print("\n=== SYSTEM READY — SPEAK NOW ===")

    # ====================================================
    # Main interaction loop
    # ====================================================
    while True:
        print("\n--- LISTENING ---")

        # ----------------------------
        # STT phase - simplified
        # ----------------------------
        user_text = recorder.text()
        
        if not user_text or not user_text.strip():
            print("[STT] No speech captured, restarting...")
            continue

        print("\n--- USER INPUT ---")
        print(user_text)

        # ----------------------------
        # VLA phase
        # ----------------------------
        print("[VLA] Running inference...")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            }
        ]

        prompt = processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = processor(
            text=prompt, images=[img], return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=MAX_NEW_TOKENS
            )

        output_text = processor.batch_decode(
            output_ids, skip_special_tokens=True
        )[0]

        assistant_text = extract_assistant_text(output_text)

        print("\n--- ASSISTANT OUTPUT ---")
        print(assistant_text)

        # ----------------------------
        # TTS phase
        # ----------------------------
        print("[TTS] Generating speech...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_path = os.path.join(
            BASE_DIR, "audio_outputs", f"reply_{timestamp}.wav"
        )

        tts_engine.save_to_file(assistant_text, audio_path)
        tts_engine.runAndWait()

        print("[TTS] Playing audio...")
        audio = AudioSegment.from_wav(audio_path)
        play(audio)

        print("[LOOP] Interaction finished — listening again")