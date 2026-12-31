import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
import requests
from faster_whisper import WhisperModel

try:
    from google import genai
except Exception:
    genai = None

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
COMPOSIO_API_KEY = os.environ.get("COMPOSIO_API_KEY", "").strip()

STATE_FILE = "state.json"
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
]


def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("runs", 0)
                    data.setdefault("published", 0)
                    data.setdefault("used_topics", [])
                    data.setdefault("history", [])
                    return data
        except Exception:
            pass
    return {"runs": 0, "published": 0, "used_topics": [], "history": []}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def extract_json_object(raw_text):
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence_match:
        text = fence_match.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    return json.loads(text)


def generate_script_package(used_topics):
    fallback = {
        "topic": "Why Your ESP32 Is a Tiny Supercomputer",
        "upgrade_note": "Fallback package used because Gemini API was unavailable.",
        "narration": (
            "Your ESP32 does more than blink LEDs. "
            "With dual cores, Wi-Fi, Bluetooth, and low-power sleep modes, "
            "it can sense, decide, and stream data from a coin cell. "
            "Build smart, keep it local, and ship real hardware."
        ),
        "visual_prompts": [
            "Macro dark engineering desk with microcontroller circuit board and subtle cyan rim light",
            "Minimalist schematic blueprint lines glowing faintly on matte obsidian background",
            "Close-up of clean jumper wires and sensor module on a workbench",
            "Sleek hardware prototype enclosure under soft studio lighting",
        ],
        "youtube_title": "Why Your ESP32 Is a Tiny Supercomputer #shorts",
        "instagram_caption": "Dual cores, wireless telemetry, and ultra-low power in your palm. #esp32 #embeddedsystems #electronics",
    }

    if not GEMINI_API_KEY or genai is None:
        print("Gemini SDK/key missing; using fallback script package.")
        return fallback

    client = genai.Client(api_key=GEMINI_API_KEY)
    avoid_list = ", ".join(used_topics[-25:]) if used_topics else "none"
    prompt = f"""
You are a short-form scriptwriter for two channels:
- YouTube Shorts (@LogicandLoom): engineering, embedded systems, IoT, hardware breakthroughs
- Instagram Reels (@pinsandpulse): ESP32, sensors, circuits, practical builds

Avoid these previously used topics: {avoid_list}

Return ONLY valid JSON with these exact keys:
{{
  "topic": "short punchy title",
  "upgrade_note": "one sentence on retention hook",
  "narration": "45-65 word spoken narration for a ~20s vertical short",
  "visual_prompts": ["scene 1", "scene 2", "scene 3", "scene 4"],
  "youtube_title": "title under 90 chars with #shorts",
  "instagram_caption": "concise caption with 3-5 hashtags"
}}
"""

    for model_name in GEMINI_MODELS:
        try:
            print(f"Trying Gemini model: {model_name}")
            resp = client.models.generate_content(model=model_name, contents=prompt)
            raw = getattr(resp, "text", "") or ""
            pkg = extract_json_object(raw)
            if isinstance(pkg.get("narration"), str) and pkg["narration"].strip():
                pkg.setdefault("topic", fallback["topic"])
                pkg.setdefault("upgrade_note", "")
                prompts = pkg.get("visual_prompts")
                if not isinstance(prompts, list) or len(prompts) < 2:
                    pkg["visual_prompts"] = fallback["visual_prompts"]
                pkg.setdefault("youtube_title", f"{pkg['topic']} #shorts")
                pkg.setdefault("instagram_caption", pkg["topic"])
                return pkg
        except Exception as e:
            print(f"Gemini model {model_name} failed: {e}")
            time.sleep(1)

    return fallback


def generate_voiceover(text, output_path="audio.mp3"):
    if ELEVENLABS_API_KEY:
        try:
            url = "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM"
            headers = {
                "xi-api-key": ELEVENLABS_API_KEY,
                "Content-Type": "application/json",
            }
            payload = {
                "text": text,
                "model_id": "eleven_turbo_v2_5",
                "voice_settings": {"stability": 0.45, "similarity_boost": 0.78},
            }
            res = requests.post(url, json=payload, headers=headers, timeout=60)
            res.raise_for_status()
            with open(output_path, "wb") as f:
                f.write(res.content)
            print(f"Generated voiceover via ElevenLabs: {output_path}")
            return output_path
        except Exception as e:
            print(f"ElevenLabs failed ({e}). Falling back to edge-tts...")

    voices = [
        "en-US-ChristopherNeural",
        "en-US-AriaNeural",
        "en-GB-RyanNeural",
        "en-US-AndrewNeural",
    ]
    clean_text = " ".join(text.split())

    for voice in voices:
        for attempt in range(2):
            try:
                subprocess.run(
                    [
                        "edge-tts",
                        "--voice", voice,
                        "--text", clean_text,
                        "--write-media", output_path,
                    ],
                    check=True,
                    timeout=60,
                )
                if os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                    print(f"Generated voiceover via edge-tts ({voice}): {output_path}")
                    return output_path
            except Exception as e:
                print(f"edge-tts failed for {voice} (attempt {attempt + 1}): {e}")
                time.sleep(2 * (attempt + 1))

    try:
        from gtts import gTTS
        gTTS(text=clean_text, lang="en").save(output_path)
        print(f"Generated voiceover via gTTS fallback: {output_path}")
        return output_path
    except Exception as e:
        print(f"gTTS fallback failed ({e}). Generating silent audio fallback...")

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", "anullsrc=r=44100:cl=mono",
            "-t", "20",
            "-q:a", "9",
            output_path,
        ],
        check=True,
    )
    print(f"Generated silent fallback audio: {output_path}")
    return output_path


def get_media_duration(path):
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        path,
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return max(float(out), 1.0)


def generate_free_clip(prompt, output_path="clip_0.mp4", duration=5.0, fps=30, zoom_in=True):
    total_frames = max(int(round(duration * fps)), 2)
    denom = max(total_frames - 1, 1)
    if zoom_in:
        z_expr = f"1+0.15*(1-cos(PI*on/{denom}))/2"
    else:
        z_expr = f"1.15-0.15*(1-cos(PI*on/{denom}))/2"

    vf = (
        f"scale=4320:-2,"
        f"zoompan=z='{z_expr}':"
        f"x='iw/2-(iw/zoom/2)':"
        f"y='ih/2-(ih/zoom/2)':"
        f"d={total_frames}:s=1080x1920:fps={fps},"
        f"format=yuv420p"
    )

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"color=c=#0d1117:s=1080x1920:d={duration}",
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "20",
        "-t", str(duration),
        output_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated free clip: {output_path} ({prompt[:40]})")
    return output_path


def format_srt_time(seconds):
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    m = (total_s // 60) % 60
    h = total_s // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def generate_srt_captions(audio_path, srt_path="captions.srt"):
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_path, word_timestamps=True)

    blocks = []
