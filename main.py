import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
import requests
from google import genai
from faster_whisper import WhisperModel

# Environment secrets
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY")
COMPOSIO_API_KEY = os.environ.get("COMPOSIO_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
HF_API_KEY_ID = os.environ.get("HF_API_KEY_ID")
HF_API_KEY_SECRET = os.environ.get("HF_API_KEY_SECRET")
HF_ENDPOINT_PATH = os.environ.get("HF_ENDPOINT_PATH", "higgsfield-ai/happy-wan/text-to-video")

STATE_FILE = "state.json"
NICHE = "Electrical engineering, semiconductors, ESP32, embedded systems, and everyday tech breakdowns"

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"used_topics": [], "history": [], "winning_patterns": []}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def parse_json_response(raw_text):
    text = (raw_text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def generate_content_plan(state):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing.")

    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""
You are the creative director for two short-form tech channels:
- YouTube Shorts: Logic and Loom
- Instagram Reels: @pinsandpulse

Niche: {NICHE}
Already covered topics (DO NOT repeat): {json.dumps(state.get("used_topics", []))}
Recent history & stats: {json.dumps(state.get("history", [])[-10:])}
Winning patterns to apply and upgrade: {json.dumps(state.get("winning_patterns", []))}

Create ONE upgraded, high-retention 30-to-40-second vertical video plan.
Return ONLY valid JSON with these exact keys:
{{
  "title": "Catchy title under 60 chars",
  "hook": "Exact opening sentence (max 12 words)",
  "script": "Full spoken voiceover script (85-110 words, crisp, no stage directions)",
  "visual_prompts": [
    "Detailed cinematic 9:16 vertical 3D macro visual prompt for scene 1",
    "Detailed cinematic 9:16 vertical 3D macro visual prompt for scene 2",
    "Detailed cinematic 9:16 vertical 3D macro visual prompt for scene 3"
  ],
  "tags": ["Tech", "Engineering", "Shorts"],
  "youtube_description": "Engaging description with hashtags",
  "instagram_caption": "Engaging caption with call-to-action and hashtags",
  "upgrade_note": "One sentence explaining how this video improves on previous ones"
}}
"""
    last_error = None
    for model_name in GEMINI_MODELS:
        try:
            print(f"Trying Gemini model: {model_name}")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            return parse_json_response(response.text)
        except Exception as e:
            print(f"Gemini model {model_name} failed: {e}")
            last_error = e

    raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")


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
            print(f"ElevenLabs failed ({e}). Falling back to free edge-tts...")

    subprocess.run(
        [
            "edge-tts",
            "--voice", "en-US-AndrewNeural",
            "--text", text,
            "--write-media", output_path,
        ],
        check=True,
    )
    print(f"Generated voiceover via edge-tts: {output_path}")
    return output_path
def generate_higgsfield_clip(prompt, output_path, timeout_s=300):
    if not HF_API_KEY_ID or not HF_API_KEY_SECRET:
        raise RuntimeError("HF_API_KEY_ID or HF_API_KEY_SECRET is missing.")

    headers = {
        "Authorization": f"Key {HF_API_KEY_ID}:{HF_API_KEY_SECRET}",
        "Content-Type": "application/json",
    }
    submit_url = f"https://api.higgsfield.ai/{HF_ENDPOINT_PATH.lstrip('/')}"
    payload = {
        "prompt": prompt,
        "aspect_ratio": "9:16",
    }
    res = requests.post(submit_url, json=payload, headers=headers, timeout=60)
    res.raise_for_status()
    job = res.json()

    status_url = job.get("status_url")
    request_id = job.get("request_id")
    if not status_url and request_id:
        status_url = f"https://api.higgsfield.ai/requests/{request_id}/status"

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        time.sleep(6)
        st = requests.get(status_url, headers=headers, timeout=30)
        st.raise_for_status()
        data = st.json()
        status = (data.get("status") or "").lower()

        if status in {"completed", "succeeded", "done"}:
            video_url = (
                data.get("video_url")
                or (data.get("output") or {}).get("video_url")
                or ((data.get("outputs") or [{}])[0]).get("url")
            )
            if not video_url:
                raise RuntimeError(f"Higgsfield completed without video URL: {data}")
            clip = requests.get(video_url, timeout=120)
            clip.raise_for_status()
            with open(output_path, "wb") as f:
                f.write(clip.content)
            print(f"Downloaded clip: {output_path}")
            return output_path

        if status in {"failed", "error", "cancelled"}:
            raise RuntimeError(f"Higgsfield job failed: {data}")

    raise TimeoutError(f"Higgsfield timed out for {output_path}")


def format_srt_time(seconds):
    ms = int((seconds % 1) * 1000)
    s = int(seconds) % 60
    m = (int(seconds) // 60) % 60
    h = int(seconds) // 3600
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def generate_srt_captions(audio_path, srt_path="captions.srt"):
    model = WhisperModel("tiny", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio_path, word_timestamps=True)

    lines = []
    idx = 1
    for seg in segments:
        words = seg.words or []
        chunk = []
        for w in words:
            chunk.append(w)
            if len(chunk) == 3:
                start = format_srt_time(chunk[0].start)
                end = format_srt_time(chunk[-1].end)
                text = " ".join(x.word.strip() for x in chunk).upper()
                lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
                idx += 1
                chunk = []
        if chunk:
            start = format_srt_time(chunk[0].start)
            end = format_srt_time(chunk[-1].end)
            text = " ".join(x.word.strip() for x in chunk).upper()
            lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
            idx += 1

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Generated captions: {srt_path}")
    return srt_path


def assemble_video(clip_paths, audio_path, srt_path, output_path="final.mp4"):
    with open("clips.txt", "w", encoding="utf-8") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")

    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "clips.txt", "-c", "copy", "merged.mp4"],
        check=True,
    )

    vf_filter = (
        "scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,"
        f"subtitles={srt_path}:force_style='Alignment=2,MarginV=260,Fontsize=18,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=3'"
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-stream_loop", "-1",
            "-i", "merged.mp4",
            "-i", audio_path,
            "-vf", vf_filter,
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            output_path,
        ],
        check=True,
    )
    print(f"Assembled final video: {output_path}")
    return output_path


def publish_to_socials(plan, video_path):
    if not COMPOSIO_API_KEY:
        print("COMPOSIO_API_KEY missing. Skipping publish.")
        return

    composio_url = "https://backend.composio.dev/api/v1/actions/execute"
    headers = {
        "x-api-key": COMPOSIO_API_KEY,
        "Content-Type": "application/json",
    }

    yt_payload = {
        "appName": "youtube",
        "actionName": "YOUTUBE_UPLOAD_VIDEO",
        "input": {
            "title": plan["title"],
            "description": plan["youtube_description"],
            "tags": plan.get("tags", []),
            "privacyStatus": "public",
            "file_path": os.path.abspath(video_path),
        },
    }

    ig_payload = {
        "appName": "instagram",
        "actionName": "INSTAGRAM_CREATE_POST",
        "input": {
            "caption": plan["instagram_caption"],
            "media_type": "REELS",
        },
    }

    for payload in [yt_payload, ig_payload]:
        try:
            res = requests.post(composio_url, json=payload, headers=headers, timeout=60)
            print(f"Composio [{payload['appName']}] {res.status_code}: {res.text}")
        except Exception as e:
            print(f"Composio error [{payload['appName']}]: {e}")


def main():
    state = load_state()
    plan = generate_content_plan(state)
    print(f"Selected new topic: {plan['title']}")
    print(f"Upgrade note: {plan.get('upgrade_note', '')}")

    audio_path = generate_voiceover(plan["script"], "audio.mp3")
    srt_path = generate_srt_captions(audio_path, "captions.srt")

    clip_paths = []
    for i, v_prompt in enumerate(plan["visual_prompts"][:3], start=1):
        clip_paths.append(generate_higgsfield_clip(v_prompt, f"clip_{i}.mp4"))

    final_video = assemble_video(clip_paths, audio_path, srt_path, "final.mp4")
    publish_to_socials(plan, final_video)

    state.setdefault("used_topics", []).append(plan["title"])
    state.setdefault("history", []).append({
        "date": datetime.now(timezone.utc).isoformat(),
        "title": plan["title"],
        "hook": plan["hook"],
        "upgrade_note": plan.get("upgrade_note", ""),
    })
    save_state(state)
    print("Pipeline complete and state.json updated.")


if __name__ == "__main__":
    main()
