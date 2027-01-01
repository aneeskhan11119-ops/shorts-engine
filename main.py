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

try:
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload
except Exception:
    Credentials = None
    Request = None
    build = None
    MediaFileUpload = None

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
COMPOSIO_API_KEY = os.environ.get("COMPOSIO_API_KEY", "").strip()
YT_CLIENT_ID = os.environ.get("YT_CLIENT_ID", "").strip()
YT_CLIENT_SECRET = os.environ.get("YT_CLIENT_SECRET", "").strip()
YT_REFRESH_TOKEN = os.environ.get("YT_REFRESH_TOKEN", "").strip()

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

    vf = f"scale=4320:-2,zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={total_frames}:s=1080x1920:fps={fps},format=yuv420p"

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


def write_fallback_srt(narration, audio_path, srt_path):
    words = [w for w in narration.split() if w.strip()]
    if not words:
        words = ["HARDWARE", "BUILD", "IN", "PROGRESS"]
    duration = get_media_duration(audio_path)
    chunks = [" ".join(words[i : i + 3]).upper() for i in range(0, len(words), 3)]
    step = duration / max(len(chunks), 1)
    blocks = []
    for idx, chunk in enumerate(chunks):
        start = format_srt_time(idx * step)
        end = format_srt_time(max((idx + 1) * step, idx * step + 0.35))
        blocks.append(f"{idx + 1}\n{start} --> {end}\n{chunk}")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n")
    print(f"Generated fallback captions: {srt_path}")
    return srt_path


def generate_srt_captions(audio_path, narration="", srt_path="captions.srt"):
    wav_path = "audio_16k.wav"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", audio_path,
                "-ac", "1",
                "-ar", "16000",
                wav_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        source_audio = wav_path if os.path.exists(wav_path) else audio_path

        model = WhisperModel("tiny", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(source_audio, word_timestamps=True)

        blocks = []
        idx = 1
        for seg in segments:
            words = seg.words or []
            chunk = []
            for w in words:
                chunk.append(w)
                if len(chunk) == 3:
                    start = format_srt_time(chunk[0].start)
                    end = format_srt_time(max(chunk[-1].end, chunk[0].start + 0.25))
                    text = " ".join(x.word.strip() for x in chunk).upper()
                    blocks.append(f"{idx}\n{start} --> {end}\n{text}")
                    idx += 1
                    chunk = []
            if chunk:
                start = format_srt_time(chunk[0].start)
                end = format_srt_time(max(chunk[-1].end, chunk[0].start + 0.25))
                text = " ".join(x.word.strip() for x in chunk).upper()
                blocks.append(f"{idx}\n{start} --> {end}\n{text}")
                idx += 1

        if blocks:
            with open(srt_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(blocks) + "\n")
            print(f"Generated captions: {srt_path}")
            return srt_path
    except Exception as e:
        print(f"Whisper captioning failed ({e}); using timed fallback captions.")

    return write_fallback_srt(narration, audio_path, srt_path)


def assemble_final_video(clip_paths, audio_path, srt_path, output_path="final.mp4"):
    concat_list = "clips.txt"
    merged_video = "merged_video.mp4"
    with open(concat_list, "w", encoding="utf-8") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", concat_list,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p",
            merged_video,
        ],
        check=True,
    )

    subtitle_filter = (
        f"subtitles={srt_path}:force_style="
        "'FontName=Arial,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=3,Outline=2,Alignment=2,MarginV=180'"
    )

    cmd = [
        "ffmpeg", "-y",
        "-i", merged_video,
        "-i", audio_path,
        "-vf", subtitle_filter,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
        "-movflags", "+faststart",
        "-shortest",
        output_path,
    ]
    try:
        subprocess.run(cmd, check=True)
    except Exception as e:
        print(f"Subtitle burn-in failed ({e}); muxing audio without burned subtitles.")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", merged_video,
                "-i", audio_path,
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
                "-movflags", "+faststart",
                "-shortest",
                output_path,
            ],
            check=True,
        )

    print(f"Assembled final video: {output_path}")
    return output_path


def upload_to_public_url(file_path):
    # Primary: push final.mp4 to GitHub and serve via immutable commit SHA (avoids CDN 404 caching)
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    ref = os.environ.get("GITHUB_REF_NAME", "main").strip() or "main"
    if repo and os.environ.get("GITHUB_ACTIONS", "").lower() == "true":
        try:
            subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=True)
            subprocess.run(["git", "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com"], check=True)
            subprocess.run(["git", "add", "-f", file_path], check=True)
            diff_res = subprocess.run(["git", "diff", "--cached", "--quiet"])
            if diff_res.returncode != 0:
                subprocess.run(["git", "commit", "-m", "chore: update final.mp4 for publishing [skip ci]"], check=True)
                subprocess.run(["git", "push", "origin", ref], check=True)

            commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
            url = f"https://raw.githubusercontent.com/{repo}/{commit_sha}/{os.path.basename(file_path)}"
            print(f"Checking public video URL (GitHub raw SHA): {url}")

            for attempt in range(12):
                try:
                    head = requests.head(url, timeout=15, allow_redirects=True)
                    if head.status_code == 200:
                        print(f"Public video URL is live (200 OK) on attempt {attempt + 1}: {url}")
                        return url
                    print(f"URL returned {head.status_code} (attempt {attempt + 1}/12); waiting 5s...")
                except Exception as e:
                    print(f"HEAD check error (attempt {attempt + 1}/12): {e}")
                time.sleep(5)

            return url
        except Exception as e:
            print(f"GitHub raw upload failed ({e}); falling back to tmpfiles.org...")

    # Fallback: tmpfiles.org
    try:
        with open(file_path, "rb") as f:
            res = requests.post(
                "https://tmpfiles.org/api/v1/upload",
                files={"file": (os.path.basename(file_path), f, "video/mp4")},
                timeout=120,
            )
        if res.ok:
            raw_url = res.json().get("data", {}).get("url", "")
            if raw_url:
                direct_url = raw_url.replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)
                print(f"Uploaded public video URL (tmpfiles): {direct_url}")
                return direct_url
        print(f"tmpfiles upload failed: {res.status_code} {res.text[:200]}")
    except Exception as e:
        print(f"tmpfiles upload error: {e}")

    return None


def upload_to_youtube_direct(pkg, video_path="final.mp4"):
    if not all([YT_CLIENT_ID, YT_CLIENT_SECRET, YT_REFRESH_TOKEN]):
        print("Missing YT_CLIENT_ID/YT_CLIENT_SECRET/YT_REFRESH_TOKEN; skipping YouTube upload.")
        return {"status": "skipped_missing_secrets"}

    if Credentials is None or build is None or MediaFileUpload is None:
        print("google-api-python-client / google-auth not installed; skipping YouTube upload.")
        return {"status": "skipped_missing_packages"}

    try:
        creds = Credentials(
            token=None,
            refresh_token=YT_REFRESH_TOKEN,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=YT_CLIENT_ID,
            client_secret=YT_CLIENT_SECRET,
            scopes=["https://www.googleapis.com/auth/youtube.upload"],
        )
        creds.refresh(Request())

        youtube = build("youtube", "v3", credentials=creds)

        title = pkg["youtube_title"][:95]
        description = f"{pkg['topic']}\n\n{pkg['instagram_caption']}"
        if "#shorts" not in title.lower() and "#shorts" not in description.lower():
            description = f"{description}\n\n#Shorts"

        body = {
            "snippet": {
                "title": title,
                "description": description[:5000],
                "tags": ["shorts", "esp32", "electronics", "embedded", "iot"],
                "categoryId": "28",
            },
            "status": {
                "privacyStatus": "public",
                "selfDeclaredMadeForKids": False,
            },
        }

        media = MediaFileUpload(video_path, mimetype="video/mp4", chunksize=-1, resumable=True)
        request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

        response = None
        while response is None:
            _, response = request.next_chunk()

        video_id = response.get("id")
        print(f"YouTube upload SUCCESS! Video ID: {video_id} -> https://youtube.com/shorts/{video_id}")
        return {"status": "ok", "video_id": video_id}
    except Exception as e:
        print(f"YouTube direct upload failed: {e}")
        return {"status": "error", "detail": str(e)}


def publish_all(pkg, video_path="final.mp4"):
    enabled = os.environ.get("PUBLISH_ENABLED", "true").strip().lower() in ("1", "true", "yes")
    if not enabled:
        print("PUBLISH_ENABLED is false; skipping social publish.")
        return {"status": "skipped_disabled", "youtube": "skipped", "instagram": "skipped"}

    # 1. Upload directly to YouTube Shorts via YouTube Data API v3
    yt_result = upload_to_youtube_direct(pkg, video_path)

    # 2. Publish to Instagram Reels via Composio (using immutable GitHub raw SHA URL)
    if not COMPOSIO_API_KEY:
        print("COMPOSIO_API_KEY not set; skipping Instagram publish step.")
        return {
            "status": "completed",
            "public_video_url": None,
            "youtube": yt_result,
            "instagram": {"status": "skipped_no_key"},
        }

    local_video_path = os.path.abspath(video_path)
    public_video_url = upload_to_public_url(video_path)
    ig_video_ref = public_video_url or local_video_path

    headers = {
        "x-api-key": COMPOSIO_API_KEY,
        "Content-Type": "application/json",
    }

    accounts = []
    try:
        acc_res = requests.get(
            "https://backend.composio.dev/api/v3/connected_accounts",
            headers=headers,
            params={"statuses": "ACTIVE"},
            timeout=30,
        )
        print(f"Composio v3 connected_accounts status: {acc_res.status_code}")
        if acc_res.ok:
            data = acc_res.json()
            accounts = data.get("items") or data.get("connected_accounts") or []
            print(f"Found {len(accounts)} active Composio account(s).")
        else:
            print(f"Composio v3 connected_accounts body: {acc_res.text[:400]}")
    except Exception as e:
        print(f"Composio v3 connected_accounts check failed: {e}")

    def find_account(app_hint):
        for acc in accounts:
            toolkit = acc.get("toolkit") or {}
            slug = str(
                toolkit.get("slug")
                or acc.get("appName")
                or acc.get("toolkitSlug")
                or ""
            ).lower()
            status = str(acc.get("status") or "").upper()
            if app_hint in slug and status in ("ACTIVE", "CONNECTED", ""):
                return (
                    acc.get("id") or acc.get("connectedAccountId"),
                    acc.get("user_id") or acc.get("userId") or acc.get("entityId") or "default",
                )
        return None, None

    ig_account_id, ig_user_id = find_account("instagram")

    def run_tool(tool_slug, connected_account_id, user_id, arguments):
        if not connected_account_id:
            print(f"No active Composio account found for {tool_slug}; skipping.")
            return {"status": "skipped_no_account"}
        url = f"https://backend.composio.dev/api/v3/tools/execute/{tool_slug}"
        body = {
            "connected_account_id": connected_account_id,
            "user_id": user_id,
            "arguments": arguments,
        }
        try:
            res = requests.post(url, headers=headers, json=body, timeout=120)
            print(f"Composio {tool_slug} status: {res.status_code}")
            try:
                parsed = res.json()
            except Exception:
                parsed = res.text[:400]
            if isinstance(parsed, dict) and parsed.get("successful") is False:
                print(f"Composio {tool_slug} error: {parsed.get('error')}")
            elif not res.ok:
                print(f"Composio {tool_slug} response: {str(parsed)[:400]}")
            return {
                "status": "ok" if (res.ok and (not isinstance(parsed, dict) or parsed.get("successful", True))) else "error",
                "http_status": res.status_code,
                "response": parsed,
            }
        except Exception as e:
            print(f"Composio {tool_slug} failed: {e}")
            return {"status": "error", "detail": str(e)}

    ig_business_id = os.environ.get("INSTAGRAM_USER_ID", "").strip()
    if ig_account_id and not ig_business_id:
        ig_info = run_tool("INSTAGRAM_GET_USER_INFO", ig_account_id, ig_user_id, {})
        if ig_info.get("status") == "ok":
            info_data = ig_info.get("response") or {}
            if isinstance(info_data, dict):
                d = info_data.get("data") or info_data
                if isinstance(d, dict):
                    ig_business_id = str(d.get("id") or d.get("user_id") or "").strip()
                    print(f"Fetched Instagram user ID: {ig_business_id}")

    if ig_account_id and ig_business_id:
        ig_container = run_tool(
            "INSTAGRAM_CREATE_MEDIA_CONTAINER",
            ig_account_id,
            ig_user_id,
            {
                "ig_user_id": ig_business_id,
                "caption": pkg["instagram_caption"],
                "media_type": "REELS",
                "video_url": ig_video_ref,
            },
        )

        creation_id = None
        if ig_container.get("status") == "ok":
            resp_data = ig_container.get("response") or {}
            if isinstance(resp_data, dict):
                creation_id = (
                    resp_data.get("data", {}).get("id")
                    or resp_data.get("id")
                    or resp_data.get("creation_id")
                )

        if creation_id:
            ig_result = {"status": "error", "detail": "Container never became ready"}
            for attempt in range(12):
                wait_s = 30 if attempt == 0 else 20
                print(f"Waiting {wait_s}s for Instagram to process Reel (attempt {attempt + 1}/12)...")
                time.sleep(wait_s)
                ig_result = run_tool(
                    "INSTAGRAM_CREATE_POST",
                    ig_account_id,
                    ig_user_id,
                    {
                        "ig_user_id": ig_business_id,
                        "creation_id": str(creation_id),
                    },
                )
                if ig_result.get("status") == "ok":
                    break
                err_text = str(ig_result.get("response", ""))
                if "not ready" not in err_text.lower() and "2207027" not in err_text:
                    break
        else:
            ig_result = {
                "status": "error",
                "step": "create_container",
                "response": ig_container,
            }
    else:
        ig_result = {
            "status": "error",
            "step": "missing_ig_user_id",
            "detail": "Could not fetch Instagram Business User ID.",
        }

    return {
        "status": "completed",
        "public_video_url": public_video_url,
        "youtube": yt_result,
        "instagram": ig_result,
    }


def main():
    state = load_state()
    state["runs"] += 1

    pkg = generate_script_package(state["used_topics"])
    topic = pkg["topic"]
    print(f"Selected new topic: {topic}")
    if pkg.get("upgrade_note"):
        print(f"Upgrade note: {pkg['upgrade_note']}")

    audio_path = generate_voiceover(pkg["narration"], "audio.mp3")
    srt_path = generate_srt_captions(audio_path, narration=pkg["narration"], srt_path="captions.srt")

    audio_dur = get_media_duration(audio_path)
    prompts = pkg["visual_prompts"]
    per_clip_dur = max(round(audio_dur / len(prompts), 2), 2.0)

    clip_paths = []
    for i, v_prompt in enumerate(prompts):
        out_clip = f"clip_{i}.mp4"
        generate_free_clip(
            v_prompt,
            output_path=out_clip,
            duration=per_clip_dur,
            fps=30,
            zoom_in=(i % 2 == 0),
        )
        clip_paths.append(out_clip)

    final_path = assemble_final_video(clip_paths, audio_path, srt_path, "final.mp4")
    pub_result = publish_all(pkg, final_path)

    state["used_topics"].append(topic)
    state["used_topics"] = state["used_topics"][-100:]
    yt_ok = pub_result.get("youtube", {}).get("status") == "ok"
    ig_ok = pub_result.get("instagram", {}).get("status") == "ok"
    if yt_ok or ig_ok:
        state["published"] += 1
    state["history"].append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "topic": topic,
            "audio_duration_s": round(audio_dur, 2),
            "publish": pub_result,
        }
    )
    state["history"] = state["history"][-50:]
    save_state(state)


if __name__ == "__main__":
    main()
