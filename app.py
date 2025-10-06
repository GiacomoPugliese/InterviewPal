import sounddevice as sd
import numpy as np
import websocket
import json
import threading
import time
import wave
import os
import re
import pytz
from datetime import datetime
from openai import OpenAI
from pydantic import BaseModel

ASSEMBLY_API_KEY = "BLANK"
OPENAI_API_KEY = "BLANK"
TEXT_MODEL = "gpt-4o-2024-08-06"

SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = np.int16
FRAMES_PER_BUFFER = int(SAMPLE_RATE * 0.05)
PING_INTERVAL = 30
ROLLING_WINDOW_SECS = 600

transcript = []
transcription_count = 0
words_count = 0
sentences_in_paragraph = 0
question_count = 0
last_ping = time.time()
stop_event = threading.Event()
recorded_frames = []
recording_lock = threading.Lock()
file_lock = threading.Lock()
final_seen = set()

client = OpenAI(api_key=OPENAI_API_KEY)

recording_name = input("Enter a name for this recording: ").strip()
transcript_file = f"{recording_name}_transcript.md"
questions_file = f"{recording_name}_questions.md"
audio_file = f"{recording_name}_full.wav"

tz = pytz.timezone("US/Eastern")
start_time = datetime.now(tz)
start_time_str = start_time.strftime("%Y-%m-%d %H:%M:%S")

with open(transcript_file, "w", encoding="utf-8") as f:
    f.write(f"# Interview Transcript\n\n")
    f.write(f"**Recording Name:** {recording_name}  \n")
    f.write(f"**Session Started:** {start_time_str}  \n\n")
    f.write("---\n\n")
    f.write("## Conversation\n\n")

with open(questions_file, "w", encoding="utf-8") as f:
    f.write("")

def clean_text(text):
    text = " ".join(text.strip().split())
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    return text

def ensure_sentence(text):
    if not text:
        return text
    if text.endswith((".", "?", "!")):
        return text
    return text + "."

def upsert_partial_block(key, text):
    marker_start = f"<!--PARTIAL:{key}-->"
    marker_end = f"<!--/PARTIAL:{key}-->"
    block = f"{marker_start}\n{text}\n{marker_end}\n"
    with file_lock:
        with open(transcript_file, "r", encoding="utf-8") as f:
            content = f.read()
        pattern = re.compile(re.escape(marker_start) + r".*?" + re.escape(marker_end) + r"\n?", re.DOTALL)
        if pattern.search(content):
            content = pattern.sub(block, content)
        else:
            if not content.endswith("\n"):
                content += "\n"
            content += block
        with open(transcript_file, "w", encoding="utf-8") as f:
            f.write(content)

def remove_partial_block(key):
    marker_start = f"<!--PARTIAL:{key}-->"
    marker_end = f"<!--/PARTIAL:{key}-->"
    with file_lock:
        with open(transcript_file, "r", encoding="utf-8") as f:
            content = f.read()
        pattern = re.compile(re.escape(marker_start) + r".*?" + re.escape(marker_end) + r"\n?", re.DOTALL)
        content = pattern.sub("", content)
        with open(transcript_file, "w", encoding="utf-8") as f:
            f.write(content)

def append_final_sentence(text):
    global transcription_count, words_count, sentences_in_paragraph
    line = ensure_sentence(clean_text(text))
    with file_lock:
        with open(transcript_file, "a", encoding="utf-8") as f:
            f.write(line + "\n\n")
    transcription_count += 1
    words_count += len(line.split())
    sentences_in_paragraph += 1
    if sentences_in_paragraph >= 3:
        with file_lock:
            with open(transcript_file, "a", encoding="utf-8") as f:
                f.write("---\n\n")
        sentences_in_paragraph = 0

class QuestionsSchema(BaseModel):
    q1: str
    q2: str
    q3: str

def generate_questions():
    global transcript, question_count
    now = time.time()
    transcript = [(t, text) for (t, text) in transcript if now - t < ROLLING_WINDOW_SECS]
    recent_text = " ".join([text for (_, text) in transcript])
    if not recent_text.strip():
        return
    try:
        with open("prompt.txt", "r", encoding="utf-8") as f:
            base_prompt = f.read().strip()
    except FileNotFoundError:
        base_prompt = "Generate 3 insightful interview questions based on this transcript:"
    prompt = base_prompt + "\n\nTranscript:\n" + recent_text
    try:
        completion = client.chat.completions.parse(
            model=TEXT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            response_format=QuestionsSchema,
        )
        parsed = completion.choices[0].message.parsed
        if parsed:
            question_count += 1
            time_only = datetime.now(tz).strftime("%H:%M")
            block = (
                f"### {time_only} - Set {question_count}\n\n"
                f"1. {parsed.q1}\n"
                f"2. {parsed.q2}\n"
                f"3. {parsed.q3}\n\n---\n\n"
            )
            existing = ""
            if os.path.exists(questions_file):
                with open(questions_file, "r", encoding="utf-8") as f:
                    existing = f.read()
            with open(questions_file, "w", encoding="utf-8") as f:
                f.write(block + existing)
            with file_lock:
                with open(transcript_file, "a", encoding="utf-8") as f:
                    f.write(f"Timestamp: {time_only}\n\n")
    except Exception as e:
        print(f"Error generating questions: {e}")

def save_audio_file():
    with wave.open(audio_file, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        with recording_lock:
            wf.writeframes(b"".join(recorded_frames))

def finalize_session():
    save_audio_file()
    end = datetime.now(tz)
    duration = end - start_time
    mins = int(duration.total_seconds() / 60)
    secs = int(duration.total_seconds() % 60)
    with file_lock:
        with open(transcript_file, "a", encoding="utf-8") as f:
            f.write("\n\n---\n\n")
            f.write("## Session Summary\n\n")
            f.write(f"**Session Ended:** {end:%Y-%m-%d %H:%M:%S}  \n")
            f.write(f"**Total Duration:** {mins} minutes {secs} seconds  \n")
            f.write(f"**Transcription Segments:** {transcription_count}  \n")
            f.write(f"**Total Words:** {words_count}  \n")
            f.write(f"**Average Words/Minute:** {words_count/max(mins, 1):.1f}  \n")
            f.write(f"**Question Sets Generated:** {question_count}  \n")
            f.write(f"**Total Questions:** {question_count*3}  \n\n")
            f.write(f"Full audio saved to: {audio_file}\n")
            f.write("Interview session complete\n")

def on_open(ws):
    def stream_audio():
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype=DTYPE, blocksize=FRAMES_PER_BUFFER) as stream:
            while not stop_event.is_set():
                try:
                    data, _ = stream.read(FRAMES_PER_BUFFER)
                    ws.send(data.tobytes(), websocket.ABNF.OPCODE_BINARY)
                    with recording_lock:
                        recorded_frames.append(data.tobytes())
                except Exception:
                    break
    threading.Thread(target=stream_audio, daemon=True).start()
    print("Connected. Listening... (Ctrl+C to stop)")

def on_message(ws, message):
    global last_ping
    try:
        data = json.loads(message)
        t = data.get("type")
        if t == "Begin":
            print(f"Session started ({data.get('id')})")
            return
        if t == "Termination":
            print("Session ended by server.")
            return
        if t != "Turn":
            return
        text = data.get("transcript") or ""
        end_of_turn = bool(data.get("end_of_turn"))
        key = str(data.get("turn_id") or f"order-{data.get('turn_order')}")
        if not text.strip():
            return
        if not end_of_turn:
            upsert_partial_block(key, clean_text(text))
            print(f"\r[Live] {clean_text(text)[:90]}...", end="", flush=True)
            return
        if key in final_seen:
            remove_partial_block(key)
            return
        remove_partial_block(key)
        final_text = clean_text(text)
        append_final_sentence(final_text)
        transcript.append((time.time(), final_text))
        final_seen.add(key)
        print(f"\n[Final] {final_text}")
        if time.time() - last_ping > PING_INTERVAL:
            last_ping = time.time()
            threading.Thread(target=generate_questions, daemon=True).start()
    except Exception as e:
        print(f"Message error: {e}")

def on_error(ws, error):
    print(f"WebSocket error: {error}")
    stop_event.set()

def on_close(ws, code, msg):
    print(f"\nDisconnected: {code} {msg}")
    stop_event.set()
    finalize_session()

def run():
    url = f"wss://streaming.assemblyai.com/v3/ws?sample_rate={SAMPLE_RATE}&format_turns=True"
    ws = websocket.WebSocketApp(
        url,
        header={"Authorization": ASSEMBLY_API_KEY},
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )
    t = threading.Thread(target=lambda: ws.run_forever(ping_interval=15, ping_timeout=10), daemon=True)
    t.start()
    try:
        while t.is_alive():
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nStopping...")
        stop_event.set()
        if ws.sock and ws.sock.connected:
            try:
                ws.send(json.dumps({"type": "Terminate"}))
                time.sleep(1.5)
            except Exception:
                pass
        ws.close()
        t.join(timeout=2)
        finalize_session()
    print("Session complete.")

if __name__ == "__main__":
    run()
