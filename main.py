import asyncio
import os
import re
import threading
import traceback
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
import discord
import httpx
from openai import AsyncOpenAI


def get_required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


DISCORD_TOKEN = get_required_env("DISCORD_TOKEN")
GROQ_API_KEY = get_required_env("GROQ_API_KEY")
TARGET_CHANNEL_ID = int(get_required_env("TARGET_CHANNEL_ID"))

http_client = httpx.AsyncClient(
    timeout=httpx.Timeout(10.0, connect=5.0),
    limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
)

ai_client = AsyncOpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1",
    http_client=http_client,
)

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)

SYSTEM_INSTRUCTION = (
    "أنت مساعد دردشة عربي طبيعي، خفيف، وسريع في سيرفر ديسكورد. "
    "تحدث بالعربية بأسلوب سلس وعفوي وقريب من الناس، واجعل ردودك قصيرة ومباشرة "
    "دون مقدمات طويلة أو تكلف أو إطالة."
)

active_model: str | None = None
model_lock = asyncio.Lock()
chat_history: deque[dict[str, str]] = deque(maxlen=6)
processed_ids_queue: deque[int] = deque(maxlen=500)
processed_ids_set: set[int] = set()
send_lock = asyncio.Lock()


class HealthCheckHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Bot is running")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, format, *args):
        return


def run_health_server():
    port = int(os.environ.get("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), HealthCheckHandler)
    server.serve_forever()


def mark_and_check_duplicate(msg_id: int) -> bool:
    if msg_id in processed_ids_set:
        return True
    if len(processed_ids_queue) == processed_ids_queue.maxlen:
        oldest = processed_ids_queue.popleft()
        processed_ids_set.discard(oldest)
    processed_ids_queue.append(msg_id)
    processed_ids_set.add(msg_id)
    return False


async def is_reply_to_bot(message: discord.Message) -> bool:
    if not message.reference or not client.user:
        return False

    ref_msg = message.reference.resolved
    if ref_msg is None and message.reference.message_id:
        try:
            ref_msg = await message.channel.fetch_message(message.reference.message_id)
        except Exception:
            return False

    return bool(ref_msg and ref_msg.author and ref_msg.author.id == client.user.id)


def clean_bot_mention(text: str, bot_id: int) -> str:
    cleaned = re.sub(rf"<@!?{bot_id}>", "", text)
    return re.sub(r"\s+", " ", cleaned).strip()


async def resolve_model() -> str:
    global active_model
    async with model_lock:
        if active_model:
            return active_model

        models_page = await ai_client.models.list()
        model_ids = [m.id for m in models_page.data if getattr(m, "id", None)]

        preferred_keywords = ["instant", "8b", "flash", "gemma", "llama", "qwen"]
        for kw in preferred_keywords:
            for mid in model_ids:
                mid_lower = mid.lower()
                if kw in mid_lower and "whisper" not in mid_lower and "guard" not in mid_lower:
                    active_model = mid
                    print(f"Selected Groq model automatically: {active_model}")
                    return active_model

        if model_ids:
            active_model = model_ids[0]
            print(f"Fallback Groq model selected: {active_model}")
            return active_model

        raise RuntimeError("No models
