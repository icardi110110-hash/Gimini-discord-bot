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
                if kw in mid.lower() and "whisper" not in mid.lower() and "guard" not in mid.lower():
                    active_model = mid
                    print(f"Selected Groq model automatically: {active_model}")
                    return active_model

        if model_ids:
            active_model = model_ids[0]
            print(f"Fallback Groq model selected: {active_model}")
            return active_model

        raise RuntimeError("No models returned from Groq models.list().")


async def generate_fast_reply(prompt: str) -> str:
    global active_model
    model_name = await resolve_model()

    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    messages.extend(list(chat_history))
    messages.append({"role": "user", "content": prompt})

    try:
        completion = await ai_client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=160,
            temperature=0.65,
        )
        content = completion.choices[0].message.content if completion.choices else ""
        return (content or "").strip()
    except Exception as exc:
        if "404" in str(exc) or "not exist" in str(exc).lower():
            async with model_lock:
                active_model = None
            retry_model = await resolve_model()
            completion = await ai_client.chat.completions.create(
                model=retry_model,
                messages=messages,
                max_tokens=160,
                temperature=0.65,
            )
            content = completion.choices[0].message.content if completion.choices else ""
            return (content or "").strip()
        raise


async def send_reply_safely(message: discord.Message, text: str):
    max_len = 1900
    async with send_lock:
        for start in range(0, len(text), max_len):
            part = text[start : start + max_len]
            if start == 0:
                await message.reply(part, mention_author=False)
            else:
                await message.channel.send(part)


async def connection_watchdog():
    await client.wait_until_ready()
    while not client.is_closed():
        await asyncio.sleep(60)
        if client.is_closed() or client.latency > 30:
            print(f"Watchdog warning: closed={client.is_closed()}, latency={client.latency:.2f}s")


@client.event
async def setup_hook():
    asyncio.create_task(connection_watchdog())


@client.event
async def on_ready():
    print(f"Bot ready: {client.user} (ID: {client.user.id}) | Target channel: {TARGET_CHANNEL_ID}")


@client.event
async def on_disconnect():
    print("Discord gateway disconnected, waiting for reconnect...")


@client.event
async def on_resumed():
    print("Discord gateway session resumed.")


@client.event
async def on_message(message: discord.Message):
    if message.author.bot or not client.user:
        return
    if message.channel.id != TARGET_CHANNEL_ID:
        return

    is_mentioned = client.user in message.mentions
    is_reply = await is_reply_to_bot(message)
    if not (is_mentioned or is_reply):
        return

    content = clean_bot_mention(message.content, client.user.id)
    if not content:
        return

    if mark_and_check_duplicate(message.id):
        return

    print(f"Received message {message.id} from {message.author}: {content[:40]}")
    try:
        async with message.channel.typing():
            reply = await asyncio.wait_for(generate_fast_reply(content), timeout=12)

        if not reply:
            print(f"Empty reply received for message {message.id}.")
            return

        chat_history.append({"role": "user", "content": content})
        chat_history.append({"role": "assistant", "content": reply})

        await send_reply_safely(message, reply)
        print(f"Replied to message {message.id} successfully.")
    except asyncio.TimeoutError:
        print(f"Timeout (>12s) while replying to message {message.id}.")
        await message.reply("تأخر الرد شوي، جرّب ترسل مرة ثانية.", mention_author=False)
    except Exception as exc:
        print(f"Error while handling message {message.id}: {exc}")
        traceback.print_exc()


if __name__ == "__main__":
    threading.Thread(target=run
