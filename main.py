import asyncio
import os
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

PRIMARY_MODEL = "llama-3.1-8b-instant"
FALLBACK_MODEL = "llama-3.3-70b-versatile"

# يحتفظ بآخر 6 رسائل فقط للحفاظ على السلاسة دون إبطاء الطلب
chat_history: deque[dict[str, str]] = deque(maxlen=6)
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


async def request_completion(model: str, messages: list[dict[str, str]]) -> str:
    completion = await ai_client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=160,
        temperature=0.65,
    )
    content = completion.choices[0].message.content if completion.choices else ""
    return (content or "").strip()


async def generate_fast_reply(prompt: str) -> str:
    messages = [{"role": "system", "content": SYSTEM_INSTRUCTION}]
    messages.extend(list(chat_history))
    messages.append({"role": "user", "content": prompt})

    try:
        reply = await request_completion(PRIMARY_MODEL, messages)
        if reply:
            return reply
    except Exception as exc:
        print(f"Primary model ({PRIMARY_MODEL}) failed, switching to fallback: {exc}")

    return await request_completion(FALLBACK_MODEL, messages)


async def send_reply_safely(message: discord.Message, text: str):
    max_len = 1900
    async with send_lock:
        for start in range(0, len(text), max_len):
            part = text[start : start + max_len]
            if start == 0:
                await message.reply(part, mention_author=False)
            else:
                await message.channel.send(part)


@client.event
async def on_ready():
    print(f"Bot ready: {client.user} (ID: {client.user.id}) | Target channel: {TARGET_CHANNEL_ID}")


@client.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if message.channel.id != TARGET_CHANNEL_ID:
        return

    content = message.content.strip()
    if not content:
        return

    try:
        async with message.channel.typing():
            reply = await asyncio.wait_for(generate_fast_reply(content), timeout=12)

        if not reply:
            print("Empty reply received from model.")
            return

        chat_history.append({"role": "user", "content": content})
        chat_history.append({"role": "assistant", "content": reply})

        await send_reply_safely(message, reply)
    except asyncio.TimeoutError:
        print(f"Timeout (>12s) while replying to message {message.id}.")
        await message.reply("تأخر الرد شوي، جرّب ترسل مرة ثانية.", mention_author=False)
    except Exception as exc:
        print(f"Error while handling message {message.id}: {exc}")
        traceback.print_exc()


if __name__ == "__main__":
    threading.Thread(target=run_health_server, daemon=True).start()
    client.run(DISCORD_TOKEN)
