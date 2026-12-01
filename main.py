import asyncio
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
import discord
from google import genai
from google.genai import types


def get_required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


DISCORD_TOKEN = get_required_env("DISCORD_TOKEN")
GEMINI_API_KEY = get_required_env("GEMINI_API_KEY")
TARGET_CHANNEL_ID = int(get_required_env("TARGET_CHANNEL_ID"))

ai_client = genai.Client(api_key=GEMINI_API_KEY)

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)

SYSTEM_INSTRUCTION = (
    "أنت مساعد سريع ومباشر في سيرفر ديسكورد عربي. "
    "أجب بالعربية فوراً وبشكل مختصر جداً دون تفصيل طويل أو مقدمات."
)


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


def build_fast_config() -> types.GenerateContentConfig:
    try:
        thinking = types.ThinkingConfig(thinking_level="low")
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            max_output_tokens=220,
            temperature=0.6,
            thinking_config=thinking,
        )
    except Exception:
        return types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            max_output_tokens=220,
            temperature=0.6,
        )


FAST_CONFIG = build_fast_config()


def generate_gemini_reply(prompt: str) -> str:
    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = ai_client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
                config=FAST_CONFIG,
            )
            return (response.text or "").strip()
        except Exception as exc:
            msg = str(exc)
            is_transient = "503" in msg or "UNAVAILABLE" in msg or "429" in msg
            if is_transient and attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise


async def send_long_message(message: discord.Message, text: str):
    max_len = 1900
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
            reply = await asyncio.to_thread(generate_gemini_reply, content)

        if not reply:
            print("Gemini returned an empty response.")
            return

        await send_long_message(message, reply)
    except Exception as exc:
        print(f"Error while handling message {message.id}: {exc}")
        traceback.print_exc()


if __name__ == "__main__":
    threading.Thread(target=run_health_server, daemon=True).start()
    client.run(DISCORD_TOKEN)
