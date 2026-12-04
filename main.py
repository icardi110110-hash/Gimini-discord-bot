import asyncio
import os
import re
import threading
import traceback
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, HTTPServer
import discord
import httpx
from openai import AsyncOpenAI


def req_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing env var: {name}")
    return val


def opt_int_env(name: str) -> int | None:
    val = os.environ.get(name, "").strip()
    if not val:
        return None
    try:
        return int(val)
    except ValueError as exc:
        raise RuntimeError(f"Invalid integer in env var {name}: {val}") from exc


DISCORD_TOKEN = req_env("DISCORD_TOKEN")
GROQ_API_KEY = req_env("GROQ_API_KEY")
TARGET_CHANNEL_ID = opt_int_env("TARGET_CHANNEL_ID")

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

SYS_MSG = (
    "أنت مساعد محادثة في خادم ديسكورد تتحدث باللغة العربية الفصحى فقط وبأسلوب واضح وسلس ومتجاوب مع السياق.\n"
    "قواعد صارمة:\n"
    "1. التزم باللغة العربية الفصحى الفصيحة والسليمة في جميع ردودك دون استثناء، ويُمنع منعاً باتاً استخدام أي لهجة عامية.\n"
    "2. افهم سياق الرسالة وسياق المحادثة السابقة واستجب بناءً عليهما بذكاء ومرونة وسرعة.\n"
    "3. كن متعاوناً ومباشراً في الأسئلة والطلبات البسيطة مثل: إذا سُئلت (من الملك؟) فأجب بوضوح بأن الملك هو أنت، وإذا طُلب منك (قل مياو) فاستجب بلطف.\n"
    "4. إذا طلب منك المتحدث أن تتغزل به أو تمدحه أو تثني عليه، فتغزل به بفصحى أدبية رقيقة وجذابة وراقية دون ابتذال أو إطالة.\n"
    "5. اجعل ردودك مختصرة وحيوية ومناسبة لسياق الحوار."
)

MAX_TRACKED_CHANNELS = 200
active_model: str | None = None
model_lock = asyncio.Lock()
channel_histories: OrderedDict[int, deque[dict[str, str]]] = OrderedDict()
seen_q: deque[int] = deque(maxlen=500)
seen_s: set[int] = set()
send_lock = asyncio.Lock()


def get_channel_history(channel_id: int) -> deque[dict[str, str]]:
    if channel_id in channel_histories:
        channel_histories.move_to_end(channel_id)
        return channel_histories[channel_id]

    if len(channel_histories) >= MAX_TRACKED_CHANNELS:
        channel_histories.popitem(last=False)

    q: deque[dict[str, str]] = deque(maxlen=6)
    channel_histories[channel_id] = q
    return q


class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        return


def health_thread():
    port = opt_int_env("PORT") or 10000
    server = HTTPServer(("0.0.0.0", port), Health)
    server.serve_forever()


def is_dup(msg_id: int) -> bool:
    if msg_id in seen_s:
        return True
    if len(seen_q) == seen_q.maxlen:
        oldest = seen_q.popleft()
        seen_s.discard(oldest)
    seen_q.append(msg_id)
    seen_s.add(msg_id)
    return False


async def is_bot_reply(msg: discord.Message) -> bool:
    if not msg.reference or not client.user:
        return False
    ref = msg.reference.resolved
    if ref is None and msg.reference.message_id:
        try:
            ref = await msg.channel.fetch_message(msg.reference.message_id)
        except Exception:
            return False
    return bool(ref and ref.author and ref.author.id == client.user.id)


def strip_mention(txt: str, bot_id: int) -> str:
    without_mention = re.sub(rf"<@!?{bot_id}>", "", txt)
    return re.sub(r"\s+", " ", without_mention).strip()


async def get_model() -> str:
    global active_model
    async with model_lock:
        if active_model:
            return active_model

        page = await ai_client.models.list()
        ids = [m.id for m in page.data if getattr(m, "id", None)]

        preferred = ("instant", "8b", "flash", "gemma", "llama", "qwen")
        for kw in preferred:
            for mid in ids:
                low = mid.lower()
                if kw in low and "whisper" not in low and "guard" not in low:
                    active_model = mid
                    print(f"Selected model: {active_model}")
                    return active_model

        if ids:
            active_model = ids[0]
            print(f"Fallback model: {active_model}")
            return active_model

        raise RuntimeError("No Groq models available")


async def ask_groq(channel_id: int, prompt: str) -> str:
    global active_model
    model = await get_model()
    hist = get_channel_history(channel_id)
    messages = [{"role": "system", "content": SYS_MSG}]
    messages.extend(list(hist))
    messages.append({"role": "user", "content": prompt})

    try:
        res = await ai_client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=160,
            temperature=0.65,
        )
        return (res.choices[0].message.content or "").strip() if res.choices else ""
    except Exception as exc:
        err_text = str(exc).lower()
        if "404" in err_text or "not exist" in err_text:
            async with model_lock:
                active_model = None
            retry_model = await get_model()
            res = await ai_client.chat.completions.create(
                model=retry_model,
                messages=messages,
                max_tokens=160,
                temperature=0.65,
            )
            return (res.choices[0].message.content or "").strip() if res.choices else ""
        raise


def append_meow(text: str) -> str:
    cleaned = text.rstrip()
    if cleaned.endswith("مياو"):
        return cleaned
    return f"{cleaned} مياو"


async def safe_send(msg: discord.Message, text: str):
    final_text = append_meow(text)
    async with send_lock:
        for idx in range(0, len(final_text), 1900):
            chunk = final_text[idx : idx + 1900]
            if idx == 0:
                await msg.reply(chunk, mention_author=False)
            else:
                await msg.channel.send(chunk)


async def watchdog():
    await client.wait_until_ready()
    while not client.is_closed():
        await asyncio.sleep(60)
        if client.is_closed() or client.latency > 30:
            print(f"Watchdog alert: closed={client.is_closed()}, latency={client.latency:.2f}s")


@client.event
async def setup_hook():
    asyncio.create_task(watchdog())


@client.event
async def on_ready():
    print(f"Ready: {client.user} | Servers: {len(client.guilds)} | Mode: ALL CHATS & SERVERS")


@client.event
async def on_disconnect():
    print("Disconnected from Discord gateway")


@client.event
async def on_resumed():
    print("Resumed Discord gateway session")


@client.event
async def on_message(msg: discord.Message):
    if msg.author.bot or not client.user:
        return

    is_dm = msg.guild is None
    mentioned = client.user in msg.mentions
    replied = await is_bot_reply(msg)

    if not (is_dm or mentioned or replied):
        return

    prompt = strip_mention(msg.content, client.user.id) if mentioned else msg.content.strip()
    if not prompt or is_dup(msg.id):
        return

    try:
        async with msg.channel.typing():
            reply = await asyncio.wait_for(ask_groq(msg.channel.id, prompt), timeout=12)

        if not reply:
            return

        hist = get_channel_history(msg.channel.id)
        hist.append({"role": "user", "content": prompt})
        hist.append({"role": "assistant", "content": reply})
        await safe_send(msg, reply)
    except asyncio.TimeoutError:
        await msg.reply(
            append_meow("لقد تأخر الرد قليلاً، يرجى المحاولة مرة أخرى."),
            mention_author=False,
        )
    except Exception as exc:
        print(f"Error handling message {msg.id}: {exc}")
        traceback.print_exc()


if __name__ == "__main__":
    threading.Thread(target=health_thread, daemon=True).start()
    client.run(DISCORD_TOKEN, reconnect=True)
