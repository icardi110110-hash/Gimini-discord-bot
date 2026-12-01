import os
import discord
from google import genai

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TARGET_CHANNEL_ID = int(os.environ["TARGET_CHANNEL_ID"])

client_ai = genai.Client(api_key=GEMINI_API_KEY)

intents = discord.Intents.default()
intents.message_content = True
bot = discord.Client(intents=intents)

SYSTEM_INSTRUCTION = (
    "أنت مساعد ذكي ودود في سيرفر ديسكورد عربي. "
    "أجب دائماً باللغة العربية بأسلوب واضح، طبيعي، ومختصر قدر الإمكان، "
    "وتفاعل بسلاسة مع أسئلة ونقاشات جميع الأعضاء دون الحاجة لأوامر."
)

@bot.event
async def on_ready():
    print(f"Logged in as {bot.user}")

@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if message.channel.id != TARGET_CHANNEL_ID:
        return
    if not message.content.strip():
        return

    async with message.channel.typing():
        try:
            response = client_ai.models.generate_content(
                model="gemini-2.5-flash",
                contents=message.content,
                config={"system_instruction": SYSTEM_INSTRUCTION},
            )
            reply = (response.text or "").strip()
            if not reply:
                return

            for i in range(0, len(reply), 1900):
                chunk = reply[i:i + 1900]
                if i == 0:
                    await message.reply(chunk, mention_author=False)
                else:
                    await message.channel.send(chunk)
        except Exception as e:
            print(f"Error generating reply: {e}")

bot.run(DISCORD_TOKEN)
