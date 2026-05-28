import asyncio
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence, TypedDict

import discord
import httpx
from dotenv import load_dotenv


LOGGER = logging.getLogger("discord_openrouter_agent")
SYSTEM_PROMPT = (
    "You are a helpful AI assistant chatting inside a Discord server. "
    "Answer naturally, be concise when possible, and use the same language as the user. "
    "Do not claim you can perform actions outside the chat unless tools are explicitly provided."
)


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class BotConfig:
    discord_token: str
    target_channel_id: int
    openrouter_api_key: str
    openrouter_model: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    app_name: str = "Discord OpenRouter Agent"
    site_url: str | None = None
    max_history_messages: int = 12
    max_message_chars: int = 1800
    request_timeout_seconds: float = 60.0
    temperature: float = 0.7
    bot_rules: str = ""


def _get_required_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _get_int_env(name: str, default: int | None = None) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        if default is None:
            raise ValueError(f"Missing required environment variable: {name}")
        return default
    try:
        return int(raw_value.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _get_float_env(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return float(raw_value.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


def load_bot_rules() -> str:
    inline_rules = os.getenv("BOT_RULES", "").strip()
    rules_file = os.getenv("BOT_RULES_FILE", "rules.txt").strip()

    if rules_file:
        path = Path(rules_file)
        if path.exists():
            file_rules = path.read_text(encoding="utf-8").strip()
            if file_rules:
                return file_rules

    return inline_rules


def load_config() -> BotConfig:
    load_dotenv()

    max_history_messages = _get_int_env("MAX_HISTORY_MESSAGES", 12)
    max_message_chars = _get_int_env("MAX_MESSAGE_CHARS", 1800)
    request_timeout_seconds = _get_float_env("REQUEST_TIMEOUT_SECONDS", 60.0)
    temperature = _get_float_env("OPENROUTER_TEMPERATURE", 0.7)

    if max_history_messages <= 0:
        raise ValueError("MAX_HISTORY_MESSAGES must be greater than 0")
    if not 200 <= max_message_chars <= 1900:
        raise ValueError("MAX_MESSAGE_CHARS must be between 200 and 1900")
    if request_timeout_seconds <= 0:
        raise ValueError("REQUEST_TIMEOUT_SECONDS must be greater than 0")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError("OPENROUTER_TEMPERATURE must be between 0.0 and 2.0")

    return BotConfig(
        discord_token=_get_required_env("DISCORD_TOKEN"),
        target_channel_id=_get_int_env("TARGET_CHANNEL_ID"),
        openrouter_api_key=_get_required_env("OPENROUTER_API_KEY"),
        openrouter_model=_get_required_env("OPENROUTER_MODEL"),
        openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/"),
        app_name=os.getenv("OPENROUTER_APP_NAME", "Discord OpenRouter Agent").strip()
        or "Discord OpenRouter Agent",
        site_url=os.getenv("OPENROUTER_SITE_URL", "").strip() or None,
        max_history_messages=max_history_messages,
        max_message_chars=max_message_chars,
        request_timeout_seconds=request_timeout_seconds,
        temperature=temperature,
        bot_rules=load_bot_rules(),
    )


def truncate_text(text: str, max_chars: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    suffix = "\n\n[Reply shortened because it was too long.]"
    return cleaned[: max_chars - len(suffix)].rstrip() + suffix


def format_discord_message(message: discord.Message) -> ChatMessage | None:
    content = message.content.strip()
    if not content or message.author.bot:
        return None

    name = message.author.display_name
    return {"role": "user", "content": f"{name}: {content}"}


def build_system_prompt(bot_rules: str) -> str:
    if not bot_rules:
        return SYSTEM_PROMPT
    return f"{SYSTEM_PROMPT}\n\nServer rules you must follow:\n{bot_rules}"


def build_messages(history: Sequence[discord.Message], incoming: discord.Message, bot_rules: str = "") -> list[ChatMessage]:
    messages: list[ChatMessage] = [{"role": "system", "content": build_system_prompt(bot_rules)}]

    for item in reversed(history):
        if item.id == incoming.id:
            continue
        content = item.content.strip()
        if not content:
            continue
        if item.author.bot:
            messages.append({"role": "assistant", "content": content})
        else:
            messages.append({"role": "user", "content": f"{item.author.display_name}: {content}"})

    incoming_message = format_discord_message(incoming)
    if incoming_message is not None:
        messages.append(incoming_message)

    return messages


def extract_openrouter_reply(payload: dict[str, Any]) -> str:
    if "error" in payload:
        error = payload.get("error") or {}
        message = error.get("message") if isinstance(error, dict) else str(error)
        raise RuntimeError(f"OpenRouter error: {message}")

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("OpenRouter response did not include choices[0].message.content") from exc

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("OpenRouter returned an empty reply")
    return content.strip()


class OpenRouterClient:
    def __init__(self, config: BotConfig) -> None:
        self.config = config
        headers = {
            "Authorization": f"Bearer {config.openrouter_api_key}",
            "Content-Type": "application/json",
            "X-Title": config.app_name,
        }
        if config.site_url:
            headers["HTTP-Referer"] = config.site_url

        self._client = httpx.AsyncClient(
            base_url=config.openrouter_base_url,
            headers=headers,
            timeout=config.request_timeout_seconds,
        )

    async def chat(self, messages: list[ChatMessage]) -> str:
        response = await self._client.post(
            "/chat/completions",
            json={
                "model": self.config.openrouter_model,
                "messages": messages,
                "temperature": self.config.temperature,
            },
        )

        if response.status_code >= 400:
            LOGGER.warning("OpenRouter HTTP %s: %s", response.status_code, response.text[:500])
            raise RuntimeError(f"OpenRouter request failed with status {response.status_code}")

        return extract_openrouter_reply(response.json())

    async def close(self) -> None:
        await self._client.aclose()


class DiscordAgentBot(discord.Client):
    def __init__(self, config: BotConfig, ai_client: OpenRouterClient) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        super().__init__(intents=intents)
        self.config = config
        self.ai_client = ai_client

    async def on_ready(self) -> None:
        LOGGER.info("Logged in as %s. Listening in channel %s", self.user, self.config.target_channel_id)

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot or message.channel.id != self.config.target_channel_id:
            return

        async with message.channel.typing():
            try:
                history = [item async for item in message.channel.history(limit=self.config.max_history_messages)]
                messages = build_messages(history, message, self.config.bot_rules)
                reply = await self.ai_client.chat(messages)
                await message.channel.send(truncate_text(reply, self.config.max_message_chars))
            except Exception:
                LOGGER.exception("Failed to process message %s", message.id)
                await message.channel.send("Xin loi, minh dang gap loi khi goi AI. Hay thu lai sau nhe.")

    async def close(self) -> None:
        await self.ai_client.close()
        await super().close()


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        config = load_config()
    except ValueError as exc:
        LOGGER.error("Configuration error: %s", exc)
        raise SystemExit(1) from exc

    ai_client = OpenRouterClient(config)
    bot = DiscordAgentBot(config, ai_client)
    async with bot:
        await bot.start(config.discord_token)


if __name__ == "__main__":
    asyncio.run(main())