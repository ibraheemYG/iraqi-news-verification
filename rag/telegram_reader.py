# telegram_reader.py
import asyncio
from datetime import timezone, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from telethon import TelegramClient
from telethon.errors import SessionPasswordNeededError, FloodWaitError
from telethon.network.connection.tcpmtproxy import ConnectionTcpMTProxyRandomizedIntermediate
from telethon.sessions import StringSession
from telethon.tl.types import Channel

from constants import logger

# Import configuration from config.py
try:
    from config import TG_API_ID, TG_API_HASH, TG_PROXY_URL, TRUSTED_CHANNELS, TG_STRING_SESSION
except ImportError as exc:
    raise ImportError("config.py not found or variables are missing.") from exc

_IRAQ_TZ = timezone(timedelta(hours=3))  # UTC+3 (Iraqi Standard Time)

# Use a specific session name for this application
SESSION_NAME = "iraqi_news_verifier"
# Use absolute path based on this file's location to avoid CWD issues in Streamlit
SESSION_DIR = Path(__file__).parent / "telegram_sessions"
SESSION_FILE = SESSION_DIR / f"{SESSION_NAME}.session"


def _build_telegram_client(session):
    client_kwargs = {
        "api_id": TG_API_ID,
        "api_hash": TG_API_HASH,
    }

    if TG_PROXY_URL:
        parsed = urlparse(TG_PROXY_URL)
        if parsed.scheme != "tg":
            raise ValueError("TELEGRAM_PROXY_URL must use the tg://proxy format.")

        params = parse_qs(parsed.query)
        server = params.get("server", [""])[0].strip()
        port_str = params.get("port", [""])[0].strip()
        secret = params.get("secret", [""])[0].strip()

        if not server or not port_str or not secret:
            raise ValueError("TELEGRAM_PROXY_URL is missing server, port, or secret.")

        client_kwargs["connection"] = ConnectionTcpMTProxyRandomizedIntermediate
        client_kwargs["proxy"] = (server, int(port_str), secret)
        logger.info(f"Telegram MTProxy enabled via {server}:{port_str}")

    return TelegramClient(session, **client_kwargs)

async def fetch_from_channel(client, channel_username, limit):
    """Fetch up to `limit` text messages from a public channel with pagination.

    Telethon's `offset_id` means "messages with id < offset_id". By stepping
    backwards we dive deep into the channel's history — `limit=2000` retrieves
    the past ~2000 posts, not just the latest 100.
    """
    channel_articles = []
    try:
        entity = await client.get_entity(channel_username)

        total_limit = max(1, int(limit))
        offset_id = 0
        fetched_total = 0

        while fetched_total < total_limit:
            batch_size = min(100, total_limit - fetched_total)
            msgs = await client.get_messages(entity, limit=batch_size, offset_id=offset_id)
            if not msgs:
                break  # reached the start of the channel

            for message in msgs:
                if message and getattr(message, "text", None):
                    url = f"https://t.me/{channel_username}/{message.id}"
                    parts = message.text.split('\n', 1)
                    title = parts[0]
                    # Single-line messages: leave body empty rather than duplicating title
                    body = parts[1].strip() if len(parts) > 1 else ""
                    # Convert Telegram UTC date to Iraqi time (UTC+3)
                    iraq_date = message.date.astimezone(_IRAQ_TZ)
                    channel_articles.append({
                        "title": title,
                        "body": body,
                        "url": url,
                        "date": iraq_date.strftime("%Y-%m-%d %H:%M:%S"),
                    })

            fetched_total += len(msgs)
            offset_id = msgs[-1].id  # step further back in history

            # Progress for long deep-fetches
            if fetched_total and fetched_total % 500 == 0:
                logger.info(f"  {channel_username}: {fetched_total} msgs fetched...")

        logger.info(f"Fetched {len(channel_articles)} messages from {channel_username}")
        return channel_articles
    except FloodWaitError as e:
        logger.warning(f"Telegram rate limit for '{channel_username}': wait {e.seconds}s")
        return []
    except ValueError:
        logger.warning(f"Channel '{channel_username}' not found or access denied.")
        return []
    except Exception as e:
        logger.error(f"Unexpected error with {channel_username}: {e}")
        return []


async def get_telegram_messages(limit_per_channel=500):
    """Connects to Telegram and fetches messages from all trusted channels concurrently.

    Default raised from 10 → 500: a single 'latest' fetch missed the bulk
    of channel history, leaving the system blind to most user questions.
    Use `limit_per_channel=2000+` for a one-time deep historical sync.
    """

    # Validation check for credentials
    if not TG_API_ID or not TG_API_HASH:
        raise ValueError(
            "بيانات الاتصال بتليجرام مفقودة (API ID/HASH). \n"
            "يرجى فتح ملف .env وإضافة TELEGRAM_API_ID و TELEGRAM_API_HASH.\n"
            "يمكنك الحصول عليها من https://my.telegram.org"
        )

    if TG_STRING_SESSION:
        client = _build_telegram_client(StringSession(TG_STRING_SESSION))
    else:
        SESSION_DIR.mkdir(parents=True, exist_ok=True)
        client = _build_telegram_client(str(SESSION_FILE))

    try:
        await client.connect()

        if not await client.is_user_authorized():
            raise ValueError(
                "جلسة تيليجرام غير مسجلة أو منتهية.\n"
                "ضع جلسة صالحة داخل telegram_sessions/iraqi_news_verifier.session أو أضف TELEGRAM_STRING_SESSION في .env.\n"
                "لن يقوم التطبيق بفتح تسجيل دخول تفاعلي داخل Streamlit."
            )

        logger.info("Telegram client connected successfully.")

        tasks = [fetch_from_channel(client, username, limit_per_channel) for username in TRUSTED_CHANNELS]
        results = await asyncio.gather(*tasks)
        all_articles = [article for sublist in results for article in sublist]

        return all_articles
    except SessionPasswordNeededError:
        logger.error("Telegram session requires 2FA password.")
        return []
    
    except Exception as e:
        logger.error(f"Error connecting to Telegram: {e}")
        return []
    
    finally:
        await client.disconnect()

# This allows running the file directly for testing purposes
if __name__ == "__main__":
    print("--- Running Telegram Reader Standalone Test ---")
    
    # Use asyncio.run() to execute the async function from a sync context
    fetched_articles = asyncio.run(get_telegram_messages(limit_per_channel=5))
    
    if fetched_articles:
        print(f"\n\nSuccessfully fetched a total of {len(fetched_articles)} articles.")
        # Print details of the first article for verification
        print("\nExample of first article fetched:")
        print(fetched_articles[0])
    else:
        print("\n\nNo articles were fetched. Please check your config.py and network connection.")
