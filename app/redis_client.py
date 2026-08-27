import redis

from app.config import settings


redis_client = None

if settings.redis_url:
    redis_client = redis.from_url(
        settings.redis_url,
        decode_responses=True,
    )


def get_redis():
    return redis_client


def check_redis() -> bool:
    if redis_client is None:
        return False

    try:
        return bool(redis_client.ping())
    except redis.RedisError:
        return False