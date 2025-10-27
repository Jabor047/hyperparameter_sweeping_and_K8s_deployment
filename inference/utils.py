import os
from httpx import AsyncClient

RETRIES = int(os.getenv("HTTP_RETRIES", "2"))

async def post_with_retries(client: AsyncClient, url: str, files=None, data=None, params=None, headers=None):
    last_exc = None
    for _ in range(RETRIES + 1):
        try:
            return await client.post(url, files=files, data=data, params=params, headers=headers)
        except Exception as e:
            last_exc = e
    raise last_exc