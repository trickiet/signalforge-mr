from __future__ import annotations

import random
import time


def retry_call(fn, tries: int = 4, base_delay: float = 1.0, factor: float = 2.0, jitter: float = 0.25):
    last_exc = None
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt == tries:
                raise
            delay = base_delay * (factor ** (attempt - 1))
            delay = delay * (1 + random.uniform(-jitter, jitter))
            time.sleep(max(0.1, delay))
    raise last_exc
