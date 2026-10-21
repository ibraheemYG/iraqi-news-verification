"""Serialize shared SQLite/model/index state across Streamlit threads."""
from functools import wraps
from threading import RLock

MEMORY_LOCK = RLock()
VECTOR_LOCK = RLock()

def serialized(lock):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with lock:
                return fn(*args, **kwargs)
        return wrapped
    return decorate
