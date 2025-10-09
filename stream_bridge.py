# stream_bridge.py
from threading import Condition
from time import monotonic
from typing import Dict, Optional

# Guardamos SIEMPRE el ultimo frame por uid
_frames: Dict[str, bytes] = {}   # uid -> bytes (JPEG mas reciente)
_conds:  Dict[str, Condition] = {}  # uid -> Condition

def _cond(uid: str) -> Condition:
    """Obtiene/crea la Condition asociada a un uid."""
    c = _conds.get(uid)
    if c is None:
        c = Condition()
        _conds[uid] = c
    return c

def push_jpeg(uid: str, data: bytes) -> None:
    """
    Guarda el ultimo JPEG para ese uid y despierta a los consumidores.
    No hay colas: siempre sobrescribe.
    """
    uid = uid or 'anon'
    c = _cond(uid)
    with c:
        _frames[uid] = data
        c.notify_all()

def pull_jpeg(uid: str, timeout: float = 5.0) -> Optional[bytes]:
    """
    Espera hasta 'timeout' por un JPEG del uid y lo devuelve.
    Si no llega nada, retorna None.
    """
    uid = uid or 'anon'
    c = _cond(uid)
    deadline = monotonic() + max(0.0, timeout)
    with c:
        while uid not in _frames:
            left = deadline - monotonic()
            if left <= 0:
                return None
            c.wait(left)
        # Devolvemos SIEMPRE el mas reciente (no se "consume")
        return _frames.get(uid)
