"""
freeze_clock.py
===============
Pins the two clock reads that make retrieval time-dependent, so a captured run
can be replayed exactly.

Why not patch datetime globally: replacing datetime.datetime with a subclass
breaks C extensions that expect the exact type -- numpy raises
"datetime.datetime size changed, may indicate binary incompatibility" and the
process dies. Only two call sites actually matter, so they are pinned directly.

  * intelligence.calculate_freshness_boost ages every article against now(),
    which changes the ranking, the top-20, and therefore the context block.
  * RAGPipeline._get_date_context derives today/tomorrow, which drive date
    filtering and template selection.

Measured on 40 captured prompts rebuilt twelve hours later: 1/40 reproduced
with neither fix, 27/40 with the corpus frozen alone. Call pin(at) after
importing the pipeline and before replaying.
"""
import datetime as _dt

_LADDER = [(48, 1.20), (168, 1.15), (336, 1.08), (720, 1.00), (2160, 0.92)]
_TAIL = 0.85
_UNDATED = 0.95
_FORMATS = (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%dT%H:%M:%S", 19), ("%Y-%m-%d", 10))

_originals = {}


def _parse(value):
    for fmt, width in _FORMATS:
        try:
            return _dt.datetime.strptime(str(value)[:width], fmt)
        except (ValueError, TypeError):
            continue
    return None


def pin(at):
    """Pin freshness ageing and date context to the instant `at`."""
    import intelligence as intel
    import rag_pipeline as rp

    if not _originals:
        _originals["boost"] = intel.calculate_freshness_boost
        _originals["date_ctx"] = rp.RAGPipeline._get_date_context

    def pinned_boost(article_date, query_date_context=None):
        if not article_date:
            return _UNDATED
        dt = _parse(article_date)
        if dt is None:
            return _UNDATED
        hours = (at - dt).total_seconds() / 3600.0
        for limit, mult in _LADDER:
            if hours <= limit:
                return mult
        return _TAIL

    original_ctx = _originals["date_ctx"]

    # rag_pipeline holds its own `datetime` name (from datetime import datetime),
    # so swapping that reference pins the module without touching the built-in
    # type -- which is what broke the C extensions when patched globally.
    class _PinnedDatetime(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return at

        @classmethod
        def today(cls):
            return at

    def pinned_ctx(self, query):
        real = rp.datetime
        rp.datetime = _PinnedDatetime
        try:
            return original_ctx(self, query)
        finally:
            rp.datetime = real

    intel.calculate_freshness_boost = pinned_boost
    rp.RAGPipeline._get_date_context = pinned_ctx
    return at


def unpin():
    if not _originals:
        return
    import intelligence as intel
    import rag_pipeline as rp
    intel.calculate_freshness_boost = _originals["boost"]
    rp.RAGPipeline._get_date_context = _originals["date_ctx"]
    _originals.clear()
