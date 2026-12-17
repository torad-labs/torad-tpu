"""CPU stand-ins without in-flight prefill reservations share this part of the engine contract."""


from types import MappingProxyType

from torad_tpu.config.engine import DEFAULT_MAX_CONTEXT


class NoPrefillReservations:
    max_context = DEFAULT_MAX_CONTEXT
    sessions = MappingProxyType({})

    def reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int:
        return 0
