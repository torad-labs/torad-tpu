"""CPU stand-ins without in-flight prefill reservations share this part of the engine contract."""


class NoPrefillReservations:
    def reserved_prefill_pages(self, *, exclude_session_id: str | None = None) -> int:
        return 0
