"""Stop-sequence holdback for streamed text, owned by `torad_tpu.scheduler.tokens`.

The live detokenizer and the HTTP-facing helpers share one matcher so that a stop
sequence resolves identically wherever it is applied. The scheduler cannot import
from `torad_tpu.api`, so the implementation lives on the scheduler side.
"""

from torad_tpu.scheduler.tokens import (
    StopHoldbackResult,
    StreamingStopSequenceHoldbackV3,
)

__all__ = ["StopHoldbackResult", "StreamingStopSequenceHoldbackV3"]
