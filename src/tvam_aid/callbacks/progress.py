from dataclasses import dataclass
from cil.optimisation.utilities import callbacks

@dataclass(frozen=True)
class Progress:
    """Configuration for displaying optimisation progress."""

    def build(self):
        """
        Build the CIL callback for displaying optimisation progress.

        returns:
            CIL progess callback
        """
        return callbacks.ProgressCallback()
