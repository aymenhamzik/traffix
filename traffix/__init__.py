"""TraffiX: junction agents advise, masters decide, the supermaster coordinates."""
# Load SUMO before anything else. If pandas comes first and pyarrow is installed, pyarrow's DLLs clash
# with libsumo's: libsumo then fails to import and every simulation silently uses the much slower socket.
from .simulation import backend as _backend  # noqa: F401
