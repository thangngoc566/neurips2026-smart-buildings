from pathlib import Path
import sys
import os
_study_root = str(Path(__file__).resolve().parents[3])
if _study_root not in sys.path:
    sys.path.insert(0, _study_root)
try:
    from hybrid_v6_io_retry import install
    install()
except BaseException as _study_error:
    os.write(2, ('Study IO overlay failed: ' + repr(_study_error) + '\n').encode('utf-8'))
    os._exit(91)
