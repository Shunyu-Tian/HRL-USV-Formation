from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
OUT=Path(os.environ.get("NAVIGATION_RUN_ROOT",str(ROOT.parent/"runs/navigation")))
