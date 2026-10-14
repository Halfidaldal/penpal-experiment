"""Copy a frozen client/ into both apps at public/reception/<version>/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reception_pipeline.config import cli_config, rpath, stimuli_dir  # noqa: E402
from reception_pipeline.freeze import publish  # noqa: E402

cfg, args = cli_config(__doc__, lambda ap: ap.add_argument(
    "--force", action="store_true", help="replace a published copy with different content (test phase only)"))
for d in publish(stimuli_dir(cfg), cfg["version"], [rpath(cfg, p) for p in cfg["paths"]["app_targets"]], force=args.force):
    print("published ->", d)
