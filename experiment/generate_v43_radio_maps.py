"""Generate the V4.3 G2A and/or A2G radio maps.

The output directory must be new. Existing maps are never overwritten.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radio_map.v43_maps import (
    DEFAULT_CONFIG_PATH,
    V43MapConfig,
    generate_map,
    summarize_map,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--kind", choices=("G2A", "A2G", "both"), default="both")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--sinr-threshold-db", type=float, default=None)
    args = parser.parse_args(argv)

    config = V43MapConfig.from_json(args.config)
    if args.samples is not None or args.sinr_threshold_db is not None:
        config = V43MapConfig(
            **{
                **config.metadata(),
                "samples": (
                    int(args.samples)
                    if args.samples is not None
                    else int(config.samples)
                ),
                "sinr_threshold_db": (
                    float(args.sinr_threshold_db)
                    if args.sinr_threshold_db is not None
                    else float(config.sinr_threshold_db)
                ),
            }
        )
        config.validate()

    kinds = ("G2A", "A2G") if args.kind == "both" else (args.kind,)
    for kind in kinds:
        path = generate_map(
            kind,
            config,
            args.outdir,
            batch_size=args.batch_size,
            workers=args.workers,
        )
        print("%s=%s" % (kind, path))
        print("%s summary=%r" % (kind, summarize_map(kind, path)))


if __name__ == "__main__":
    main()
