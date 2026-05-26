from __future__ import annotations

import dataclasses
import hashlib
import json


def stable_genome_id(genome) -> str:
    items = sorted(dataclasses.asdict(genome).items())
    digest = hashlib.md5(json.dumps(items, sort_keys=True).encode()).hexdigest()[:8]
    return f"{genome.strategy_type}_{digest}"
