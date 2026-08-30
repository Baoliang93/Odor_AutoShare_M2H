from __future__ import annotations

import hashlib
import json
from typing import Dict, Optional, Tuple


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_TOKEN = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
REGION_NAMES = ("TM1", "TM2", "TM3", "TM4", "TM5", "TM6", "TM7")
MODULE_NAMES = (
    "NTERM", "TM1", "ICL1", "TM2", "ECL1", "TM3", "ICL2", "TM4",
    "ECL2", "TM5", "ICL3", "TM6", "ECL3", "TM7", "CTERM",
)


def stable_hash(text: str, modulo: int) -> int:
    digest = hashlib.blake2b(str(text).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % int(modulo)


def clean_sequence(sequence: str) -> str:
    return "".join(aa for aa in str(sequence).upper() if aa in AA_TO_TOKEN)


def infer_tm_bounds(encoded: str, sequence_length: int) -> Optional[Tuple[int, int]]:
    """Decode M2OR's compact start-last-digit/end transmembrane annotation."""
    if not encoded or "_" not in str(encoded):
        return None
    try:
        start_last_digit, end_text = str(encoded).split("_", 1)
        start_last_digit, end = int(start_last_digit), int(end_text)
    except (TypeError, ValueError):
        return None
    if end < 1 or end > sequence_length:
        return None
    candidates = []
    for prefix in range(sequence_length // 10 + 2):
        start = 10 * prefix + start_last_digit
        length = end - start + 1
        if 18 <= length <= 35:
            candidates.append((abs(length - 22), start, end))
    if not candidates:
        return None
    _, start, end = min(candidates)
    return start, end


def extract_regions(sequence: str, blast_bw: str) -> Tuple[Dict[str, str], bool, str]:
    seq = clean_sequence(sequence)
    try:
        annotation = json.loads(str(blast_bw))
    except (TypeError, json.JSONDecodeError):
        annotation = {}
    if not isinstance(annotation, dict) or not seq:
        return {}, False, "invalid_annotation_or_sequence"
    bounds = {name: infer_tm_bounds(annotation.get(name, ""), len(seq)) for name in REGION_NAMES}
    if any(bounds[name] is None for name in REGION_NAMES):
        return {}, False, "missing_or_invalid_tm_boundary"

    previous_end = 0
    for name in REGION_NAMES:
        start, end = bounds[name]  # type: ignore[misc]
        if start <= previous_end or end < start:
            return {}, False, "non_monotonic_tm_boundaries"
        previous_end = end

    regions = {}
    for name in REGION_NAMES:
        start, end = bounds[name]  # type: ignore[misc]
        regions[name] = seq[start - 1 : end]

    # Mammalian ORs have an extracellular N terminus. Loops therefore
    # alternate intracellular/extracellular after TM1.
    loop_specs = (
        ("ICL1", "TM1", "TM2"), ("ECL1", "TM2", "TM3"),
        ("ICL2", "TM3", "TM4"), ("ECL2", "TM4", "TM5"),
        ("ICL3", "TM5", "TM6"), ("ECL3", "TM6", "TM7"),
    )
    for loop_name, left, right in loop_specs:
        left_end = bounds[left][1]  # type: ignore[index]
        right_start = bounds[right][0]  # type: ignore[index]
        regions[loop_name] = seq[left_end : right_start - 1]
        if len(regions[loop_name]) > 80:
            return {}, False, f"implausible_{loop_name.lower()}_length"
    tm1_start = bounds["TM1"][0]  # type: ignore[index]
    tm7_end = bounds["TM7"][1]  # type: ignore[index]
    regions["NTERM"] = seq[: tm1_start - 1]
    regions["CTERM"] = seq[tm7_end:]
    regions["POCKET"] = "X".join(regions[x] for x in ("TM3", "ECL2", "TM5", "TM6", "TM7"))
    regions["TM67"] = "X".join((regions["TM6"], regions["TM7"]))
    regions["FULL"] = seq
    return regions, True, "ok"


def deterministic_matched_region(sequence: str, target_length: int, key: str) -> str:
    """Length-matched negative-control segment, sampled away from sequence ends."""
    seq = clean_sequence(sequence)
    if not seq or target_length <= 0:
        return ""
    if len(seq) <= target_length:
        return seq
    start = stable_hash(key, len(seq) - target_length + 1)
    return seq[start : start + target_length]


def tokenize(sequence: str, max_length: int) -> Tuple[list[int], list[int]]:
    # X delimiters and unknown residues are represented by padding/masked token 0.
    tokens = [AA_TO_TOKEN.get(aa, 0) for aa in str(sequence).upper()][: int(max_length)]
    mask = [int(token > 0) for token in tokens]
    pad = int(max_length) - len(tokens)
    return tokens + [0] * pad, mask + [0] * pad
