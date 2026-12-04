"""Generate and verify 264-slot JEV ``verbalizer.json`` for ``Qwen/Qwen3.5-9B`` with JEV-35B parity."""

import hashlib
import json
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3.5-9B"
JEV35B_HEAD_URL = "https://huggingface.co/autotrust/JEV-35B/resolve/main/adapter_vllm/decision_head.json"
PROTOCOL = "jev27-bare-v1"
PROMPT_TAIL = "\n[decision]:"
SYS2_PREFIX = "Answer: ("


def build_verbalizer(out_path: Path) -> dict:
    """Verify exact 264/264 token parity with ``autotrust/JEV-35B`` and write canonical JSON."""
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    jev_head = json.loads(urllib.request.urlopen(JEV35B_HEAD_URL, timeout=30).read().decode("utf-8"))

    verbalizers: list[str] = jev_head["slots"]["verbalizers"]
    verbalizer_ids: list[int] = jev_head["verbalizer_ids"]
    ranges: dict[str, list[int]] = jev_head["slots"]["ranges"]

    assert len(verbalizers) == 264 and len(verbalizer_ids) == 264
    assert len(set(verbalizer_ids)) == 264
    assert ranges == {"noul": [0, 2], "score": [2, 8], "choice": [8, 264]}

    tail_ids = tok.encode(PROMPT_TAIL, add_special_tokens=False)
    ans_base = tok.encode(SYS2_PREFIX, add_special_tokens=False)
    ans_end = tok.encode(")", add_special_tokens=False)

    decoded_tokens = [tok.decode([vid]) for vid in verbalizer_ids]
    has_leading_space = [d.startswith(" ") for d in decoded_tokens]
    assert not any(has_leading_space), f"Unexpected leading spaces in JEV-35B IDs: {decoded_tokens[:10]}"

    raw_matches = 0
    spc_matches = 0
    for lab, dec, vid in zip(verbalizers, decoded_tokens, verbalizer_ids):
        assert lab == dec, f"Label/token string mismatch: {lab!r} != {dec!r} (id={vid})"
        if tok.encode(PROMPT_TAIL + lab, add_special_tokens=False) == tail_ids + [vid]:
            raw_matches += 1
        if tok.encode(PROMPT_TAIL + " " + lab, add_special_tokens=False) == tail_ids + [vid]:
            spc_matches += 1
        assert tok.encode(f"{SYS2_PREFIX}{lab})", add_special_tokens=False) == ans_base + [vid] + ans_end, (
            f"System-2 token alignment mismatch for {lab!r}"
        )

    assert raw_matches == 264, f"Expected 264/264 bare tail alignment, got {raw_matches}/264 (spc={spc_matches})"

    core = {
        "protocol": PROTOCOL,
        "model": MODEL_ID,
        "reference_head": "autotrust/JEV-35B",
        "prompt_tail": PROMPT_TAIL,
        "prompt_tail_ids": tail_ids,
        "value_prefix": "",
        "sys2_prefix": SYS2_PREFIX,
        "sys2_prefix_ids": ans_base,
        "ranges": ranges,
        "verbalizers": verbalizers,
        "verbalizer_ids": verbalizer_ids,
    }
    digest = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    payload = {
        **core,
        "sha256": digest,
        "checks": {
            "jev35b_id_parity": 264,
            "bare_tail_alignment": raw_matches,
            "spaced_tail_matches": spc_matches,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "verbalizer.json"
    result = build_verbalizer(target)
    print(
        f"Wrote {target} | parity=264/264 | bare_tail={result['checks']['bare_tail_alignment']}/264 "
        f"| noul={result['verbalizer_ids'][0:2]} | score={result['verbalizer_ids'][2:8]} "
        f"| choice_tail={result['verbalizers'][-4:]} | sha256={result['sha256'][:16]}..."
    )
