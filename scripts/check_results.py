"""Validate the linked README table against fixed run records, using only Python."""
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("dense", "rtn", "gptq", "wanda", "obc")


def check():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for size in ("0.5B", "1.5B", "3B"):
        row, = [line for line in text.splitlines() if line.startswith(f"| {size} |")]
        cells = re.findall(r"\[(\d+\.\d+)\]\((results/[\w.]+\.json)\)", row)
        for method, (display, path) in zip(METHODS, cells, strict=True):
            record = json.loads((ROOT / path).read_text(encoding="utf-8"))
            p, m = record["params"], record["metrics"]
            if record["method"] != method or record["model"].split("/")[-1] != f"Qwen2.5-{size}":
                raise ValueError(f"{path}: unexpected method or model")
            if (m["n_blocks"], m["block_size"], m["n_tokens"]) != (32, 2048, 65504):
                raise ValueError(f"{path}: unexpected evaluation length")
            if display != format(m["ppl"], ".2f") or not math.isclose(
                math.exp(m["nll"]), m["ppl"], rel_tol=1e-5
            ):
                raise ValueError(f"{path}: PPL mismatch")
            if method in ("rtn", "gptq") and (p["bits"], p["group_size"]) != (4, 128):
                raise ValueError(f"{path}: expected W4 g128")
            if method in ("wanda", "obc") and (p["sparsity"], p["structure"]) != (0.5, "unstructured"):
                raise ValueError(f"{path}: expected 50% unstructured")
        print(f"Qwen2.5-{size}: 5 linked results verified")


if __name__ == "__main__":
    check()
