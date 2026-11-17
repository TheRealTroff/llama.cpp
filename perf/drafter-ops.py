#!/usr/bin/env python3
"""drafter-ops.py <metalprof server.log> [...] - the drafter's (m2) per-round GPU time by component.

Input: llama-server logs run with GGML_METAL_PROFILE=1 (one encoder per op: serialized GPU time, shares and
per-call us, not wall). Rows with more than 16 columns are the prompt-time injection of the context into the
drafter window and are listed apart. Rounds = the drafter's lm_head call count at decode width.
"""
import re, sys

PAT = re.compile(r'ggml_metal_prof:\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s+(m\d) (\S+)\s+(\S+)\s+s0=\[([\d,]+)\] s1=\[([\d,]+)\] dst=\[([\d,]+)\]')
ORDER = ["output head", "ffn up/gate/down", "attention q/k/v/o", "flash_attn", "fc (feature fusion)", "bridge (bf16)", "top-k", "small ops"]


def kind(op, typ, s0):
    if op == "MUL_MAT":
        if s0[1] > 100000: return "output head"
        if 17408 in s0[:2]: return "ffn up/gate/down"
        if s0[0] == 25600: return "fc (feature fusion)"
        if typ == "bf16": return "bridge (bf16)"
        return "attention q/k/v/o"
    if op == "FLASH_ATTN_EXT": return "flash_attn"
    if op == "TOP_K": return "top-k"
    return "small ops"


for path in sys.argv[1:]:
    rows = set()
    for line in open(path, errors="replace"):
        m = PAT.search(line)
        if m and m.group(4) == "m2":
            rows.add((float(m.group(1)), int(m.group(2)), m.group(5), m.group(6), tuple(int(x) for x in m.group(7).split(",")), tuple(int(x) for x in m.group(8).split(","))))
    heads = [r for r in rows if kind(r[2], r[3], r[4]) == "output head"]
    rounds = max(r[1] for r in heads)
    per, n_ops, prompt, prompt_ops, head_fmt = {}, {}, 0.0, 0, ""
    for ms, cnt, op, typ, s0, s1 in rows:
        cols = s1[1] if op in ("MUL_MAT",) else (s0[1] if op == "TOP_K" else 0)
        wide = (op == "MUL_MAT" and cols > 16) or (op != "MUL_MAT" and len(s0) > 2 and s0[2] > 64) or (op != "MUL_MAT" and s0[1] > 64 and op not in ("TOP_K", "SET_ROWS", "FLASH_ATTN_EXT", "GET_ROWS"))
        if wide or cnt < rounds // 2:
            prompt += ms; prompt_ops += cnt
            continue
        k = kind(op, typ, s0)
        if k == "output head": head_fmt = typ
        per[k] = per.get(k, 0.0) + ms / rounds
        n_ops[k] = n_ops.get(k, 0) + cnt / rounds
    tot = sum(per.values())
    print(f"{path.split('/')[-1]}: {rounds} rounds, drafter serialized GPU {tot:.2f} ms/round, head = {head_fmt}; prompt-time injection {prompt:.0f} ms total ({prompt_ops} ops)")
    for k in ORDER:
        if k in per:
            print(f"  {k:<22} {per[k]:6.2f} ms  {100 * per[k] / tot:5.1f}%  {n_ops[k]:6.1f} ops/round")
