#!/usr/bin/env python3
"""Export UniG2P-NAR EMA weights to safetensors and generate golden fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIG2P_ROOT = Path(r"D:\project\unig2p")

MODEL_FORMAT = "unig2p-go-model-v1"
GOLDEN_FORMAT = "unig2p-go-golden-v1"

CASES = [
    {
        "name": "ja_kana_simple",
        "text": "今日はいい天気ですね。",
        "lang": "ja",
        "fmt": "kana",
        "overrides": [],
    },
    {
        "name": "ja_pron_simple",
        "text": "今日はいい天気ですね。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [],
    },
    {
        "name": "ja_pron_library",
        "text": "今日は図書館に行く。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [],
    },
    {
        "name": "ja_kana_date",
        "text": "2026年12月5日の価格は1,980円です。",
        "lang": "ja",
        "fmt": "kana",
        "overrides": [],
    },
    {
        "name": "ja_pron_date",
        "text": "2026年12月15日に3冊買った。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [],
    },
    {
        "name": "ja_pron_code_switch",
        "text": "OpenAIのChatGPTとPython",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [],
    },
    {
        "name": "ja_pron_override_library",
        "text": "今日は図書館に行く。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [{"surface": "図書館", "reading": "ほんのいえ"}],
    },
    {
        "name": "ja_pron_override_names",
        "text": "足立レイと重音テトが話す。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [
            {"surface": "足立レイ", "reading": "あだちれい"},
            {"surface": "重音テト", "reading": "かさねてと"},
        ],
    },
    {
        "name": "ja_pron_long",
        "text": "今日はとてもいい天気なので、友達と一緒に公園へ行って、お弁当を食べながらゆっくり話しました。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [],
    },
    {
        "name": "ja_kana_past",
        "text": "昨日、学校へ行った。",
        "lang": "ja",
        "fmt": "kana",
        "overrides": [],
    },
    {
        "name": "ja_accent",
        "text": "橋の端で箸を落とした。",
        "lang": "ja",
        "fmt": "kana_accent",
        "overrides": [],
    },
    {
        "name": "en_arpabet_standard",
        "text": "This is a test message in English.",
        "lang": "en",
        "fmt": "arpabet",
        "overrides": [],
    },
    {
        "name": "en_arpabet_pangram",
        "text": "The quick brown fox jumps over the lazy dog.",
        "lang": "en",
        "fmt": "arpabet",
        "overrides": [],
    },
    {
        "name": "en_arpabet_override",
        "text": "PyTorch and Zundamon.",
        "lang": "en",
        "fmt": "arpabet",
        "overrides": [{"surface": "Zundamon", "reading": "Z AH0 N D AE1 M AH0 N"}],
    },
    {
        "name": "en_ipa",
        "text": "He read the book yesterday.",
        "lang": "en",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "zh_pinyin_polyphone",
        "text": "中国银行行长出席会议。",
        "lang": "zh",
        "fmt": "pinyin",
        "overrides": [],
    },
    {
        "name": "zh_pinyin_polyphone_travel",
        "text": "银行行长去重庆旅行。",
        "lang": "zh",
        "fmt": "pinyin",
        "overrides": [],
    },
    {
        "name": "zh_pinyin_punctuation",
        "text": "这是一条中文测试信息。",
        "lang": "zh",
        "fmt": "pinyin",
        "overrides": [],
    },
    {
        "name": "zh_pinyin_override",
        "text": "银行在重庆。",
        "lang": "zh",
        "fmt": "pinyin",
        "overrides": [{"surface": "银行", "reading": "yin2 hang2"}],
    },
    {
        "name": "es_ipa_standard",
        "text": "Este es un mensaje de prueba en español.",
        "lang": "es",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "es_ipa_greeting",
        "text": "Buenos días, ¿cómo estás?",
        "lang": "es",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "pt_ipa_standard",
        "text": "Esta é uma mensagem de teste em português.",
        "lang": "pt",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "pt_ipa_greeting",
        "text": "Bom dia, como você está?",
        "lang": "pt",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "ko_ipa",
        "text": "안녕하세요. 오늘 날씨가 좋네요.",
        "lang": "ko",
        "fmt": "ipa",
        "overrides": [],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=UNIG2P_ROOT / "runs" / "nar_v2_prod" / "latest.pt",
        help="Training checkpoint containing the EMA state dict.",
    )
    ap.add_argument(
        "--onnx",
        type=Path,
        default=UNIG2P_ROOT / "out" / "unig2p-v0.1.0" / "unig2p.int8.onnx",
        help="Published INT8 ONNX model with unig2p.spec and unig2p.meta metadata.",
    )
    ap.add_argument(
        "--spec",
        type=Path,
        default=UNIG2P_ROOT / "spec" / "spec.json",
        help="Optional spec.json used to cross-check the ONNX metadata.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "out" / "model-v0.1.0",
        help="Output directory for model.safetensors and model.json.",
    )
    ap.add_argument(
        "--golden-out",
        type=Path,
        default=REPO_ROOT / "testdata" / "golden.json",
        help="Output path for golden fixtures.",
    )
    ap.add_argument(
        "--train-dir",
        type=Path,
        default=UNIG2P_ROOT / "train",
        help="Directory containing the unig2p_train package.",
    )
    ap.add_argument(
        "--runtime-dir",
        type=Path,
        default=UNIG2P_ROOT / "runtime" / "python",
        help="Directory containing unig2p_ort.py.",
    )
    ap.add_argument("--skip-golden", action="store_true", help="Only export the model files.")
    return ap.parse_args()


def load_onnx_metadata(onnx_path: Path) -> tuple[dict, dict]:
    import onnx

    proto = onnx.load(str(onnx_path))
    props = {p.key: p.value for p in proto.metadata_props}
    for key in ("unig2p.spec", "unig2p.meta"):
        if key not in props:
            raise SystemExit(f"error: ONNX metadata is missing {key!r}: {onnx_path}")
    return json.loads(props["unig2p.spec"]), json.loads(props["unig2p.meta"])


def main() -> int:
    args = parse_args()
    for p in (args.checkpoint, args.onnx):
        if not p.is_file():
            raise SystemExit(f"error: input file not found: {p}")

    sys.path.insert(0, str(args.train_dir))
    import torch
    from safetensors.torch import save_file
    from unig2p_train.nar_model import UniG2PNarModel, ctc_greedy_decode

    onnx_spec, onnx_meta = load_onnx_metadata(args.onnx)
    if args.spec.is_file():
        disk_spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if disk_spec != onnx_spec:
            print(f"warning: {args.spec} differs from ONNX metadata unig2p.spec; using ONNX metadata", file=sys.stderr)

    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    for key in ("cfg", "ema"):
        if key not in ckpt:
            raise SystemExit(f"error: checkpoint is missing {key!r}: {args.checkpoint}")
    cfg = ckpt["cfg"]
    cfg_dict = asdict(cfg)
    meta_cfg = onnx_meta.get("nar_config")
    if cfg_dict != meta_cfg:
        diffs = {
            k: {"checkpoint": cfg_dict.get(k), "onnx": (meta_cfg or {}).get(k)}
            for k in sorted(set(cfg_dict) | set(meta_cfg or {}))
            if cfg_dict.get(k) != (meta_cfg or {}).get(k)
        }
        raise SystemExit(f"error: checkpoint EMA config does not match ONNX meta.nar_config: {diffs}")
    if onnx_meta.get("arch") != "nar_ctc":
        raise SystemExit(f"error: expected ONNX meta.arch == 'nar_ctc', got {onnx_meta.get('arch')!r}")

    ema = ckpt["ema"]
    if not isinstance(ema, dict):
        raise SystemExit("error: checkpoint 'ema' is not a state dict")

    reference = UniG2PNarModel(cfg)
    ref_sd = reference.state_dict()
    if set(ema.keys()) != set(ref_sd.keys()):
        missing = sorted(set(ref_sd.keys()) - set(ema.keys()))
        extra = sorted(set(ema.keys()) - set(ref_sd.keys()))
        raise SystemExit(f"error: EMA state dict keys differ from model: missing={missing[:10]} extra={extra[:10]}")
    for key, ref_tensor in ref_sd.items():
        if tuple(ema[key].shape) != tuple(ref_tensor.shape):
            raise SystemExit(
                f"error: shape mismatch for {key}: checkpoint {tuple(ema[key].shape)} vs model {tuple(ref_tensor.shape)}"
            )

    tensors = {
        key: ema[key].detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
        for key in ref_sd.keys()
    }
    if len(tensors) != len(ref_sd):
        raise SystemExit(f"error: exported tensor count {len(tensors)} != expected {len(ref_sd)}")
    sample_shapes = {
        "emb.byte_emb.weight": (288, 192),
        "layers.0.qkv.weight": (1152, 384),
        "layers.1.ffn.e_fc1.0.weight": (768, 384),
        "upsample_proj.weight": (1536, 384),
        "ctc_head.weight": (512, 256),
    }
    for key, shape in sample_shapes.items():
        if tuple(tensors[key].shape) != shape:
            raise SystemExit(f"error: unexpected shape for {key}: {tuple(tensors[key].shape)} != {shape}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = args.out_dir / "model.safetensors"
    fd, tmp_st = tempfile.mkstemp(dir=str(args.out_dir), prefix="model.", suffix=".safetensors.tmp")
    os.close(fd)
    try:
        save_file(tensors, tmp_st)
        os.replace(tmp_st, safetensors_path)
    except BaseException:
        try:
            os.unlink(tmp_st)
        except OSError:
            pass
        raise

    model_json = {"format": MODEL_FORMAT, "spec": onnx_spec, "meta": onnx_meta}
    model_json_path = args.out_dir / "model.json"
    write_text_atomic(model_json_path, json.dumps(model_json, ensure_ascii=False, indent=2) + "\n")

    checkpoint_sha = sha256_file(args.checkpoint)
    safetensors_sha = sha256_file(safetensors_path)
    sample = {k: list(t.shape) for k, t in tensors.items() if k in sample_shapes}
    print(f"exported: {safetensors_path}")
    print(f"model_json: {model_json_path}")
    print(f"tensors: {len(tensors)}")
    print(f"sample_shapes: {json.dumps(sample)}")
    print(f"checkpoint_sha256: {checkpoint_sha}")
    print(f"safetensors_sha256: {safetensors_sha}")

    if args.skip_golden:
        return 0

    sys.path.insert(0, str(args.runtime_dir))
    import numpy as np
    from unig2p_ort import OverrideRule, UniG2POnnx

    engine = UniG2POnnx.from_file(args.onnx)
    if engine.spec != onnx_spec or engine.meta != onnx_meta:
        raise SystemExit("error: runtime metadata differs from ONNX metadata")

    model = UniG2PNarModel(cfg)
    model.load_state_dict(ema, strict=True)
    model.eval().cpu()

    golden_cases = []
    mismatches = 0
    empty = 0
    with torch.inference_mode():
        for case in CASES:
            text = case["text"]
            lang = case["lang"]
            fmt = case["fmt"]
            overrides = [OverrideRule(o["surface"], o["reading"]) for o in case["overrides"]]
            if lang not in engine.langs:
                raise SystemExit(f"error: unknown lang {lang!r} in case {case['name']}")
            if fmt not in engine.formats:
                raise SystemExit(f"error: unknown fmt {fmt!r} in case {case['name']}")

            src = engine._encode_input(text, lang, fmt, overrides=overrides)
            if src.shape[1] >= engine.enc_max_len:
                print(f"warning: case {case['name']} uses {src.shape[1]} encoder slots", file=sys.stderr)
            logits, _, _ = model(torch.from_numpy(src).to(torch.int64))
            raw_ids = logits[0].argmax(dim=-1).tolist()
            fp32_ids = [engine.dec_bos] + ctc_greedy_decode(raw_ids, blank_id=engine.dec_pad) + [engine.dec_eos]
            fp32_text = engine._decode_ids(fp32_ids)

            int8_ids = engine.generate_ids(text, lang, fmt, overrides=overrides)
            int8_text = engine._decode_ids(int8_ids)

            if not fp32_text or not int8_text:
                empty += 1
            if fp32_ids != int8_ids:
                mismatches += 1
                print(
                    f"mismatch: {case['name']}: fp32={fp32_text!r} int8={int8_text!r}",
                    file=sys.stderr,
                )
            golden_cases.append(
                {
                    "name": case["name"],
                    "text": text,
                    "lang": lang,
                    "fmt": fmt,
                    "overrides": case["overrides"],
                    "fp32_ids": [int(x) for x in fp32_ids],
                    "fp32_text": fp32_text,
                    "int8_ids": [int(x) for x in int8_ids],
                    "int8_text": int8_text,
                }
            )

    golden = {
        "format": GOLDEN_FORMAT,
        "model_format": MODEL_FORMAT,
        "model_sha256": safetensors_sha,
        "cases": golden_cases,
    }
    write_text_atomic(args.golden_out, json.dumps(golden, ensure_ascii=False, indent=2) + "\n")
    print(f"golden: {args.golden_out}")
    print(f"golden_cases: {len(golden_cases)}")
    print(f"fp32_int8_mismatches: {mismatches}")
    print(f"empty_outputs: {empty}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
