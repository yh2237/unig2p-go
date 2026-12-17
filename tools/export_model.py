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
    # v0.3.0: additional languages
    {
        "name": "fr_ipa_standard",
        "text": "Bonjour, comment allez-vous aujourd'hui ?",
        "lang": "fr",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "de_ipa_standard",
        "text": "Guten Tag, wie geht es Ihnen heute?",
        "lang": "de",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "nl_ipa_standard",
        "text": "Hallo, hoe gaat het vandaag met je?",
        "lang": "nl",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "vi_ipa_standard",
        "text": "Xin chào, hôm nay bạn có khỏe không?",
        "lang": "vi",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "fi_ipa_standard",
        "text": "Hyvää päivää, mitä kuuluu tänään?",
        "lang": "fi",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "ro_ipa_standard",
        "text": "Bună ziua, ce mai faci astăzi?",
        "lang": "ro",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "sv_ipa_standard",
        "text": "God dag, hur mår du idag?",
        "lang": "sv",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "sw_ipa_standard",
        "text": "Habari za asubuhi, hujambo leo?",
        "lang": "sw",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "yue_ipa_standard",
        "text": "你好，今日天氣好好。",
        "lang": "yue",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "is_ipa_standard",
        "text": "Góðan dag, hvað segirðu í dag?",
        "lang": "is",
        "fmt": "ipa",
        "overrides": [],
    },
    # v0.3.0: lightweight normalization
    {
        "name": "en_norm_currency_time",
        "text": "It costs $12.50, about 25% off at 12:30 on 2026-12-05.",
        "lang": "en",
        "fmt": "arpabet",
        "overrides": [],
    },
    {
        "name": "en_norm_url_email",
        "text": "Contact test@example.com or visit https://example.com/a?b=1 for $1 or 3.14.",
        "lang": "en",
        "fmt": "ipa",
        "overrides": [],
    },
    {
        "name": "ja_norm_units",
        "text": "2026年12月5日に3.5km歩いて、50%引きで1,980円、連絡先はinfo@example.comです。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [],
    },
    {
        "name": "ja_norm_postal_phone",
        "text": "〒123-4567 と 090-1234-5678",
        "lang": "ja",
        "fmt": "kana",
        "overrides": [],
    },
    {
        "name": "zh_norm_currency",
        "text": "2026年12月5日，价格是1,980元，涨了25%。",
        "lang": "zh",
        "fmt": "pinyin",
        "overrides": [],
    },
    {
        "name": "ja_pron_override_norm",
        "text": "2026年12月5日に図書館へ行って、50%引きで本を買った。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [{"surface": "図書館", "reading": "ほんのいえ"}],
    },
    # v0.3.0: long-text chunking
    {
        "name": "ja_pron_long_chunk",
        "text": "今日はとてもいい天気なので、友達と一緒に公園へ行って、お弁当を食べながらゆっくり話しました。午後からは図書館に行って本を借り、夕方には駅前のカフェでコーヒーを飲みました。明日も晴れるといいですね。それから週末には家族と一緒に買い物に行く予定です。新しい映画も見たいし、美味しいレストランにも行きたいです。来月は旅行の計画も立てています。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [],
    },
    {
        "name": "ja_pron_long_chunk_override",
        "text": "今日はとてもいい天気なので、友達と一緒に図書館へ行って、お弁当を食べながらゆっくり話しました。午後からは図書館に行って本を借り、夕方には駅前のカフェでコーヒーを飲みました。明日も晴れるといいですね。それから週末には家族と一緒に買い物に行く予定です。新しい映画も見たいし、美味しいレストランにも行きたいです。来月は旅行の計画も立てています。",
        "lang": "ja",
        "fmt": "kana_pron",
        "overrides": [{"surface": "図書館", "reading": "ほんのいえ"}],
    },
    {
        "name": "en_arpabet_long_chunk",
        "text": "The quick brown fox jumps over the lazy dog, while the curious cat watches from the window. Good pronunciation models need careful handling of punctuation, numbers, and long sentences that exceed the encoder limit. This case verifies that automatic chunking preserves spaces and sentence boundaries.",
        "lang": "en",
        "fmt": "arpabet",
        "overrides": [],
    },
    {
        "name": "zh_pinyin_long_chunk",
        "text": "今天天气很好，我们一起去公园散步，带了午饭在草地上吃。下午去图书馆借了几本书，傍晚在车站附近的咖啡店喝了咖啡。明天如果还是晴天，就带家人一起去买东西。新电影也想去看看，好吃餐厅也想去试试。下个月还计划去旅行。",
        "lang": "zh",
        "fmt": "pinyin",
        "overrides": [],
    },
    {
        "name": "ko_ipa_long",
        "text": "안녕하세요. 오늘 날씨가 정말 좋네요. 친구들과 함께 공원에 가서 점심을 먹고 이야기를 나눴습니다. 오후에는 도서관에 가서 책을 빌렸고 저녁에는 집에서 음악을 들었습니다.",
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
        default=UNIG2P_ROOT / "runs" / "nar_v030" / "latest.pt",
        help="Training checkpoint containing the EMA state dict.",
    )
    ap.add_argument(
        "--onnx",
        type=Path,
        default=UNIG2P_ROOT / "out" / "unig2p-v0.3.0" / "unig2p.int8.onnx",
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
        default=REPO_ROOT / "out" / "model-v0.3.0",
        help="Output directory for model.safetensors and model.json.",
    )
    ap.add_argument(
        "--golden-out",
        type=Path,
        default=REPO_ROOT / "testdata" / "golden_v030.json",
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
    ap.add_argument(
        "--dtype",
        choices=("fp32", "int8", "f16"),
        default="fp32",
        help="Weight storage dtype: fp32 (default), int8 per-channel weights + F32 scales, or f16 2D linear weights.",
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


def is_compact_weight(name: str, tensor) -> bool:
    """2D linear/router matrices are eligible for compact storage (embedding stays F32)."""
    return tensor.ndim == 2 and name.endswith(".weight") and name != "emb.byte_emb.weight"


def quantize_int8_per_channel(weight):
    """Symmetric per-output-channel INT8 quantization with a float32 scale per row."""
    import torch

    w = weight.detach().to(device="cpu", dtype=torch.float32)
    max_abs = w.abs().amax(dim=1)
    scale = (max_abs / 127.0).clamp_min(1e-12)
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float32)


def build_export_tensors(tensors: dict, dtype: str) -> tuple[dict, dict]:
    """Return (safetensors payload dict, dequantized reference state dict for int8)."""
    import torch

    if dtype == "fp32":
        return {k: v.to(torch.float32).contiguous().clone() for k, v in tensors.items()}, {}

    exported: dict = {}
    dequant: dict = {}
    for name, tensor in tensors.items():
        if dtype == "int8" and is_compact_weight(name, tensor):
            q, scale = quantize_int8_per_channel(tensor)
            exported[name] = q.contiguous()
            exported[name + ".scale"] = scale.contiguous()
            dequant[name] = (q.to(torch.float32) * scale[:, None]).contiguous()
        elif dtype == "f16" and is_compact_weight(name, tensor):
            exported[name] = tensor.to(device="cpu", dtype=torch.float16).contiguous().clone()
        else:
            exported[name] = tensor.to(device="cpu", dtype=torch.float32).contiguous().clone()
    if dtype == "int8":
        for name, tensor in tensors.items():
            if name not in dequant:
                dequant[name] = tensor.to(device="cpu", dtype=torch.float32).contiguous().clone()
    return exported, dequant


def main() -> int:
    args = parse_args()
    for p in (args.checkpoint, args.onnx):
        if not p.is_file():
            raise SystemExit(f"error: input file not found: {p}")

    sys.path.insert(0, str(args.train_dir))
    import torch
    from safetensors.torch import save_file
    from unig2p_train.nar_model import NarConfig, UniG2PNarModel, ctc_greedy_decode

    onnx_spec, onnx_meta = load_onnx_metadata(args.onnx)
    if args.spec.is_file():
        disk_spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if disk_spec != onnx_spec:
            print(f"warning: {args.spec} differs from ONNX metadata unig2p.spec; using ONNX metadata", file=sys.stderr)

    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    for key in ("cfg", "ema"):
        if key not in ckpt:
            raise SystemExit(f"error: checkpoint is missing {key!r}: {args.checkpoint}")
    raw_cfg = ckpt["cfg"]
    defaults = asdict(NarConfig())
    cfg_dict = {**defaults, **vars(raw_cfg)}
    cfg_dict = {k: cfg_dict[k] for k in defaults}
    meta_cfg = onnx_meta.get("nar_config")
    meta_cfg_dict = meta_cfg if isinstance(meta_cfg, dict) else {}
    diffs = {}
    for k in sorted(set(cfg_dict) | set(meta_cfg_dict)):
        onnx_val = meta_cfg_dict[k] if k in meta_cfg_dict else defaults.get(k)
        if cfg_dict.get(k) != onnx_val:
            diffs[k] = {"checkpoint": cfg_dict.get(k), "onnx": onnx_val}
    if diffs:
        raise SystemExit(f"error: checkpoint EMA config does not match ONNX meta.nar_config: {diffs}")
    cfg = NarConfig(**cfg_dict)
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

    expected_shapes = {
        "emb.byte_emb.weight": (int(cfg.enc_vocab), int(cfg.d_model) // 2),
        "layers.0.qkv.weight": (int(cfg.d_model) * 3, int(cfg.d_model)),
        "upsample_proj.weight": (int(cfg.upsample) * int(cfg.d_refiner), int(cfg.d_model)),
        "ctc_head.weight": (int(cfg.dec_vocab), int(cfg.d_refiner)),
    }
    if "layers.1.ffn.e_fc1.0.weight" in tensors:
        expected_shapes["layers.1.ffn.e_fc1.0.weight"] = (int(cfg.d_expert), int(cfg.d_model))
    for key, shape in expected_shapes.items():
        if key in tensors and tuple(tensors[key].shape) != shape:
            raise SystemExit(f"error: unexpected shape for {key}: {tuple(tensors[key].shape)} != {shape}")

    exported, dequant_sd = build_export_tensors(tensors, args.dtype)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    safetensors_path = args.out_dir / "model.safetensors"
    fd, tmp_st = tempfile.mkstemp(dir=str(args.out_dir), prefix="model.", suffix=".safetensors.tmp")
    os.close(fd)
    try:
        save_file(exported, tmp_st)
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
    sample_keys = [
        "emb.byte_emb.weight",
        "layers.0.qkv.weight",
        "layers.1.ffn.e_fc1.0.weight",
        "upsample_proj.weight",
        "ctc_head.weight",
    ]
    sample = {k: list(exported[k].shape) for k in sample_keys if k in exported}
    print(f"exported: {safetensors_path}")
    print(f"model_json: {model_json_path}")
    print(f"dtype: {args.dtype}")
    print(f"safetensors_bytes: {safetensors_path.stat().st_size}")
    print(f"tensors: {len(exported)}")
    print(f"sample_shapes: {json.dumps(sample)}")
    print(f"checkpoint_sha256: {checkpoint_sha}")
    print(f"safetensors_sha256: {safetensors_sha}")

    if args.skip_golden:
        return 0

    sys.path.insert(0, str(args.runtime_dir))
    import numpy as np
    from unig2p_ort import OverrideRule, UniG2POnnx

    class TorchReferenceEngine(UniG2POnnx):
        """Reuse the Python runtime's normalization/chunking/repair with PyTorch weights."""

        def __init__(self, base_engine, torch_model):
            self.__dict__.update(base_engine.__dict__)
            self.torch_model = torch_model

        def generate_ids(self, text, lang, fmt, overrides=None, max_len=None, repeat_guard=True):
            src = self._encode_input(text, lang, fmt, overrides=overrides)
            with torch.inference_mode():
                logits, _, _ = self.torch_model(torch.from_numpy(src).to(torch.int64))
            raw_ids = logits[0].argmax(dim=-1).tolist()
            return [self.dec_bos] + ctc_greedy_decode(raw_ids, blank_id=self.dec_pad) + [self.dec_eos]

    engine = UniG2POnnx.from_file(args.onnx)
    if engine.spec != onnx_spec or engine.meta != onnx_meta:
        raise SystemExit("error: runtime metadata differs from ONNX metadata")

    model = UniG2PNarModel(cfg)
    model.load_state_dict(ema, strict=True)
    model.eval().cpu()
    torch_engine = TorchReferenceEngine(engine, model)

    # Always include a compact INT8-weight reference so tests can verify the Go
    # INT8 loader independently from the published ONNX dynamic INT8 model.
    if args.dtype == "int8":
        q8_dequant = dequant_sd
    else:
        _, q8_dequant = build_export_tensors(tensors, "int8")
    q8_model = UniG2PNarModel(cfg)
    q8_model.load_state_dict(q8_dequant, strict=True)
    q8_model.eval().cpu()
    q8_engine = TorchReferenceEngine(engine, q8_model)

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

            # Raw single-pass IDs (matches Go GenerateIDs, which performs NFC only).
            fp32_ids = torch_engine.generate_ids(text, lang, fmt, overrides=overrides)
            # Full Python runtime pipeline: normalization + chunking + ARPAbet repair.
            fp32_text = torch_engine.predict(text, lang, fmt, overrides=overrides)
            int8_ids = engine.generate_ids(text, lang, fmt, overrides=overrides)
            int8_text = engine.predict(text, lang, fmt, overrides=overrides)

            q8_ids = None
            q8_text = None
            if q8_engine is not None:
                q8_ids = q8_engine.generate_ids(text, lang, fmt, overrides=overrides)
                q8_text = q8_engine.predict(text, lang, fmt, overrides=overrides)

            if not fp32_text or not int8_text:
                empty += 1
            if fp32_ids != int8_ids:
                mismatches += 1
                print(
                    f"mismatch: {case['name']}: fp32_ids={fp32_ids} int8_ids={int8_ids}",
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
                    "q8_ids": [int(x) for x in q8_ids] if q8_ids is not None else None,
                    "q8_text": q8_text,
                }
            )

    golden = {
        "format": GOLDEN_FORMAT,
        "model_format": MODEL_FORMAT,
        "model_dtype": args.dtype,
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
