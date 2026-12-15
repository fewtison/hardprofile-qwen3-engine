import base64
import concurrent.futures
import dataclasses
import hashlib
import inspect
import json
import os
import re
import subprocess
import tempfile
import time
import zlib

import numpy as np
import runpod
import soundfile as sf
import torch
from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from qwen_tts import Qwen3TTSModel

MODEL_ID = "siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
LOCAL_MODEL_DIR = "/app/model_weights"
RAW_VOICE_ENC_PATH = "/app/voice_sample.enc"
BUNDLE_ENC_PATH = "/app/voice_bundle.enc"

_OGO_KEEP_STEMS = {
    "много", "немного", "премного", "намного", "понемного",
    "строго", "нестрого", "престрого",
    "дорого", "недорого", "втридорога",
    "полого", "убого", "отлого", "сухоного", "кривоного", "босоного",
    "лого", "иго", "благо", "танго", "манго", "конго", "лего", "эго", "ого",
    "бого", "синагого", "педагого", "демагого",
}


def aes_decrypt(enc_bytes: bytes, key_hex: str) -> bytes:
    key = bytes.fromhex(key_hex.strip())
    iv, ct = enc_bytes[:16], enc_bytes[16:]
    dec = Cipher(algorithms.AES(key), modes.CBC(iv)).decryptor()
    padded = dec.update(ct) + dec.finalize()
    unp = sym_padding.PKCS7(128).unpadder()
    return unp.update(padded) + unp.finalize()


def prepare_qwen_ru_text(raw: str) -> str:
    """Russian G2P normalizer for Qwen3-TTS: fixes literal '-оГо/-еГо' & 'чт' splits while keeping accents."""
    if not raw:
        return ""
    t = raw.replace("*", "").strip()
    t = t.replace("\u0422\u0430\u0301\u043d\u0433\u0438\u043d\u0441", "\u0422\u0430\u0301\u043d\u0433\u0435\u043d\u0441")
    t = t.replace("\u0442\u0430\u0301\u043d\u0433\u0438\u043d\u0441", "\u0442\u0430\u0301\u043d\u0433\u0435\u043d\u0441")
    t = t.replace("\u0422\u0430\u043d\u0433\u0438\u043d\u0441", "\u0422\u0430\u043d\u0433\u0435\u043d\u0441")
    t = t.replace("\u0442\u0430\u043d\u0433\u0438\u043d\u0441", "\u0442\u0430\u043d\u0433\u0435\u043d\u0441")

    def _fix_word(m):
        w = m.group(0)
        plain = w.replace("\u0301", "").lower()

        if plain in ("сегодня", "сегодняшний", "сегодняшнего", "сегодняшнему", "сегодняшним", "сегодняшнем"):
            w = re.sub(r"(?i)([еЕ]\u0301?)г([оО]\u0301?дн)", r"\1в\2", w)
            plain = w.replace("\u0301", "").lower()
        if plain == "итого":
            return re.sub(r"(?i)г([оО]\u0301?)$", r"в\1", w)
        if plain in ("что", "чтобы", "чтоб", "ничто", "кое-что"):
            return re.sub(r"(?i)^чт", lambda cm: ("Шт" if cm.group(0)[0].isupper() else "шт"), w)
        if plain in (
            "его", "того", "кого", "чего", "него", "сего", "моего", "твоего", "своего",
            "нашего", "вашего", "этого", "всего", "одного", "никого", "ничего",
            "кого-то", "чего-то", "какого-то", "какого-нибудь",
        ):
            return re.sub(r"(?i)([оОеЕ]\u0301?)г([оО]\u0301?)(?=$|-)", r"\1в\2", w)

        if plain in _OGO_KEEP_STEMS:
            return w

        if len(plain) >= 5 and re.search(r"[ое]го$", plain):
            return re.sub(r"(?i)([оОеЕ]\u0301?)г([оО]\u0301?)$", r"\1в\2", w)
        return w

    t = re.sub(r"[А-Яа-яЁё\u0301]+(?:-[А-Яа-яЁё\u0301]+)*", _fix_word, t)
    if t and t[-1] not in ".!?;:…":
        t = t + "."
    return t


def trim_trailing_dead_air(arr: np.ndarray, sr: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32).squeeze()
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    hop = max(1, int(0.020 * sr))
    n_f = len(arr) // hop
    if n_f < 8:
        return arr
    frames = arr[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    pk = float(np.max(rms)) if len(rms) else 0.0
    if pk < 0.008:
        return arr
    thr = max(0.004, pk * 0.045)
    act = np.where(rms >= thr)[0]
    if len(act) == 0:
        return arr
    end_sample = min(len(arr), (int(act[-1]) + 1) * hop + int(0.18 * sr))
    return arr[:end_sample]


def encode_audio_bytes(wav_arr, in_sr: int, out_fmt: str = "mp3_44100_192") -> bytes:
    """Clean, natural studio baritone mastering WITHOUT atempo WSOLA phase smearing!"""
    arr = wav_arr
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().float().numpy()
    arr = trim_trailing_dead_air(arr, int(in_sr))

    ram_root = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.TemporaryDirectory(dir=ram_root) as tmpd:
        in_wav = os.path.join(tmpd, "raw.wav")
        sf.write(in_wav, arr, int(in_sr), subtype="FLOAT")

        # Pure phase-clean analog-style studio baritone chain (NO atempo WSOLA!)
        af_chain = (
            "highpass=f=35,"
            "equalizer=f=112:t=q:w=1.1:g=1.6,"
            "acompressor=threshold=-20dB:ratio=1.8:attack=18:release=180:makeup=1.5dB,"
            "alimiter=limit=0.93"
        )

        if out_fmt.startswith("wav"):
            out_wav = os.path.join(tmpd, "out_44k.wav")
            rc = subprocess.call(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", in_wav, "-af", af_chain, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            if rc != 0 or not os.path.isfile(out_wav):
                subprocess.run(
                    ["ffmpeg", "-y", "-loglevel", "error", "-i", in_wav, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", out_wav],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            return open(out_wav, "rb").read()

        out_mp3 = os.path.join(tmpd, "out_44k.mp3")
        rc = subprocess.call(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", in_wav, "-af", af_chain, "-ar", "44100", "-ac", "1", "-b:a", "192k", out_mp3],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if rc != 0 or not os.path.isfile(out_mp3):
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", in_wav, "-ar", "44100", "-ac", "1", "-b:a", "192k", out_mp3],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        return open(out_mp3, "rb").read()


def _extract_energetic_voiced_chunks(wav: np.ndarray, sr: int) -> list:
    hop = int(0.025 * sr)
    n_f = len(wav) // hop
    if n_f < 10:
        return [wav]
    frames = wav[: n_f * hop].reshape(n_f, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    rough_voiced = rms[rms > 0.008]
    if len(rough_voiced) < 8:
        return [wav]
    e_thr = max(0.014, float(np.percentile(rough_voiced, 32)))
    mask = rms >= e_thr
    padded_mask = mask.copy()
    for i in range(1, n_f - 1):
        if mask[i - 1] or mask[i + 1]:
            padded_mask[i] = True
    active_wav = frames[padded_mask].reshape(-1)
    if len(active_wav) < int(2.5 * sr):
        active_wav = wav

    chunk_len = int(5.5 * sr)
    step_len = int(4.0 * sr)
    chunks = []
    for start in range(0, max(1, len(active_wav) - int(2.2 * sr)), step_len):
        seg = active_wav[start : start + chunk_len].copy()
        if len(seg) >= int(2.2 * sr):
            pk = float(np.max(np.abs(seg)))
            if pk > 0.02:
                seg = seg * (0.85 / pk)
            chunks.append(seg)
        if len(chunks) >= 6:
            break
    return chunks if chunks else [active_wav]


print("[HardProfile Worker v4.6_tensor_turbo] Booting Qwen3-TTS Natural Baritone...", flush=True)
t_boot = time.time()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

VOICE_KEY_HEX = os.environ.get("HP_VOICE_KEY", "").strip()
if len(VOICE_KEY_HEX) != 64:
    raise RuntimeError("Missing HP_VOICE_KEY in RunPod environment")

use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
model_dtype = torch.bfloat16 if use_bf16 else torch.float16
load_src = LOCAL_MODEL_DIR if os.path.isfile(os.path.join(LOCAL_MODEL_DIR, "config.json")) else MODEL_ID

try:
    TTS_MODEL = Qwen3TTSModel.from_pretrained(load_src, device_map="cuda:0", dtype=model_dtype, attn_implementation="sdpa")
except Exception:
    TTS_MODEL = Qwen3TTSModel.from_pretrained(load_src, device_map="cuda:0", dtype=model_dtype)

try:
    TTS_MODEL.model.eval()
except Exception:
    pass

GEN_SIG = inspect.signature(TTS_MODEL.generate_voice_clone).parameters
HAS_VAR_KW = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in GEN_SIG.values())


def _filter_gen_kwargs(cand_kw: dict) -> dict:
    if HAS_VAR_KW:
        return cand_kw
    return {k: v for k, v in cand_kw.items() if k in GEN_SIG}


_ram_dir = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()
with tempfile.TemporaryDirectory(dir=_ram_dir) as _boot_tmp:
    if os.path.isfile(RAW_VOICE_ENC_PATH):
        _raw_audio = aes_decrypt(open(RAW_VOICE_ENC_PATH, "rb").read(), VOICE_KEY_HEX)
        REF_SHA = hashlib.sha256(_raw_audio).hexdigest()[:16]
        _in_p = os.path.join(_boot_tmp, "in_voice.m4a")
        _w24_p = os.path.join(_boot_tmp, "full_24k.wav")
        open(_in_p, "wb").write(_raw_audio)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", _in_p, "-t", "90", "-af", "highpass=f=35,alimiter=limit=0.93", "-ar", "24000", "-ac", "1", "-c:a", "pcm_f32le", _w24_p],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        _full_wav, _sr = sf.read(_w24_p, dtype="float32")
    else:
        _b_raw = zlib.decompress(aes_decrypt(open(BUNDLE_ENC_PATH, "rb").read(), VOICE_KEY_HEX))
        _b_obj = json.loads(_b_raw.decode("utf-8"))
        REF_SHA = _b_obj["voice_sha256"]
        _w24_p = os.path.join(_boot_tmp, "bundle_24k.wav")
        open(_w24_p, "wb").write(base64.b64decode(_b_obj["wav_b64"]))
        _full_wav, _sr = sf.read(_w24_p, dtype="float32")

    if _full_wav.ndim > 1:
        _full_wav = _full_wav.mean(axis=1)
    _chunks = _extract_energetic_voiced_chunks(np.asarray(_full_wav, dtype=np.float32), int(_sr))
    REF_DUR = round(sum(len(c) for c in _chunks) / float(_sr), 2)
    NUM_CHUNKS = len(_chunks)

    _items = []
    with torch.inference_mode():
        for idx_c, ch_arr in enumerate(_chunks):
            ch_p = os.path.join(_boot_tmp, f"ch_{idx_c}.wav")
            sf.write(ch_p, ch_arr, int(_sr), subtype="PCM_16")
            it_list = TTS_MODEL.create_voice_clone_prompt(
                ref_audio=ch_p,
                x_vector_only_mode=True,
            )
            _items.append(it_list[0])

    _embs = torch.stack([it.ref_spk_embedding.detach().float() for it in _items], dim=0)
    _orig_norm = _embs.norm(dim=-1).mean()
    _mean_dir = torch.nn.functional.normalize(_embs.mean(dim=0), dim=-1)
    _mean_emb = (_mean_dir * _orig_norm).to(_items[0].ref_spk_embedding.dtype)

    try:
        VOICE_PROMPT = [dataclasses.replace(_items[0], ref_spk_embedding=_mean_emb)]
    except Exception:
        _items[0].ref_spk_embedding = _mean_emb
        VOICE_PROMPT = [_items[0]]

GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(
    f"[HardProfile Worker v4.6_tensor_turbo] Ready in {time.time() - t_boot:.1f}s | "
    f"GPU: {GPU_NAME} | Natural Baritone G2P (no atempo, T=0.40/0.36) over {NUM_CHUNKS} chunks",
    flush=True,
)


_ENC_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def synth_batch_tensor_baritone(
    raw_texts: list,
    take_idx: int = 0,
    t_main: float = 0.40,
    t_sub: float = 0.36,
    tp: float = 0.84,
) -> tuple:
    """
    True GPU Tensor-Batched Baritone Synthesis (6 phrases in 1 forward pass = 5x-6x faster & cheaper!):
    • Preserves Speaker-Only x-vector averaged embedding + Russian G2P ('-ово/-ево')
    • Passes explicit baritone lock kwargs (non_streaming_mode=True, T=0.40/0.36, top_p=0.84) to batch!
    """
    clean_list = [prepare_qwen_ru_text(str(x)) for x in raw_texts]
    clean_list = [c if c else "." for c in clean_list]
    n_items = len(clean_list)

    h_seed = int(hashlib.md5("||".join(clean_list).encode("utf-8")).hexdigest()[:6], 16)
    seed = 40600 + (h_seed % 10000) + int(take_idx) * 7919
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    max_chars = max(len(c) for c in clean_list)
    max_toks = min(380, max(85, int(max_chars * 2.15) + 48))

    full_kw = _filter_gen_kwargs({
        "non_streaming_mode": True,
        "do_sample": True,
        "temperature": float(t_main),
        "top_p": float(tp),
        "top_k": 30,
        "repetition_penalty": 1.05,
        "subtalker_dosample": True,
        "subtalker_temperature": float(t_sub),
        "subtalker_top_p": float(tp),
        "subtalker_top_k": 30,
        "max_new_tokens": max_toks,
    })
    min_kw = _filter_gen_kwargs({
        "non_streaming_mode": True,
        "temperature": float(t_main),
        "top_p": float(tp),
        "max_new_tokens": max_toks,
    })

    langs = ["Russian"] * n_items

    with torch.inference_mode():
        if n_items > 1:
            for vp_arg in (VOICE_PROMPT, VOICE_PROMPT * n_items):
                try:
                    wavs, sr = TTS_MODEL.generate_voice_clone(
                        text=clean_list,
                        language=langs,
                        voice_clone_prompt=vp_arg,
                        **full_kw,
                    )
                    if len(wavs) == n_items:
                        return list(wavs), int(sr), "tensor_batch"
                except TypeError:
                    try:
                        wavs, sr = TTS_MODEL.generate_voice_clone(
                            text=clean_list,
                            language=langs,
                            voice_clone_prompt=vp_arg,
                            **min_kw,
                        )
                        if len(wavs) == n_items:
                            return list(wavs), int(sr), "tensor_batch_min"
                    except Exception:
                        continue
                except ValueError:
                    continue
                except Exception:
                    break

        out_wavs = []
        sr_out = 24000
        for idx_i, c_txt in enumerate(clean_list):
            torch.manual_seed(seed + idx_i * 137)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + idx_i * 137)
            try:
                w_1, sr_out = TTS_MODEL.generate_voice_clone(
                    text=c_txt,
                    language="Russian",
                    voice_clone_prompt=VOICE_PROMPT,
                    **full_kw,
                )
            except TypeError:
                w_1, sr_out = TTS_MODEL.generate_voice_clone(
                    text=c_txt,
                    language="Russian",
                    voice_clone_prompt=VOICE_PROMPT,
                    **min_kw,
                )
            out_wavs.append(w_1[0])
        return out_wavs, int(sr_out), "single"


def handler(job: dict) -> dict:
    payload = job.get("input") or {}
    mode = str(payload.get("mode", "tts")).strip().lower()

    if mode == "ping":
        return {
            "ok": True,
            "version": "v4.6_tensor_turbo",
            "gpu": GPU_NAME,
            "model": MODEL_ID,
            "voice_sha256": REF_SHA,
            "chunks_averaged": NUM_CHUNKS,
            "ref_duration_sec": REF_DUR,
        }

    out_fmt = str(payload.get("output_format", "mp3_44100_192")).strip().lower()
    take_idx = int(payload.get("take_idx", 0))
    t_main = float(payload.get("temperature", 0.40))
    t_sub = float(payload.get("subtalker_temperature", 0.36))
    tp = float(payload.get("top_p", 0.84))

    texts_batch = payload.get("texts")
    if isinstance(texts_batch, list) and len(texts_batch) > 0:
        t0 = time.time()
        wavs_list, sr, b_mode = synth_batch_tensor_baritone(
            texts_batch, take_idx=take_idx, t_main=t_main, t_sub=t_sub, tp=tp
        )
        enc_futs = [_ENC_POOL.submit(encode_audio_bytes, w_it, sr, out_fmt) for w_it in wavs_list]
        out_b64_list = [base64.b64encode(f.result()).decode("ascii") for f in enc_futs]

        return {
            "ok": True,
            "version": "v4.6_tensor_turbo",
            "batch_mode": b_mode,
            "gpu": GPU_NAME,
            "format": out_fmt,
            "count": len(out_b64_list),
            "gen_sec": round(time.time() - t0, 2),
            "audios_b64": out_b64_list,
        }

    single_text = str(payload.get("text", "")).strip()
    if not single_text:
        return {"ok": False, "error": "empty_text"}

    t0 = time.time()
    wavs_1, sr, b_mode = synth_batch_tensor_baritone(
        [single_text], take_idx=take_idx, t_main=t_main, t_sub=t_sub, tp=tp
    )
    raw_audio = encode_audio_bytes(wavs_1[0], sr, out_fmt=out_fmt)
    return {
        "ok": True,
        "version": "v4.6_tensor_turbo",
        "batch_mode": b_mode,
        "gpu": GPU_NAME,
        "format": out_fmt,
        "gen_sec": round(time.time() - t0, 2),
        "audio_b64": base64.b64encode(raw_audio).decode("ascii"),
    }


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
