import copy
import dataclasses
import importlib.abc
import importlib.machinery
import os
import sys
import types
import numpy as np
import torch
import torch.nn as nn

# --- 1. Python 3.14 Patch für @dataclass mutable defaults in avhubert ---
_orig_get_field = dataclasses._get_field

def _patched_get_field(cls, a_name, a_type, kw_only):
    default = cls.__dict__.get(a_name, dataclasses.MISSING)
    if (
        default is not dataclasses.MISSING
        and not isinstance(default, dataclasses.Field)
        and getattr(default, "__hash__", None) is None
    ):
        setattr(
            cls,
            a_name,
            dataclasses.field(default_factory=lambda d=default: copy.deepcopy(d)),
        )
    return _orig_get_field(cls, a_name, a_type, kw_only)

dataclasses._get_field = _patched_get_field

# --- 2. Auto-Resolver Shim für fairseq.* auf Python 3.14 (CPU-Inferenz) ---
class Dictionary:
    def __init__(self):
        self.symbols = ["<bos>", "<pad>", "<eos>", "<unk>"]
    def __len__(self):
        return len(self.symbols)
    def pad(self):
        return 1
    def eos(self):
        return 2
    def unk(self):
        return 3

class FairseqDataclass:
    pass

class BaseFairseqModel(nn.Module):
    pass

class FairseqTask:
    def __init__(self, cfg=None):
        self.cfg = cfg

class FairseqDataset:
    pass

class FairseqIncrementalDecoder(nn.Module):
    pass

class GradMultiply:
    @staticmethod
    def apply(x, scale):
        return x

class MultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, self_attention=True, **kwargs):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=False)

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None, **kwargs):
        out, weights = self.attn(query, key, value, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return out, weights

class TransformerEncoder(nn.Module):
    def __init__(self, args, dictionary=None, embed_tokens=None, **kwargs):
        super().__init__()
        raw_dim = getattr(args, "encoder_embed_dim", 768)
        embed_dim = raw_dim if isinstance(raw_dim, int) and raw_dim > 0 else 768

        raw_heads = getattr(args, "encoder_attention_heads", 12)
        num_heads = raw_heads if isinstance(raw_heads, int) and raw_heads > 0 else 12

        raw_layers = getattr(args, "encoder_layers", 12)
        num_layers = raw_layers if isinstance(raw_layers, int) and raw_layers > 0 else 12

        raw_ffn = getattr(args, "encoder_ffn_embed_dim", 3072)
        ffn_dim = raw_ffn if isinstance(raw_ffn, int) and raw_ffn > 0 else 3072

        raw_drop = getattr(args, "dropout", 0.1)
        dropout = raw_drop if isinstance(raw_drop, (int, float)) else 0.1

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
       

    def forward(self, src_tokens, src_lengths=None, padding_mask=None, **kwargs):
        # src_tokens hat Form (B, T, 768), padding_mask hat Form (B, T)
        out = self.encoder(src_tokens, src_key_padding_mask=padding_mask)
        return out, None

def compute_mask_indices(shape, padding_mask, mask_prob, mask_length, mask_type="static", mask_other=0.0, min_masks=0, no_overlap=False, min_space=0):
    B, T = shape
    return np.zeros((B, T), dtype=bool)

def _universal_fallback(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn

KNOWN_SYMBOLS = {
    "LayerNorm": nn.LayerNorm,
    "Fp32LayerNorm": nn.LayerNorm,
    "SamePad": nn.Identity,
    "GradMultiply": GradMultiply,
    "MultiheadAttention": MultiheadAttention,
    "TransformerEncoder": TransformerEncoder,
    "Dictionary": Dictionary,
    "FairseqDataclass": FairseqDataclass,
    "BaseFairseqModel": BaseFairseqModel,
    "FairseqTask": FairseqTask,
    "FairseqDataset": FairseqDataset,
    "FairseqIncrementalDecoder": FairseqIncrementalDecoder,
    "compute_mask_indices": compute_mask_indices,
    "buffered_arange": lambda max_len, dtype=torch.long, device="cpu": torch.arange(max_len, dtype=dtype, device=device),
    "index_put": lambda tensor, indices, value: tensor.index_put_(indices, value),
    "get_activation_fn": lambda activation: torch.relu if activation == "relu" else nn.functional.gelu,
}

class AutoFairseqModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []
        self.__package__ = name

    def __getattr__(self, item):
        if item in KNOWN_SYMBOLS:
            return KNOWN_SYMBOLS[item]
        return _universal_fallback

class FairseqFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname == "fairseq" or fullname.startswith("fairseq."):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return AutoFairseqModule(spec.name)

    def exec_module(self, module):
        pass

sys.meta_path.insert(0, FairseqFinder())

model_pkg = types.ModuleType("model")
model_pkg.__path__ = ["model"]
sys.modules["model"] = model_pkg

sys.path.insert(0, os.path.abspath("model/avhubert"))

# --- 3. MRDF_CE importieren & auf CPU ausführen ---
from model.mrdf_ce import MRDF_CE


def extract_mrdf_ce_artifacts(model: MRDF_CE, video: torch.Tensor, audio: torch.Tensor, mask: torch.Tensor):
    model.eval()
    with torch.no_grad():
        a_features = model.feature_extractor_audio_hubert(audio).transpose(1, 2)
        v_features = model.feature_extractor_video_hubert(video).transpose(1, 2)
        av_features = torch.cat([a_features, v_features], dim=2)

        a_proj = model.project_audio(a_features)
        v_proj = model.project_video(v_features)
        av_proj = model.project_hubert(av_features)

        # Original: Clip-Durchschnitt
        a_clip_logits = model.audio_classifier(a_proj.mean(1))
        v_clip_logits = model.video_classifier(v_proj.mean(1))

        # Abweichung vom Original: Zeitschrittweise Klassifikation
        a_step_logits = model.audio_classifier(a_proj)
        v_step_logits = model.video_classifier(v_proj)

        # Gesamturteil
        av_fused, _ = model.fusion_encoder_hubert(av_proj, padding_mask=mask)
        m_logits = model.mm_classifier(av_fused[:, 0, :])

        return {
            "m_logits": m_logits,
            "m_fake_prob": torch.softmax(m_logits, dim=-1)[:, 1],
            "a_clip_fake_prob": torch.softmax(a_clip_logits, dim=-1)[:, 1],
            "v_clip_fake_prob": torch.softmax(v_clip_logits, dim=-1)[:, 1],
            "a_step_fake_probs": torch.softmax(a_step_logits, dim=-1)[:, :, 1],
            "v_step_fake_probs": torch.softmax(v_step_logits, dim=-1)[:, :, 1],
            "num_timesteps": a_proj.shape[1],
        }


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")

    print("Initialisiere MRDF_CE auf der CPU mit Zufallsgewichten...")
    model = MRDF_CE().to(device)
    model.eval()

    batch_size = 1
    num_frames = 50
    dummy_video = torch.randn(batch_size, 3, num_frames, 88, 88, device=device)
    dummy_audio = torch.randn(batch_size, 104, num_frames, device=device)
    dummy_mask = torch.zeros(batch_size, num_frames, dtype=torch.bool, device=device)

    with torch.no_grad():
        m_logits, v_cross, a_cross, v_embeds, a_embeds = model(dummy_video, dummy_audio, dummy_mask)
    print("\n--- Original forward() erfolgreich ---")
    print(f"m_logits shape: {m_logits.shape} | Werte: {m_logits.tolist()}")
    print(f"v_embeds shape: {v_embeds.shape} | Werte: {v_embeds.tolist()}")
    print(f"a_embeds shape: {a_embeds.shape} | Werte: {a_embeds.tolist()}")

    results = extract_mrdf_ce_artifacts(model, dummy_video, dummy_audio, dummy_mask)
    print("\n--- Erweiterte Sprint-2-Extraktion erfolgreich ---")
    print(f"Zeitschritte T: {results['num_timesteps']}")
    print(f"Gesamturteil Fake-Wahrsch.: {results['m_fake_prob'].item():.4f}")
    print(f"Audio Clip Fake-Wahrsch.:   {results['a_clip_fake_prob'].item():.4f}")
    print(f"Video Clip Fake-Wahrsch.:   {results['v_clip_fake_prob'].item():.4f}")
    print(f"Audio Zeitschritte shape:   {results['a_step_fake_probs'].shape}")
    print(f"Video Zeitschritte shape:   {results['v_step_fake_probs'].shape}")


if __name__ == "__main__":
    main()