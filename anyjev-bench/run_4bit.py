#!/usr/bin/env python
"""Run an existing bench script with a 4-bit (NF4) frozen backbone.

Usage: python run_4bit.py <script.py> [script args...]

Patches transformers.AutoModelForCausalLM.from_pretrained so HFBackend loads
the model in 4-bit on the single GPU; no other code changes are needed.
"""
from __future__ import annotations

import runpy
import sys

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

_orig = AutoModelForCausalLM.from_pretrained


def _patched(pretrained_model_name_or_path, *args, **kwargs):
    kwargs.pop("torch_dtype", None)
    kwargs.pop("dtype", None)
    kwargs.pop("device_map", None)
    kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    kwargs["device_map"] = {"": 0}
    return _orig(pretrained_model_name_or_path, *args, **kwargs)


AutoModelForCausalLM.from_pretrained = staticmethod(_patched)

script = sys.argv[1]
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
