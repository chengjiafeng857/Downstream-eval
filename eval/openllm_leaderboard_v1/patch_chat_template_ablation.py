#!/usr/bin/env python3
"""Patch the pinned old harness to allow a chat-template GSM8K ablation.

This intentionally keeps the default behavior unchanged. The patch only affects
runs that pass `apply_chat_template=True` in old harness `--model_args`.
"""

from __future__ import annotations

import argparse
from pathlib import Path


MARKER = "# OPENLLM_V1_CHAT_TEMPLATE_ABLATION_PATCH"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-dir", required=True)
    return parser.parse_args()


def patch_file(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    if MARKER in text:
        return False

    old_signature = """        bnb_4bit_compute_dtype: Optional[Union[str, torch.dtype]] = None,
    ):
"""
    new_signature = """        bnb_4bit_compute_dtype: Optional[Union[str, torch.dtype]] = None,
        apply_chat_template: Optional[bool] = False,
        chat_template_system_prompt: Optional[str] = None,
    ):
"""
    if old_signature not in text:
        raise SystemExit(f"Could not find __init__ signature insertion point in {path}")
    text = text.replace(old_signature, new_signature, 1)

    old_init = """        super().__init__()

        assert isinstance(pretrained, str)
"""
    new_init = f"""        super().__init__()
        {MARKER}
        self._apply_chat_template = bool(apply_chat_template)
        self._chat_template_system_prompt = chat_template_system_prompt

        assert isinstance(pretrained, str)
"""
    if old_init not in text:
        raise SystemExit(f"Could not find __init__ body insertion point in {path}")
    text = text.replace(old_init, new_init, 1)

    old_context = """            context = [c[0] for c in chunk]
            request_args = chunk[0][1]
"""
    new_context = """            context = [c[0] for c in chunk]
            if self._apply_chat_template:
                chat_context = []
                for prompt in context:
                    messages = []
                    if self._chat_template_system_prompt:
                        messages.append(
                            {"role": "system", "content": self._chat_template_system_prompt}
                        )
                    messages.append({"role": "user", "content": prompt})
                    chat_context.append(
                        self.tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                context = chat_context
            request_args = chunk[0][1]
"""
    if old_context not in text:
        raise SystemExit(f"Could not find greedy_until context insertion point in {path}")
    text = text.replace(old_context, new_context, 1)

    path.write_text(text, encoding="utf-8")
    return True


def main() -> None:
    args = parse_args()
    target = Path(args.harness_dir) / "lm_eval" / "models" / "huggingface.py"
    changed = patch_file(target)
    print(f"{'Patched' if changed else 'Already patched'} {target}")


if __name__ == "__main__":
    main()
