# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import os
from typing import Any

from transformers import TokenizersBackend

from vllm.entrypoints.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
)
from .deepseek_v41_encoding_literal import encode_messages as _encode_literal
from .deepseek_v41_encoding_literal import _Prompt as _LiteralPrompt
from .deepseek_v41_encoding_literal import tokenize_prompt as _tokenize_literal
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike
from vllm.logger import init_logger

logger = init_logger(__name__)

# Tandem: token ids from DeepSeek's 1214 reference encoder (tokenize_prompt). The plain path renders
# the prompt to one string and tokenizes it, so "<｜end▁of▁sentence｜>" or a DSML tag typed by a user or
# returned by a tool became a real control token (prompt injection). Text-only prompts only (images keep
# the plain path). VLLM_DSV41_LITERAL_TEXT=0 restores the plain path.
_LITERAL = os.environ.get("VLLM_DSV41_LITERAL_TEXT", "1") != "0"
_literal_warned = False


def _has_image(conversation: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(m.get("content"), str) and IMAGE_PLACEHOLDER in m["content"]
        for m in conversation
    )


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[dict[str, Any]]:
    result = [dict(message) for message in copy.deepcopy(messages)]
    for message in result:
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    parts.append(block.get("text", ""))
                elif part_type in ("image_url", "input_image", "image_pil"):
                    parts.append(IMAGE_PLACEHOLDER)
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
    return result


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            conversation = _normalize_messages(messages)
            if tools:
                system = next((m for m in conversation if m["role"] == "system"), None)
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = tools

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
            )
            if (_LITERAL and "truncation" not in kwargs and "max_length" not in kwargs
                    and not _has_image(conversation)):
                global _literal_warned
                try:
                    literal = _encode_literal(
                        copy.deepcopy(conversation),
                        thinking_mode="thinking" if thinking else "chat",
                        drop_thinking=kwargs.get("drop_thinking", True),
                        reasoning_effort=effort,
                    )
                    if str(literal) == prompt:
                        # tokenize=False (vLLM's online chat path): return the same text as a str
                        # subclass carrying the control-token spans; __call__/encode below honour it.
                        if not kwargs.get("tokenize", True):
                            return literal
                        return _tokenize_literal(literal, self)
                    if not _literal_warned:
                        _literal_warned = True
                        logger.warning("DeepSeek V4.1: reference encoder renders this prompt "
                                       "differently; using the plain tokenization path")
                except Exception as e:  # noqa: BLE001
                    if not _literal_warned:
                        _literal_warned = True
                        logger.warning("DeepSeek V4.1: literal-text tokenization failed (%s); "
                                       "using the plain tokenization path", e)
            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    key: kwargs[key]
                    for key in ("truncation", "max_length")
                    if key in kwargs
                }
                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
            return prompt

        def _literal_ids(self, text, kwargs):
            """Token ids for a literal prompt, or None to take the plain path."""
            if not isinstance(text, _LiteralPrompt) or kwargs.get("return_offsets_mapping"):
                return None
            if kwargs.get("add_special_tokens", True) and self.num_special_tokens_to_add():
                return None
            ids = _tokenize_literal(text, self)
            max_length = kwargs.get("max_length")
            if kwargs.get("truncation") and max_length is not None and len(ids) > max_length:
                ids = ids[:max_length]
            return ids

        def __call__(self, text=None, *args, **kwargs):
            ids = None if args else self._literal_ids(text, kwargs)
            if ids is None:
                return super().__call__(text, *args, **kwargs)
            from transformers import BatchEncoding
            return BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})

        def encode(self, text, *args, **kwargs):
            ids = None if args else self._literal_ids(text, kwargs)
            return super().encode(text, *args, **kwargs) if ids is None else ids

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
