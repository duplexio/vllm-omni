# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sampling configuration of one DuplexIO session, fixed when it starts."""

import math

from pydantic import BaseModel, ConfigDict, Field

# The longest repetition window a policy may ask for; the sampling graphs take
# every row's recent tokens padded to it, so all policies share one shape.
MAX_REPETITION_WINDOW = 256


class EmissionPolicy(BaseModel):
    """Temperature and probability threshold of a stream's speak-versus-silence decision.

    Zero temperature is greedy (emits when ``sigmoid(logit) >= threshold``).
    ``threshold`` shifts the emit logit by ``-log(threshold / (1 - threshold))``:
    ``0.5`` is neutral (zero bias); lower values emit more eagerly.
    """

    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(default=0.0, ge=0)
    threshold: float = Field(default=0.5, gt=0.0, lt=1.0)

    def logit_bias(self) -> float:
        return 0.0 if self.threshold == 0.5 else -math.log(self.threshold / (1.0 - self.threshold))


class ContentPolicy(BaseModel):
    """How a stream draws a token once it speaks; zero temperature is greedy.

    ``repetition_penalty`` scales, as in vLLM, the logits of the tokens among the
    stream's last ``repetition_window`` words (given or sampled): positive logits
    are divided by it, negative ones multiplied. One is no penalty. The tool-call
    stream is never penalized; its grammar repeats structural tokens by design.
    """

    model_config = ConfigDict(extra="forbid")
    temperature: float = Field(default=0.0, ge=0)
    top_k: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0, le=1)
    repetition_penalty: float = Field(default=1.0, gt=0)
    repetition_window: int = Field(default=64, ge=1, le=MAX_REPETITION_WINDOW)


class SamplingPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    emission: EmissionPolicy = Field(default_factory=EmissionPolicy)
    content: ContentPolicy = Field(default_factory=ContentPolicy)


class AudioPolicy(BaseModel):
    """Sampling and live CFG settings of the agent-audio flow head.

    ``temperature`` falls back to the checkpoint's default when absent; zero
    draws the flow map's noise-free frame. ``text_guidance`` and
    ``voice_guidance`` (> 1.0) enable live batched classifier-free guidance
    (matching ``duplexio.decode``) when the engine is started with
    ``additional_config.duplexio_cfg_branches`` >= 2 (text) or 3 (text+voice).
    """

    model_config = ConfigDict(extra="forbid")
    temperature: float | None = Field(default=None, ge=0)
    text_guidance: float = Field(default=1.0, ge=1.0)
    voice_guidance: float = Field(default=1.0, ge=1.0)
    guidance_rescale: float = Field(default=0.0, ge=0.0, le=1.0)


def cfg_branches_from_additional_config(additional_config: dict | None) -> int:
    """Validate and return ``duplexio_cfg_branches`` (1 = off, 2 = text CFG, 3 = text+voice CFG)."""
    if not additional_config:
        return 1
    branches = int(additional_config.get("duplexio_cfg_branches", 1))
    if branches not in (1, 2, 3):
        raise ValueError(f"duplexio_cfg_branches must be 1, 2, or 3; got {branches}")
    return branches


class SamplingConfig(BaseModel):
    """Per-stream sampling: ``tool`` inherits ``agent`` when omitted; ``user`` transcribes."""

    model_config = ConfigDict(extra="forbid")
    agent: SamplingPolicy = Field(
        default_factory=lambda: SamplingPolicy(
            emission=EmissionPolicy(temperature=1.0),
            content=ContentPolicy(temperature=0.6, top_k=20, top_p=0.95),
        )
    )
    tool: SamplingPolicy | None = None
    user: SamplingPolicy = Field(default_factory=SamplingPolicy)
    audio: AudioPolicy = Field(default_factory=AudioPolicy)
