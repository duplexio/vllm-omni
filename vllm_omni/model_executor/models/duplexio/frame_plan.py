# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Host bookkeeping of DuplexIO's packed frame sequence: appends as frames, frames as positions.

An append is a list of frames (``frame_layout.FRAME_POSITIONS`` positions
each), so the scheduler, whose budgets are whole frames, never splits one.
Every append ends with the frame deciding the next row, and returns that
decision:

- the session's opening append, before any user audio: text frames of the
  voice prompt, the system tokens and any tool result, padded with no-ops,
  then the BOS frame deciding live row 0;
- each user-audio append: its live frame, then, with a tool result, the
  result's text frames and a BOS frame.

``Cursor`` holds what a request's positions so far leave behind: its row (the
RoPE position), the audio clock, and how much of each KV region
(``kv_reclamation.DuplexIOKVLayout``) it has written. ``FramePlanner`` lays a
frame out from it, as ``duplexio.decode.Decoder`` appends it, and advances it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

from vllm_omni.model_executor.models.duplexio.frame_layout import (
    AGENT,
    FRAME_POSITIONS,
    GDN_AGENT_AUDIO_STREAM,
    GDN_USER_AUDIO_STREAM,
    SYSTEM,
    TOOL_CALL,
    USER,
)


class Region(IntEnum):
    """The KV region a key is written to."""

    RING = 0  # Live audio, modulo the ring.
    PERSISTENT = 2  # Tokens and the pinned voice prompt.


class Embed(IntEnum):
    """What a position's input embedding is."""

    NOOP = 0  # Zero.
    TOKEN = 1  # The token's embedding plus its stream's channel embedding.
    CELL = 2  # A learned query cell, ``query_emb[stream]``.
    USER_AUDIO = 3  # The user adapter over the frame's encoder features.
    AGENT_AUDIO = 4  # The agent adapter over an agent latent.


class FrameKind(IntEnum):
    TEXT = 0
    QUERY = 1
    LIVE = 2


@dataclass(frozen=True)
class Frame:
    """One frame of an append; a text frame lists ``(stream, token id)`` entries, stream -1 for a prompt row."""

    kind: FrameKind
    entries: tuple[tuple[int, int], ...] = ()


PROMPT = -1  # A text-frame entry that is a pinned voice-prompt row; its id is the prompt row.


def append_frames(
    prompt_rows: int,
    system_token_ids: tuple[int, ...],
    tool_token_ids: tuple[int, ...],
    *,
    opening: bool,
    prefix_only: bool = False,
) -> list[Frame]:
    """The frames of one append: optional prefix/tool text rows, ending with a live or prefix-query frame."""
    text: list[tuple[int, int]] = []
    if opening:
        text += [(PROMPT, row) for row in range(prompt_rows)]
        text += [(SYSTEM, token) for token in system_token_ids]
    text += [(SYSTEM, token) for token in tool_token_ids]
    tail = Frame(FrameKind.QUERY) if prefix_only else Frame(FrameKind.LIVE)
    return [*text_frames(text), tail]


def text_frames(entries: list[tuple[int, int]]) -> list[Frame]:
    return [
        Frame(FrameKind.TEXT, tuple(entries[start : start + FRAME_POSITIONS]))
        for start in range(0, len(entries), FRAME_POSITIONS)
    ]


def append_frame_count(
    prompt_rows: int,
    system_tokens: int,
    tool_tokens: int,
    *,
    opening: bool,
    prefix_only: bool = False,
) -> int:
    """``len(append_frames(...))`` from the counts alone, for the scheduler side."""
    del prefix_only
    text = tool_tokens + (prompt_rows + system_tokens if opening else 0)
    return -(-text // FRAME_POSITIONS) + 1


@dataclass
class Cursor:
    """What a request's positions so far leave behind."""

    row: int = 0  # The next causal step (and RoPE position for < v12).
    live_rows: int = 0  # Live rows so far, for KV ring eviction.
    audio_pos: int = 0  # The 80 ms audio clock: voice-prompt and live frames (MRoPE T for v12+).
    text_pos: int = (
        0  # The logical text/event clock: non-prompt text and token-bearing live frames (MRoPE H, W for v12+).
    )
    ring_keys: int = 0  # Keys written to the audio ring.
    persistent_keys: int = 0
    gdn_fresh: bool = True  # No position has written the request's GDN slot yet.

    def fork(self) -> Cursor:
        return replace(self)


@dataclass
class Position:
    """One planned position: its input and its addressing (``qwen_backbone`` step columns)."""

    embed: Embed
    value: int = 0  # Token id, cell slot, or the row of its audio input.
    stream: int = 0  # A token's stream, for its channel embedding.
    rope: int = 0
    audio_rope: int = 0  # MRoPE T axis (== rope for < v12, real-time audio clock for v12+).
    text_rope: int = 0  # MRoPE H, W axes (== rope for < v12, async text/event clock for v12+).
    write: int = -1  # Slot of its key within ``region``, -1 for none.
    region: Region = Region.PERSISTENT
    ranges: tuple[int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0)
    own_key: bool = False  # Attends to its own key, which the cache does not hold.
    gdn_stream: int = 0
    gdn_real: bool = False


class FramePlanner:
    """Lay frames out against one request's cursor, which it advances.

    Audio keys stay visible for ``audio_window_frames`` frames of audio clock;
    each ring holds ``2 * (audio_window_frames + 1)`` keys.
    """

    def __init__(
        self,
        cursor: Cursor,
        *,
        audio_window_frames: int,
        max_persistent_keys: int,
        frame_block_causal_rubato: bool = False,
        hide_agent_text: bool = False,
        skip_voice_prompt: bool = False,
    ) -> None:
        self.cursor = cursor
        self.audio_window_frames = audio_window_frames
        self.ring_slots = 2 * (audio_window_frames + 1)
        self.ring_stride = 1 if hide_agent_text else 2
        self.max_persistent_keys = max_persistent_keys
        self.frame_block_causal_rubato = frame_block_causal_rubato
        self.hide_agent_text = hide_agent_text
        self.skip_voice_prompt = skip_voice_prompt

    def ranges(self, clock: int) -> tuple[int, int, int, int, int, int]:
        """What a position with audio clock ``clock`` sees of what is written: audio of clocks ``clock - window`` on.

        Text and voice-prompt keys are persistent and always seen. On isolated CFG branches
        (``hide_agent_text=True``), only ``AGENT_AUDIO`` keys are written to the ring (stride 1)
        and only voice-prompt keys (when not skipped) are written to persistent KV.
        """
        cursor = self.cursor
        oldest = clock - self.audio_window_frames
        audio_start = min(self.ring_stride * (max(1, oldest) - 1), cursor.ring_keys)
        return (audio_start, cursor.ring_keys, 0, 0, 0, cursor.persistent_keys)

    def _pos(
        self,
        embed: Embed,
        value: int = 0,
        stream: int = 0,
        *,
        row: int,
        gdn_stream: int = 0,
    ) -> Position:
        rubato = self.frame_block_causal_rubato
        return Position(
            embed,
            value,
            stream,
            rope=row,
            audio_rope=self.cursor.audio_pos if rubato else row,
            text_rope=self.cursor.text_pos if rubato else row,
            gdn_stream=gdn_stream,
        )

    def _noop(self, row: int, clock: int) -> Position:
        return self.invisible(self._pos(Embed.NOOP, row=row), clock)

    def real(self, position: Position, clock: int, region: Region) -> Position:
        """Write ``position``'s key to ``region``, then let it see everything up to and including it."""
        cursor = self.cursor
        position.region = region
        if region == Region.RING:
            position.write = cursor.ring_keys % self.ring_slots
            cursor.ring_keys += 1
        else:
            if cursor.persistent_keys >= self.max_persistent_keys:
                raise RuntimeError(f"persistent KV capacity exceeded ({self.max_persistent_keys})")
            position.write = cursor.persistent_keys
            cursor.persistent_keys += 1
        position.gdn_real = True
        position.ranges = self.ranges(clock)
        return position

    def invisible(self, position: Position, clock: int) -> Position:
        """A query or no-op: it sees what is written and its own key, and writes nothing."""
        position.ranges = self.ranges(clock)
        position.own_key = True
        return position

    def plan(self, frame: Frame, live_tokens: dict[int, int] | None = None) -> list[Position]:
        """Lay ``frame`` out; a live frame carries ``live_tokens``, its present tokens by stream."""
        cursor = self.cursor
        if frame.kind == FrameKind.TEXT:
            positions = []
            for stream, value in frame.entries:
                clock = cursor.live_rows
                if stream == PROMPT:
                    if self.skip_voice_prompt:
                        positions.append(self._noop(cursor.row, clock))
                        continue
                    cursor.audio_pos += 1
                    position = self._pos(
                        Embed.AGENT_AUDIO,
                        value,
                        row=cursor.row,
                        gdn_stream=GDN_AGENT_AUDIO_STREAM,
                    )
                    positions.append(self.real(position, clock, Region.PERSISTENT))
                else:
                    cursor.text_pos += 1
                    if self.hide_agent_text:
                        positions.append(self._noop(cursor.row, clock))
                    else:
                        position = self._pos(Embed.TOKEN, value, stream, row=cursor.row)
                        positions.append(self.real(position, clock, Region.PERSISTENT))
                cursor.row += 1
            while len(positions) < FRAME_POSITIONS:
                positions.append(self._noop(cursor.row, cursor.live_rows))
            return positions
        if frame.kind == FrameKind.QUERY:
            # Non-committing prefix queries on the final text row, matching layout.py's frame_query.
            row = max(0, cursor.row - 1)
            clock = cursor.live_rows
            if self.hide_agent_text:
                return [self._noop(row, clock) for _ in range(FRAME_POSITIONS)]
            return [
                self._noop(row, clock),
                self.invisible(self._pos(Embed.CELL, AGENT, row=row), clock),
                self.invisible(self._pos(Embed.CELL, TOOL_CALL, row=row), clock),
                self._noop(row, clock),
                self._noop(row, clock),
            ]
        clock = cursor.live_rows + 1
        row = cursor.row
        assert live_tokens is not None
        cursor.audio_pos += 1
        # Match duplexio.decode.Decoder.live_row: text_pos advances whenever any live token is present.
        if live_tokens:
            cursor.text_pos += 1
        positions = []
        if self.hide_agent_text:
            # Isolated AGENT_AUDIO CFG (duplexio#94): only AGENT_AUDIO commits to KV & GDN stream 2.
            positions.extend(self._noop(row, clock) for _ in range(FRAME_POSITIONS - 1))
        else:
            for stream in (USER, AGENT, TOOL_CALL):
                token = live_tokens.get(stream)
                if token is not None:
                    positions.append(
                        self.real(self._pos(Embed.TOKEN, token, stream, row=row), clock, Region.PERSISTENT)
                    )
                elif stream == USER:
                    positions.append(self._noop(row, clock))
                else:
                    positions.append(self.invisible(self._pos(Embed.CELL, stream, row=row), clock))
            positions.append(
                self.real(self._pos(Embed.USER_AUDIO, row=row, gdn_stream=GDN_USER_AUDIO_STREAM), clock, Region.RING)
            )
        positions.append(
            self.real(self._pos(Embed.AGENT_AUDIO, row=row, gdn_stream=GDN_AGENT_AUDIO_STREAM), clock, Region.RING)
        )
        if self.frame_block_causal_rubato:
            frame_ranges = self.ranges(clock)
            for pos in positions:
                pos.ranges = frame_ranges
        cursor.row += 1
        cursor.live_rows += 1
        return positions


__all__ = [
    "PROMPT",
    "Cursor",
    "Region",
    "Embed",
    "Frame",
    "FrameKind",
    "FramePlanner",
    "Position",
    "append_frame_count",
    "append_frames",
]
