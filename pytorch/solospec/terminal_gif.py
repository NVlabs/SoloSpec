# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Replay recorded token arrivals as a two-column terminal GIF."""

import argparse
from bisect import bisect_right
from itertools import groupby
import json
import math
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont
from .replay import TraceReader


BACKGROUND = (24, 24, 27)
FOREGROUND = (211, 211, 215)
STYLES = [(BACKGROUND, FOREGROUND), ((134, 174, 0), (0, 0, 0)),
          ((0, 95, 175), (255, 255, 255))]
COLUMNS, LANE_WIDTH, BODY_ROWS = 120, 58, 16
CELL, ROW, MARGIN = 11, 24, 12


def terminal_font(path):
    for name in ([path] if path else ["Menlo.ttc", "DejaVuSansMono.ttf", "consola.ttf"]):
        try:
            return ImageFont.truetype(name, 18)
        except OSError:
            continue
    raise ValueError("Pass --font with the path to a monospace TrueType font.")


def styled_lines(events, colored):
    # Tokenizers can revise the last character when an incomplete UTF-8 sequence resolves.
    final = events[-1]["text"].rstrip("\ufffd") if events else ""
    end = 0
    lines = [[]]
    for i, event in enumerate(events):
        new_end = min(len(final), max(end, len(event["text"].rstrip("\ufffd"))))
        style = 1 + ((i - 1) % 2) if colored and not event.get("prefill") else 0
        for ch in final[end:new_end].replace("\t", "    "):
            if ch == "\n":
                lines.append([])
                continue
            line = lines[-1]
            line.append((ch, style))
            if len(line) > LANE_WIDTH:
                cut = next((j + 1 for j in range(LANE_WIDTH - 1, -1, -1) if line[j][0] == " "), LANE_WIDTH)
                lines[-1:] = [line[:cut], line[cut:]]
        end = new_end
    return lines[-BODY_ROWS:]


def palette():
    # Reserve antialiasing shades for all three terminal text/background pairs.
    colors = []
    for bg, fg in STYLES:
        for i in range(64):
            colors.extend(round(a + (b - a) * i / 63) for a, b in zip(bg, fg))
    swatch = Image.new("P", (1, 1))
    swatch.putpalette(colors + [0] * (768 - len(colors)))
    return swatch


def lane_status(run, lane, shown, t):
    tokens = sum(len(event["ids"]) for event in shown)
    if lane == "ar":
        end = run.get("ar_end")
        steps = len(shown)
        if end is not None and t >= end and run.get("ar_terminal_id") is not None:
            steps += 1  # The final AR forward produced EOS.
        unit = "step" if end is not None and "ar_terminal_id" in run else "visible step"
        activity = f"{steps} {unit}{'s' if steps != 1 else ''}"
    else:
        end = run.get("spec_end")
        verified = [event for event in shown if not event.get("prefill")]
        blocks = len(verified)
        activity = f"{blocks} block{'s' if blocks != 1 else ''}"
        if blocks:
            committed = sum(len(event["ids"]) for event in verified)
            activity += f" ({committed / blocks:.1f} per block)"
    status = f"{tokens} token{'s' if tokens != 1 else ''} in {activity}"
    if end is None:
        if not run[lane]:
            return status + ", timing unavailable"
        end = run[lane][-1]["time"]
    elapsed = min(t, end)
    status += f", {elapsed:.1f} s"
    if elapsed > 0:
        status += f", {tokens / elapsed:.1f} tok/s"
    return status


def render(run, destination, font):
    lanes = ("ar", "blocks")
    ar_ids, spec_ids = ([token for event in run[lane] for token in event["ids"]] for lane in lanes)
    if not run.get("matches") or ar_ids != spec_ids:
        raise ValueError("A greedy replay requires identical token IDs.")
    mode = (f"Greedy decoding. All {len(ar_ids)} output token IDs match." if ar_ids
            else "Greedy decoding. Neither run emitted a visible token.")
    ends = [run[key] for key in ("ar_end", "spec_end") if run.get(key) is not None]
    times = [[event["time"] for event in run[lane]] for lane in lanes]
    # Browsers slow down GIF frames shorter than 20 ms. Coalesce nearby arrivals.
    ticks = sorted({0, *(2 * math.ceil(t * 50) for seq in [*times, ends] for t in seq)})
    timing_note = ("Both runs use the same GPU and replay at their measured speeds." if len(ends) == 2
                   else "Where an end time is missing, elapsed time stops at the last recorded event.")
    notes = [mode, "Qwen3.8-27B, eager PyTorch. " + timing_note]
    swatch = palette()
    frames = []
    for tick in ticks:
        t = tick / 100
        frame = Image.new("RGB", (1344, 648), BACKGROUND)
        draw = ImageDraw.Draw(frame)

        def put(col, row, text, style=0):
            x, y = MARGIN + CELL * col, MARGIN + ROW * row
            bg, fg = STYLES[style]
            if style:
                draw.rectangle((x, y, x + CELL * len(text) - 1, y + ROW - 1), fill=bg)
            # Keep ANSI character-cell positions even on systems with fractional font advances.
            for j, char in enumerate(text):
                if char != " ":
                    draw.text((x + CELL * j, y + 3), char, font=font, fill=fg)

        put(0, 0, ("Prompt: " + " ".join(run["prompt"].split()))[:COLUMNS])
        for row in (1, 3, 4 + BODY_ROWS):
            put(0, row, "-" * COLUMNS)
        put(0, 2, "AR: base model only, 1 forward pass per step")
        put(61, 2, "SoloSpec: each color marks one verified block")
        for row in [2, *range(4, 4 + BODY_ROWS), 5 + BODY_ROWS]:
            put(59, row, "|")

        for index, lane in enumerate(lanes):
            shown = run[lane][:bisect_right(times[index], t)]
            start_col = 61 * index
            for row, line in enumerate(styled_lines(shown, colored=(lane == "blocks")), 4):
                col = start_col
                for style, group in groupby(line, key=lambda item: item[1]):
                    text = "".join(ch for ch, _ in group)
                    put(col, row, text, style)
                    col += len(text)
            put(start_col, 5 + BODY_ROWS, lane_status(run, lane, shown, t))
        row = 6 + BODY_ROWS
        for note in notes:
            for line in textwrap.wrap(note, COLUMNS):
                put(0, row, line)
                row += 1
        frames.append(frame.quantize(palette=swatch, dither=Image.Dither.NONE))
    durations = [10 * (b - a) for a, b in zip(ticks, ticks[1:])] + [5000]
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", help="Monospace font path (Menlo is used for the README recording).")
    args = parser.parse_args()
    reader = TraceReader()
    reader.feed(args.trace.read_text(encoding="utf-8"))
    render(json.loads("".join(reader.parts)), args.output, terminal_font(args.font))


if __name__ == "__main__":
    main()
