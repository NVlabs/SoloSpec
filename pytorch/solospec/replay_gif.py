# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Render the recorded example as an animated GIF for a GitHub README (Pillow >= 10.1)."""

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import textwrap

from PIL import Image, ImageDraw, ImageFont


class TraceReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.recording = False

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.recording = dict(attrs).get("id") == "run" and dict(attrs).get("type") == "application/json"

    def handle_endtag(self, tag):
        if tag == "script":
            self.recording = False

    def handle_data(self, data):
        if self.recording:
            self.parts.append(data)


def render(run, output):
    lanes = [("Autoregressive", run["ar"], "#667465"), ("SoloSpec", run["blocks"], "#397117")]
    total = max((ev["time"] for _, events, _ in lanes for ev in events), default=0)
    heading, body, small = (ImageFont.load_default(size=size) for size in (31, 23, 17))
    images = []
    for i in range(61):
        t = i * total / 60
        image = Image.new("RGB", (1000, 345), "#f7f9f4")
        draw = ImageDraw.Draw(image)
        draw.text((26, 17), "Qwen3.8-27B", font=heading, fill="#172315")
        prompt = textwrap.shorten(run["prompt"], width=100, placeholder="…")
        draw.text((27, 61), prompt, font=small, fill="#384b35")
        for lane, (title, events, accent) in enumerate(lanes):
            x = 26 + lane * 482
            draw.rounded_rectangle((x, 100, x+464, 274), 12, fill="white", outline="#c8d3bf")
            draw.text((x+18, 114), title, font=body, fill=accent)
            shown = [event for event in events if event["time"] <= t]
            line = shown[-1]["text"] if shown else ""
            # The GIF is a compact excerpt; the HTML replay keeps the complete output.
            lines = textwrap.wrap(line, width=34, max_lines=3, placeholder="…")
            draw.multiline_text((x+18, 156), "\n".join(lines), font=body, fill="#1a2717", spacing=5)
            tokens = sum(len(event["ids"]) for event in shown)
            unit = "verifier calls" if lane else "token steps"
            draw.text((x+18, 243), f"{tokens} tokens  ·  {len(shown)} {unit}", font=small, fill=accent)
        draw.line((27, 300, 973, 300), fill="#d0d9ca", width=4)
        draw.line((27, 300, 27 + int(946*i/60), 300), fill="#52842b", width=4)
        draw.text((27, 310), f"Recorded time  {t:.2f} / {total:.2f} s", font=small, fill="#384b35")
        images.append(image)
    # Every replay occupies six seconds plus a hold on the final frame.
    images[0].save(output, save_all=True, append_images=images[1:], duration=[100]*60+[1700], loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reader = TraceReader()
    reader.feed(args.trace.read_text(encoding="utf-8"))
    render(json.loads("".join(reader.parts)), args.output)


if __name__ == "__main__":
    main()
