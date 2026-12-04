// The scene files register their examples before DOMContentLoaded.
window.soloClips = Object.create(null);

(() => {
  const clipSeconds = 4;
  const clamp = (n, low, high) => Math.max(low, Math.min(n, high));
  const escape = (value) =>
    String(value).replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );

  function text(
    x,
    y,
    label,
    { size = 16, fill = "#e9f1e2", anchor = "start", weight = 500 } = {},
  ) {
    return `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" stroke="none" text-anchor="${anchor}" font-weight="${weight}">${escape(label)}</text>`;
  }
  function box(
    x,
    y,
    w,
    h,
    { fill = "#242e26", stroke = "#51664f", radius = 6 } = {},
  ) {
    return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${radius}" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>`;
  }
  function line(
    x1,
    y1,
    x2,
    y2,
    { stroke = "#7b8d76", width = 2, dash = "", opacity = 1 } = {},
  ) {
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${width}" stroke-dasharray="${dash || "none"}" opacity="${opacity}"/>`;
  }
  function chip(
    x,
    y,
    w,
    label,
    { fill, stroke, color = "#e9f1e2", size = 16, h = 31 } = {},
  ) {
    return (
      box(x, y, w, h, { fill, stroke }) +
      text(x + w / 2, y + h / 2 + size * 0.34, label, {
        anchor: "middle",
        weight: 560,
        fill: color,
        size,
      })
    );
  }
  const graphics = {
    text,
    box,
    line,
    chip,
    escape,
    ease(n) {
      const p = clamp(n, 0, 1);
      return p * p * (3 - 2 * p);
    },
    lerp(a, b, t) {
      return a + (b - a) * t;
    },
  };
  const clock = (seconds) =>
    "0:" + String(Math.floor(seconds)).padStart(2, "0");

  function mount() {
    const section = document.querySelector("#techniques");
    if (!section) return;
    const find = (selector) => section.querySelector(selector);
    const triggers = section.querySelectorAll("button[data-clip]");
    const player = find("#technique-player");
    const reduced = matchMedia("(prefers-reduced-motion: reduce)");
    const plot = find(".clip-graphic");
    const scrub = find(".clip-timeline");
    const playButton = find(".clip-play");
    const previous = find(".clip-prev");
    const next = find(".clip-next");
    const notes = find(".clip-copy");
    const status = find(".clip-sr");
    let active,
      clip,
      duration,
      position = 0,
      displayedStep = -1;
    let playing = false,
      frame,
      lastPaint = 0,
      lastTick = 0;
    let paintedTime = "",
      poster = true;
    const stepNumber = () =>
      Math.min(clip.steps.length - 1, Math.floor(position / clipSeconds));

    function render(force = false) {
      const index = stepNumber();
      const step = clip.steps[index];
      // Paused posters and reduced-motion users see the complete example for a beat.
      const progress =
        poster || reduced.matches
          ? 1
          : clamp(position / clipSeconds - index, 0, 1);
      const frameKey = index + "/" + progress.toFixed(3);
      if (force || frameKey !== paintedTime) {
        plot.innerHTML = clip.draw(index, progress, graphics);
        paintedTime = frameKey;
      }
      if (force || index !== displayedStep) {
        displayedStep = index;
        Array.from(notes.children).forEach((note, i) => {
          note.setAttribute("aria-hidden", String(i !== index));
        });
        find("#clip-svg-title").textContent =
          active.textContent + " — " + step.title;
        find("#clip-svg-desc").textContent = step.caption;
      }
      const progressPct = (position / duration) * 100;
      scrub.value = position;
      scrub.style.setProperty("--played", progressPct + "%");
      scrub.setAttribute(
        "aria-valuetext",
        clock(position) + " of " + clock(duration) + ", " + step.title,
      );
      find(".clip-clock").textContent =
        clock(position) + " / " + clock(duration);
      const label = playing
        ? "Pause"
        : position >= duration
          ? "Replay"
          : "Play";
      find(".clip-play-label").textContent = label;
      find(".clip-play-icon").textContent = playing
        ? "Ⅱ"
        : position >= duration
          ? "↺"
          : "▶";
      playButton.setAttribute(
        "aria-label",
        label + " " + active.textContent + " animation",
      );
      previous.disabled = index === 0;
      next.disabled = index === clip.steps.length - 1;
    }
    function stop() {
      playing = false;
      cancelAnimationFrame(frame);
      lastTick = 0;
    }
    function pause() {
      stop();
      render();
    }
    function tick(now) {
      if (!playing) return;
      if (lastTick)
        position = Math.min(duration, position + (now - lastTick) / 1000);
      lastTick = now;
      if (position >= duration) {
        stop();
        render();
        return;
      }
      if (now - lastPaint >= 40) {
        render();
        lastPaint = now;
      }
      frame = requestAnimationFrame(tick);
    }
    function play() {
      if (playing) return;
      if (position >= duration) position = 0;
      poster = false;
      playing = true;
      lastTick = 0;
      render();
      frame = requestAnimationFrame(tick);
    }
    function openClip(trigger) {
      stop();
      if (active) active.setAttribute("aria-expanded", "false");
      active = trigger;
      trigger.setAttribute("aria-expanded", "true");
      trigger.after(player);
      player.setAttribute("aria-labelledby", trigger.id);
      clip = window.soloClips[trigger.dataset.clip];
      duration = clip.steps.length * clipSeconds;
      position = 0;
      poster = true;
      paintedTime = "";
      displayedStep = -1;
      scrub.max = duration;
      // Stack the captions so changing steps keeps the controls in place.
      notes.innerHTML = clip.steps.map((step, index) =>
        `<div class="clip-note" aria-hidden="true">
          <span class="clip-step" aria-hidden="true">Step ${index + 1} of ${clip.steps.length}</span>
          <h3 class="clip-heading">${escape(step.title)}</h3>
          <p class="clip-caption">${escape(step.caption)}</p>
        </div>`
      ).join("");
      status.textContent = "";
      render(true);
      player.hidden = false;
      if (trigger.getBoundingClientRect().bottom < (document.querySelector(".site-header")?.offsetHeight || 0)) {
        trigger.scrollIntoView({ block: "start", behavior: "instant" });
      }
      if (!reduced.matches) play();
    }
    function seek(value, showStep = false) {
      stop();
      position = clamp(value, 0, duration);
      poster = showStep;
      render();
      if (showStep) {
        const step = clip.steps[stepNumber()];
        status.textContent = step.title + ". " + step.caption;
      }
    }
    function closeClip() {
      stop();
      player.hidden = true;
      active.setAttribute("aria-expanded", "false");
      active.focus({ preventScroll: true });
      active = null;
    }
    triggers.forEach((trigger) => {
      trigger.addEventListener("click", () => {
        if (trigger === active) closeClip();
        else openClip(trigger);
      });
    });
    section.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && active) {
        event.preventDefault();
        closeClip();
      }
    });
    playButton.addEventListener("click", () => {
      if (playing) pause();
      else play();
    });
    scrub.addEventListener("input", () => seek(Number(scrub.value)));
    previous.addEventListener("click", () =>
      seek((stepNumber() - 1) * clipSeconds, true),
    );
    next.addEventListener("click", () =>
      seek((stepNumber() + 1) * clipSeconds, true),
    );
    reduced.addEventListener("change", () => {
      if (player.hidden) return;
      if (reduced.matches) pause();
      render(true);
    });
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && playing) pause();
    });
  }
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", mount, { once: true });
  else mount();
})();
