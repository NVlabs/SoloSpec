(() => {
  "use strict";

  // 1. Scroll progress bar & active nav link
  const progressBar = document.querySelector(".scroll-progress");
  const navLinks = Array.from(document.querySelectorAll(".site-nav a"));
  const sections = navLinks
    .map((a) => document.querySelector(a.getAttribute("href")))
    .filter(Boolean);

  function onScroll() {
    const doc = document.documentElement;
    const max = doc.scrollHeight - doc.clientHeight;
    if (progressBar && max > 0) {
      progressBar.style.width = ((window.scrollY / max) * 100).toFixed(2) + "%";
    }
    const offset = window.scrollY + 140;
    let current = sections[0];
    for (const sec of sections) {
      if (sec.offsetTop <= offset) current = sec;
    }
    navLinks.forEach((a) => {
      a.classList.toggle("is-active", current && a.getAttribute("href") === "#" + current.id);
    });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // 2. Copy BibTeX button
  const copyBtn = document.querySelector("[data-copy-bibtex]");
  const bibEl = document.querySelector("#bibtex-code");
  if (copyBtn && bibEl) {
    copyBtn.addEventListener("click", async () => {
      const text = bibEl.textContent.trim();
      try {
        await navigator.clipboard.writeText(text);
        copyBtn.textContent = "Copied";
        copyBtn.classList.add("is-copied");
        setTimeout(() => {
          copyBtn.textContent = "Copy";
          copyBtn.classList.remove("is-copied");
        }, 1600);
      } catch {
        const range = document.createRange();
        range.selectNodeContents(bibEl);
        const sel = window.getSelection();
        sel.removeAllRanges();
        sel.addRange(range);
        copyBtn.textContent = "Selected";
        setTimeout(() => (copyBtn.textContent = "Copy BibTeX"), 1800);
      }
    });
  }
})();
