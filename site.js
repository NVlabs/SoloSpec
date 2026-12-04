(() => {
  const project = window.soloSpecProject;
  function element(tag, className, content) {
    const node = document.createElement(tag);
    node.className = className;
    if (content) node.textContent = content;
    return node;
  }

  const header = document.querySelector(".site-header");
  const disclosure = header.querySelector(".menu-disclosure");
  const nav = header.querySelector(".primary-nav");
  nav.addEventListener("click", (event) => {
    if (event.target.closest("a")) disclosure.open = false;
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && disclosure.open) {
      disclosure.open = false;
      disclosure.querySelector("summary").focus();
    }
  });
  document.addEventListener("click", (event) => {
    if (!header.contains(event.target)) disclosure.open = false;
  });
  window.matchMedia("(max-width: 1080px)").addEventListener("change", () => {
    disclosure.open = false;
  });
  header.classList.add("nav-enhanced");

  const navLinks = [...nav.querySelectorAll('a[href^="#"]')];
  function currentSection() {
    let current = "overview";
    for (const id of [
      "resources",
      "demo",
      "techniques",
      "training",
      "results",
      "zoo",
      "news",
    ]) {
      if (document.getElementById(id).getBoundingClientRect().top <= 150)
        current = id;
    }
    for (const link of navLinks) {
      if (link.hash === "#" + current)
        link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  }
  let frame = 0;
  window.addEventListener(
    "scroll",
    () => {
      if (!frame)
        frame = requestAnimationFrame(() => {
          currentSection();
          frame = 0;
        });
    },
    { passive: true },
  );
  currentSection();

  const news = document.querySelector(".news-list");
  for (const item of project?.news ?? []) {
    const row = element("article", "news-item");
    const date = element("time", "news-date", item.displayDate);
    date.dateTime = item.date;
    const detail = element("div", "");
    detail.append(element("h3", "", item.title), element("p", "", item.text));
    row.append(date, detail);
    news.append(row);
  }
})();
