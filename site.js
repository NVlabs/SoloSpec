(() => {
  const project = window.soloSpecProject;
  function element(tag, className, content) {
    const node = document.createElement(tag);
    node.className = className;
    if (content) node.textContent = content;
    return node;
  }

  const resources = document.querySelector("#resources");
  for (const [id, resource] of Object.entries(project.resources)) {
    const item = document.createElement("li");
    const active = Boolean(resource.url);
    const chip = element(active ? "a" : "span", "resource-chip");
    if (active) chip.href = resource.url;
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    icon.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(icon.namespaceURI, "use");
    use.setAttribute("href", "#resource-" + id);
    icon.append(use);
    const words = element("span", "resource-words");
    words.append(element("span", "resource-name", resource.label),
      element("span", "resource-note", active ? resource.detail : resource.pending));
    chip.append(icon, words);
    item.append(chip);
    resources.append(item);
  }

  const news = document.querySelector(".news-list");
  for (const item of project.news) {
    const row = element("article", "news-item");
    const date = element("time", "news-date", item.displayDate);
    date.dateTime = item.date;
    const detail = element("div", "");
    detail.append(element("h3", "", item.title), element("p", "", item.text));
    row.append(date, detail);
    news.append(row);
  }

  const menuButton = document.querySelector(".menu-button");
  const nav = document.querySelector(".primary-nav");
  function closeMenu() {
    nav.classList.remove("is-open");
    menuButton.setAttribute("aria-expanded", "false");
  }
  menuButton.addEventListener("click", () => {
    const open = nav.classList.toggle("is-open");
    menuButton.setAttribute("aria-expanded", String(open));
  });
  nav.addEventListener("click", closeMenu);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && nav.classList.contains("is-open")) {
      closeMenu();
      menuButton.focus();
    }
  });
  document.addEventListener("click", (event) => {
    if (!event.target.closest(".site-header")) closeMenu();
  });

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

})();
