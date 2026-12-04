(() => {
  const project = window.soloSpecProject;
  const resourceGrid = document.querySelector(".resource-grid");

  function linkOrLabel(label, url, className) {
    const hasUrl = Boolean(url && /^https:\/\//i.test(url));
    const element = document.createElement(hasUrl ? "a" : "span");
    element.className = className;
    element.textContent = label;
    if (hasUrl) element.href = url;
    return element;
  }

  function icon(name) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS(svg.namespaceURI, "use");
    use.setAttribute("href", "#i-" + name);
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.append(use);
    return svg;
  }

  function element(tag, className, content) {
    const node = document.createElement(tag);
    node.className = className;
    if (content) node.textContent = content;
    return node;
  }

  for (const [id, item] of Object.entries(project.resources)) {
    const row = element("div", "resource-item");
    const detail = element("div", "resource-info");
    detail.append(
      linkOrLabel(item.label, item.url, "resource-title"),
      element("p", "", item.summary),
    );
    const mark = element("div", "resource-mark");
    mark.append(icon(id));
    row.append(
      mark,
      detail,
      element(
        "span",
        "resource-status",
        item.url ? "Available" : "Forthcoming",
      ),
    );
    resourceGrid.append(row);
  }

  const zoo = document.querySelector(".model-list");
  for (const model of project.models) {
    const card = element("article", "model-card");
    const status = element(
      "span",
      "model-state",
      model.released ? "Released adapter" : "Planned adapter",
    );
    card.append(
      status,
      element("h3", "", model.name),
      element("p", "", model.description),
    );
    const cardUrl = model.cardUrl || project.resources.cards.url;
    const cardLink = linkOrLabel(
      cardUrl ? "Hugging Face model card" : "Hugging Face card forthcoming",
      cardUrl,
      "model-link",
    );
    cardLink.prepend(icon("cards"));
    card.append(cardLink);
    zoo.append(card);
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
      "demo",
      "techniques",
      "training",
      "results",
      "zoo",
      "resources",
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

  const abstract = document.getElementById("abstract-dialog");
  document
    .querySelector(".abstract-button")
    .addEventListener("click", () => abstract.showModal());
  abstract.addEventListener("click", (event) => {
    if (event.target === abstract) abstract.close();
  });

  const copy = document.querySelector(".copy-button");
  const snippet = document.querySelector("#adapter-code");
  const copyLabel = copy.querySelector("span");
  let feedbackTimer;
  copy.addEventListener("click", async () => {
    try {
      if (!navigator.clipboard) throw new Error("Clipboard API unavailable");
      await navigator.clipboard.writeText(snippet.textContent);
      copyLabel.textContent = "Copied";
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(snippet);
      selection.removeAllRanges();
      selection.addRange(range);
      copyLabel.textContent = document.execCommand("copy")
        ? "Copied"
        : "Text selected";
    }
    clearTimeout(feedbackTimer);
    feedbackTimer = setTimeout(() => {
      copyLabel.textContent = "Copy";
    }, 2300);
  });
})();
