(() => {
  const project = window.soloSpecProject;
  function element(tag, className, content) {
    const node = document.createElement(tag);
    node.className = className;
    if (content) node.textContent = content;
    return node;
  }

  const news = document.querySelector(".news-list");
  for (const item of project?.news ?? []) {
    const row = element("article", "news-item");
    const date = element(item.date ? "time" : "span", "news-date", item.displayDate);
    if (item.date) date.dateTime = item.date;
    const detail = element("div", "");
    detail.append(element("h3", "", item.title), element("p", "", item.text));
    if (item.links?.length) {
      const links = element("p", "news-links");
      for (const { label, href } of item.links) {
        if (links.childElementCount) links.append(" · ");
        const link = element("a", "", label);
        link.href = href;
        links.append(link);
      }
      detail.append(links);
    }
    row.append(date, detail);
    news.append(row);
  }
})();
