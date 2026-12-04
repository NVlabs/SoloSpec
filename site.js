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
    const date = element("time", "news-date", item.displayDate);
    date.dateTime = item.date;
    const detail = element("div", "");
    detail.append(element("h3", "", item.title), element("p", "", item.text));
    row.append(date, detail);
    news.append(row);
  }
})();
