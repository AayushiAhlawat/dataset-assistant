/** Safe subset of Markdown for LLM replies (no raw HTML in source). */

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function humanSourceUrl(href) {
  const raw = String(href).replace(/&amp;/g, "&");
  let parsed;
  try {
    parsed = new URL(raw);
  } catch {
    return href;
  }
  if (parsed.hostname === "datasets-server.huggingface.co") {
    const dataset = parsed.searchParams.get("dataset");
    if (!dataset) return href;
    const repo = dataset
      .split("/")
      .map((part) => encodeURIComponent(part))
      .join("/");
    let page = `https://huggingface.co/datasets/${repo}/viewer`;
    const config = parsed.searchParams.get("config");
    const split = parsed.searchParams.get("split");
    if (config && split && parsed.pathname.replace(/\/$/, "") === "/statistics") {
      page += `/${encodeURIComponent(config)}/${encodeURIComponent(split)}`;
    }
    return page.replace(/&/g, "&amp;");
  }
  if (
    parsed.hostname === "huggingface.co" &&
    /\/datasets\/.+\/resolve\/[^/]+\/README\.md$/i.test(parsed.pathname)
  ) {
    return raw.replace("/resolve/", "/blob/").replace(/&/g, "&amp;");
  }
  return href;
}

function linkHtml(label, href) {
  return `<a href="${humanSourceUrl(href)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
}

function inlineFormat(escaped) {
  let s = escaped;
  s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, (_, label, href) =>
    linkHtml(label, href)
  );
  s = s.replace(/(^|[\s(])((https?:\/\/)[^\s<)\]]+)/g, (_, prefix, href) =>
    `${prefix}${linkHtml(humanSourceUrl(href), href)}`
  );
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  // stray single-asterisk emphasis the model didn't close
  s = s.replace(/(^|[\s(])\*([^*\n]{2,120})\*/g, "$1<em>$2</em>");
  return s;
}

/**
 * @param {string} raw
 * @returns {string} HTML string
 */
export function renderMarkdown(raw) {
  const lines = String(raw).replace(/\r\n/g, "\n").split("\n");
  const parts = [];
  let i = 0;

  const flushParagraph = (buf) => {
    const t = buf.join(" ").trim();
    if (t) parts.push(`<p>${inlineFormat(escapeHtml(t))}</p>`);
    buf.length = 0;
  };

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    const h3 = trimmed.match(/^###\s+(.+)$/);
    if (h3) {
      parts.push(`<h3 class="md-h3">${inlineFormat(escapeHtml(h3[1]))}</h3>`);
      i++;
      continue;
    }

    const h2 = trimmed.match(/^##\s+(.+)$/);
    if (h2) {
      parts.push(`<h2 class="md-h2">${inlineFormat(escapeHtml(h2[1]))}</h2>`);
      i++;
      continue;
    }

    if (/^\d+\.\s/.test(trimmed)) {
      const items = [];
      while (i < lines.length) {
        const tline = lines[i].trim();
        if (!tline || !/^\d+\.\s/.test(tline)) break;
        let itemText = tline.replace(/^\d+\.\s+/, "");
        itemText = itemText.replace(/^repo_id:\s*/i, "").replace(/^\*\*repo_id\*\*:\s*/i, "");
        const subLines = [];
        i++;
        while (i < lines.length) {
          const n = lines[i];
          const nt = n.trim();
          if (!nt) {
            i++;
            break;
          }
          if (/^\d+\.\s/.test(nt) || /^#{1,3}\s/.test(nt)) break;
          if (/^[-*•]\s/.test(nt) || /^\*\*[^*]+:\*\*/.test(nt)) {
            subLines.push(nt);
            i++;
            continue;
          }
          if (/^\s{2,}\S/.test(n) || n.startsWith("\t")) {
            subLines.push(nt.replace(/^[-*•]\s*/, ""));
            i++;
            continue;
          }
          break;
        }
        items.push(buildListItem(itemText, subLines));
      }
      parts.push(`<ol class="md-ol dataset-cards">${items.join("")}</ol>`);
      continue;
    }

    if (/^[-*•]\s/.test(trimmed)) {
      const items = [];
      while (i < lines.length) {
        const nt = lines[i].trim();
        if (!nt || !/^[-*•]\s/.test(nt)) break;
        items.push(
          `<li class="md-ul-li">${inlineFormat(escapeHtml(nt.replace(/^[-*•]\s+/, "")))}</li>`
        );
        i++;
      }
      parts.push(`<ul class="md-ul">${items.join("")}</ul>`);
      continue;
    }

    const para = [];
    while (i < lines.length) {
      const nt = lines[i].trim();
      if (!nt) {
        i++;
        break;
      }
      if (/^\d+\.\s/.test(nt) || /^[-*•]\s/.test(nt) || /^#{1,3}\s/.test(nt)) break;
      para.push(nt);
      i++;
    }
    flushParagraph(para);
  }

  return parts.join("") || `<p>${inlineFormat(escapeHtml(raw))}</p>`;
}

function buildListItem(titleLine, subLines) {
  const titleHtml = inlineFormat(escapeHtml(titleLine));
  let subs = "";
  if (subLines.length) {
    const rows = subLines.map((sl) => {
      const cleaned = sl.replace(/^[-*•]\s+/, "");
      return `<li>${inlineFormat(escapeHtml(cleaned))}</li>`;
    });
    subs = `<ul class="md-meta">${rows.join("")}</ul>`;
  }
  return `<li class="md-ol-li dataset-card"><div class="dataset-title">${titleHtml}</div>${subs}</li>`;
}
