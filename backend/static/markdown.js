// Markdown for answers: bold, code, lists, headings, tables, paragraphs. Everything is HTML-escaped FIRST, so the output is safe to inject.
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const inline = (s) => s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
const isRow = (l) => l.trim().startsWith("|");
const isSep = (l) => l.includes("|") && /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(l);
const cells = (l) => l.trim().replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());

function table(rows, sep) { // rows[0] is the header; `sep` is the |---|:---:| line that sets column alignment
  const align = cells(sep).map((c) => (/^:-+:$/.test(c) ? "center" : /-:$/.test(c) ? "right" : ""));
  const row = (cs, tag) => "<tr>" + cs.map((c, i) => `<${tag}${align[i] ? ` style="text-align:${align[i]}"` : ""}>${inline(c)}</${tag}>`).join("") + "</tr>";
  const [head, ...body] = rows.map(cells);
  return `<div class="tablewrap"><table><thead>${row(head, "th")}</thead><tbody>${body.map((r) => row(r, "td")).join("")}</tbody></table></div>`;
}

function blocks(text) {
  const out = []; let list = null;
  const lines = text.split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (isRow(line) && i + 1 < lines.length && isSep(lines[i + 1])) { // a table: header row, separator row, then body rows
      list = null;
      const rows = [line]; let j = i + 2;
      while (j < lines.length && isRow(lines[j])) rows.push(lines[j++]);
      out.push(table(rows, lines[i + 1])); i = j - 1;
      continue;
    }
    const li = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)/);
    if (li) { if (!list) { list = []; out.push(list); } list.push(inline(li[1])); continue; }
    list = null;
    if (!line.trim()) continue;
    const h = line.match(/^#{1,6}\s+(.*)/);
    out.push(h ? `<h4>${inline(h[1])}</h4>` : `<p>${inline(line)}</p>`);
  }
  return out.map((x) => (Array.isArray(x) ? `<ul>${x.map((i) => `<li>${i}</li>`).join("")}</ul>` : x)).join("");
}

function markdown(src) {
  return esc(src).split("```").map((p, i) => (i % 2 ? `<pre><code>${p.replace(/^\w*\n/, "")}</code></pre>` : blocks(p))).join("");
}
