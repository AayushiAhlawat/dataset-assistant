/** Clean LLM replies for display (no JSON blobs or internal field names). */

const FIELD_ALIASES = [
  [/^\s*repo_id\s*:\s*/gim, ""],
  [/^\s*\*\*repo_id\*\*\s*:\s*/gim, ""],
  [/^\s*\*\*License\*\*\s*:\s*/gim, "License: "],
  [/^\s*\*\*URL\*\*\s*:\s*/gim, ""],
  [/^\s*URL\s*:\s*/gim, ""],
  [/^\s*\*Why it fits\*\*\s*:\s*/gim, "Why it fits: "],
  [/^\s*\*\*Why it fits\*\*\s*:\s*/gim, "Why it fits: "],
  [/^\s*\*Why it fits\*\s*:\s*/gim, "Why it fits: "],
];

export function stripJsonBlocks(text) {
  let s = String(text);
  s = s.replace(/```(?:json)?\s*[\s\S]*?```/gi, "");
  const lines = s.split("\n");
  const kept = [];
  for (const line of lines) {
    const t = line.trim();
    if (t.startsWith("{") && t.endsWith("}")) continue;
    if (t.startsWith("[") && t.endsWith("]")) continue;
    if (/^"[\w_]+"\s*:/.test(t)) continue;
    kept.push(line);
  }
  return kept.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

export function fixBoldGlitches(s) {
  let t = String(s);
  // LLM typo: *Label::*repo** or *Label::**repo**
  t = t.replace(/\*([^*\n]+?)::\*+\*([^*\n]+?)\*+/g, "**$1:** $2");
  t = t.replace(/\*([^*\n]+?)\*::\*([^*\n]+?)\*\*/g, "**$1:** $2");
  t = t.replace(/\*([^*\n]+?)\*::\*\*([^*\n]+?)\*\*/g, "**$1:** $2");
  // *Label:* still single-star
  t = t.replace(/(^|[\s•-])\*([^*\n:]{2,80}):\*/g, "$1**$2:**");
  t = t.replace(/\*\*([^*\n]+)\*\*\s*\*/g, "**$1**:");
  t = t.replace(/\*([^*\n]+)\*\*\s*:/g, "**$1**:");
  t = t.replace(/::+/g, ":");
  return t;
}

export function humanizeReply(raw) {
  let s = stripJsonBlocks(raw);
  for (const [pat, repl] of FIELD_ALIASES) {
    s = s.replace(pat, repl);
  }
  s = fixBoldGlitches(s);
  return s;
}