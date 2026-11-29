// Shared by the status page and the events page.

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  for (const child of children)
    node.append(child instanceof Node ? child : String(child ?? ""));
  return node;
}
const clock = (ts) =>
  new Date(ts * 1000).toLocaleString("zh-TW", {
    hour12: false,
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
const setText = (id, text) => {
  document.getElementById(id).textContent = text;
};

async function get(path) {
  const response = await fetch(path, { cache: "no-store" });
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

// Theme: follows the system until the button sets light or dark; the choice is
// remembered per browser when storage is available.
const media = matchMedia("(prefers-color-scheme: dark)");
function storedTheme() {
  try {
    return localStorage.getItem("lab-status-theme");
  } catch {
    return null;
  }
}
function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme;
  else delete document.documentElement.dataset.theme;
  const dark = theme ? theme === "dark" : media.matches;
  document.getElementById("theme").textContent = dark ? "淺色" : "深色";
  document.getElementById("theme").title = dark
    ? "切換為淺色主題"
    : "切換為深色主題";
}
document.getElementById("theme").addEventListener("click", () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : media.matches;
  const next = dark ? "light" : "dark";
  try {
    localStorage.setItem("lab-status-theme", next);
  } catch {}
  applyTheme(next);
});
media.addEventListener("change", () =>
  applyTheme(document.documentElement.dataset.theme),
);
applyTheme(storedTheme());
