import { classifyText } from "./utils/api.js";

const el = (id) => document.getElementById(id);
const analyzeBtn = el("analyzeBtn");
const analyzePageBtn = el("analyzePageBtn");
const input = el("inputText");
const card = el("resultCard");
const pill = el("statusPill");
const conf = el("confPerc");
const bar = el("confBar");
const msg = el("message");
const reasonsEl = el("reasons");
const errorBox = el("errorBox");

const STYLES = {
  provavel_verdadeira: { cls: "ok",    title: "Parece confiável ✅" },
  provavel_falsa:      { cls: "bad",   title: "Pode ser desinformação ❌" },
  duvidosa:            { cls: "warn",  title: "Análise inconclusiva ⚠️" }
};

function renderResult(res) {
  // limpar estados
  errorBox.classList.add("fc-hidden");
  card.classList.remove("fc-hidden");
  pill.className = "fc-pill";
  reasonsEl.innerHTML = "";

  const label = res.label ?? "duvidosa";
  const score = Number(res.score ?? 0);
  const s = STYLES[label] || STYLES.duvidosa;

  pill.classList.add(s.cls);
  pill.textContent = s.title;

  const perc = Math.round(score * 100);
  conf.textContent = perc + "%";
  bar.style.width = Math.round(perc) + "%";

  // mensagem curta
  msg.textContent =
    label === "provavel_verdadeira" ? "O texto tem alta probabilidade de estar correto."
  : label === "provavel_falsa"      ? "Sinais de informação potencialmente falsa ou enganosa."
                                    : "Não há evidência suficiente para decidir com confiança.";

  // razões da API (se vierem)
  const reasons = Array.isArray(res.reasons) ? res.reasons : [];
  if (reasons.length) {
    reasons.slice(0, 5).forEach(r => {
      const li = document.createElement("li");
      li.textContent = r;
      reasonsEl.appendChild(li);
    });
  }
}

async function onAnalyze(text) {
  if (!text || !text.trim()) return;
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Analisando…";
  try {
    const data = await classifyText(text.trim());
    renderResult(data);
  } catch (e) {
    card.classList.add("fc-hidden");
    errorBox.textContent = "Erro ao consultar a IA: " + (e.message || e);
    errorBox.classList.remove("fc-hidden");
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analisar";
  }
}

analyzeBtn.addEventListener("click", () => onAnalyze(input.value));

// Botão para “capturar texto da página” (MVP simples: pega body.innerText até 20k chars)
analyzePageBtn.addEventListener("click", async () => {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      func: () => document.body.innerText.slice(0, 20000)
    });
    input.value = result || "";
  } catch (e) {
    errorBox.textContent = "Não foi possível ler a página: " + (e.message || e);
    errorBox.classList.remove("fc-hidden");
  }
});

// enter envia
input.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) onAnalyze(input.value);
});
