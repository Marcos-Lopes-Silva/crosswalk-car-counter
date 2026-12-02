const POLL_MS = 1000;
const STATUS_LABEL = {
  idle: "iniciando", loading_model: "carregando modelo", running: "processando",
  finished: "vídeo finalizado", error: "erro",
};
const CLASS_LABEL = { car: "carro", motorcycle: "moto", bus: "ônibus", truck: "caminhão" };

const $ = (sel) => document.querySelector(sel);
const fmt = new Intl.NumberFormat("pt-BR");
const chart = $("#chart");
const tooltip = $("#tooltip");

function renderKpis(d) {
  $("#total").textContent = fmt.format(d.total);
  document.querySelectorAll("[data-class]").forEach((el) => {
    el.textContent = fmt.format(d.by_class[el.dataset.class] || 0);
  });
  $("#active").textContent = d.active_tracks;
  $("#stationary").textContent = d.stationary_tracks;
  $("#fps").textContent = d.fps.toFixed(1);
  $("#source").textContent = `Fonte: ${d.source}`;

  const status = $("#status");
  status.dataset.state = d.status;
  status.querySelector("span").textContent = STATUS_LABEL[d.status] || d.status;
  const err = $("#error");
  err.hidden = !d.error;
  err.textContent = d.error ? `Erro: ${d.error}` : "";
}

function renderChart(d) {
  const stripes = d.stripes;
  const max = Math.max(1, ...stripes.map((s) => s.count));
  const maxId = stripes.reduce((a, s) => (s.count > (a?.count ?? -1) ? s : a), null)?.id;
  const active = new Set(d.active_stripes);

  if (chart.children.length !== stripes.length) {
    chart.innerHTML = stripes.map((s) =>
      `<div class="bar-col" data-id="${s.id}"><span class="bar-value"></span><div class="bar"></div></div>`
    ).join("");
    let axis = chart.nextElementSibling;
    if (!axis || !axis.classList.contains("bar-axis")) {
      axis = document.createElement("div");
      axis.className = "bar-axis";
      chart.after(axis);
    }
    axis.innerHTML = stripes.map((s) => `<span>L${s.id}</span>`).join("");
  }

  stripes.forEach((s, i) => {
    const col = chart.children[i];
    col.dataset.count = s.count;
    col.classList.toggle("active", active.has(s.id));
    col.querySelector(".bar").style.height = `calc(var(--h) * ${s.count / max})`;
    col.querySelector(".bar-value").textContent = s.id === maxId && s.count > 0 ? fmt.format(s.count) : "";
  });

  const pct = (n) => (d.total ? `${Math.round((n / d.total) * 100)}%` : "—");
  $("#stripe-table tbody").innerHTML = stripes
    .map((s) => `<tr><td>L${s.id}</td><td>${fmt.format(s.count)}</td><td>${pct(s.count)}</td></tr>`)
    .join("");
  chart.dataset.total = d.total;
}

function renderEvents(d) {
  const ul = $("#events");
  if (!d.recent_events.length) {
    ul.innerHTML = '<li class="muted">Nenhuma ainda.</li>';
    return;
  }
  ul.innerHTML = d.recent_events.map((e) => {
    const t = new Date(e.timestamp * 1000).toLocaleTimeString("pt-BR");
    const stripes = e.stripes.length ? e.stripes.map((s) => `L${s}`).join(", ") : "nenhuma listra";
    return `<li><time>${t}</time>#${e.track_id} ${CLASS_LABEL[e.class_name] || e.class_name} — ${stripes}</li>`;
  }).join("");
}

chart.addEventListener("mousemove", (ev) => {
  const col = ev.target.closest(".bar-col");
  if (!col) { tooltip.hidden = true; return; }
  const total = Number(chart.dataset.total) || 0;
  const n = Number(col.dataset.count);
  const share = total ? ` · ${Math.round((n / total) * 100)}% dos veículos` : "";
  tooltip.textContent = `Listra L${col.dataset.id}: ${fmt.format(n)} passagens${share}`;
  const box = chart.parentElement.getBoundingClientRect();
  tooltip.style.left = `${ev.clientX - box.left + 12}px`;
  tooltip.style.top = `${ev.clientY - box.top - 32}px`;
  tooltip.hidden = false;
});
chart.addEventListener("mouseleave", () => { tooltip.hidden = true; });

$("#reset").addEventListener("click", async (ev) => {
  const btn = ev.currentTarget;
  if (btn.dataset.confirm !== "1") {
    btn.dataset.confirm = "1";
    btn.textContent = "Confirmar?";
    setTimeout(() => { btn.dataset.confirm = ""; btn.textContent = "Zerar contagens"; }, 3000);
    return;
  }
  btn.dataset.confirm = "";
  btn.textContent = "Zerar contagens";
  await fetch("/api/reset", { method: "POST" });
  poll();
});

async function poll() {
  try {
    const res = await fetch("/api/counts");
    const d = await res.json();
    renderKpis(d);
    renderChart(d);
    renderEvents(d);
  } catch (e) {
    $("#status").dataset.state = "error";
    $("#status span").textContent = "servidor indisponível";
  }
}

poll();
setInterval(poll, POLL_MS);
