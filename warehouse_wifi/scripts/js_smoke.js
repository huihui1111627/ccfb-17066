/* 最小 DOM/fetch 桩：在 node 里真实执行 app.js，验证渲染逻辑无运行时错误。 */
const fs = require("fs");
const path = require("path");

function makeEl() {
  return {
    style: {}, dataset: {}, value: "1", textContent: "", innerHTML: "",
    width: 1120, height: 720, max: 0, checked: true,
    classList: { add() {}, remove() {} },
    getContext: () => ({
      clearRect() {}, fillRect() {}, beginPath() {}, arc() {}, fill() {},
      stroke() {}, moveTo() {}, lineTo() {}, fillText() {}, strokeRect() {},
      fillStyle: "", strokeStyle: "", lineWidth: 1, font: "", setLineDash() {},
      drawImage() {}, measureText: () => ({ width: 40 }),
    }),
    querySelectorAll: () => [],
    querySelector: () => makeEl(),
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 1120, height: 720 }),
    onclick: null, oninput: null, onchange: null,
  };
}
const els = {};
global.document = {
  getElementById: (id) => (els[id] || (els[id] = makeEl())),
  querySelectorAll: () => [{ classList: { add() {}, remove() {} }, dataset: {} }],
  querySelector: () => makeEl(),
  createElement: () => makeEl(),
};
global.fetch = async (url) => {
  const rel = url.replace(/^\//, "").split("?")[0];   // data/xxx.json
  const file = path.join(__dirname, "..", "web", rel);
  return { ok: true, json: async () => JSON.parse(fs.readFileSync(file, "utf8")) };
};

require(path.join(__dirname, "..", "web", "app.js"));
setTimeout(() => {
  console.log("app.js executed; rendered panels without throwing.");
  const ids = Object.keys(els);
  console.log("elements touched by app:", ids.length);
  console.log("kpi populated:", (els["kpi-bar"]?.innerHTML || "").length > 0);
  console.log("auth table populated:", (els["auth-table"]?.innerHTML || "").length > 0);
  console.log("confusion matrix populated:", (els["confusion-matrix"]?.innerHTML || "").length > 0);
  console.log("roam heatmap populated:", (els["roam-heat-normal"]?.innerHTML || "").length > 0);
  process.exit(0);
}, 800);
