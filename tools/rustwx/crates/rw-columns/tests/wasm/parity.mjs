// The page's side of the columns, end to end, against the native reader: read each cell's columns by byte ranges
// over HTTP as a page does (the first 64 KiB, then the one block, inflated by zlib as DecompressionStream does),
// decode the block with the wasm module, then draw the sounding's numbers with the wasm module; compare every value
// and every number with the native `rw_mpas_columns column --inputs --numbers` answers for the same cells.
//
//   node parity.mjs BASE_URL RUN_WASM NATIVE.jsonl [HOUR]
//
// BASE_URL is the run folder over a range server; NATIVE.jsonl one native answer a line.
import { inflateSync } from "node:zlib";
import { readFileSync } from "node:fs";

const [base, wasmPath, nativePath, hourArg] = process.argv.slice(2);
const hour = Number(hourArg ?? 0);
const native = readFileSync(nativePath, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const { instance } = await WebAssembly.instantiate(readFileSync(wasmPath));
const x = instance.exports;
const mem = () => new Uint8Array(x.memory.buffer);

let bytes = 0, requests = 0;
async function get(url, a, b) {
  requests++;
  const r = await fetch(url, { headers: { Range: `bytes=${a}-${b}` } });
  if (r.status !== 206) throw new Error(`${url}: ${r.status} for a range`);
  const buf = new Uint8Array(await r.arrayBuffer());
  bytes += buf.byteLength;
  return buf;
}

const heads = new Map();
async function header(url) {
  if (heads.has(url)) return heads.get(url);
  const first = await get(url, 0, 65535);
  const dv = new DataView(first.buffer, first.byteOffset);
  const H = dv.getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(first.subarray(8, 8 + H)));
  const nb = Math.ceil(head.cells / head.block);
  if (8 + H + 8 * (nb + 1) > first.byteLength) throw new Error("the header did not fit the first read");
  const off = [];
  for (let i = 0; i <= nb; i++) off.push(Number(dv.getBigUint64(8 + H + 8 * i, true)));
  const coding = new Float64Array(4 * head.levels);
  head.coding.forEach((c, k) => {
    coding[4 * k] = c.type === "linear" ? 0 : c.type === "log10" ? 1 : 2;
    coding[4 * k + 1] = c.lo; coding[4 * k + 2] = c.step; coding[4 * k + 3] = c.floor ?? 0;
  });
  const h = { head, off, coding };
  heads.set(url, h);
  return h;
}

let decodeMs = 0, decodes = 0;
async function column(file, pos) {
  const url = `${base}/${file}`;
  const { head, off, coding } = await header(url);
  const b = Math.floor(pos / head.block), i = pos % head.block, L = head.levels;
  const n = Math.min(head.block, head.cells - b * head.block);
  const blob = await get(url, off[b], off[b + 1] - 1);
  const t0 = performance.now();
  const raw = inflateSync(blob);
  const pr = x.alloc(raw.byteLength), pc = x.alloc(coding.byteLength), po = x.alloc(4 * n * L);
  mem().set(raw, pr);
  mem().set(new Uint8Array(coding.buffer), pc);
  if (x.wcx_values(pr, raw.byteLength, n, L, pc, po) !== 0) throw new Error(`${file}: the block did not decode`);
  const vals = new Float32Array(x.memory.buffer, po, n * L).slice(i * L, (i + 1) * L);
  x.dealloc(pr, raw.byteLength); x.dealloc(pc, coding.byteLength); x.dealloc(po, 4 * n * L);
  decodeMs += performance.now() - t0; decodes++;
  return vals;
}

function sounding(lat, lon, c) {
  const L = c.p_hpa.length;
  const inp = new Float64Array(2 + 5 * L + 2 * (L + 1));
  inp[0] = lat; inp[1] = lon;
  [c.p_hpa, c.t_k, c.qv_gkg, c.u, c.v].forEach((a, j) => inp.set(Float64Array.from(a, (v) => v ?? NaN), 2 + j * L));
  inp.set(Float64Array.from(c.w, (v) => v ?? NaN), 2 + 5 * L);
  inp.set(Float64Array.from(c.zi, (v) => v ?? NaN), 2 + 6 * L + 1);
  const p = x.alloc(inp.byteLength);
  mem().set(new Uint8Array(inp.buffer), p);
  const t0 = performance.now();
  const at = x.sounding(p, L);
  const ms = performance.now() - t0;
  const text = new TextDecoder().decode(mem().subarray(at, at + x.result_len()));
  x.dealloc(p, inp.byteLength);
  return { out: JSON.parse(text), ms };
}

const files = { p_hpa: "pressure", t_k: "temperature", qv_gkg: "qv", u: "u", v: "v", w: "w" };
const H = String(hour).padStart(3, "0");
let valueDiffs = 0, valuesCompared = 0, numberDiffs = [], worstNumber = 0, soundMs = [], cellMs = [];
function flat(o, pre = "", out = {}) {
  for (const [k, v] of Object.entries(o ?? {})) {
    if (v && typeof v === "object" && !Array.isArray(v)) flat(v, pre + k + ".", out); else out[pre + k] = v;
  }
  return out;
}
for (const nat of native) {
  const pos = nat.column.pos;
  const t0 = performance.now();
  const got = {};
  for (const [k, f] of Object.entries(files)) got[k] = Array.from(await column(`columns/${f}/${H}.wcx`, pos));
  got.zi = Array.from(await column("columns/static/zgrid.wcx", pos));
  cellMs.push(performance.now() - t0);
  for (const k of Object.keys(got)) {
    got[k].forEach((v, j) => {
      const want = nat.inputs[k][j];
      valuesCompared++;
      const same = (want === null && Number.isNaN(v)) || Math.fround(want) === v;
      if (!same) valueDiffs++;
    });
  }
  const { out, ms } = sounding(nat.inputs.lat, nat.inputs.lon, got);
  soundMs.push(ms);
  const a = flat(out.numbers), b = flat(nat.sounding.numbers);
  for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
    if (a[k] === b[k]) continue;
    const d = typeof a[k] === "number" && typeof b[k] === "number" ? Math.abs(a[k] - b[k]) : Infinity;
    worstNumber = Math.max(worstNumber, d);
    numberDiffs.push({ pos, key: k, wasm: a[k], native: b[k] });
  }
  for (const k of ["p", "z", "t", "td", "u", "v", "omega"]) {
    const wa = out.levels[k], na = nat.sounding.levels[k];
    if (wa.length !== na.length || wa.some((v, j) => v !== na[j])) numberDiffs.push({ pos, key: `levels.${k}`, wasmLen: wa.length, nativeLen: na.length });
  }
}
const med = (a) => [...a].sort((p, q) => p - q)[Math.floor(a.length / 2)];
console.log(JSON.stringify({
  cells: native.length, hour, valuesCompared, valueDiffs, numberDiffs: numberDiffs.slice(0, 20), numberDiffCount: numberDiffs.length,
  worstNumberDiff: worstNumber, wasmBytes: readFileSync(wasmPath).byteLength,
  msPerCellRead7Fields: { median: +med(cellMs).toFixed(1), max: +Math.max(...cellMs).toFixed(1) },
  msPerBlockDecode: +(decodeMs / decodes).toFixed(2),
  msPerSounding: { median: +med(soundMs).toFixed(2), max: +Math.max(...soundMs).toFixed(2) },
  bytes, requests,
}));
