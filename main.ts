const fs = require('node:fs');

// Fastest top-10 word frequency.
// Words of up to 11 letters are encoded exactly as a base-26 integer with a
// leading sentinel digit (26^11 * 1.04 < 2^53, so the encoding is exact and
// unique per word) and counted in a custom open-addressing hash table over
// typed arrays: no string is allocated per token. Longer words are keyed by
// a 32-bit FNV-1a hash stored as a negative key, and every hash hit is
// verified by comparing the actual bytes, so hash collisions (crafted or
// not) can never merge two different words.
function solve(buf) {
  const n = buf.length;
  // cap ~ n/8 measured fastest across vocab sizes (smaller tables cost less
  // to allocate/zero; grow() covers vocab-heavy inputs). State-machine scan
  // and hash mixing were both measured slower, so the nested-loop scan and
  // plain multiplicative index stay.
  let cap = 1024;
  while (cap < n / 8) cap <<= 1;
  let mask = cap - 1;
  let keys = new Float64Array(cap); // 0 empty; >0 encoded short word; <0 long-word hash
  let counts = new Uint32Array(cap);
  let offs = new Uint32Array(cap);
  let lens = new Uint32Array(cap);
  let occupied = new Int32Array(cap);
  let distinct = 0;

  function grow() {
    const oldKeys = keys, oldCounts = counts, oldOffs = offs, oldLens = lens;
    const oldOcc = occupied, oldDistinct = distinct;
    cap <<= 1; mask = cap - 1;
    keys = new Float64Array(cap);
    counts = new Uint32Array(cap);
    offs = new Uint32Array(cap);
    lens = new Uint32Array(cap);
    occupied = new Int32Array(cap);
    distinct = 0;
    for (let k = 0; k < oldDistinct; k++) {
      const o = oldOcc[k];
      const key = oldKeys[o];
      let idx = (key > 0 ? Math.imul(key, 2654435761) : (-key - 1) | 0) & mask;
      while (counts[idx] !== 0) idx = (idx + 1) & mask;
      keys[idx] = key;
      counts[idx] = oldCounts[o];
      offs[idx] = oldOffs[o];
      lens[idx] = oldLens[o];
      occupied[distinct++] = idx;
    }
  }

  let i = 0;
  while (i < n) {
    let c = buf[i];
    if (c < 97) { i++; continue; }
    const st = i;
    let enc = 1;
    while (i < n && (c = buf[i]) >= 97) { enc = enc * 26 + (c - 97); i++; }
    const len = i - st;
    if (len <= 11) {
      let idx = Math.imul(enc, 2654435761) & mask;
      while (true) {
        const k = keys[idx];
        if (k === enc) { counts[idx]++; break; }
        if (k === 0) {
          keys[idx] = enc; counts[idx] = 1; offs[idx] = st; lens[idx] = len;
          occupied[distinct++] = idx;
          if (distinct > cap * 0.8) grow();
          break;
        }
        idx = (idx + 1) & mask;
      }
    } else {
      let h = 2166136261;
      for (let j = st; j < i; j++) h = Math.imul(h ^ buf[j], 16777619);
      const key = -(h >>> 0) - 1;
      let idx = h & mask;
      while (true) {
        if (counts[idx] === 0) {
          keys[idx] = key; counts[idx] = 1; offs[idx] = st; lens[idx] = len;
          occupied[distinct++] = idx;
          if (distinct > cap * 0.8) grow();
          break;
        }
        if (keys[idx] === key && lens[idx] === len) {
          let eq = true;
          const o = offs[idx];
          for (let j = 0; j < len; j++) if (buf[o + j] !== buf[st + j]) { eq = false; break; }
          if (eq) { counts[idx]++; break; }
        }
        idx = (idx + 1) & mask;
      }
    }
  }

  const wordCmp = (a, b) => {
    const la = lens[a], lb = lens[b], oa = offs[a], ob = offs[b];
    const m = la < lb ? la : lb;
    for (let j = 0; j < m; j++) {
      const d = buf[oa + j] - buf[ob + j];
      if (d) return d;
    }
    return la - lb;
  };
  const best = [];
  const sortBest = () => best.sort((a, b) => counts[b] - counts[a] || wordCmp(a, b));
  for (let k = 0; k < distinct; k++) {
    const idx = occupied[k];
    const c = counts[idx];
    if (best.length < 10) {
      best.push(idx);
      if (best.length === 10) sortBest();
    } else {
      const w = best[9];
      if (c > counts[w] || (c === counts[w] && wordCmp(idx, w) < 0)) {
        best[9] = idx;
        sortBest();
      }
    }
  }
  sortBest();
  let out = '';
  for (let k = 0; k < best.length; k++) {
    const idx = best[k];
    out += buf.toString('latin1', offs[idx], offs[idx] + lens[idx]) + ' ' + counts[idx] + '\n';
  }
  return out;
}

const names = fs.readdirSync('/input');
fs.mkdirSync('/output', { recursive: true });
for (const name of names) {
  if (!name.endsWith('.in')) continue;
  const buf = fs.readFileSync('/input/' + name);
  fs.writeFileSync('/output/' + name.slice(0, -3) + '.out', solve(buf));
}
