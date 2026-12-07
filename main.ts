// Rubik's Cube solver for rubiks-cube-solver-01: Herbert Kociemba's two-phase algorithm,
// implemented from the algorithm's standard coordinates (twist, flip, UD-slice, permutation
// subsets), searching all three subgroup axes and the inverse cube (6 views) with a fixed
// deterministic node budget shared across views and cubes. Phase 1 enumerates subgroup
// entries starting two moves past the phase-1 lower bound, ordering each node's children by
// their phase-1 distance estimate (precomputed per-coordinate policy tables: for every
// twist/slice and flip/slice state, the slice-twist / slice-flip distance after each move),
// so promising subgroup entries are reached first; phase 2 is branch-and-bound against the
// best total so far. Pruning tables: slice-twist, slice-flip, flip-twist (phase 1);
// slice-corner-parity and slice-edge-parity (phase 2). No clock is read; budgets count
// search nodes only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cubie model
// Corners URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR FL BL BR.
// Coordinates: x=R, y=U, z=F. Face order U R F D L B.
const FACES = 'URFDLB';
const CPOS = [[1,1,1],[-1,1,1],[-1,1,-1],[1,1,-1],[1,-1,1],[-1,-1,1],[-1,-1,-1],[1,-1,-1]];
const CNORM = [[[0,1,0],[1,0,0],[0,0,1]],[[0,1,0],[0,0,1],[-1,0,0]],[[0,1,0],[-1,0,0],[0,0,-1]],[[0,1,0],[0,0,-1],[1,0,0]],
  [[0,-1,0],[0,0,1],[1,0,0]],[[0,-1,0],[-1,0,0],[0,0,1]],[[0,-1,0],[0,0,-1],[-1,0,0]],[[0,-1,0],[1,0,0],[0,0,-1]]];
const EPOS = [[1,1,0],[0,1,1],[-1,1,0],[0,1,-1],[1,-1,0],[0,-1,1],[-1,-1,0],[0,-1,-1],[1,0,1],[-1,0,1],[-1,0,-1],[1,0,-1]];
const ENORM = [[[0,1,0],[1,0,0]],[[0,1,0],[0,0,1]],[[0,1,0],[-1,0,0]],[[0,1,0],[0,0,-1]],
  [[0,-1,0],[1,0,0]],[[0,-1,0],[0,0,1]],[[0,-1,0],[-1,0,0]],[[0,-1,0],[0,0,-1]],
  [[0,0,1],[1,0,0]],[[0,0,1],[-1,0,0]],[[0,0,-1],[-1,0,0]],[[0,0,-1],[1,0,0]]];
const CCOL = ['URF','UFL','ULB','UBR','DFR','DLF','DBL','DRB'];
const ECOL = ['UR','UF','UL','UB','DR','DF','DL','DB','FR','FL','BL','BR'];
const FACE_NORM = [[0,1,0],[1,0,0],[0,0,1],[0,-1,0],[-1,0,0],[0,0,-1]];
const eq = (a,b) => a[0]===b[0] && a[1]===b[1] && a[2]===b[2];

// Facelet indices (Kociemba order, faces U R F D L B, row by row from outside).
const fIdx = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fIdx('U',9),fIdx('R',1),fIdx('F',3)],[fIdx('U',7),fIdx('F',1),fIdx('L',3)],
  [fIdx('U',1),fIdx('L',1),fIdx('B',3)],[fIdx('U',3),fIdx('B',1),fIdx('R',3)],
  [fIdx('D',3),fIdx('F',9),fIdx('R',7)],[fIdx('D',1),fIdx('L',9),fIdx('F',7)],
  [fIdx('D',7),fIdx('B',9),fIdx('L',7)],[fIdx('D',9),fIdx('R',9),fIdx('B',7)]];
const EDGE_FACELET = [
  [fIdx('U',6),fIdx('R',2)],[fIdx('U',8),fIdx('F',2)],[fIdx('U',4),fIdx('L',2)],[fIdx('U',2),fIdx('B',2)],
  [fIdx('D',6),fIdx('R',8)],[fIdx('D',2),fIdx('F',8)],[fIdx('D',4),fIdx('L',8)],[fIdx('D',8),fIdx('B',8)],
  [fIdx('F',6),fIdx('R',4)],[fIdx('F',4),fIdx('L',6)],[fIdx('B',6),fIdx('L',4)],[fIdx('B',4),fIdx('R',6)]];

class Cube {
  constructor(o) {
    this.cp = o ? o.cp.slice() : [0,1,2,3,4,5,6,7];
    this.co = o ? o.co.slice() : [0,0,0,0,0,0,0,0];
    this.ep = o ? o.ep.slice() : [0,1,2,3,4,5,6,7,8,9,10,11];
    this.eo = o ? o.eo.slice() : [0,0,0,0,0,0,0,0,0,0,0,0];
  }
  clone() { return new Cube(this); }
  cornerMultiply(m) {
    const cp = new Array(8), co = new Array(8);
    for (let to = 0; to < 8; to++) { const from = m.cp[to]; cp[to] = this.cp[from]; co[to] = (this.co[from] + m.co[to]) % 3; }
    this.cp = cp; this.co = co; return this;
  }
  edgeMultiply(m) {
    const ep = new Array(12), eo = new Array(12);
    for (let to = 0; to < 12; to++) { const from = m.ep[to]; ep[to] = this.ep[from]; eo[to] = (this.eo[from] + m.eo[to]) % 2; }
    this.ep = ep; this.eo = eo; return this;
  }
  turn(m) { const face = BASIC[(m/3)|0]; for (let k = 0; k <= m % 3; k++) this.cornerMultiply(face).edgeMultiply(face); return this; }
  apply(moves) { for (const m of moves) this.turn(m); return this; }
  isSolved() {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  static fromFacelets(s) {
    const c = new Cube();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      const col1 = s[CORNER_FACELET[i][(ori+1)%3]], col2 = s[CORNER_FACELET[i][(ori+2)%3]];
      const j = CCOL.findIndex(cc => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0) return null;
      c.cp[i] = j; c.co[i] = ori;
    }
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
      let j = ECOL.findIndex(ec => ec[0] === a && ec[1] === b), o = 0;
      if (j < 0) { j = ECOL.findIndex(ec => ec[0] === b && ec[1] === a); o = 1; }
      if (j < 0) return null;
      c.ep[i] = j; c.eo[i] = o;
    }
    return c;
  }
}

// The six quarter turns, derived from the geometry: rotate the face's layer by -90 degrees
// about the outward normal (clockwise seen from outside); track each cubie's primary sticker.
function deriveBasic() {
  const out = [];
  for (let face = 0; face < 6; face++) {
    const n = FACE_NORM[face];
    const axis = n.findIndex(v => v !== 0);
    const sign = n[axis];
    // rotation about axis by -90*sign degrees (right-hand rule about +axis, scaled)
    const rot = (v) => {
      const w = v.slice();
      const a = (axis + 1) % 3, b = (axis + 2) % 3;
      // clockwise looking from tip of n: for sign=+1, (a,b) -> (b,-a) in cyclic order x,y,z
      if (sign > 0) { w[a] = v[b]; w[b] = -v[a]; } else { w[a] = -v[b]; w[b] = v[a]; }
      return w;
    };
    const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
    for (let i = 0; i < 8; i++) {
      if (CPOS[i][axis] !== sign) { cp[i] = i; co[i] = 0; continue; }
      const p2 = rot(CPOS[i]);
      const j = CPOS.findIndex(p => eq(p, p2));
      cp[j] = i;
      const prim = rot(CNORM[i][0]);
      co[j] = CNORM[j].findIndex(x => eq(x, prim));
    }
    for (let i = 0; i < 12; i++) {
      if (EPOS[i][axis] !== sign) { ep[i] = i; eo[i] = 0; continue; }
      const p2 = rot(EPOS[i]);
      const j = EPOS.findIndex(p => eq(p, p2));
      ep[j] = i;
      const prim = rot(ENORM[i][0]);
      eo[j] = ENORM[j].findIndex(x => eq(x, prim));
    }
    out.push({ cp, co, ep, eo });
  }
  return out;
}
const BASIC = deriveBasic();
const moveName = (m) => FACES[(m/3)|0] + ['', '2', "'"][m % 3];

// Conjugation by a whole-cube rotation R (maps the UD axis to another axis), and inversion.
function rotateCube(cube, R) {
  const out = new Cube();
  const fp = FACE_NORM.map(n => FACE_NORM.findIndex(x => eq(x, R(n))));
  const invFp = []; fp.forEach((g, f) => invFp[g] = f);
  const cpos2 = CPOS.map(p => CPOS.findIndex(q => eq(q, R(p))));
  const epos2 = EPOS.map(p => EPOS.findIndex(q => eq(q, R(p))));
  for (let i = 0; i < 8; i++) {
    const j = cpos2[i], c = cube.cp[i], c2 = cpos2[c];
    out.cp[j] = c2;
    const want = FACES[invFp[FACES.indexOf(CCOL[c2][0])]];
    const slot = (CCOL[c].indexOf(want) + cube.co[i]) % 3;
    const dir = R(CNORM[i][slot]);
    out.co[j] = CNORM[j].findIndex(x => eq(x, dir));
  }
  for (let i = 0; i < 12; i++) {
    const j = epos2[i], c = cube.ep[i], c2 = epos2[c];
    out.ep[j] = c2;
    const want = FACES[invFp[FACES.indexOf(ECOL[c2][0])]];
    const slot = (ECOL[c].indexOf(want) + cube.eo[i]) % 2;
    const dir = R(ENORM[i][slot]);
    out.eo[j] = ENORM[j].findIndex(x => eq(x, dir));
  }
  return out;
}
function faceMapBack(R) {
  const fp = FACE_NORM.map(n => FACE_NORM.findIndex(x => eq(x, R(n))));
  const m = []; fp.forEach((g, f) => m[g] = f); return m;
}
function invertCube(cube) {
  const out = new Cube();
  for (let i = 0; i < 8; i++) { out.cp[cube.cp[i]] = i; out.co[cube.cp[i]] = (3 - cube.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { out.ep[cube.ep[i]] = i; out.eo[cube.ep[i]] = cube.eo[i]; }
  return out;
}
const ROTS = [v => v, v => [v[0], -v[2], v[1]], v => [-v[1], v[0], v[2]]];

// ---------------------------------------------------------------- coordinates & tables
const CnkT = [];
for (let n = 0; n < 13; n++) { CnkT.push(new Array(13).fill(0)); CnkT[n][0] = CnkT[n][n] = 1; for (let k = 1; k < n; k++) CnkT[n][k] = CnkT[n-1][k-1] + CnkT[n-1][k]; }
const Cnk = (n, k) => (k < 0 || k > n) ? 0 : CnkT[n][k];
const FACT = [1,1,2,6,24,120,720,5040,40320];

function permIndex(corners, start, end, fromEnd = false) {
  const maxOur = end - start, maxB = FACT[maxOur + 1], maxAll = corners ? 7 : 11, name = corners ? 'cp' : 'ep';
  const our = new Array(maxOur + 1).fill(0);
  const rotL = (a, l, r) => { const t = a[l]; for (let i = l; i < r; i++) a[i] = a[i+1]; a[r] = t; };
  const rotR = (a, l, r) => { const t = a[r]; for (let i = r; i > l; i--) a[i] = a[i-1]; a[l] = t; };
  return {
    set(cube, index) {
      for (let i = 0; i <= maxOur; i++) our[i] = i + start;
      let b = index % maxB, a = (index / maxB) | 0;
      const perm = cube[name];
      for (let i = 0; i <= maxAll; i++) perm[i] = -1;
      for (let j = 1; j <= maxOur; j++) { let k = b % (j + 1); b = (b / (j + 1)) | 0; while (k > 0) { rotR(our, 0, j); k--; } }
      let x = maxOur;
      if (fromEnd) { for (let j = 0; j <= maxAll; j++) { const c = Cnk(maxAll - j, x + 1); if (a - c >= 0) { perm[j] = our[maxOur - x]; a -= c; x--; } } }
      else { for (let j = maxAll; j >= 0; j--) { const c = Cnk(j, x + 1); if (a - c >= 0) { perm[j] = our[x]; a -= c; x--; } } }
      return cube;
    },
    get(cube) {
      const perm = cube[name];
      for (let i = 0; i <= maxOur; i++) our[i] = -1;
      let a = 0, b = 0, x = 0;
      if (fromEnd) { for (let j = maxAll; j >= 0; j--) if (start <= perm[j] && perm[j] <= end) { a += Cnk(maxAll - j, x + 1); our[maxOur - x] = perm[j]; x++; } }
      else { for (let j = 0; j <= maxAll; j++) if (start <= perm[j] && perm[j] <= end) { a += Cnk(j, x + 1); our[x] = perm[j]; x++; } }
      for (let j = maxOur; j >= 0; j--) { let k = 0; while (our[j] !== start + j) { rotL(our, 0, j); k++; } b = (j + 1) * b + k; }
      return a * maxB + b;
    }
  };
}
const COORD = {
  twist: { set(c, v) { let p = 0; for (let i = 6; i >= 0; i--) { const o = v % 3; v = (v / 3) | 0; c.co[i] = o; p += o; } c.co[7] = (3 - p % 3) % 3; return c; },
           get(c) { let v = 0; for (let i = 0; i < 7; i++) v = 3 * v + c.co[i]; return v; } },
  flip: { set(c, v) { let p = 0; for (let i = 10; i >= 0; i--) { const o = v % 2; v = (v / 2) | 0; c.eo[i] = o; p += o; } c.eo[11] = (2 - p % 2) % 2; return c; },
          get(c) { let v = 0; for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i]; return v; } },
  URFtoDLF: permIndex(true, 0, 5),
  URtoUL: permIndex(false, 0, 2),
  UBtoDF: permIndex(false, 3, 5),
  URtoDF: permIndex(false, 0, 5),
  FRtoBR: permIndex(false, 8, 11, true),
};
const cornerParity = c => { let s = 0; for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (c.cp[j] > c.cp[i]) s++; return s & 1; };

const N_TWIST = 2187, N_FLIP = 2048, N_FR = 11880, N_SLICE = 495, N_URF = 20160, N_URDF = 20160;
const MOVES2 = [0,1,2,4,7,9,10,11,13,16];
const IN2 = new Uint8Array(18); for (const m of MOVES2) IN2[m] = 1;
const PARITY_MOVE = new Uint8Array(36);
for (let p = 0; p < 2; p++) for (let m = 0; m < 18; m++) PARITY_MOVE[p*18+m] = p ^ (m % 3 !== 1 ? 1 : 0);
const NEXT1 = [], NEXT2 = [];
for (let last = 0; last < 7; last++) {
  const a = [], b = [];
  for (let face = 0; face < 6; face++) {
    if (last !== 6 && (face === last || face === last - 3)) continue;
    for (let p = 0; p < 3; p++) { const m = face * 3 + p; a.push(m); if (IN2[m]) b.push(m); }
  }
  NEXT1.push(Int8Array.from(a)); NEXT2.push(Int8Array.from(b));
}

const T = {};
function moveTable(corners, coord, size) {
  const table = new Uint16Array(size * 18);
  const cube = new Cube();
  const apply = corners ? 'cornerMultiply' : 'edgeMultiply';
  for (let i = 0; i < size; i++) {
    COORD[coord].set(cube, i);
    for (let j = 0; j < 6; j++) {
      for (let k = 0; k < 3; k++) { cube[apply](BASIC[j]); table[i*18 + j*3 + k] = COORD[coord].get(cube); }
      cube[apply](BASIC[j]);
    }
  }
  return table;
}
function initTables() {
  if (T.ready) return;
  T.twist = moveTable(true, 'twist', N_TWIST);
  T.flip = moveTable(false, 'flip', N_FLIP);
  T.FRtoBR = moveTable(false, 'FRtoBR', N_FR);
  T.URFtoDLF = moveTable(true, 'URFtoDLF', N_URF);
  T.URtoDF = moveTable(false, 'URtoDF', N_URDF);
  T.URtoUL = moveTable(false, 'URtoUL', 1320);
  T.UBtoDF = moveTable(false, 'UBtoDF', 1320);
  T.sliceOf = new Uint16Array(N_FR);
  for (let i = 0; i < N_FR; i++) T.sliceOf[i] = (i / 24) | 0;
  const sliceMove = new Int32Array(N_SLICE * 18);
  for (let s = 0; s < N_SLICE; s++) for (let m = 0; m < 18; m++) sliceMove[s*18+m] = (T.FRtoBR[s*24*18+m] / 24) | 0;
  T.merge = new Int32Array(336 * 336);
  {
    const a = new Cube(), b = new Cube();
    for (let x = 0; x < 336; x++) for (let y = 0; y < 336; y++) {
      COORD.URtoUL.set(a, x); COORD.UBtoDF.set(b, y);
      let v = 0;
      for (let i = 0; i < 8; i++) if (a.ep[i] !== -1) { if (b.ep[i] !== -1) { v = -1; break; } b.ep[i] = a.ep[i]; }
      T.merge[x*336+y] = v === -1 ? -1 : COORD.URtoDF.get(b);
    }
  }
  // Pruning tables by BFS (queue encoded states, inlined transitions).
  { // slice-twist: index twist*495+slice
    const tab = new Uint8Array(N_TWIST * N_SLICE).fill(255); tab[0] = 0;
    const q = new Int32Array(N_TWIST * N_SLICE); let qh = 0, qt = 0; q[qt++] = 0;
    const tm = T.twist;
    while (qh < qt) {
      const code = q[qh++], twist = code >> 9, slice = code & 511;
      const d = tab[twist*495+slice] + 1, t18 = twist * 18, s18 = slice * 18;
      for (let m = 0; m < 18; m++) {
        const t2 = tm[t18+m], s2 = sliceMove[s18+m], idx = t2 * 495 + s2;
        if (tab[idx] === 255) { tab[idx] = d; q[qt++] = (t2 << 9) | s2; }
      }
    }
    T.sliceTwist = tab;
  }
  { // slice-flip: index flip*495+slice
    const tab = new Uint8Array(N_FLIP * N_SLICE).fill(255); tab[0] = 0;
    const q = new Int32Array(N_FLIP * N_SLICE); let qh = 0, qt = 0; q[qt++] = 0;
    const fm = T.flip;
    while (qh < qt) {
      const code = q[qh++], flip = code >> 9, slice = code & 511;
      const d = tab[flip*495+slice] + 1, f18 = flip * 18, s18 = slice * 18;
      for (let m = 0; m < 18; m++) {
        const f2 = fm[f18+m], s2 = sliceMove[s18+m], idx = f2 * 495 + s2;
        if (tab[idx] === 255) { tab[idx] = d; q[qt++] = (f2 << 9) | s2; }
      }
    }
    T.sliceFlip = tab;
  }
  { // flip-twist: index flip*2187+twist
    const tab = new Uint8Array(N_FLIP * N_TWIST).fill(255); tab[0] = 0;
    const q = new Int32Array(N_FLIP * N_TWIST); let qh = 0, qt = 0; q[qt++] = 0;
    const fm = T.flip, tm = T.twist;
    while (qh < qt) {
      const code = q[qh++], flip = code >> 12, twist = code & 4095;
      const d = tab[flip*2187+twist] + 1, f18 = flip * 18, t18 = twist * 18;
      for (let m = 0; m < 18; m++) {
        const f2 = fm[f18+m], t2 = tm[t18+m], idx = f2 * 2187 + t2;
        if (tab[idx] === 255) { tab[idx] = d; q[qt++] = (f2 << 12) | t2; }
      }
    }
    T.flipTwist = tab;
  }
  for (const [name, move, size] of [['sliceURFParity', T.URFtoDLF, N_URF], ['sliceURDFParity', T.URtoDF, N_URDF]]) {
    const tab = new Uint8Array(size * 48).fill(255); tab[0] = 0;
    const q = new Int32Array(size * 48); let qh = 0, qt = 0; q[qt++] = 0;
    while (qh < qt) {
      const code = q[qh++], c = code >> 6, fr = (code >> 1) & 31, par = code & 1;
      const d = tab[(c*24+fr)*2+par] + 1, c18 = c * 18, fr18 = fr * 18, p18 = par * 18;
      for (let k = 0; k < 10; k++) {
        const m = MOVES2[k];
        const c2 = move[c18+m], fr2 = T.FRtoBR[fr18+m], par2 = PARITY_MOVE[p18+m];
        const idx = (c2*24+fr2)*2+par2;
        if (tab[idx] === 255) { tab[idx] = d; q[qt++] = (c2 << 6) | (fr2 << 1) | par2; }
      }
    }
    T[name] = tab;
  }
  { // Policy tables: child phase-1 distance estimates per move, for ordering phase-1 children.
    // ddST[(twist*495+slice)*18+m] = slice-twist distance after move m; ddSF likewise for flip/slice.
    const sliceMove2 = new Int32Array(N_SLICE * 18);
    for (let sl = 0; sl < N_SLICE; sl++) for (let m = 0; m < 18; m++) sliceMove2[sl*18+m] = (T.FRtoBR[sl*24*18+m] / 24) | 0;
    const ddST = new Uint8Array(N_TWIST * N_SLICE * 18);
    for (let twist = 0; twist < N_TWIST; twist++) {
      const t18 = twist * 18;
      for (let slice = 0; slice < N_SLICE; slice++) {
        const base = (twist * N_SLICE + slice) * 18, s18 = slice * 18;
        for (let m = 0; m < 18; m++) ddST[base+m] = T.sliceTwist[T.twist[t18+m] * N_SLICE + sliceMove2[s18+m]];
      }
    }
    T.ddST = ddST;
    const ddSF = new Uint8Array(N_FLIP * N_SLICE * 18);
    for (let flip = 0; flip < N_FLIP; flip++) {
      const f18 = flip * 18;
      for (let slice = 0; slice < N_SLICE; slice++) {
        const base = (flip * N_SLICE + slice) * 18, s18 = slice * 18;
        for (let m = 0; m < 18; m++) ddSF[base+m] = T.sliceFlip[T.flip[f18+m] * N_SLICE + sliceMove2[s18+m]];
      }
    }
    T.ddSF = ddSF;
  }
  T.ready = true;
}

// ---------------------------------------------------------------- search (one view)
function solveView(cube, nodes, bestLenInit, d1StartOffset) {
  const flip0 = COORD.flip.get(cube), twist0 = COORD.twist.get(cube), fr0 = COORD.FRtoBR.get(cube);
  const parity0 = cornerParity(cube), urf0 = COORD.URFtoDLF.get(cube);
  const urtoul0 = COORD.URtoUL.get(cube), ubtodf0 = COORD.UBtoDF.get(cube);
  const sliceFlip = T.sliceFlip, sliceTwist = T.sliceTwist, flipTwist = T.flipTwist;
  const flipMove = T.flip, twistMove = T.twist, frMove = T.FRtoBR, sliceOf = T.sliceOf;
  const urfMove = T.URFtoDLF, urdfMove = T.URtoDF, merge = T.merge;
  const urtoulMove = T.URtoUL, ubtodfMove = T.UBtoDF;
  const pURF = T.sliceURFParity, pURDF = T.sliceURDFParity;
  const ddST = T.ddST, ddSF = T.ddSF;
  const path = new Int8Array(64);
  const candM = new Int8Array(64 * 18), candD = new Int8Array(64 * 18);
  const ordM = new Int8Array(64 * 18), ordD = new Int8Array(64 * 18);
  let best = null, bestLen = bestLenInit, spent = 0, stop = false;

  function phase2(depth, urdf, urf, fr, par, last) {
    if ((++spent & 1023) === 0 && spent > nodes) { stop = true; return; }
    let d = pURDF[(urdf*24+fr)*2+par];
    const d2 = pURF[(urf*24+fr)*2+par]; if (d2 > d) d = d2;
    if (d === 0) { if (depth < bestLen) { best = Array.from(path.subarray(0, depth)); bestLen = depth; } return; }
    if (depth + d >= bestLen) return;
    const next = NEXT2[last];
    const u18 = urdf * 18, urf18 = urf * 18, fr18 = fr * 18, p18 = par * 18;
    for (let k = 0; k < next.length; k++) {
      const m = next[k]; path[depth] = m;
      phase2(depth + 1, urdfMove[u18+m], urfMove[urf18+m], frMove[fr18+m], PARITY_MOVE[p18+m], (m/3)|0);
      if (stop) return;
    }
  }
  function startPhase2(d1, fr) {
    let urf = urf0, par = parity0, a = urtoul0, b = ubtodf0;
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      urf = urfMove[urf*18+m]; a = urtoulMove[a*18+m]; b = ubtodfMove[b*18+m];
      if (m % 3 !== 1) par ^= 1;
    }
    const urdf = merge[a*336+b];
    let d2min = pURDF[(urdf*24+fr)*2+par];
    const dd = pURF[(urf*24+fr)*2+par]; if (dd > d2min) d2min = dd;
    if (d1 + d2min >= bestLen) return;
    phase2(d1, urdf, urf, fr, par, d1 === 0 ? 6 : (path[d1-1]/3)|0);
  }
  // dKnown is the phase-1 distance estimate max(sliceFlip, sliceTwist) for this node when the
  // parent already computed it while ordering children, else -1. The flip-twist table refines
  // it near the depth limit.
  function phase1(depth, togo, flip, twist, fr, last, dKnown) {
    if ((++spent & 1023) === 0 && spent > nodes) { stop = true; return; }
    let d = dKnown;
    if (d < 0) {
      const slice = sliceOf[fr];
      d = sliceFlip[flip*495+slice];
      const d2 = sliceTwist[twist*495+slice]; if (d2 > d) d = d2;
    }
    if (togo > 0 && d >= togo - 2) { const d3 = flipTwist[flip*2187+twist]; if (d3 > d) d = d3; }
    if (togo === 0) {
      if (d === 0 && (depth === 0 || !IN2[path[depth-1]])) startPhase2(depth, fr);
      return;
    }
    if (d > togo) return;
    const next = NEXT1[last];
    const f18 = flip * 18, t18 = twist * 18, fr18 = fr * 18;
    // Order children by their estimated phase-1 distance after the move (policy tables):
    // moves that reduce the estimate first, then equal, then increasing. The estimate changes
    // by at most one per move, so three buckets suffice. Children whose estimate already
    // exceeds the remaining depth are pruned here instead of at entry.
    const slice = sliceOf[fr];
    const dApprox = dKnown >= 0 ? dKnown
      : Math.max(sliceFlip[flip*495+slice], sliceTwist[twist*495+slice]);
    const stBase = (twist * 495 + slice) * 18, sfBase = (flip * 495 + slice) * 18;
    const base = depth * 18;
    let nc = 0, c0 = 0, c1 = 0;
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      let dd = ddST[stBase+m];
      const d2 = ddSF[sfBase+m]; if (d2 > dd) dd = d2;
      if (dd > togo - 1) continue;
      candM[base+nc] = m; candD[base+nc] = dd; nc++;
      if (dd < dApprox) c0++; else if (dd === dApprox) c1++;
    }
    let o0 = 0, o1 = c0, o2 = c0 + c1;
    for (let i = 0; i < nc; i++) {
      const dd = candD[base+i];
      const pos = base + (dd < dApprox ? o0++ : (dd === dApprox ? o1++ : o2++));
      ordM[pos] = candM[base+i]; ordD[pos] = dd;
    }
    for (let i = 0; i < nc; i++) {
      const m = ordM[base+i]; path[depth] = m;
      phase1(depth + 1, togo - 1, flipMove[f18+m], twistMove[t18+m], frMove[fr18+m], (m/3)|0, ordD[base+i]);
      if (stop) return;
    }
  }
  const slice0 = sliceOf[fr0];
  let d10 = sliceFlip[flip0*495+slice0];
  const dd = sliceTwist[twist0*495+slice0]; if (dd > d10) d10 = dd;
  const d3 = flipTwist[flip0*2187+twist0]; if (d3 > d10) d10 = d3;
  const seq = [];
  for (let d1 = d10 + d1StartOffset; d1 < bestLenInit; d1++) seq.push(d1);
  for (let d1 = d10; d1 < d10 + d1StartOffset; d1++) seq.push(d1);
  for (const d1 of seq) {
    if (stop || d1 >= bestLen) continue;
    phase1(0, d1, flip0, twist0, fr0, 6, -1);
  }
  return { moves: best, spent };
}

function solveCube(cube, pool) {
  let best = null;
  const views = [];
  for (const R of ROTS) for (const inv of [false, true]) views.push({ R, inv });
  for (const { R, inv } of views) {
    if (best && best.length <= 16) { pool.viewsLeft--; continue; }
    // Equal share of the remaining pool per remaining view, capped: views after an early
    // finish (a cube solved in 16 or fewer) inherit the saved budget.
    const budget = Math.min(3500000, Math.max(1200000, Math.floor(pool.remaining / pool.viewsLeft)));
    pool.viewsLeft--;
    let c = rotateCube(cube, R);
    if (inv) c = invertCube(c);
    const r = solveView(c, budget, best ? best.length : 23, 2);
    pool.remaining -= r.spent;
    if (!r.moves) continue;
    let moves = r.moves.slice();
    if (inv) moves = moves.reverse().map(m => ((m/3)|0) * 3 + [2,1,0][m % 3]);
    const fm = faceMapBack(R);
    moves = moves.map(m => fm[(m/3)|0] * 3 + (m % 3));
    if (!best || moves.length < best.length) best = moves;
  }
  if (!best) {
    // Fallback: plain increasing phase-1 depth, generous budget, until something solves it.
    for (const { R, inv } of views) {
      let c = rotateCube(cube, R);
      if (inv) c = invertCube(c);
      const r = solveView(c, 40000000, 23, 0);
      if (!r.moves) continue;
      let moves = r.moves.slice();
      if (inv) moves = moves.reverse().map(m => ((m/3)|0) * 3 + [2,1,0][m % 3]);
      const fm = faceMapBack(R);
      moves = moves.map(m => fm[(m/3)|0] * 3 + (m % 3));
      best = moves;
      break;
    }
  }
  return best;
}

// ---------------------------------------------------------------- main
initTables();
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const nodePool = { remaining: 150000000, viewsLeft: ids.length * 6 };
for (const id of ids) {
  const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  const moves = cube ? solveCube(cube, nodePool) : null;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
}
