import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.165.0/build/three.module.js';


// -----------------------------------------------------------
// ICP Registration (Kabsch)
// -----------------------------------------------------------
export function optimizePointCloud(cloud, mesh) {
  const meshPos = mesh.geometry.attributes.position.array;
  const triangles = [];
  for (let i = 0; i < meshPos.length; i += 9) {
    const a = new THREE.Vector3(meshPos[i], meshPos[i + 1], meshPos[i + 2]);
    const b = new THREE.Vector3(meshPos[i + 3], meshPos[i + 4], meshPos[i + 5]);
    const c = new THREE.Vector3(meshPos[i + 6], meshPos[i + 7], meshPos[i + 8]);
    triangles.push([a, b, c]);
  }

  const pos = cloud.geometry.attributes.position;
  const maxIter = 20;
  const eps = 1e-4;
  let lastRMS = Infinity;

  for (let iter = 0; iter < maxIter; iter++) {
    const pairs = [];
    let rms = 0;
    for (let i = 0; i < pos.count; i++) {
      const p = new THREE.Vector3(pos.getX(i), pos.getY(i), pos.getZ(i));
      let bestQ = null, bestD = Infinity;
      for (const [a, b, c] of triangles) {
        const q = closestPointOnTriangle(p, a, b, c);
        const d = p.distanceToSquared(q);
        if (d < bestD) { bestD = d; bestQ = q; }
      }
      pairs.push({ p, q: bestQ });
      rms += bestD;
    }
    rms = Math.sqrt(rms / pos.count);
    console.log(`Iter ${iter + 1}: RMS=${rms.toFixed(6)}`);

    if (Math.abs(lastRMS - rms) < eps) {
      console.log("Converged.");
      break;
    }
    lastRMS = rms;

    const cp = new THREE.Vector3(), cq = new THREE.Vector3();
    pairs.forEach(({ p, q }) => { cp.add(p); cq.add(q); });
    cp.divideScalar(pairs.length); cq.divideScalar(pairs.length);

    let H = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const { p, q } of pairs) {
      const dp = [p.x - cp.x, p.y - cp.y, p.z - cp.z];
      const dq = [q.x - cq.x, q.y - cq.y, q.z - cq.z];
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) H[r][c] += dp[r] * dq[c];
    }

    const { U, V } = svd3x3(H);
    let R = multiply3x3(V, transpose3x3(U));
    if (det3x3(R) < 0) {
      V[2][0] *= -1; V[2][1] *= -1; V[2][2] *= -1;
      R = multiply3x3(V, transpose3x3(U));
    }

    const rot = new THREE.Matrix4().set(
      R[0][0], R[0][1], R[0][2], 0,
      R[1][0], R[1][1], R[1][2], 0,
      R[2][0], R[2][1], R[2][2], 0,
      0, 0, 0, 1
    );
    const t = cq.clone().sub(cp.clone().applyMatrix4(rot));

    for (let i = 0; i < pos.count; i++) {
      const v = new THREE.Vector3(pos.getX(i), pos.getY(i), pos.getZ(i));
      v.applyMatrix4(rot).add(t);
      pos.setXYZ(i, v.x, v.y, v.z);
    }
    pos.needsUpdate = true;
  }

  cloud.geometry.computeBoundingSphere();
  console.log("ICP registration complete.");
}

// -----------------------------------------------------------
// Linear Algebra Helpers
// -----------------------------------------------------------
function transpose3x3(m) { return [[m[0][0], m[1][0], m[2][0]], [m[0][1], m[1][1], m[2][1]], [m[0][2], m[1][2], m[2][2]]]; }
function multiply3x3(a, b) { const r = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]; for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) r[i][j] += a[i][k] * b[k][j]; return r; }
function det3x3(m) { return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]); }
function svd3x3(M) { const Mt = transpose3x3(M), AtA = multiply3x3(Mt, M); const { eigVecs } = eigenSym3x3(AtA); const V = eigVecs; const AV = multiply3x3(M, V); const U = []; for (let i = 0; i < 3; i++) { const n = Math.hypot(AV[0][i], AV[1][i], AV[2][i]) || 1e-9; U.push([AV[0][i] / n, AV[1][i] / n, AV[2][i] / n]); } return { U: transpose3x3(U), V }; }
function eigenSym3x3(A) { let v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]; for (let it = 0; it < 25; it++) { let p = 0, q = 1, max = Math.abs(A[0][1]); if (Math.abs(A[0][2]) > max) { p = 0; q = 2; max = Math.abs(A[0][2]); } if (Math.abs(A[1][2]) > max) { p = 1; q = 2; max = Math.abs(A[1][2]); } if (max < 1e-10) break; const phi = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]); const c = Math.cos(phi), s = Math.sin(phi); const App = A[p][p], Aqq = A[q][q], Apq = A[p][q]; A[p][p] = c * c * App - 2 * s * c * Apq + s * s * Aqq; A[q][q] = s * s * App + 2 * s * c * Apq + c * c * Aqq; A[p][q] = A[q][p] = 0; for (let r = 0; r < 3; r++) { if (r !== p && r !== q) { const Arp = A[r][p], Arq = A[r][q]; A[r][p] = A[p][r] = c * Arp - s * Arq; A[r][q] = A[q][r] = s * Arp + c * Arq; } const vrp = v[r][p], vrq = v[r][q]; v[r][p] = c * vrp - s * vrq; v[r][q] = s * vrp + c * vrq; } } return { eigVecs: v }; }
function closestPointOnTriangle(p, a, b, c) { const ab = b.clone().sub(a); const ac = c.clone().sub(a); const ap = p.clone().sub(a); const d1 = ab.dot(ap); const d2 = ac.dot(ap); if (d1 <= 0 && d2 <= 0) return a.clone(); const bp = p.clone().sub(b); const d3 = ab.dot(bp); const d4 = ac.dot(bp); if (d3 >= 0 && d4 <= d3) return b.clone(); const vc = d1 * d4 - d3 * d2; if (vc <= 0 && d1 >= 0 && d3 <= 0) return a.clone().add(ab.multiplyScalar(d1 / (d1 - d3))); const cp = p.clone().sub(c); const d5 = ab.dot(cp); const d6 = ac.dot(cp); if (d6 >= 0 && d5 <= d6) return c.clone(); const vb = d5 * d2 - d1 * d6; if (vb <= 0 && d2 >= 0 && d6 <= 0) return a.clone().add(ac.multiplyScalar(d2 / (d2 - d6))); const va = d3 * d6 - d5 * d4; if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) return b.clone().add(c.clone().sub(b).multiplyScalar((d4 - d3) / ((d4 - d3) + (d5 - d6)))); const denom = 1 / (va + vb + vc); const v = vb * denom, w = vc * denom; return a.clone().add(ab.multiplyScalar(v)).add(ac.multiplyScalar(w)); }
