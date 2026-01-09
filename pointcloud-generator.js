import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.165.0/build/three.module.js';
// -----------------------------------------------------------
// Generate Noisy Machined Point Cloud
// -----------------------------------------------------------
const numSamples = 4;
const noiseIntensity = 0.05;
const initialTranslationOffset = new THREE.Vector3(0.3, 0.1, 0.1);
const initialRotationAngles = new THREE.Vector3(0.1, -0.1, 0.05);

export  function generatePointCloud(mesh) {
  const positions = mesh.geometry.attributes.position.array;
  const pts = [];
  const vertexCount = positions.length / 3;

  for (let i = 0; i < vertexCount; i += 3) {
    const a = new THREE.Vector3(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    const b = new THREE.Vector3(positions[i * 3 + 3], positions[i * 3 + 4], positions[i * 3 + 5]);
    const c = new THREE.Vector3(positions[i * 3 + 6], positions[i * 3 + 7], positions[i * 3 + 8]);

    const ab = new THREE.Vector3().subVectors(b, a);
    const ac = new THREE.Vector3().subVectors(c, a);
    const n = new THREE.Vector3().crossVectors(ab, ac).normalize();

    for (let i = 0; i < numSamples; i++) {
      for (let j = 0; j < numSamples; j++) {
        const r1 = (i + Math.random()) / numSamples;
        const r2 = (j + Math.random()) / numSamples;
        const su = Math.sqrt(r1);
        const u = 1 - su;
        const v = r2 * su;
        const w = 1 - u - v;

        const base = new THREE.Vector3()
          .copy(a).multiplyScalar(u)
          .add(b.clone().multiplyScalar(v))
          .add(c.clone().multiplyScalar(w));

        const noisy = base.addScaledVector(n, (Math.random() - 0.5) * noiseIntensity);
        pts.push(applyInitialTransformation(noisy));
      }
    }
  }

  const geom = new THREE.BufferGeometry().setFromPoints(pts);
  return new THREE.Points(geom, new THREE.PointsMaterial({ color: 0x00ff00, size: 0.03 }));
}

export function analyzePatchRegion(originalGroup, meshes, hits, pointCloud) {
  // ---------- Build GLOBAL triangle soup ----------
  const worldVerts = [], triIndex = [], triNormals = [], tris = [];
  const meshTriStart = new Map();
  const bbox = new THREE.Box3();

  originalGroup.updateMatrixWorld(true);
  meshes.forEach(m => {
    const pos = m.geometry.attributes.position;
    const tmp = new THREE.Box3().setFromBufferAttribute(pos);
    tmp.min.applyMatrix4(m.matrixWorld);
    tmp.max.applyMatrix4(m.matrixWorld);
    bbox.expandByPoint(tmp.min);
    bbox.expandByPoint(tmp.max);
  });
  const diag = bbox.getSize(new THREE.Vector3()).length() || 1;
  const EPS = diag * 2e-5;

  let triStart = 0, vertStart = 0;
  for (const m of meshes) {
    const g = m.geometry;
    const pos = g.attributes.position;
    const idx = g.index ? g.index.array : null;

    meshTriStart.set(m, triStart);

    // world vertices
    for (let vi = 0; vi < pos.count; vi++) {
      const p = new THREE.Vector3(pos.getX(vi), pos.getY(vi), pos.getZ(vi)).applyMatrix4(m.matrixWorld);
      worldVerts.push(p);
    }

    // triangle list
    const triCount = idx ? idx.length / 3 : pos.count / 3;
    for (let t = 0; t < triCount; t++) {
      const i3 = t * 3;
      const ia = idx ? idx[i3] + vertStart : i3 + vertStart;
      const ib = idx ? idx[i3 + 1] + vertStart : i3 + 1 + vertStart;
      const ic = idx ? idx[i3 + 2] + vertStart : i3 + 2 + vertStart;

      triIndex.push(ia, ib, ic);
      const a = worldVerts[ia], b = worldVerts[ib], c = worldVerts[ic];
      const n = new THREE.Vector3().crossVectors(b.clone().sub(a), c.clone().sub(a)).normalize();
      triNormals.push(n);
      tris.push({
        a, b, c, n,
        centroid: a.clone().add(b).add(c).multiplyScalar(1 / 3)
      });
      triStart++;
    }
    vertStart = worldVerts.length;
  }

  // ---------- Seed ----------
  const hit = hits[0];
  const seedMesh = hit.object;
  const seedLocalFace = hit.faceIndex ?? 0;
  const seedTri = (meshTriStart.get(seedMesh) || 0) + seedLocalFace;

  // ---------- Vertex unification ----------
  const inv = 1 / EPS;
  const keyOf = (v) => `${Math.round(v.x * inv)},${Math.round(v.y * inv)},${Math.round(v.z * inv)}`;
  const cellToUid = new Map();
  const unifiedIndex = new Uint32Array(worldVerts.length);
  let nextUid = 0;
  for (let vi = 0; vi < worldVerts.length; vi++) {
    const k = keyOf(worldVerts[vi]);
    if (!cellToUid.has(k)) cellToUid.set(k, nextUid++);
    unifiedIndex[vi] = cellToUid.get(k);
  }

  // ---------- v2tris ----------
  const v2tris = new Map();
  const globalTriCount = triIndex.length / 3;
  for (let t = 0; t < globalTriCount; t++) {
    const i3 = t * 3;
    const ua = unifiedIndex[triIndex[i3]];
    const ub = unifiedIndex[triIndex[i3 + 1]];
    const uc = unifiedIndex[triIndex[i3 + 2]];
    for (const u of [ua, ub, uc]) {
      if (!v2tris.has(u)) v2tris.set(u, []);
      v2tris.get(u).push(t);
    }
  }

  // ---------- Region grow ----------
  const COS_SMOOTH = Math.cos(THREE.MathUtils.degToRad(60));
  const COS_PLANAR = Math.cos(THREE.MathUtils.degToRad(85));
  const planeGapTol = EPS * 10;

  const region = new Set([seedTri]);
  const queue = [seedTri];
  const visited = new Set();

  while (queue.length) {
    const t = queue.pop();
    if (visited.has(t)) continue;
    visited.add(t);

    const i3 = t * 3;
    const ua = unifiedIndex[triIndex[i3]];
    const ub = unifiedIndex[triIndex[i3 + 1]];
    const uc = unifiedIndex[triIndex[i3 + 2]];
    const neighbors = new Set([
      ...(v2tris.get(ua) || []),
      ...(v2tris.get(ub) || []),
      ...(v2tris.get(uc) || []),
    ]);

    const nA = triNormals[t];
    const cA = tris[t].centroid;

    for (const n of neighbors) {
      if (region.has(n)) continue;
      const nB = triNormals[n];
      const cB = tris[n].centroid;
      const dot = nA.dot(nB);

      if (Math.abs(dot) > COS_SMOOTH) {
        region.add(n);
        queue.push(n);
        continue;
      }
      const coplanar = Math.abs(dot) > COS_PLANAR &&
        Math.abs(cA.clone().sub(cB).dot(nA)) < planeGapTol;
      if (coplanar) {
        region.add(n);
        queue.push(n);
      }
    }
  }

  // ---------- Point segmentation (against real triangles) ----------
  const pts = [];
  if (pointCloud) {
    const delta = 0.06;
    const arr = pointCloud.geometry.attributes.position.array;
    const regionArr = Array.from(region);
    const keptIdx = new Set();

    for (let ri = 0; ri < regionArr.length; ri++) {
      const t = regionArr[ri];
      const { a, b, c, n } = tris[t];

      for (let i = 0; i < arr.length; i += 3) {
        if (keptIdx.has(i)) continue;
        const p = new THREE.Vector3(arr[i], arr[i + 1], arr[i + 2]);

        // perpendicular distance
        const distToPlane = Math.abs(n.dot(p.clone().sub(a)));
        if (distToPlane > delta) continue;

        // barycentric inside check
        const v0 = b.clone().sub(a);
        const v1 = c.clone().sub(a);
        const v2 = p.clone().sub(a);
        const d00 = v0.dot(v0), d01 = v0.dot(v1), d11 = v1.dot(v1);
        const d20 = v2.dot(v0), d21 = v2.dot(v1);
        const denom = d00 * d11 - d01 * d01;
        const v = (d11 * d20 - d01 * d21) / denom;
        const w = (d00 * d21 - d01 * d20) / denom;
        const u = 1 - v - w;

        if (u >= -1e-6 && v >= -1e-6 && w >= -1e-6) {
          keptIdx.add(i);
        }
      }
    }

    keptIdx.forEach(i => pts.push(new THREE.Vector3(arr[i], arr[i + 1], arr[i + 2])));
  }

  console.log(`Region extracted: ${region.size} tris, ${pts.length} nearby points`);
  return { tris, region, pts };
}

function applyInitialTransformation(p) {
  const rot = new THREE.Matrix4().makeRotationFromEuler(
    new THREE.Euler(initialRotationAngles.x, initialRotationAngles.y, initialRotationAngles.z)
  );

  return p.clone().applyMatrix4(rot).add(initialTranslationOffset);
}