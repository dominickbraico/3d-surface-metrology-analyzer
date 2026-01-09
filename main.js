// -----------------------------------------------------------
// Imports
// -----------------------------------------------------------
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.165.0/build/three.module.js';
import { OrbitControls } from 'https://cdn.jsdelivr.net/npm/three@0.165.0/examples/jsm/controls/OrbitControls.js';
import { OBJLoader } from 'https://cdn.jsdelivr.net/npm/three@0.165.0/examples/jsm/loaders/OBJLoader.js';


import { generatePointCloud, analyzePatchRegion } from './pointcloud-generator.js';
import { optimizePointCloud } from './icp-registration.js';

// -----------------------------------------------------------
// Globals & Parameters
// -----------------------------------------------------------
let scene, camera, renderer, controls;
let originalGroup, originalBackup, pointCloud;  
let patchMesh = null;
let patchPts = null;
const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();


// -----------------------------------------------------------
// Init Scene
// -----------------------------------------------------------
init();
loadModel();

function init() {
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 100);
  camera.position.set(2, 2, 6);

  renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(window.innerWidth, window.innerHeight);
  document.body.appendChild(renderer.domElement);

  controls = new OrbitControls(camera, renderer.domElement);

  const light = new THREE.HemisphereLight(0xffffff, 0x444444, 1.2);
  scene.add(light);

  // Add Global Coordinate Axes (X=red, Y=green, Z=blue)
  const axesHelper = new THREE.AxesHelper(1.5); // length of axes lines
  scene.add(axesHelper);

  window.addEventListener('resize', onWindowResize);
  window.addEventListener('click', onMouseClick);
  animate();
}

// -----------------------------------------------------------
// Load OBJ Model
// -----------------------------------------------------------
function loadModel() {
  const loader = new OBJLoader();

  loader.load('object.obj', (obj) => {
    // 1) Save references
    if (!obj) { console.error("ERROR: OBJ returned null"); return; }
    originalGroup = obj;
    originalBackup = obj.clone(true);

    // 2) Prep materials & bounds
    obj.traverse((child) => {
      if (child.isMesh) {
        child.material = new THREE.MeshPhongMaterial({
          // color: 0x888888,
          transparent: true,
          opacity: 0.8,
          side: THREE.DoubleSide,
        });
        if (child.geometry?.isBufferGeometry) {
          child.geometry.computeBoundingBox?.();
          child.geometry.computeBoundingSphere?.();
        }
      }
    });

    // 3) Add solid, then name it
    scene.add(obj);
    obj.name = "fullSolid";

    // 4) Find a mesh anywhere in the group (not just direct child)
    let mesh = null;
    obj.traverse((c) => { if (!mesh && c.isMesh) mesh = c; });
    if (!mesh) { console.error("ERROR: No mesh found in OBJ"); return; }

    // 5) Create the simulated scan, add it, then name it
    pointCloud = generatePointCloud(mesh);
    if (!pointCloud) { console.error("ERROR: Failed to create point cloud"); return; }
    scene.add(pointCloud);
    pointCloud.name = "fullPointCloud";

    // 6) Register the cloud to the mesh
    try {
      optimizePointCloud(pointCloud, mesh);
    } catch (e) {
      console.error("WARNING: optimizePointCloud failed:", e);
    }
  }, undefined, (err) => {
    console.error("ERROR: Failed to load OBJ:", err);
  });
}

// -----------------------------------------------------------
// Raycast and compute Ra / Rq
// -----------------------------------------------------------
function onMouseClick(event) {
  if (!originalGroup) return;

  // Collect meshes
  const meshes = [];
  originalGroup.traverse(o => { if (o.isMesh && o.geometry?.attributes?.position) meshes.push(o); });
  if (!meshes.length) return;

  // Raycast
  mouse.x = (event.clientX / window.innerWidth) * 2 - 1;
  mouse.y = -(event.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(mouse, camera);
  const hits = raycaster.intersectObjects(meshes, true);

  // Reset
  if (!hits.length) {
    originalGroup.traverse(o => { if (o.isMesh) o.visible = true; });
    if (pointCloud) pointCloud.visible = true;
    if (patchMesh) patchMesh.visible = false;
    if (patchPts)  patchPts.visible  = false;
    return;
  }

  // Analyze region externally
  const { tris, region, pts } = analyzePatchRegion(originalGroup, meshes, hits, pointCloud);

  // ---------- Ra / Rq computation ----------
  const { Ra, Rq } = computeRoughnessMinDistance(pts, tris, region);
  if (Ra !== undefined) {
    console.log(`Ra=${Ra.toExponential(4)}, Rq=${Rq.toExponential(4)}, pts=${pts.length}`);
  } else {
    console.log("WARNING: No nearby points - Ra/Rq skipped");
  }

  
  // ---------- THW Part 2.a True Position of features ----------//
  const truePosition  = computeTruePosition(pts);
  if (truePosition !== undefined) {
    console.log('true position:', truePosition);
  } else {
    console.log("WARNING: No truePosition - truePosition skipped");
  }

  // // ---------- THW Part 2.b Tolerance Zone  ----------//
  const { profileZone, globalMin, globalMax } = computeProfileToleranceZone(pts, tris, region);
  if (profileZone !== undefined) {
    console.log(`profileZone=${profileZone.toExponential(4)}, pts=${pts.length}`);
  } else {
     console.log("WARNING: No profileZone - profileZone skipped");
  }

  // ---------- Display ----------
  originalGroup.traverse(o => { if (o.isMesh) o.visible = false; });
  if (pointCloud) pointCloud.visible = false;
  showOnlyPatch(null, tris, region, pts);
}

function showOnlyPatch(mesh, tris, region, pts) {
  if (!region || region.size === 0) {
    console.warn("WARNING: Empty region; hiding overlays.");
    if (patchMesh) patchMesh.visible = false;
    if (patchPts)  patchPts.visible  = false;
    return;
  }

  // ---- Build a single unified triangle soup for the region ----
  const verts = [];
  const normals = [];

  for (const t of region) {
    const tri = tris[t];
    if (!tri) continue;

    // add full triangle vertices
    verts.push(
      tri.a.x, tri.a.y, tri.a.z,
      tri.b.x, tri.b.y, tri.b.z,
      tri.c.x, tri.c.y, tri.c.z
    );

    // use triangle normal for all three vertices (flat shade)
    for (let i = 0; i < 3; i++) {
      normals.push(tri.n.x, tri.n.y, tri.n.z);
    }
  }

  // if few vertices, bail
  if (verts.length < 9) {
    console.warn("WARNING: Too few vertices for patch");
    if (patchMesh) patchMesh.visible = false;
    if (patchPts)  patchPts.visible = false;
    return;
  }

  // ---- Create-once / reuse the red patch mesh ----
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
  geom.setAttribute("normal", new THREE.Float32BufferAttribute(normals, 3));
  geom.computeBoundingSphere();

  const mat = new THREE.MeshPhongMaterial({
    color: 0xff0000,
    side: THREE.DoubleSide,
    transparent: true,
    opacity: 0.6,
    flatShading: true,     // keeps the smooth region planar and solid
  });

  if (!patchMesh) {
    patchMesh = new THREE.Mesh(geom, mat);
    patchMesh.name = "patch";
    scene.add(patchMesh);
  } else {
    patchMesh.geometry.dispose();
    patchMesh.geometry = geom;
    patchMesh.material = mat;
  }

  patchMesh.visible = true;

  // ---- Show nearby points ----
  if (pts && pts.length > 0) {
    const ptsGeom = new THREE.BufferGeometry().setFromPoints(pts);
    if (!patchPts) {
      const ptsMat = new THREE.PointsMaterial({ color: 0x00ff00, size: 0.02 });
      patchPts = new THREE.Points(ptsGeom, ptsMat);
      patchPts.name = "patchPts";
      scene.add(patchPts);
    } else {
      patchPts.geometry.dispose();
      patchPts.geometry = ptsGeom;
    }
    patchPts.visible = true;
  } else {
    if (patchPts) patchPts.visible = false;
  }
}

function computeRoughnessMinDistance(pts, tris, region) {
  if (!pts || !pts.length) {
    console.log("WARNING: No points for Ra/Rq computation");
    return;
  }

  const regionArr = Array.from(region);
  const triData = regionArr.map(t => tris[t]);
  let sumAbs = 0, sumSqr = 0, N = 0;

  for (const p of pts) {
    let dmin = Infinity;

    for (const tri of triData) {
      const { a, b, c, n } = tri;

      // 1. project onto plane
      const distToPlane = n.dot(p.clone().sub(a));
      const proj = p.clone().sub(n.clone().multiplyScalar(distToPlane));

      // 2. check if inside triangle via barycentric
      const v0 = b.clone().sub(a);
      const v1 = c.clone().sub(a);
      const v2 = proj.clone().sub(a);
      const d00 = v0.dot(v0), d01 = v0.dot(v1), d11 = v1.dot(v1);
      const d20 = v2.dot(v0), d21 = v2.dot(v1);
      const denom = d00 * d11 - d01 * d01;
      const v = (d11 * d20 - d01 * d21) / denom;
      const w = (d00 * d21 - d01 * d20) / denom;
      const u = 1 - v - w;

      let d;
      if (u >= 0 && v >= 0 && w >= 0) {
        // inside triangle
        d = Math.abs(distToPlane);
      } else {
        // outside → distance to edges or vertices
        d = Math.min(
          pointSegDist(p, a, b),
          pointSegDist(p, b, c),
          pointSegDist(p, c, a)
        );
      }

      if (d < dmin) dmin = d;
    }

    sumAbs += dmin;
    sumSqr += dmin * dmin;
    N++;
  }

  const Ra = sumAbs / N;
  const Rq = Math.sqrt(sumSqr / N);
  return { Ra, Rq };
}

// ---------- HW PART 2.a: computeTruePosition ----------
// Compute centroid of a set of 3D points (e.g., hole surface samples)
function computeTruePosition(points) {
  if (!points?.length) return null;

  //https://threejs.org/docs/#Vector3
  const sum = new THREE.Vector3();
  for (const p of points) {
    sum.add(p) // This will all point coordinates added together [sum(x), sum(y), sum(z)]
  }
  return sum.divideScalar(points.length); //Average of all point coordinates
}


// ---------- HW PART 2.b: computeProfileToleranceZone ----------
// This funtion is a modified version of computeRoughnessMinDistance above.
// Inputs: pts (THREE.Vector3[]), tris ({a,b,c,n}[]), region (Set of indices)
// Output: { profileZone, globalMin, globalMax }
//
// For each point, find the min signed distance to triangles in 'region'.
// profileZone = max(distance) - min(distance)
function computeProfileToleranceZone(pts, tris, region) {
  if (!pts || !pts.length) {
    console.log("WARNING: No points for tolerance computation");
    return;
  }

  const regionArr = Array.from(region);
  const triData = regionArr.map(t => tris[t]);

  // Initialize globalMin and globalMax for the tolerance range
  let globalMin = Infinity
  let globalMax = -Infinity
  
  for (const p of pts) {
    let dmin = Infinity;

    // Define a variable signedD to store the signed distance for this point
    let signedD = 0; // Initialize with 0

    for (const tri of triData) {
      const { a, b, c, n } = tri;

      // Project point onto triangle plane
      const distToPlane = n.dot(p.clone().sub(a));
      const proj = p.clone().sub(n.clone().multiplyScalar(distToPlane));

      // Barycentric check: is projection inside triangle?
      const v0 = b.clone().sub(a);
      const v1 = c.clone().sub(a);
      const v2 = proj.clone().sub(a);
      const d00 = v0.dot(v0), d01 = v0.dot(v1), d11 = v1.dot(v1);
      const d20 = v2.dot(v0), d21 = v2.dot(v1);
      const denom = d00 * d11 - d01 * d01;
      const v = (d11 * d20 - d01 * d21) / denom;
      const w = (d00 * d21 - d01 * d20) / denom;
      const u = 1 - v - w;

      let d;
      if (u >= 0 && v >= 0 && w >= 0) {
        // Use signed perpendicular distance (not absolute)
        d = distToPlane;
      } else {
        // Outside triangle → use distance to nearest edge
        const de = Math.min(
          pointSegDist(p, a, b),
          pointSegDist(p, b, c),
          pointSegDist(p, c, a)
        );
        // Assign d with correct sign depending on normal direction
        d = Math.abs(de)*Math.sign(distToPlane)
      }

      // Keep the smallest (absolute) distance for this point
      const d_absolute = Math.abs(d)
      if (d_absolute < dmin){
        dmin = d_absolute;
        signedD = d;
      }
    }

    // Update globalMin and globalMax using the signed distance
    globalMin = Math.min(globalMin, signedD);
    globalMax = Math.max(globalMax, signedD);
  }

  // Compute total profile tolerance zone = globalMax - globalMin
  const profileZone = globalMax - globalMin;

  // Log or return the results (profileZone, globalMin, globalMax)
  console.log(`profileZone=${profileZone.toExponential(4)} (Min: ${globalMin.toExponential(4)}, Max: ${globalMax.toExponential(4)})`);
  return { profileZone, globalMin, globalMax };
}

// helper: point–segment distance
function pointSegDist(p, a, b) {
  const ab = b.clone().sub(a);
  const t = Math.max(0, Math.min(1, p.clone().sub(a).dot(ab) / ab.dot(ab)));
  const closest = a.clone().add(ab.multiplyScalar(t));
  return p.distanceTo(closest);
}

// -----------------------------------------------------------
function onWindowResize() { camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix(); renderer.setSize(window.innerWidth, window.innerHeight); }

function animate() {
  requestAnimationFrame(animate);
  if (controls) controls.update();

  // Guard: hide any renderable missing a valid position attribute
  scene.traverse(o => {
    if (o.isMesh || o.isPoints || o.isLine || o.isLineSegments) {
      const pos = o.geometry?.attributes?.position;
      if (!pos || typeof pos.count !== 'number') o.visible = false;
    }
  });

  renderer.render(scene, camera);
}
