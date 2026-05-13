import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useRef, useState, useCallback } from "react";
import {
  Upload, Share2, Grid3x3, Image as ImageIcon, Check,
  Download, Sparkles, Settings, Loader2, X, Wand2, RefreshCw,
} from "lucide-react";

export const Route = createFileRoute("/")(({
  component: Visualizer,
  head: () => ({
    meta: [
      { title: "Impex Tiles · AI Room Visualizer" },
      { name: "description", content: "Upload your room photo — AI automatically detects floor, walls and ceiling and applies your chosen tile instantly." },
    ],
  }),
} as Parameters<typeof createFileRoute<"/">>[0]));

// ─── Design tokens ─────────────────────────────────────────────────────────
const C = {
  bg: "#0C0C0C", surface: "#161616", elev: "#1E1E1E",
  border: "#2A2A2A", gold: "#C8872A", goldLight: "#E8A84A",
  text: "#F5F0E8", muted: "#9A9A8A",
};

// ─── ADE20K label indices that SegFormer returns ────────────────────────────
// Full ADE20K 150-class label list (only ones we use are marked *)
const ADE20K_LABELS: Record<number, string> = {
  0: "wall",        // *
  3: "floor",       // *
  5: "ceiling",     // *
  6: "road",
  8: "windowpane",
  14: "door",
  15: "table",
  18: "curtain",
  21: "chair",
  24: "carpet",     // treat as floor
  28: "bed",
  59: "bathtub",
  64: "countertop", // treat as wall
  67: "stairway",
};

type ZoneId = "floor" | "wall" | "ceiling";

// Pixel mask data per zone
type ZoneMasks = Record<ZoneId, Uint8ClampedArray | null>;

// ─── Perspective warp (derived from wanadev/perspective.js, Apache-2.0) ──────
function perspectiveDraw(
  ctxd: CanvasRenderingContext2D,
  src: HTMLCanvasElement,
  pts: [number, number][]
) {
  const [[d0x, d0y], [d1x, d1y], [d2x, d2y], [d3x, d3y]] = pts;
  const ow = src.width, oh = src.height;
  const dims = [
    Math.hypot(d1x - d0x, d1y - d0y),
    Math.hypot(d2x - d1x, d2y - d1y),
    Math.hypot(d3x - d2x, d3y - d2y),
    Math.hypot(d0x - d3x, d0y - d3y),
  ];
  let bi = 0, mr = 0, zn = 0;
  for (let i = 0; i < 4; i++) {
    const r = i % 2 ? dims[i] / ow : dims[i] / oh;
    if (r > mr) { bi = i; mr = r; }
    if (dims[i] === 0) zn++;
  }
  if (zn > 1) return;
  const step = 2, cs = step * 5;
  const cvst = document.createElement("canvas");
  cvst.width = ctxd.canvas.width; cvst.height = ctxd.canvas.height;
  const ctxt = cvst.getContext("2d")!;
  if (bi % 2 === 0) {
    const cvsl = document.createElement("canvas"); cvsl.width = ow; cvsl.height = cs;
    const ctxl = cvsl.getContext("2d")!; ctxl.globalCompositeOperation = "copy";
    for (let y = 0; y < oh; y += step) {
      const r = y / oh;
      const sx = d0x + (d3x - d0x) * r, sy = d0y + (d3y - d0y) * r;
      const ex = d1x + (d2x - d1x) * r, ey = d1y + (d2y - d1y) * r;
      const ag = Math.atan2(ey - sy, ex - sx), sc = Math.hypot(ex - sx, ey - sy) / ow;
      ctxl.setTransform(1, 0, 0, 1, 0, -y); ctxl.drawImage(src, 0, 0);
      ctxt.translate(sx, sy); ctxt.rotate(ag); ctxt.scale(sc, sc); ctxt.drawImage(cvsl, 0, 0);
      ctxt.setTransform(1, 0, 0, 1, 0, 0);
    }
  } else {
    const cvsl = document.createElement("canvas"); cvsl.width = cs; cvsl.height = oh;
    const ctxl = cvsl.getContext("2d")!; ctxl.globalCompositeOperation = "copy";
    for (let x = 0; x < ow; x += step) {
      const r = x / ow;
      const sx = d0x + (d1x - d0x) * r, sy = d0y + (d1y - d0y) * r;
      const ex = d3x + (d2x - d3x) * r, ey = d3y + (d2y - d3y) * r;
      const ag = Math.atan2(sx - ex, ey - sy), sc = Math.hypot(ex - sx, ey - sy) / oh;
      ctxl.setTransform(1, 0, 0, 1, -x, 0); ctxl.drawImage(src, 0, 0);
      ctxt.translate(sx, sy); ctxt.rotate(ag); ctxt.scale(sc, sc); ctxt.drawImage(cvsl, 0, 0);
      ctxt.setTransform(1, 0, 0, 1, 0, 0);
    }
  }
  ctxd.save();
  ctxd.beginPath();
  ctxd.moveTo(d0x, d0y); ctxd.lineTo(d1x, d1y); ctxd.lineTo(d2x, d2y); ctxd.lineTo(d3x, d3y);
  ctxd.closePath(); ctxd.clip();
  ctxd.globalCompositeOperation = "source-over"; ctxd.globalAlpha = 1;
  ctxd.drawImage(cvst, 0, 0);
  ctxd.restore();
}


// ═══════════════════════════════════════════════════════════════════════════════
// FULL AUTO HOMOGRAPHY PIPELINE
// Steps: mask → Canny edges → Hough lines → vanishing point → homography → warp
// ═══════════════════════════════════════════════════════════════════════════════

// ── Types ─────────────────────────────────────────────────────────────────────
type Vec2H = { x: number; y: number };
type HoughLine = { rho: number; theta: number; votes: number };
type QuadH = [Vec2H, Vec2H, Vec2H, Vec2H]; // TL, TR, BR, BL

// ── 1. CANNY EDGE DETECTION on floor mask ─────────────────────────────────────
// Input: binary mask (Uint8ClampedArray, white=floor), mask dimensions
// Output: edge pixels as binary array
function cannyEdges(
  mask: Uint8ClampedArray,
  W: number,
  H: number
): Uint8Array {
  // Step A: Gaussian blur (sigma=1.4, 5x5 kernel) to reduce noise
  const kernel = [2, 4, 5, 4, 2, 4, 9, 12, 9, 4, 5, 12, 15, 12, 5, 4, 9, 12, 9, 4, 2, 4, 5, 4, 2];
  const kSum = 159;
  const blurred = new Float32Array(W * H);

  for (let y = 2; y < H - 2; y++) {
    for (let x = 2; x < W - 2; x++) {
      let sum = 0;
      for (let ky = -2; ky <= 2; ky++) {
        for (let kx = -2; kx <= 2; kx++) {
          const ki = (ky + 2) * 5 + (kx + 2);
          const pi = ((y + ky) * W + (x + kx)) * 4;
          sum += (mask[pi] / 255) * kernel[ki];
        }
      }
      blurred[y * W + x] = sum / kSum;
    }
  }

  // Step B: Sobel gradient magnitude and direction
  const mag   = new Float32Array(W * H);
  const angle = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const gx =
        -blurred[(y-1)*W+(x-1)] + blurred[(y-1)*W+(x+1)]
        - 2*blurred[y*W+(x-1)] + 2*blurred[y*W+(x+1)]
        - blurred[(y+1)*W+(x-1)] + blurred[(y+1)*W+(x+1)];
      const gy =
        blurred[(y-1)*W+(x-1)] + 2*blurred[(y-1)*W+x] + blurred[(y-1)*W+(x+1)]
        - blurred[(y+1)*W+(x-1)] - 2*blurred[(y+1)*W+x] - blurred[(y+1)*W+(x+1)];
      mag[y*W+x]   = Math.hypot(gx, gy);
      angle[y*W+x] = Math.atan2(gy, gx);
    }
  }

  // Step C: Non-maximum suppression
  const suppressed = new Float32Array(W * H);
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const a = ((angle[y*W+x] * 180 / Math.PI) + 180) % 180;
      const m = mag[y*W+x];
      let n1 = 0, n2 = 0;
      if ((a < 22.5) || (a >= 157.5)) {
        n1 = mag[y*W+(x-1)]; n2 = mag[y*W+(x+1)];
      } else if (a < 67.5) {
        n1 = mag[(y-1)*W+(x+1)]; n2 = mag[(y+1)*W+(x-1)];
      } else if (a < 112.5) {
        n1 = mag[(y-1)*W+x]; n2 = mag[(y+1)*W+x];
      } else {
        n1 = mag[(y-1)*W+(x-1)]; n2 = mag[(y+1)*W+(x+1)];
      }
      suppressed[y*W+x] = (m >= n1 && m >= n2) ? m : 0;
    }
  }

  // Step D: Double threshold + hysteresis
  const maxMag = Math.max(...suppressed);
  const highT = maxMag * 0.2;
  const lowT  = maxMag * 0.1;
  const edges = new Uint8Array(W * H);
  const STRONG = 255, WEAK = 128;

  for (let i = 0; i < suppressed.length; i++) {
    if (suppressed[i] >= highT) edges[i] = STRONG;
    else if (suppressed[i] >= lowT) edges[i] = WEAK;
  }

  // Hysteresis: weak edges connected to strong become strong
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      if (edges[y*W+x] === WEAK) {
        const connected =
          edges[(y-1)*W+(x-1)] === STRONG || edges[(y-1)*W+x] === STRONG ||
          edges[(y-1)*W+(x+1)] === STRONG || edges[y*W+(x-1)]   === STRONG ||
          edges[y*W+(x+1)]     === STRONG || edges[(y+1)*W+(x-1)] === STRONG ||
          edges[(y+1)*W+x]     === STRONG || edges[(y+1)*W+(x+1)] === STRONG;
        edges[y*W+x] = connected ? STRONG : 0;
      }
    }
  }

  return edges;
}

// ── 2. HOUGH TRANSFORM → dominant lines ───────────────────────────────────────
// Returns top N lines sorted by vote count
function houghLines(
  edges: Uint8Array,
  W: number,
  H: number,
  numLines = 20
): HoughLine[] {
  const thetaSteps = 180;
  const dTheta = Math.PI / thetaSteps;
  const maxRho = Math.round(Math.hypot(W, H));
  const rhoSteps = maxRho * 2;
  const accumulator = new Int32Array(thetaSteps * rhoSteps);

  // Pre-compute sin/cos
  const sinT = new Float32Array(thetaSteps);
  const cosT = new Float32Array(thetaSteps);
  for (let t = 0; t < thetaSteps; t++) {
    sinT[t] = Math.sin(t * dTheta);
    cosT[t] = Math.cos(t * dTheta);
  }

  // Vote
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (edges[y * W + x] < 200) continue;
      for (let t = 0; t < thetaSteps; t++) {
        const rho = Math.round(x * cosT[t] + y * sinT[t]) + maxRho;
        if (rho >= 0 && rho < rhoSteps) {
          accumulator[t * rhoSteps + rho]++;
        }
      }
    }
  }

  // Find peaks with non-max suppression in accumulator
  const peaks: HoughLine[] = [];
  const suppR = 10, suppT = 10;
  const acc2 = new Int32Array(accumulator);

  for (let k = 0; k < numLines; k++) {
    // Find max in accumulator
    let maxVotes = 0, maxIdx = 0;
    for (let i = 0; i < acc2.length; i++) {
      if (acc2[i] > maxVotes) { maxVotes = acc2[i]; maxIdx = i; }
    }
    if (maxVotes < 15) break;

    const t = Math.floor(maxIdx / rhoSteps);
    const r = (maxIdx % rhoSteps) - maxRho;
    peaks.push({ theta: t * dTheta, rho: r, votes: maxVotes });

    // Suppress neighborhood
    for (let dt = -suppT; dt <= suppT; dt++) {
      for (let dr = -suppR; dr <= suppR; dr++) {
        const nt = t + dt, nr = r + maxRho + dr;
        if (nt >= 0 && nt < thetaSteps && nr >= 0 && nr < rhoSteps) {
          acc2[nt * rhoSteps + nr] = 0;
        }
      }
    }
  }

  return peaks;
}

// ── 3. LINE INTERSECTION ───────────────────────────────────────────────────────
function lineIntersect(l1: HoughLine, l2: HoughLine): Vec2H | null {
  // Each line: x*cos(theta) + y*sin(theta) = rho
  const cos1 = Math.cos(l1.theta), sin1 = Math.sin(l1.theta);
  const cos2 = Math.cos(l2.theta), sin2 = Math.sin(l2.theta);
  const det = cos1 * sin2 - cos2 * sin1;
  if (Math.abs(det) < 1e-10) return null; // parallel
  return {
    x: (l1.rho * sin2 - l2.rho * sin1) / det,
    y: (l2.rho * cos1 - l1.rho * cos2) / det,
  };
}

// ── 4. VANISHING POINT from line set ─────────────────────────────────────────
// Separates lines into two groups (near-horizontal convergence for floor)
// Uses RANSAC-style voting to find most consistent intersection
function findVanishingPoint(lines: HoughLine[], W: number, H: number): Vec2H | null {
  if (lines.length < 3) return null;

  // Filter: keep lines that are roughly "perspective lines" for a floor
  // i.e., theta between 20° and 80° (neither purely horizontal nor vertical)
  const perspLines = lines.filter(l => {
    const deg = l.theta * 180 / Math.PI;
    return (deg > 15 && deg < 75) || (deg > 105 && deg < 165);
  });

  if (perspLines.length < 2) {
    // Fallback: use all lines
    perspLines.push(...lines);
  }

  // RANSAC: find vanishing point with most support
  const candidates: Vec2H[] = [];
  for (let i = 0; i < perspLines.length; i++) {
    for (let j = i + 1; j < perspLines.length; j++) {
      const pt = lineIntersect(perspLines[i], perspLines[j]);
      if (pt && pt.x > -W && pt.x < W * 2 && pt.y > -H * 0.5 && pt.y < H * 1.5) {
        candidates.push(pt);
      }
    }
  }

  if (candidates.length === 0) return null;

  // Cluster: find centroid of densest cluster
  const CLUSTER_R = Math.min(W, H) * 0.15;
  let bestCount = 0, bestCenter: Vec2H = candidates[0];

  for (const c of candidates) {
    const inliers = candidates.filter(p =>
      Math.hypot(p.x - c.x, p.y - c.y) < CLUSTER_R
    );
    if (inliers.length > bestCount) {
      bestCount = inliers.length;
      bestCenter = {
        x: inliers.reduce((s, p) => s + p.x, 0) / inliers.length,
        y: inliers.reduce((s, p) => s + p.y, 0) / inliers.length,
      };
    }
  }

  // Clamp to reasonable range (VP should be near horizon, not outside image)
  bestCenter.x = Math.max(-W * 0.5, Math.min(W * 1.5, bestCenter.x));
  bestCenter.y = Math.max(-H * 0.3, Math.min(H * 0.8, bestCenter.y));

  return bestCenter;
}

// ── 5. FLOOR QUAD from mask + vanishing point ─────────────────────────────────
// Finds the 4 corners of the floor polygon using the mask boundary
// and uses the VP to ensure perspective-correct corner assignment
function extractFloorQuadH(
  mask: Uint8ClampedArray,
  maskW: number,
  maskH: number,
  vp: Vec2H | null,
  canvasW: number,
  canvasH: number
): QuadH {
  const sx = canvasW / maskW, sy = canvasH / maskH;

  // Find boundary pixels of the floor mask
  const topEdge   = new Int32Array(maskW).fill(maskH);
  const botEdge   = new Int32Array(maskW).fill(-1);
  const leftEdge  = new Int32Array(maskH).fill(maskW);
  const rightEdge = new Int32Array(maskH).fill(-1);

  for (let y = 0; y < maskH; y++) {
    for (let x = 0; x < maskW; x++) {
      if (mask[(y * maskW + x) * 4] > 128) {
        if (y < topEdge[x])   topEdge[x]   = y;
        if (y > botEdge[x])   botEdge[x]   = y;
        if (x < leftEdge[y])  leftEdge[y]  = x;
        if (x > rightEdge[y]) rightEdge[y] = x;
      }
    }
  }

  // Bottom corners: widest span in bottom 15% of mask
  const botBand = Math.floor(maskH * 0.85);
  let blX = maskW, blY = maskH - 1, brX = 0, brY = maskH - 1;
  for (let y = botBand; y < maskH; y++) {
    if (leftEdge[y]  < maskW && leftEdge[y]  < blX) { blX = leftEdge[y];  blY = y; }
    if (rightEdge[y] >= 0    && rightEdge[y] > brX) { brX = rightEdge[y]; brY = y; }
  }

  // Top corners: narrowest span in top 25% of mask (perspective convergence)
  const topBand = Math.floor(maskH * 0.25);
  let tlX = maskW / 2, tlY = 0, trX = maskW / 2, trY = 0;
  for (let y = 0; y < topBand; y++) {
    if (topEdge[y] < maskH) {
      // Look for left and right boundary at this y
      if (leftEdge[y]  < maskW) { tlX = leftEdge[y];  tlY = y; break; }
    }
  }
  for (let y = 0; y < topBand; y++) {
    if (rightEdge[y] >= 0) { trX = rightEdge[y]; trY = y; break; }
  }

  // If we have a vanishing point, snap TL and TR toward it
  // for better perspective accuracy
  if (vp) {
    const vpMaskX = vp.x / sx, vpMaskY = vp.y / sy;
    // Blend top corners toward VP by 30% — corrects for mask imprecision at top
    tlX = tlX * 0.7 + vpMaskX * 0.3;
    tlY = tlY * 0.7 + vpMaskY * 0.3;
    trX = trX * 0.7 + vpMaskX * 0.3;
    trY = trY * 0.7 + vpMaskY * 0.3;
  }

  return [
    { x: tlX * sx, y: tlY * sy }, // TL
    { x: trX * sx, y: trY * sy }, // TR
    { x: brX * sx, y: brY * sy }, // BR
    { x: blX * sx, y: blY * sy }, // BL
  ];
}

// ── 6. HOMOGRAPHY MATRIX (3×3) from 4 point correspondences ──────────────────
// Maps unit square [0,1]² to the floor quad
// Using Direct Linear Transform (DLT)
function computeHomography(quad: QuadH): number[] {
  const [tl, tr, br, bl] = quad;
  // Source: unit square corners
  // Dest: quad corners
  // Solve H such that H * [x,y,1]^T ~ [X,Y,1]^T

  const pts: [number, number, number, number][] = [
    [0, 0, tl.x, tl.y],
    [1, 0, tr.x, tr.y],
    [1, 1, br.x, br.y],
    [0, 1, bl.x, bl.y],
  ];

  // Build 8×8 matrix A from DLT equations
  const A: number[][] = [];
  for (const [x, y, X, Y] of pts) {
    A.push([-x, -y, -1,  0,  0,  0, x*X, y*X, X]);
    A.push([ 0,  0,  0, -x, -y, -1, x*Y, y*Y, Y]);
  }

  // Solve with Gaussian elimination (8 equations, 8 unknowns + scale)
  // We solve the reduced 8×8 system
  const n = 8;
  const b: number[] = [];
  const M: number[][] = [];
  for (let i = 0; i < 8; i++) {
    M.push(A[i].slice(0, 8));
    b.push(-A[i][8]);
  }

  // Forward elimination
  for (let col = 0; col < n; col++) {
    // Find pivot
    let maxRow = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(M[row][col]) > Math.abs(M[maxRow][col])) maxRow = row;
    }
    [M[col], M[maxRow]] = [M[maxRow], M[col]];
    [b[col], b[maxRow]] = [b[maxRow], b[col]];

    const piv = M[col][col];
    if (Math.abs(piv) < 1e-12) continue;

    for (let row = col + 1; row < n; row++) {
      const f = M[row][col] / piv;
      for (let k = col; k < n; k++) M[row][k] -= f * M[col][k];
      b[row] -= f * b[col];
    }
  }

  // Back substitution
  const h = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    h[i] = b[i];
    for (let j = i + 1; j < n; j++) h[i] -= M[i][j] * h[j];
    h[i] /= M[i][i] || 1;
  }

  // H is 3×3, last element = 1 (scale)
  return [...h, 1]; // [h0..h7, 1]
}

// ── 7. APPLY HOMOGRAPHY to warp tile texture ──────────────────────────────────
// For each pixel in the output canvas, compute the inverse-mapped texture coord
// Uses bilinear interpolation for smooth result
function applyHomographyWarp(
  dst: HTMLCanvasElement,
  tileSrc: HTMLCanvasElement,
  H: number[],        // 3×3 homography (row-major)
  maskFull: HTMLCanvasElement,
  tileSize: number    // physical tile size in pixels
): void {
  const W = dst.width, Hh = dst.height;
  const ctx = dst.getContext("2d")!;

  // Get inverse of H for backward mapping
  const inv = invertH(H);
  if (!inv) return;

  // Read tile source pixels
  const tctx = tileSrc.getContext("2d")!;
  const tileW = tileSrc.width, tileH = tileSrc.height;
  const tileData = tctx.getImageData(0, 0, tileW, tileH);
  const td = tileData.data;

  // Read mask
  const mctx = maskFull.getContext("2d")!;
  const maskData = mctx.getImageData(0, 0, W, Hh);
  const md = maskData.data;

  // Output buffer
  const out = ctx.createImageData(W, Hh);
  const od = out.data;

  for (let y = 0; y < Hh; y++) {
    for (let x = 0; x < W; x++) {
      const pi = (y * W + x) * 4;

      // Skip pixels outside mask
      if (md[pi + 3] < 10) continue;

      // Apply inverse homography: (x,y) → (u,v) in unit square [0,1]²
      const denom = inv[6]*x + inv[7]*y + inv[8];
      if (Math.abs(denom) < 1e-10) continue;
      let u = (inv[0]*x + inv[1]*y + inv[2]) / denom;
      let v = (inv[3]*x + inv[4]*y + inv[5]) / denom;

      // Tile repeat with modulo — creates infinite tiling
      u = ((u % 1) + 1) % 1;
      v = ((v % 1) + 1) % 1;

      // Scale to tile source size
      const tx = u * tileW, ty = v * tileH;
      const tx0 = Math.floor(tx), ty0 = Math.floor(ty);
      const tx1 = Math.min(tx0 + 1, tileW - 1);
      const ty1 = Math.min(ty0 + 1, tileH - 1);
      const fx = tx - tx0, fy = ty - ty0;

      // Bilinear interpolation
      const i00 = (ty0 * tileW + tx0) * 4;
      const i10 = (ty0 * tileW + tx1) * 4;
      const i01 = (ty1 * tileW + tx0) * 4;
      const i11 = (ty1 * tileW + tx1) * 4;

      for (let c = 0; c < 3; c++) {
        od[pi + c] = Math.round(
          td[i00+c] * (1-fx)*(1-fy) +
          td[i10+c] * fx*(1-fy) +
          td[i01+c] * (1-fx)*fy +
          td[i11+c] * fx*fy
        );
      }
      od[pi + 3] = md[pi + 3]; // carry mask alpha through
    }
  }

  ctx.putImageData(out, 0, 0);
}

// ── 8. 3×3 MATRIX INVERSE ─────────────────────────────────────────────────────
function invertH(H: number[]): number[] | null {
  const [a,b,c,d,e,f,g,h,i] = H;
  const det = a*(e*i-f*h) - b*(d*i-f*g) + c*(d*h-e*g);
  if (Math.abs(det) < 1e-12) return null;
  const inv_det = 1 / det;
  return [
    (e*i-f*h)*inv_det, (c*h-b*i)*inv_det, (b*f-c*e)*inv_det,
    (f*g-d*i)*inv_det, (a*i-c*g)*inv_det, (c*d-a*f)*inv_det,
    (d*h-e*g)*inv_det, (b*g-a*h)*inv_det, (a*e-b*d)*inv_det,
  ];
}

// ── 9. MAIN ENTRY — full auto pipeline ───────────────────────────────────────
// Called once per render when floor mask is available
// Returns: { quad, vp } for debug overlay, and draws warped tile to dstCtx
function autoHomographyWarp(
  dstCtx: CanvasRenderingContext2D,
  tileSrc: HTMLCanvasElement,
  maskData: Uint8ClampedArray,
  maskW: number, maskH: number,
  canvasW: number, canvasH: number,
  tileAcross: number,
  roomBuf: HTMLCanvasElement,
  opacity: number
): { quad: QuadH; vp: Vec2H | null } {
  // A. Canny edges on mask boundary
  const edges = cannyEdges(maskData, maskW, maskH);

  // B. Hough transform → dominant lines
  const lines = houghLines(edges, maskW, maskH, 30);

  // C. Vanishing point from line intersections
  const vp = findVanishingPoint(lines, maskW, maskH);
  const vpCanvas = vp
    ? { x: vp.x * (canvasW / maskW), y: vp.y * (canvasH / maskH) }
    : null;

  // D. Extract floor quad using mask boundary + VP
  const quad = extractFloorQuadH(maskData, maskW, maskH, vp, canvasW, canvasH);

  // E. Compute tile size in destination pixels
  const tilePixels = Math.round(canvasW / tileAcross);

  // F. Build tile texture at the right size (512x512 source → tilePixels)
  // Scale the tile source to tilePixels x tilePixels
  const tileScaled = document.createElement("canvas");
  tileScaled.width = tileScaled.height = 512; // keep 512 for UV math
  tileScaled.getContext("2d")!.drawImage(tileSrc, 0, 0, 512, 512);

  // G. Compute homography: unit square → floor quad
  // Scale quad to [0,1] space for the homography
  const normQuad: QuadH = [
    { x: quad[0].x / canvasW, y: quad[0].y / canvasH },
    { x: quad[1].x / canvasW, y: quad[1].y / canvasH },
    { x: quad[2].x / canvasW, y: quad[2].y / canvasH },
    { x: quad[3].x / canvasW, y: quad[3].y / canvasH },
  ];

  // Scale by canvas size so H operates in pixel space
  const pixQuad: QuadH = [
    { x: normQuad[0].x * canvasW, y: normQuad[0].y * canvasH },
    { x: normQuad[1].x * canvasW, y: normQuad[1].y * canvasH },
    { x: normQuad[2].x * canvasW, y: normQuad[2].y * canvasH },
    { x: normQuad[3].x * canvasW, y: normQuad[3].y * canvasH },
  ];

  const H = computeHomography(pixQuad);

  // H. Build feathered mask at canvas size
  const maskCanvas = buildMaskCanvas_inline(maskData, maskW, maskH, canvasW, canvasH);

  // I. Warp canvas — pixel-by-pixel backward mapping with bilinear interp
  const warpDst = document.createElement("canvas");
  warpDst.width = canvasW; warpDst.height = canvasH;
  applyHomographyWarp(warpDst, tileScaled, H, maskCanvas, tilePixels);

  // J. Luminosity light map for physical compositing
  const lightMap = buildLightMap_inline(roomBuf, maskCanvas, canvasW, canvasH);

  // K. Composite onto destination
  dstCtx.save();
  dstCtx.globalCompositeOperation = "source-over";
  dstCtx.globalAlpha = opacity;
  dstCtx.drawImage(warpDst, 0, 0);
  dstCtx.globalCompositeOperation = "soft-light";
  dstCtx.globalAlpha = 0.65;
  dstCtx.drawImage(lightMap, 0, 0);
  dstCtx.globalCompositeOperation = "multiply";
  dstCtx.globalAlpha = 0.22;
  dstCtx.drawImage(lightMap, 0, 0);
  dstCtx.restore();

  return { quad, vp: vpCanvas };
}

// Inline versions (duplicated to keep this file self-contained)
function buildMaskCanvas_inline(
  maskData: Uint8ClampedArray, maskW: number, maskH: number,
  canvasW: number, canvasH: number
): HTMLCanvasElement {
  const raw = document.createElement("canvas");
  raw.width = maskW; raw.height = maskH;
  const rctx = raw.getContext("2d")!;
  const id = rctx.createImageData(maskW, maskH);
  for (let i = 0; i < maskData.length; i += 4) {
    id.data[i] = id.data[i+1] = id.data[i+2] = 255;
    id.data[i+3] = maskData[i] > 128 ? 255 : 0;
  }
  rctx.putImageData(id, 0, 0);
  const out = document.createElement("canvas");
  out.width = canvasW; out.height = canvasH;
  const octx = out.getContext("2d")!;
  octx.imageSmoothingEnabled = true; octx.imageSmoothingQuality = "high";
  const feather = Math.max(3, Math.round(canvasW / 120));
  octx.filter = `blur(${feather}px)`;
  octx.drawImage(raw, 0, 0, canvasW, canvasH);
  octx.filter = "none";
  const bd = octx.getImageData(0, 0, canvasW, canvasH);
  for (let i = 3; i < bd.data.length; i += 4) {
    if (bd.data[i] > 200) bd.data[i] = 255;
    else if (bd.data[i] < 40) bd.data[i] = 0;
  }
  octx.putImageData(bd, 0, 0);
  return out;
}

function buildLightMap_inline(
  roomBuf: HTMLCanvasElement, maskCanvas: HTMLCanvasElement,
  W: number, H: number
): HTMLCanvasElement {
  const lm = document.createElement("canvas"); lm.width = W; lm.height = H;
  const lctx = lm.getContext("2d")!;
  lctx.drawImage(maskCanvas, 0, 0);
  lctx.globalCompositeOperation = "source-atop";
  lctx.drawImage(roomBuf, 0, 0, W, H);
  lctx.globalCompositeOperation = "source-over";
  const id = lctx.getImageData(0, 0, W, H); const d = id.data;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i+3] < 10) continue;
    const lum = 0.2126*d[i] + 0.7152*d[i+1] + 0.0722*d[i+2];
    const boost = Math.min(255, Math.max(0, (lum - 128) * 1.45 + 128));
    d[i] = d[i+1] = d[i+2] = boost;
  }
  lctx.putImageData(id, 0, 0);
  return lm;
}


// ─── Homography pipeline types ───────────────────────────────────────────────

// ─── Build tiled canvas ─────────────────────────────────────────────────────
// ── 1. TILED CANVAS with randomized UV offsets + grout physics ──────────────
// Randomized offsets prevent "wallpaper repeat" look on marble veins
// Grout inner shadow gives tiles physical depth
function buildTiled(
  src: HTMLCanvasElement,
  W: number, H: number,
  across: number
): HTMLCanvasElement {
  const ts = Math.round(W / across);
  const groutW = Math.max(1, Math.round(ts / 60)); // grout ~1/60th of tile
  const out = document.createElement("canvas");
  out.width = W; out.height = H;
  const ctx = out.getContext("2d")!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";

  // Seeded random for consistent offsets per tile position
  const rng = (seed: number) => {
    const s = Math.sin(seed * 9301 + 49297) * 233280;
    return s - Math.floor(s);
  };

  for (let row = 0; row * ts < H + ts; row++) {
    for (let col = 0; col * ts < W + ts; col++) {
      const seed = row * 1000 + col;
      // Random UV offset: shift source rect by up to 50% of texture size
      const ox = Math.floor(rng(seed)     * src.width  * 0.5);
      const oy = Math.floor(rng(seed + 1) * src.height * 0.5);
      const x = col * ts, y = row * ts;

      // Draw tile with UV offset using drawImage source rect
      ctx.drawImage(
        src,
        ox, oy,                          // source offset
        src.width - ox, src.height - oy, // source size (wraps naturally via repeat below)
        x, y, ts, ts
      );
      // Fill remaining if offset caused gap (draw the wrapped portion)
      if (ox > 0) {
        ctx.drawImage(src, 0, oy, ox, src.height - oy, x + (src.width - ox) * ts / src.width, y, ox * ts / src.width, ts);
      }

      // ── Grout lines with inner shadow ──────────────────────────────────
      // Right grout line
      ctx.fillStyle = "#3A3830";
      ctx.fillRect(x + ts - groutW, y, groutW, ts);
      // Bottom grout line
      ctx.fillRect(x, y + ts - groutW, ts, groutW);

      // Inner shadow on left edge of each tile (makes tile look raised)
      const shadowGrad = ctx.createLinearGradient(x, 0, x + groutW * 2.5, 0);
      shadowGrad.addColorStop(0, "rgba(0,0,0,0.22)");
      shadowGrad.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = shadowGrad;
      ctx.fillRect(x, y, groutW * 2, ts - groutW);

      // Inner shadow on top edge
      const topShadow = ctx.createLinearGradient(0, y, 0, y + groutW * 2.5);
      topShadow.addColorStop(0, "rgba(0,0,0,0.18)");
      topShadow.addColorStop(1, "rgba(0,0,0,0)");
      ctx.fillStyle = topShadow;
      ctx.fillRect(x, y, ts - groutW, groutW * 2);

      // Highlight on bottom-right (light catch)
      ctx.fillStyle = "rgba(255,255,255,0.06)";
      ctx.fillRect(x + ts - groutW * 3, y + ts - groutW * 3, groutW * 2, groutW * 2);
    }
  }
  return out;
}

// ── 2. LUMINANCE LIGHT MAP — extract room lighting for soft-light blend ──────
// Converts room area to high-contrast grayscale "light map"
// Applied via soft-light blend mode to make tile take room's actual lighting
function buildLightMap(
  roomBuf: HTMLCanvasElement,
  maskFull: HTMLCanvasElement,
  canvasW: number, canvasH: number
): HTMLCanvasElement {
  const lightMap = document.createElement("canvas");
  lightMap.width = canvasW; lightMap.height = canvasH;
  const lctx = lightMap.getContext("2d")!;

  // 1. Draw room photo clipped to mask
  lctx.drawImage(maskFull, 0, 0);
  lctx.globalCompositeOperation = "source-atop";
  lctx.drawImage(roomBuf, 0, 0, canvasW, canvasH);
  lctx.globalCompositeOperation = "source-over";

  // 2. Convert to grayscale by reading pixel data
  const imgData = lctx.getImageData(0, 0, canvasW, canvasH);
  const d = imgData.data;
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] < 10) continue; // skip transparent
    // Luminance formula (perceptual)
    const lum = 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
    // Boost contrast: stretch midtones
    const boosted = Math.min(255, Math.max(0, (lum - 128) * 1.4 + 128));
    d[i] = d[i + 1] = d[i + 2] = boosted;
  }
  lctx.putImageData(imgData, 0, 0);

  return lightMap;
}

// ── 3. MASK CANVAS with confidence feathering ────────────────────────────────
// Builds the alpha mask with feathered edges at zone boundaries
// Uses CSS filter blur on a separate "edge" pass then re-thresholds
function buildMaskCanvas(
  maskData: Uint8ClampedArray,
  maskW: number, maskH: number,
  canvasW: number, canvasH: number
): HTMLCanvasElement {
  // Step A: binary mask at native resolution
  const raw = document.createElement("canvas");
  raw.width = maskW; raw.height = maskH;
  const rctx = raw.getContext("2d")!;
  const id = rctx.createImageData(maskW, maskH);
  for (let i = 0; i < maskData.length; i += 4) {
    const on = maskData[i] > 128;
    id.data[i] = id.data[i+1] = id.data[i+2] = 255;
    id.data[i+3] = on ? 255 : 0;
  }
  rctx.putImageData(id, 0, 0);

  // Step B: scale to canvas size with bilinear smoothing
  const scaled = document.createElement("canvas");
  scaled.width = canvasW; scaled.height = canvasH;
  const sctx = scaled.getContext("2d")!;
  sctx.imageSmoothingEnabled = true;
  sctx.imageSmoothingQuality = "high";
  sctx.drawImage(raw, 0, 0, canvasW, canvasH);

  // Step C: GPU blur to create feathered alpha at edges
  const feather = Math.max(3, Math.round(canvasW / 100));
  const blurred = document.createElement("canvas");
  blurred.width = canvasW; blurred.height = canvasH;
  const bctx = blurred.getContext("2d")!;
  bctx.filter = `blur(${feather}px)`;
  bctx.drawImage(scaled, 0, 0);
  bctx.filter = "none";

  // Step D: re-threshold: solid interior, feathered edges preserved
  const bd = bctx.getImageData(0, 0, canvasW, canvasH);
  for (let i = 3; i < bd.data.length; i += 4) {
    // >85% confident = fully solid; 20-85% = feathered edge; <20% = cut off
    if      (bd.data[i] > 217) bd.data[i] = 255;
    else if (bd.data[i] < 50)  bd.data[i] = 0;
    // else keep intermediate value for feathering
  }
  bctx.putImageData(bd, 0, 0);

  return blurred;
}

// ── 4. APPLY TILE with luminance light map + soft-light blend ────────────────
function applyTileOnMask(
  ctx: CanvasRenderingContext2D,
  tiledSrc: HTMLCanvasElement,
  maskData: Uint8ClampedArray,
  maskW: number, maskH: number,
  canvasW: number, canvasH: number,
  roomBuf: HTMLCanvasElement,
  opacity: number
) {
  // Build feathered mask
  const maskFull = buildMaskCanvas(maskData, maskW, maskH, canvasW, canvasH);

  // ── Tile layer: texture clipped to mask ──
  const tileLayer = document.createElement("canvas");
  tileLayer.width = canvasW; tileLayer.height = canvasH;
  const tlctx = tileLayer.getContext("2d")!;
  tlctx.drawImage(maskFull, 0, 0);
  tlctx.globalCompositeOperation = "source-atop";
  tlctx.drawImage(tiledSrc, 0, 0, canvasW, canvasH);

  // ── Light map: high-contrast grayscale of room area ──
  const lightMap = buildLightMap(roomBuf, maskFull, canvasW, canvasH);

  // ── Composite onto main canvas ──
  ctx.save();

  // 1. Tile at full opacity inside mask
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = opacity;
  ctx.drawImage(tileLayer, 0, 0);

  // 2. soft-light blend of light map — tile "takes" room lighting
  // This is the key luminance trick: highlights stay bright, shadows stay dark
  ctx.globalCompositeOperation = "soft-light";
  ctx.globalAlpha = 0.65;
  ctx.drawImage(lightMap, 0, 0);

  // 3. multiply pass at very low opacity for shadow depth
  ctx.globalCompositeOperation = "multiply";
  ctx.globalAlpha = 0.22;
  ctx.drawImage(lightMap, 0, 0);

  ctx.restore();
}

// ─── Tile definitions ───────────────────────────────────────────────────────
type TileConfig = {
  baseColors: string[]; veinColor: string; veinColor2?: string;
  noiseOpacity: number;
  variant: "marble" | "porcelain" | "travertine" | "terrazzo";
  chips?: string[]; aiPrompt: string;
};
type TileDef = { id: string; name: string; material: string; config: TileConfig; };

const TILES: TileDef[] = [
  { id: "carrara", name: "Carrara White", material: "MARBLE", config: { baseColors: ["#F4F1EC", "#EAE6DE", "#DEDAD2"], veinColor: "#A8A49C", veinColor2: "#888480", noiseOpacity: 0.06, variant: "marble", aiPrompt: "seamless carrara white marble top-down photorealistic tileable high resolution" } },
  { id: "nero", name: "Nero Marquina", material: "MARBLE", config: { baseColors: ["#181818", "#0E0E0E", "#141414"], veinColor: "#E8E4DC", veinColor2: "#C8C0B0", noiseOpacity: 0.04, variant: "marble", aiPrompt: "seamless nero marquina black marble white veins top-down photorealistic tileable" } },
  { id: "calacatta", name: "Calacatta Gold", material: "MARBLE", config: { baseColors: ["#FAF6EE", "#F4EEE2", "#EEE4D4"], veinColor: "#C8872A", veinColor2: "#8A7848", noiseOpacity: 0.05, variant: "marble", aiPrompt: "seamless calacatta gold marble gold veins luxury top-down photorealistic tileable" } },
  { id: "travertine", name: "Travertine Beige", material: "STONE", config: { baseColors: ["#DDD0B4", "#D4C4A0", "#CAB890"], veinColor: "#8A7A5C", noiseOpacity: 0.12, variant: "travertine", aiPrompt: "seamless travertine beige stone texture top-down photorealistic tileable" } },
  { id: "neroporcelain", name: "Nero Porcelain", material: "PORCELAIN", config: { baseColors: ["#1C1C1C", "#141414", "#181818"], veinColor: "#3A3A3A", noiseOpacity: 0.03, variant: "porcelain", aiPrompt: "seamless dark charcoal polished porcelain tile top-down photorealistic tileable" } },
  { id: "terrazzo", name: "Modern Terrazzo", material: "TERRAZZO", config: { baseColors: ["#6E6E6E", "#646464", "#686868"], veinColor: "#888888", noiseOpacity: 0.08, variant: "terrazzo", chips: ["#F5F0E8", "#C8872A", "#2A2A2A", "#D4C4A8", "#9A9A8A", "#B44", "#4A6A8A", "#EEE8D8"], aiPrompt: "seamless modern terrazzo multicolor chips top-down photorealistic tileable" } },
  { id: "forest", name: "Forest Green", material: "MARBLE", config: { baseColors: ["#1F4232", "#173526", "#214535"], veinColor: "#F0EAD6", veinColor2: "#D4C8A0", noiseOpacity: 0.07, variant: "marble", aiPrompt: "seamless forest green marble cream veins top-down photorealistic tileable" } },
  { id: "blush", name: "Blush Rosa", material: "MARBLE", config: { baseColors: ["#EFD9D2", "#E8CECA", "#E2C2BA"], veinColor: "#9A6058", veinColor2: "#C49088", noiseOpacity: 0.06, variant: "marble", aiPrompt: "seamless blush rose pink marble subtle veins top-down photorealistic tileable" } },
  { id: "grigio", name: "Grigio Cement", material: "CEMENT", config: { baseColors: ["#8A8A8A", "#7E7E7E", "#848484"], veinColor: "#5A5A5A", noiseOpacity: 0.14, variant: "porcelain", aiPrompt: "seamless grey cement concrete texture top-down photorealistic tileable" } },
  { id: "onyx", name: "Black Onyx", material: "MARBLE", config: { baseColors: ["#0A0A0A", "#060606", "#0C0C0C"], veinColor: "#C8872A", veinColor2: "#D4A840", noiseOpacity: 0.03, variant: "marble", aiPrompt: "seamless black onyx marble gold veins dramatic top-down photorealistic tileable" } },
];

function hexRgb(h: string): [number, number, number] {
  const c = h.replace("#", "");
  return [parseInt(c.slice(0, 2), 16), parseInt(c.slice(2, 4), 16), parseInt(c.slice(4, 6), 16)];
}
function fbm(x: number, y: number, oct = 4): number {
  let v = 0, a = 0.5, f = 1, m = 0;
  for (let i = 0; i < oct; i++) { v += a * (Math.sin(x * f * 0.8 + Math.cos(y * f * 1.2)) * 0.5 + 0.5); m += a; a *= 0.5; f *= 2.1; }
  return v / m;
}

function generateTexture(canvas: HTMLCanvasElement, cfg: TileConfig) {
  const S = 512; canvas.width = canvas.height = S;
  const ctx = canvas.getContext("2d")!;

  // ── 1. Multi-stop base gradient ──
  const g = ctx.createLinearGradient(0, 0, S, S);
  cfg.baseColors.forEach((c, i) => g.addColorStop(i / (cfg.baseColors.length - 1), c));
  ctx.fillStyle = g; ctx.fillRect(0, 0, S, S);

  // ── 2. FBM noise baked into pixels ──
  const id = ctx.getImageData(0, 0, S, S); const d = id.data;
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    const n = (fbm(x / 60, y / 60) - 0.5) * 255 * cfg.noiseOpacity;
    const i = (y * S + x) * 4;
    d[i]   = Math.max(0, Math.min(255, d[i]   + n));
    d[i+1] = Math.max(0, Math.min(255, d[i+1] + n));
    d[i+2] = Math.max(0, Math.min(255, d[i+2] + n));
  }
  ctx.putImageData(id, 0, 0);

  // ── 3. Variant detail ──
  if (cfg.variant === "travertine") {
    for (let y = 0; y < S; y += 10 + Math.random() * 18) {
      ctx.strokeStyle = `rgba(80,60,30,${0.08 + Math.random() * 0.14})`;
      ctx.lineWidth = 0.8 + Math.random();
      ctx.beginPath(); ctx.moveTo(0, y);
      for (let x = 0; x < S; x += 20) ctx.lineTo(x, y + (Math.random()-0.5)*5);
      ctx.stroke();
    }
    for (let i = 0; i < 200; i++) {
      ctx.fillStyle = `rgba(60,44,24,${0.1 + Math.random() * 0.2})`;
      ctx.beginPath();
      ctx.ellipse(Math.random()*S, Math.random()*S, 2+Math.random()*8, 1+Math.random()*3, Math.random()*Math.PI, 0, Math.PI*2);
      ctx.fill();
    }
  } else if (cfg.variant === "porcelain") {
    ctx.strokeStyle = "rgba(0,0,0,0.18)"; ctx.lineWidth = 2;
    [S/2, S].forEach(x => { ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,S); ctx.stroke(); });
    [S/2, S].forEach(y => { ctx.beginPath(); ctx.moveTo(0,y); ctx.lineTo(S,y); ctx.stroke(); });
    // Gloss sheen
    const gl = ctx.createLinearGradient(0, 0, S*0.6, S*0.6);
    gl.addColorStop(0, "rgba(255,255,255,0.1)"); gl.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = gl; ctx.fillRect(0, 0, S, S);
  } else if (cfg.variant === "terrazzo" && cfg.chips) {
    for (let i = 0; i < 420; i++) {
      const chip = cfg.chips[Math.floor(Math.random() * cfg.chips.length)];
      const [r,g,b] = hexRgb(chip);
      ctx.fillStyle = `rgba(${r},${g},${b},${0.7 + Math.random()*0.3})`;
      ctx.beginPath();
      ctx.ellipse(Math.random()*S, Math.random()*S, 2+Math.random()*10, 2+Math.random()*8, Math.random()*Math.PI, 0, Math.PI*2);
      ctx.fill();
      ctx.strokeStyle = "rgba(0,0,0,0.28)"; ctx.lineWidth = 0.6; ctx.stroke();
    }
  } else {
    // ── MARBLE VEINS ──
    const drawVein = (thick: number, alpha: number, col: string, segs = 3) => {
      let sx = Math.random() * S * 0.3, sy = Math.random() * S;
      const vert = Math.random() > 0.6;
      if (vert) { sx = Math.random() * S; sy = Math.random() * S * 0.2; }
      ctx.beginPath(); ctx.moveTo(sx, sy);
      let cx = sx, cy = sy;
      for (let s = 0; s < segs; s++) {
        const ex = vert ? cx + (Math.random()-0.5)*S*0.3 : cx + S*(0.35 + Math.random()*0.3);
        const ey = vert ? cy + S*(0.35 + Math.random()*0.2) : cy + (Math.random()-0.5)*S*0.4;
        ctx.bezierCurveTo(
          cx+(ex-cx)*0.3+(Math.random()-0.5)*S*0.15, cy+(ey-cy)*0.3+(Math.random()-0.5)*S*0.15,
          cx+(ex-cx)*0.7+(Math.random()-0.5)*S*0.15, cy+(ey-cy)*0.7+(Math.random()-0.5)*S*0.15,
          ex, ey
        );
        cx = ex; cy = ey;
      }
      const vg = ctx.createLinearGradient(sx, sy, cx, cy);
      const [r,g,b] = hexRgb(col);
      vg.addColorStop(0, `rgba(${r},${g},${b},0)`);
      vg.addColorStop(0.15, `rgba(${r},${g},${b},${alpha})`);
      vg.addColorStop(0.5,  `rgba(${r},${g},${b},${Math.min(1, alpha*1.3)})`);
      vg.addColorStop(0.85, `rgba(${r},${g},${b},${alpha})`);
      vg.addColorStop(1, `rgba(${r},${g},${b},0)`);
      ctx.strokeStyle = vg; ctx.lineWidth = thick; ctx.lineCap = "round"; ctx.stroke();
      // Feathered halo
      ctx.lineWidth = thick * 4; ctx.globalAlpha = 0.08; ctx.stroke();
      ctx.globalAlpha = 1;
    };
    // Primary (bold)
    for (let i = 0; i < 2 + Math.floor(Math.random()*3); i++)
      drawVein(2.5 + Math.random()*3.5, 0.5 + Math.random()*0.25, cfg.veinColor, 2 + Math.floor(Math.random()*2));
    // Secondary
    const c2 = cfg.veinColor2 || cfg.veinColor;
    for (let i = 0; i < 7; i++) drawVein(0.6 + Math.random()*1.4, 0.22 + Math.random()*0.18, c2, 2);
    // Micro hair veins
    for (let i = 0; i < 14; i++) drawVein(0.3 + Math.random()*0.5, 0.08 + Math.random()*0.1, cfg.veinColor, 1);
  }

  // ── 4. Surface sheen (directional light simulation) ──
  const sh = ctx.createLinearGradient(0, 0, S*0.7, S*0.4);
  sh.addColorStop(0, "rgba(255,255,255,0.1)");
  sh.addColorStop(0.4, "rgba(255,255,255,0.03)");
  sh.addColorStop(1, "rgba(0,0,0,0)");
  ctx.fillStyle = sh; ctx.fillRect(0, 0, S, S);

  // ── 5. Fake normal map: brightness-derivative highlight ──
  // Read texture, compute local brightness gradient, add as specular highlight
  const texData = ctx.getImageData(0, 0, S, S);
  const nd = texData.data;
  const specular = ctx.createImageData(S, S);
  const sp = specular.data;
  for (let y = 1; y < S-1; y++) {
    for (let x = 1; x < S-1; x++) {
      const i = (y*S+x)*4;
      const lum = (nd[i]*0.299 + nd[i+1]*0.587 + nd[i+2]*0.114);
      // Sobel X and Y derivatives
      const lumL = (nd[i-4]*0.299 + nd[i-4+1]*0.587 + nd[i-4+2]*0.114);
      const lumR = (nd[i+4]*0.299 + nd[i+4+1]*0.587 + nd[i+4+2]*0.114);
      const lumU = (nd[(i-S*4)]*0.299 + nd[(i-S*4)+1]*0.587 + nd[(i-S*4)+2]*0.114);
      const lumD = (nd[(i+S*4)]*0.299 + nd[(i+S*4)+1]*0.587 + nd[(i+S*4)+2]*0.114);
      const gx = (lumR - lumL) / 2;
      const gy = (lumD - lumU) / 2;
      // Light direction: top-left
      const spec = Math.max(0, (-gx - gy) / 2);
      const boost = spec * 40;
      sp[i]   = Math.min(255, nd[i]   + boost);
      sp[i+1] = Math.min(255, nd[i+1] + boost);
      sp[i+2] = Math.min(255, nd[i+2] + boost);
      sp[i+3] = Math.min(255, boost * 1.5); // alpha proportional to highlight
    }
  }
  ctx.globalCompositeOperation = "screen";
  ctx.globalAlpha = 0.25;
  ctx.putImageData(specular, 0, 0);
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;

  // ── 6. Edge vignette ──
  const vg = ctx.createRadialGradient(S/2, S/2, S*0.25, S/2, S/2, S*0.8);
  vg.addColorStop(0, "rgba(0,0,0,0)"); vg.addColorStop(1, "rgba(0,0,0,0.2)");
  ctx.fillStyle = vg; ctx.fillRect(0, 0, S, S);
}


// ─── Segmentation state ─────────────────────────────────────────────────────
type SegState = "idle" | "loading-model" | "running" | "done" | "error";

// ─── Main component ─────────────────────────────────────────────────────────
function Visualizer() {
  const canvasRef    = useRef<HTMLCanvasElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const tileTexRef   = useRef<HTMLCanvasElement[]>([]);
  const aiTexRef     = useRef<Array<HTMLImageElement | null>>([]);
  const roomImgRef   = useRef<HTMLImageElement | null>(null);
  const roomBufRef   = useRef<HTMLCanvasElement | null>(null);
  const segMasksRef  = useRef<ZoneMasks>({ floor: null, wall: null, ceiling: null });
  const maskSizeRef  = useRef<{ w: number; h: number }>({ w: 512, h: 512 });

  const [tab, setTab]              = useState<"tile" | "room">("tile");
  const [tileIdx, setTileIdx]      = useState(0);
  const [activeZones, setActiveZones] = useState<Set<ZoneId>>(new Set(["floor"]));
  const [segState, setSegState]    = useState<SegState>("idle");
  const [segProgress, setSegProgress] = useState("");
  const [detectedZones, setDetectedZones] = useState<Set<ZoneId>>(new Set());
  const [toast, setToast]          = useState<string | null>(null);
  const [aiLoading, setAiLoading]  = useState<Record<string, boolean>>({});
  const [useAi, setUseAi]          = useState<Record<string, boolean>>({});
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [hfToken, setHfToken]      = useState("");
  const [tilesAcross, setTilesAcross] = useState(6);
  const [opacity, setOpacity]      = useState(92);
  const [ready, setReady]          = useState(false);
  const [hasRoom, setHasRoom]      = useState(false);

  const showToast = (msg: string, ms = 2800) => { setToast(msg); setTimeout(() => setToast(null), ms); };

  useEffect(() => {
    // Generate textures progressively — UI stays responsive, tiles appear one by one
    const arr: HTMLCanvasElement[] = [];
    TILES.forEach(() => { const c = document.createElement("canvas"); arr.push(c); });
    tileTexRef.current = arr;
    aiTexRef.current = TILES.map(() => null);
    const tok = localStorage.getItem("impex_hf_token") || "";
    if (tok) setHfToken(tok);

    let idx = 0;
    const genNext = () => {
      if (idx >= TILES.length) { setReady(true); return; }
      generateTexture(arr[idx], TILES[idx].config);
      idx++;
      // Yield to browser between each texture so UI doesn't freeze
      if (typeof requestIdleCallback !== "undefined") {
        requestIdleCallback(genNext, { timeout: 300 });
      } else {
        setTimeout(genNext, 4);
      }
    };
    // Start after first paint
    requestAnimationFrame(() => genNext());
  }, []);

  // ── Core render ──
  const render = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas || !ready) return;
    const parent = canvas.parentElement!;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = parent.clientWidth, H = parent.clientHeight;
    if (!W || !H) return;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.width = W + "px"; canvas.style.height = H + "px";
    const ctx = canvas.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Draw room
    if (roomBufRef.current) {
      const rb = roomBufRef.current;
      const ir = rb.width / rb.height, cr = W / H;
      let dw = W, dh = H, dx = 0, dy = 0;
      if (ir > cr) { dh = H; dw = H * ir; dx = (W - dw) / 2; }
      else { dw = W; dh = W / ir; dy = (H - dh) / 2; }
      ctx.drawImage(rb, dx, dy, dw, dh);
    } else {
      // Placeholder when no room loaded
      ctx.fillStyle = C.elev;
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = C.gold + "44";
      ctx.font = `${Math.min(W * 0.04, 24)}px Inter, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("Upload a room photo to begin", W / 2, H / 2 - 16);
      ctx.font = `${Math.min(W * 0.025, 14)}px Inter, sans-serif`;
      ctx.fillStyle = C.muted;
      ctx.fillText("AI will auto-detect floor, walls and ceiling", W / 2, H / 2 + 18);
      return;
    }

    // Get tile texture
    const aiImg = aiTexRef.current[tileIdx];
    const useAiTex = !!(useAi[TILES[tileIdx].id] && aiImg);
    const rawTile = tileTexRef.current[tileIdx];
    if (!rawTile && !useAiTex) return;
    const tileSrc = document.createElement("canvas"); tileSrc.width = tileSrc.height = 512;
    if (useAiTex && aiImg) tileSrc.getContext("2d")!.drawImage(aiImg, 0, 0, 512, 512);
    else tileSrc.getContext("2d")!.drawImage(rawTile, 0, 0, 512, 512);
    const tiled = buildTiled(tileSrc, W, H, tilesAcross);

    // Create room buffer at canvas size for lighting
    const roomFull = document.createElement("canvas"); roomFull.width = W; roomFull.height = H;
    const rfctx = roomFull.getContext("2d")!;
    const rb = roomBufRef.current!;
    const ir = rb.width / rb.height, cr = W / H;
    let dw = W, dh = H, dx = 0, dy = 0;
    if (ir > cr) { dh = H; dw = H * ir; dx = (W - dw) / 2; }
    else { dw = W; dh = W / ir; dy = (H - dh) / 2; }
    rfctx.drawImage(rb, dx, dy, dw, dh);

    const masks = segMasksRef.current;
    const mw = maskSizeRef.current.w, mh = maskSizeRef.current.h;

    activeZones.forEach(zid => {
      const mask = masks[zid];
      if (!mask) return;

      // Use full homography pipeline for floor (perspective warping)
      // Use standard mask compositing for wall and ceiling (they are flat)
      if (zid === "floor") {
        autoHomographyWarp(
          ctx, tileSrc, mask, mw, mh, W, H,
          tilesAcross, roomFull, opacity / 100
        );
      } else {
        // Wall/ceiling: flat tiling with luminosity compositing
        applyTileOnMask(ctx, tiled, mask, mw, mh, W, H, roomFull, opacity / 100);
      }
    });

    // Vignette
    ctx.save(); ctx.globalCompositeOperation = "source-over";
    const vg = ctx.createRadialGradient(W / 2, H * 0.55, W * 0.2, W / 2, H * 0.55, W * 0.8);
    vg.addColorStop(0, "rgba(0,0,0,0)"); vg.addColorStop(1, "rgba(0,0,0,0.35)");
    ctx.fillStyle = vg; ctx.fillRect(0, 0, W, H); ctx.restore();
  }, [tileIdx, activeZones, useAi, tilesAcross, opacity, ready, hasRoom]);

  useEffect(() => { render(); }, [render]);
  useEffect(() => { const r = () => render(); window.addEventListener("resize", r); return () => window.removeEventListener("resize", r); }, [render]);

  // ── Upload room ──
  const handleUpload = (file: File) => {
    const reader = new FileReader();
    reader.onload = e => {
      const img = new Image();
      img.onload = () => {
        roomImgRef.current = img;
        // Store in canvas buffer
        const buf = document.createElement("canvas");
        buf.width = img.width; buf.height = img.height;
        buf.getContext("2d")!.drawImage(img, 0, 0);
        roomBufRef.current = buf;
        // Reset masks
        segMasksRef.current = { floor: null, wall: null, ceiling: null };
        setDetectedZones(new Set());
        setHasRoom(true);
        showToast(`✓ Photo loaded — click "Auto Detect" to apply AI`);
        render();
      };
      img.src = e.target?.result as string;
    };
    reader.readAsDataURL(file);
  };

  // ── AUTO DETECT ─────────────────────────────────────────────────────────────
  const runAutoDetect = async () => {
    const img = roomImgRef.current;
    if (!img) { showToast("Upload a room photo first"); return; }

    setSegState("loading-model");
    setSegProgress("Loading AI model (downloading ~14MB once)...");

    try {
      const { pipeline, env, RawImage } = await import("@huggingface/transformers");
      env.allowLocalModels = false;
      env.backends.onnx.wasm.proxy = false; // proxy=true causes issues in Vite dev

      setSegProgress("Starting segmentation model...");

      // b0 with int8 quantization = ~14MB, fast, reliable in browser
      const segmenter = await pipeline(
        "image-segmentation",
        "Xenova/segformer-b0-finetuned-ade-512-512",
        { dtype: "int8" }
      );

      setSegState("running");
      setSegProgress("Detecting surfaces in your room...");

      const buf = roomBufRef.current!;
      const dataUrl = buf.toDataURL("image/jpeg", 0.92);
      const rawImg = await RawImage.fromURL(dataUrl);

      const results = await segmenter(rawImg) as Array<{
        label: string;
        score: number;
        mask: { data: Uint8Array | Uint8ClampedArray; width: number; height: number };
      }>;

      setSegProgress("Building masks...");
      console.log("Detected segments:", results.map(r => `${r.label}(${r.score.toFixed(2)})`));

      const SIZE = 512;
      const floorMask = new Uint8ClampedArray(SIZE * SIZE * 4).fill(0);
      const wallMask  = new Uint8ClampedArray(SIZE * SIZE * 4).fill(0);
      const ceilMask  = new Uint8ClampedArray(SIZE * SIZE * 4).fill(0);

      // Comprehensive ADE20K label matching
      const isFloor   = (l: string) => /floor|carpet|rug|mat|ground|pavement|path|stairway/.test(l);
      const isWall    = (l: string) => /wall|brick|stone wall|panel|wainscot|column|pillar/.test(l);
      const isCeiling = (l: string) => /ceiling/.test(l);

      let floorPx = 0, wallPx = 0, ceilPx = 0;

      for (const seg of results) {
        const lbl = seg.label.toLowerCase();
        let targetMask: Uint8ClampedArray | null = null;

        if (isFloor(lbl))        targetMask = floorMask;
        else if (isWall(lbl))    targetMask = wallMask;
        else if (isCeiling(lbl)) targetMask = ceilMask;
        if (!targetMask) continue;

        // Scale mask data to 512x512
        const mw = seg.mask.width, mh = seg.mask.height;
        const srcC = document.createElement("canvas");
        srcC.width = mw; srcC.height = mh;
        const sctx = srcC.getContext("2d")!;
        const srcId = sctx.createImageData(mw, mh);
        const src = seg.mask.data;
        for (let i = 0; i < mw * mh; i++) {
          const v = src[i] > 0 ? 255 : 0;
          srcId.data[i*4] = srcId.data[i*4+1] = srcId.data[i*4+2] = v;
          srcId.data[i*4+3] = v;
        }
        sctx.putImageData(srcId, 0, 0);

        // Scale to SIZE
        const dstC = document.createElement("canvas");
        dstC.width = dstC.height = SIZE;
        dstC.getContext("2d")!.drawImage(srcC, 0, 0, SIZE, SIZE);
        const dstId = dstC.getContext("2d")!.getImageData(0, 0, SIZE, SIZE);

        let px = 0;
        for (let i = 0; i < dstId.data.length; i += 4) {
          if (dstId.data[i] > 128) {
            targetMask[i] = targetMask[i+1] = targetMask[i+2] = targetMask[i+3] = 255;
            px++;
          }
        }
        if (targetMask === floorMask) floorPx += px;
        if (targetMask === wallMask)  wallPx  += px;
        if (targetMask === ceilMask)  ceilPx  += px;
      }

      const MIN = 300;
      const detected = new Set<ZoneId>();
      if (floorPx > MIN) { segMasksRef.current.floor   = floorMask; detected.add("floor"); }
      if (wallPx  > MIN) { segMasksRef.current.wall    = wallMask;  detected.add("wall"); }
      if (ceilPx  > MIN) { segMasksRef.current.ceiling = ceilMask;  detected.add("ceiling"); }
      maskSizeRef.current = { w: SIZE, h: SIZE };

      setDetectedZones(detected);

      if (detected.size === 0) {
        setSegState("error");
        showToast("Nothing detected — try a photo with more visible wall or floor area");
        return;
      }

      const autoOn = new Set([...detected].filter(z => z === "floor" || z === "wall"));
      setActiveZones(autoOn.size > 0 ? autoOn : detected);
      setSegState("done");
      setSegProgress("");
      showToast(`✓ Detected: ${[...detected].join(", ")}`);
      render();

    } catch (err: unknown) {
      console.error("Segmentation error:", err);
      setSegState("error");
      setSegProgress("");
      const errMsg = err instanceof Error ? err.message : String(err);
      console.error("Full error:", err);
      showToast("Detection failed: " + errMsg.slice(0, 80));
    }
  };

  // ── AI texture enhance ──
  const enhanceWithAI = async (idx: number) => {
    const t = TILES[idx];
    // No token needed — runs fully in browser via Transformers.js
    setAiLoading(m => ({ ...m, [t.id]: true }));
    try {
      const res = await fetch(
        "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1.0",
        { method: "POST", headers: { Authorization: `Bearer ${hfToken}`, "Content-Type": "application/json" }, body: JSON.stringify({ inputs: t.config.aiPrompt, parameters: { width: 512, height: 512, num_inference_steps: 25 } }) }
      );
      if (!res.ok) throw new Error("HF " + res.status);
      const blob = await res.blob();
      const img = new Image();
      img.onload = () => { aiTexRef.current[idx] = img; setUseAi(m => ({ ...m, [t.id]: true })); setAiLoading(m => ({ ...m, [t.id]: false })); showToast(`✨ AI texture ready: ${t.name}`); };
      img.src = URL.createObjectURL(blob);
    } catch { setAiLoading(m => ({ ...m, [t.id]: false })); showToast("AI texture failed — using procedural"); }
  };

  const downloadPreview = () => {
    canvasRef.current?.toBlob(blob => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a"); a.href = url; a.download = "impex-tiles-preview.png"; a.click();
      URL.revokeObjectURL(url); showToast("Preview saved");
    });
  };
  const sharePreview = () => {
    canvasRef.current?.toBlob(async blob => {
      if (!blob) return;
      const file = new File([blob], "impex-tiles-preview.png", { type: "image/png" });
      const nav = navigator as Navigator & { canShare?: (d: { files: File[] }) => boolean; share?: (d: unknown) => Promise<void> };
      if (nav.canShare?.({ files: [file] }) && nav.share) { try { await nav.share({ files: [file], title: "My Impex Tiles preview" }); } catch { downloadPreview(); } }
      else downloadPreview();
    });
  };

  const tile = TILES[tileIdx];
  const isSegRunning = segState === "loading-model" || segState === "running";

  return (
    <div style={{ background: C.bg, color: C.text, fontFamily: "'Inter',sans-serif", minHeight: "100vh" }}>
      <FontInjector />

      {/* NAV */}
      <nav style={{ position: "fixed", top: 0, left: 0, right: 0, zIndex: 50, background: "rgba(12,12,12,0.95)", backdropFilter: "blur(16px)", borderBottom: `1px solid ${C.border}` }}>
        <div style={{ maxWidth: 1440, margin: "0 auto", padding: "13px 28px", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <Logo />
          <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
            <NavLink>Materials</NavLink>
            <NavLink>Range</NavLink>
            <NavLink>Studio</NavLink>
            <NavLink>Showrooms</NavLink>
            <button style={{ background: C.gold, color: C.bg, padding: "8px 20px", borderRadius: 999, fontSize: 11, letterSpacing: "0.14em", textTransform: "uppercase", fontWeight: 700, border: "none", cursor: "pointer" }}
              onMouseEnter={e => (e.currentTarget.style.background = C.goldLight)}
              onMouseLeave={e => (e.currentTarget.style.background = C.gold)}>Book Visit</button>
          </div>
        </div>
      </nav>

      {/* HERO */}
      <section style={{ minHeight: "34vh", display: "flex", alignItems: "center", justifyContent: "center", textAlign: "center", padding: "108px 24px 36px" }}>
        <div style={{ maxWidth: 740 }}>
          <div style={{ fontSize: 10, letterSpacing: "0.3em", textTransform: "uppercase", color: C.gold, marginBottom: 16 }}>Impex Tiles · AI Room Visualizer</div>
          <h1 style={{ fontFamily: "'Playfair Display',serif", fontSize: "clamp(34px,5vw,66px)", lineHeight: 1.06, fontWeight: 700, color: C.text, marginBottom: 16 }}>
            See It Before You Install It
          </h1>
          <p style={{ color: C.muted, fontSize: 15, lineHeight: 1.72, maxWidth: 540, margin: "0 auto" }}>
            Upload a photo of any room. Our AI detects the floor, walls and ceiling — then instantly shows how any of our tiles will look, lit by your room's actual lighting.
          </p>
        </div>
      </section>

      {/* VISUALIZER */}
      <section style={{ padding: "0 16px 80px" }}>
        <div style={{ maxWidth: 1440, margin: "0 auto", display: "grid", gridTemplateColumns: "1fr", border: `1px solid ${C.border}`, borderRadius: 12, overflow: "hidden", background: C.surface }} className="vz-grid">

          {/* Canvas column */}
          <div style={{ display: "flex", flexDirection: "column", minWidth: 0 }}>

            {/* Toolbar */}
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "12px 18px", borderBottom: `1px solid ${C.border}`, flexWrap: "wrap", gap: 8 }}>
              <span style={{ fontSize: 10, letterSpacing: "0.24em", textTransform: "uppercase", color: C.gold }}>Your Vision</span>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>

                {/* Upload button */}
                <button onClick={() => fileInputRef.current?.click()}
                  style={{ display: "inline-flex", alignItems: "center", gap: 7, padding: "7px 16px", background: C.elev, border: `1px solid ${C.border}`, color: C.text, borderRadius: 4, fontSize: 11, letterSpacing: "0.12em", textTransform: "uppercase", cursor: "pointer", fontWeight: 600 }}
                  onMouseEnter={e => e.currentTarget.style.borderColor = C.gold}
                  onMouseLeave={e => e.currentTarget.style.borderColor = C.border}>
                  <Upload size={13} /> Upload Room
                </button>

                {/* AUTO DETECT — the main new button */}
                <button onClick={runAutoDetect} disabled={isSegRunning || !hasRoom}
                  style={{ display: "inline-flex", alignItems: "center", gap: 7, padding: "7px 18px", background: isSegRunning ? C.elev : C.gold, border: `1px solid ${isSegRunning ? C.border : C.gold}`, color: isSegRunning ? C.muted : C.bg, borderRadius: 4, fontSize: 11, letterSpacing: "0.12em", textTransform: "uppercase", cursor: isSegRunning || !hasRoom ? "not-allowed" : "pointer", fontWeight: 700, opacity: !hasRoom ? 0.5 : 1 }}
                  onMouseEnter={e => { if (!isSegRunning && hasRoom) e.currentTarget.style.background = C.goldLight; }}
                  onMouseLeave={e => { if (!isSegRunning && hasRoom) e.currentTarget.style.background = C.gold; }}>
                  {isSegRunning ? <Loader2 size={13} className="spin" /> : <Wand2 size={13} />}
                  {isSegRunning ? "Detecting..." : "Auto Detect"}
                </button>

                <IconBtn onClick={() => setSettingsOpen(true)} aria="Settings"><Settings size={14} /></IconBtn>
                <IconBtn onClick={sharePreview} aria="Share"><Share2 size={14} /></IconBtn>
              </div>
            </div>

            {/* AI progress bar */}
            {isSegRunning && (
              <div style={{ background: C.elev, padding: "10px 18px", borderBottom: `1px solid ${C.border}`, display: "flex", alignItems: "center", gap: 12 }}>
                <Loader2 size={14} className="spin" style={{ color: C.gold, flexShrink: 0 }} />
                <div style={{ flex: 1 }}>
                  <div style={{ fontSize: 11, color: C.gold, letterSpacing: "0.08em", marginBottom: 5 }}>{segProgress}</div>
                  <div style={{ height: 2, background: C.border, borderRadius: 1 }}>
                    <div style={{ height: "100%", background: C.gold, borderRadius: 1, width: "60%", animation: "pulse 1.5s ease-in-out infinite" }} />
                  </div>
                </div>
              </div>
            )}

            {/* Zone toggles — only show detected zones */}
            {segState === "done" && detectedZones.size > 0 && (
              <div style={{ display: "flex", gap: 8, padding: "10px 18px", borderBottom: `1px solid ${C.border}`, background: C.bg, alignItems: "center", flexWrap: "wrap" }}>
                <span style={{ fontSize: 9, letterSpacing: "0.2em", textTransform: "uppercase", color: C.muted, marginRight: 4 }}>Apply to:</span>
                {(["floor", "wall", "ceiling"] as ZoneId[]).map(zid => {
                  if (!detectedZones.has(zid)) return null;
                  const active = activeZones.has(zid);
                  return (
                    <button key={zid} onClick={() => setActiveZones(prev => { const n = new Set(prev); n.has(zid) ? n.delete(zid) : n.add(zid); return n; })}
                      style={{ padding: "5px 14px", background: active ? C.gold + "22" : C.surface, border: `1px solid ${active ? C.gold : C.border}`, color: active ? C.gold : C.muted, fontSize: 10, letterSpacing: "0.12em", textTransform: "uppercase", cursor: "pointer", borderRadius: 3, fontWeight: 600, transition: "all 0.15s" }}>
                      {active ? "✓ " : ""}{zid}
                    </button>
                  );
                })}
                <button onClick={() => { segMasksRef.current = { floor: null, wall: null, ceiling: null }; setDetectedZones(new Set()); setSegState("idle"); render(); }}
                  style={{ padding: "5px 10px", background: "transparent", border: `1px solid ${C.border}`, color: C.muted, fontSize: 9, letterSpacing: "0.12em", textTransform: "uppercase", cursor: "pointer", borderRadius: 3, display: "inline-flex", alignItems: "center", gap: 5, marginLeft: "auto" }}>
                  <RefreshCw size={10} /> Re-detect
                </button>
              </div>
            )}

            {/* Canvas */}
            <div style={{ position: "relative", width: "100%", aspectRatio: "16/10", background: "#060606", flexShrink: 0 }}>
              <canvas ref={canvasRef} style={{ display: "block", width: "100%", height: "100%" }} />

              {/* Upload prompt overlay when no room */}
              {!hasRoom && (
                <div onClick={() => fileInputRef.current?.click()}
                  style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 14, cursor: "pointer" }}>
                  <div style={{ width: 64, height: 64, borderRadius: "50%", border: `2px dashed ${C.gold}66`, display: "flex", alignItems: "center", justifyContent: "center" }}>
                    <Upload size={24} style={{ color: C.gold }} />
                  </div>
                  <div style={{ textAlign: "center" }}>
                    <div style={{ fontSize: 15, color: C.text, marginBottom: 6 }}>Upload a room photo</div>
                    <div style={{ fontSize: 12, color: C.muted }}>JPEG, PNG — any room, any angle</div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "8px 18px", background: C.gold + "18", border: `1px solid ${C.gold}44`, borderRadius: 4 }}>
                    <Wand2 size={13} style={{ color: C.gold }} />
                    <span style={{ fontSize: 11, color: C.gold, letterSpacing: "0.12em", textTransform: "uppercase" }}>AI will auto-detect surfaces</span>
                  </div>
                </div>
              )}

              {toast && (
                <div style={{ position: "absolute", bottom: 16, left: "50%", transform: "translateX(-50%)", background: "rgba(12,12,12,0.96)", border: `1px solid ${C.gold}`, color: C.text, padding: "8px 18px", borderRadius: 6, fontSize: 12, letterSpacing: "0.08em", whiteSpace: "nowrap", zIndex: 10 }}>
                  {toast}
                </div>
              )}
            </div>

            {/* Status bar */}
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "11px 18px", background: C.elev, borderTop: `1px solid ${C.border}`, flexWrap: "wrap", gap: 10 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap" }}>
                <span style={{ fontSize: 11, letterSpacing: "0.1em", color: C.muted, textTransform: "uppercase" }}>
                  {tile.name} <span style={{ color: C.gold }}>{tile.material}</span>
                </span>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <span style={{ fontSize: 9, color: C.muted, letterSpacing: "0.1em", textTransform: "uppercase" }}>Size:</span>
                  {([["XL", 4], ["L", 6], ["M", 8], ["S", 10]] as [string, number][]).map(([label, n]) => (
                    <button key={n} onClick={() => setTilesAcross(n)}
                      style={{ padding: "3px 7px", background: tilesAcross === n ? C.gold + "22" : "transparent", border: `1px solid ${tilesAcross === n ? C.gold : C.border}`, color: tilesAcross === n ? C.gold : C.muted, fontSize: 9, cursor: "pointer", borderRadius: 3 }}>
                      {label}
                    </button>
                  ))}
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <span style={{ fontSize: 9, color: C.muted, letterSpacing: "0.1em", textTransform: "uppercase" }}>Opacity:</span>
                  <input type="range" min={40} max={100} value={opacity} onChange={e => setOpacity(+e.target.value)}
                    style={{ width: 70, accentColor: C.gold, cursor: "pointer" }} />
                  <span style={{ fontSize: 9, color: C.gold, minWidth: 28 }}>{opacity}%</span>
                </div>
              </div>
              <button onClick={downloadPreview}
                style={{ background: "transparent", border: `1px solid ${C.gold}`, color: C.gold, padding: "7px 15px", borderRadius: 3, fontSize: 10, letterSpacing: "0.14em", textTransform: "uppercase", cursor: "pointer", display: "inline-flex", alignItems: "center", gap: 7 }}
                onMouseEnter={e => { e.currentTarget.style.background = C.gold; e.currentTarget.style.color = C.bg; }}
                onMouseLeave={e => { e.currentTarget.style.background = "transparent"; e.currentTarget.style.color = C.gold; }}>
                <Download size={13} /> Download
              </button>
            </div>
          </div>

          {/* Control panel */}
          <aside style={{ background: C.surface, borderTop: `1px solid ${C.border}`, display: "flex", flexDirection: "column" }} className="vz-panel">
            <div style={{ display: "flex", borderBottom: `1px solid ${C.border}` }}>
              <TabBtn active={tab === "tile"} onClick={() => setTab("tile")}><Grid3x3 size={13} /> Select Tile</TabBtn>
              <TabBtn active={tab === "room"} onClick={() => setTab("room")}><ImageIcon size={13} /> Upload</TabBtn>
            </div>

            {tab === "tile" ? (
              <div style={{ padding: 16, overflowY: "auto", flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, letterSpacing: "0.16em", textTransform: "uppercase", color: C.muted, marginBottom: 14 }}>
                  <span>Collections</span><span style={{ color: C.gold }}>{TILES.length} Designs</span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                  {TILES.map((t, i) => (
                    <TileCard key={t.id} tile={t} selected={i === tileIdx} onSelect={() => setTileIdx(i)}
                      texture={useAi[t.id] && aiTexRef.current[i] ? aiTexRef.current[i]! : tileTexRef.current[i]}
                      onAi={() => enhanceWithAI(i)} aiLoading={!!aiLoading[t.id]} aiActive={!!useAi[t.id] && !!aiTexRef.current[i]} />
                  ))}
                </div>
              </div>
            ) : (
              <div style={{ padding: 20, flex: 1, display: "flex", flexDirection: "column", gap: 16 }}>
                <div>
                  <div style={{ fontSize: 10, letterSpacing: "0.18em", textTransform: "uppercase", color: C.muted, marginBottom: 12 }}>How It Works</div>
                  {[
                    { n: "1", t: "Upload your room photo", d: "Any room, any angle. Photo from your phone works great." },
                    { n: "2", t: "Click Auto Detect", d: "AI analyzes the photo and detects floor, walls, and ceiling automatically." },
                    { n: "3", t: "Choose your tile", d: "Pick any tile from the collection — it appears instantly on all detected surfaces." },
                  ].map(s => (
                    <div key={s.n} style={{ display: "flex", gap: 12, marginBottom: 16 }}>
                      <div style={{ width: 22, height: 22, borderRadius: "50%", background: C.gold + "22", border: `1px solid ${C.gold}`, color: C.gold, fontSize: 11, fontWeight: 700, display: "flex", alignItems: "center", justifyContent: "center", flexShrink: 0 }}>{s.n}</div>
                      <div>
                        <div style={{ fontSize: 12, color: C.text, fontWeight: 600, marginBottom: 3 }}>{s.t}</div>
                        <div style={{ fontSize: 11, color: C.muted, lineHeight: 1.55 }}>{s.d}</div>
                      </div>
                    </div>
                  ))}
                </div>
                <button onClick={() => fileInputRef.current?.click()}
                  style={{ padding: "14px 20px", background: C.gold, color: C.bg, border: "none", borderRadius: 4, fontSize: 12, letterSpacing: "0.14em", textTransform: "uppercase", fontWeight: 700, cursor: "pointer", display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}
                  onMouseEnter={e => (e.currentTarget.style.background = C.goldLight)}
                  onMouseLeave={e => (e.currentTarget.style.background = C.gold)}>
                  <Upload size={16} /> Upload Room Photo
                </button>
                <div style={{ fontSize: 10, color: C.muted, textAlign: "center", lineHeight: 1.6 }}>
                  AI detection runs fully in your browser — no server, no API key needed.
                </div>
              </div>
            )}
          </aside>
        </div>
        <input ref={fileInputRef} type="file" accept="image/*" style={{ display: "none" }}
          onChange={e => { const f = e.target.files?.[0]; if (f) handleUpload(f); e.target.value = ""; }} />
      </section>

      {/* CTA */}
      <section style={{ padding: "60px 24px 90px", textAlign: "center", borderTop: `1px solid ${C.border}`, background: C.surface }}>
        <div style={{ maxWidth: 640, margin: "0 auto" }}>
          <h2 style={{ fontFamily: "'Playfair Display',serif", fontSize: "clamp(28px,4vw,48px)", color: C.text, marginBottom: 14 }}>See it in person.</h2>
          <p style={{ color: C.muted, fontSize: 15, lineHeight: 1.65, marginBottom: 32 }}>Visit our Blantyre or Lilongwe showroom for a full material consultation.</p>
          <div style={{ display: "flex", gap: 12, justifyContent: "center", flexWrap: "wrap" }}>
            <PrimaryBtn>Book Blantyre Visit</PrimaryBtn>
            <SecondaryBtn>Book Lilongwe Visit</SecondaryBtn>
          </div>
          <p style={{ color: C.muted, fontSize: 11, marginTop: 20, letterSpacing: "0.06em" }}>
            Blantyre: Glyn Jones Rd, near Toyota · Lilongwe: Diab Complex, Opp. Maula Parish
          </p>
        </div>
      </section>

      <footer style={{ borderTop: `1px solid ${C.border}`, padding: "24px", textAlign: "center", color: C.muted, fontSize: 10, letterSpacing: "0.18em", textTransform: "uppercase" }}>
        © Impex Tiles · Bathware · Tiles · Ceramics · Blantyre & Lilongwe, Malawi
      </footer>

      {settingsOpen && (
        <SettingsDialog token={hfToken}
          onSave={v => { setHfToken(v); try { localStorage.setItem("impex_hf_token", v); } catch (_) { } setSettingsOpen(false); showToast("Token saved"); }}
          onClose={() => setSettingsOpen(false)} />
      )}

      <style>{`
        @media(min-width:960px){.vz-grid{grid-template-columns:65% 35% !important;}.vz-panel{border-top:none !important;border-left:1px solid ${C.border} !important;}}
        *{box-sizing:border-box;margin:0;padding:0;}body{background:${C.bg};}
        canvas{display:block;}a{text-decoration:none;}button{font-family:'Inter',sans-serif;}
        .spin{animation:spin 1s linear infinite;}@keyframes spin{to{transform:rotate(360deg);}}
        @keyframes pulse{0%,100%{opacity:0.5}50%{opacity:1}}
        input[type=range]{-webkit-appearance:none;height:3px;border-radius:2px;background:${C.border};}
        input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;border-radius:50%;background:${C.gold};cursor:pointer;}
      `}</style>
    </div>
  );
}

// ─── Sub-components ─────────────────────────────────────────────────────────
function FontInjector() {
  useEffect(() => {
    if (document.getElementById("impex-fonts")) return;
    const l = document.createElement("link"); l.id = "impex-fonts"; l.rel = "stylesheet";
    l.href = "https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,400&family=Inter:wght@400;500;600;700&display=swap";
    document.head.appendChild(l);
  }, []);
  return null;
}
function NavLink({ children }: { children: React.ReactNode }) {
  return <a href="#" style={{ fontSize: 11, letterSpacing: "0.12em", textTransform: "uppercase", color: C.muted, padding: "4px 2px" }} onMouseEnter={e => (e.currentTarget.style.color = C.text)} onMouseLeave={e => (e.currentTarget.style.color = C.muted)}>{children}</a>;
}
function Logo() {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
      <div style={{ width: 36, height: 36, background: C.gold, borderRadius: 6, display: "flex", alignItems: "center", justifyContent: "center", color: C.bg, fontFamily: "'Playfair Display',serif", fontWeight: 700, fontSize: 20 }}>I</div>
      <div style={{ lineHeight: 1.15 }}>
        <div style={{ color: C.text, fontWeight: 700, fontSize: 14, letterSpacing: "-0.01em" }}>Impex Tiles</div>
        <div style={{ color: C.gold, fontSize: 8, letterSpacing: "0.2em", textTransform: "uppercase", marginTop: 2 }}>Bathware · Tiles · Ceramics</div>
      </div>
    </div>
  );
}
function IconBtn({ children, onClick, aria }: { children: React.ReactNode; onClick: () => void; aria: string }) {
  return (
    <button aria-label={aria} onClick={onClick} style={{ width: 32, height: 32, display: "inline-flex", alignItems: "center", justifyContent: "center", background: "transparent", border: `1px solid ${C.border}`, color: C.muted, borderRadius: 4, cursor: "pointer" }}
      onMouseEnter={e => { e.currentTarget.style.color = C.gold; e.currentTarget.style.borderColor = C.gold; }}
      onMouseLeave={e => { e.currentTarget.style.color = C.muted; e.currentTarget.style.borderColor = C.border; }}>
      {children}
    </button>
  );
}
function TabBtn({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button onClick={onClick} style={{ flex: 1, background: "transparent", border: "none", padding: "14px 12px", color: active ? C.gold : C.muted, fontSize: 10, letterSpacing: "0.16em", textTransform: "uppercase", fontWeight: 600, cursor: "pointer", borderBottom: `2px solid ${active ? C.gold : "transparent"}`, display: "inline-flex", alignItems: "center", justifyContent: "center", gap: 7 }}>
      {children}
    </button>
  );
}
function TileCard({ tile, selected, onSelect, texture, onAi, aiLoading, aiActive }: { tile: TileDef; selected: boolean; onSelect: () => void; texture?: HTMLCanvasElement | HTMLImageElement | null; onAi: () => void; aiLoading: boolean; aiActive: boolean; }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!ref.current || !texture) return;
    const c = ref.current; c.width = 240; c.height = 240;
    c.getContext("2d")!.drawImage(texture as CanvasImageSource, 0, 0, 240, 240);
  }, [texture]);
  return (
    <div style={{ background: C.elev, border: selected ? `2px solid ${C.gold}` : `1px solid ${C.border}`, borderRadius: 7, overflow: "hidden", position: "relative", boxShadow: selected ? `0 0 10px ${C.gold}33` : "none", transition: "all 0.15s" }}
      onMouseEnter={e => { if (!selected) (e.currentTarget as HTMLDivElement).style.borderColor = C.gold + "88"; }}
      onMouseLeave={e => { if (!selected) (e.currentTarget as HTMLDivElement).style.borderColor = C.border; }}>
      <button onClick={onSelect} style={{ all: "unset", display: "block", width: "100%", cursor: "pointer" }}>
        <div style={{ position: "relative", aspectRatio: "1/1", background: "#000", overflow: "hidden" }}>
          <canvas ref={ref} style={{ width: "100%", height: "100%", display: "block" }} />
          {selected && <div style={{ position: "absolute", top: 7, right: 7, width: 20, height: 20, background: C.gold, color: C.bg, borderRadius: 999, display: "flex", alignItems: "center", justifyContent: "center" }}><Check size={11} strokeWidth={3} /></div>}
          {aiActive && <div style={{ position: "absolute", top: 7, left: 7, background: C.gold, color: C.bg, borderRadius: 3, padding: "2px 5px", fontSize: 8, letterSpacing: "0.14em", textTransform: "uppercase", fontWeight: 700 }}>AI</div>}
        </div>
        <div style={{ padding: "8px 10px 5px" }}>
          <div style={{ fontFamily: "'Playfair Display',serif", fontSize: 12, color: C.text, marginBottom: 2 }}>{tile.name}</div>
          <div style={{ fontSize: 8, letterSpacing: "0.2em", textTransform: "uppercase", color: C.gold }}>{tile.material}</div>
        </div>
      </button>
      <button onClick={e => { e.stopPropagation(); onAi(); }} disabled={aiLoading}
        style={{ margin: "0 10px 9px", width: "calc(100% - 20px)", background: "transparent", border: `1px solid ${C.border}`, color: C.muted, padding: "4px 8px", borderRadius: 3, fontSize: 8, letterSpacing: "0.14em", textTransform: "uppercase", cursor: aiLoading ? "wait" : "pointer", fontWeight: 600, display: "inline-flex", alignItems: "center", justifyContent: "center", gap: 4 }}
        onMouseEnter={e => { if (!aiLoading) { e.currentTarget.style.color = C.gold; e.currentTarget.style.borderColor = C.gold; } }}
        onMouseLeave={e => { e.currentTarget.style.color = C.muted; e.currentTarget.style.borderColor = C.border; }}>
        {aiLoading ? <Loader2 size={9} className="spin" /> : <Sparkles size={9} />} AI Texture
      </button>
    </div>
  );
}
function PrimaryBtn({ children }: { children: React.ReactNode }) {
  return (
    <button style={{ background: C.gold, color: C.bg, border: "none", padding: "12px 26px", borderRadius: 4, fontSize: 11, letterSpacing: "0.18em", textTransform: "uppercase", fontWeight: 700, cursor: "pointer" }}
      onMouseEnter={e => (e.currentTarget.style.background = C.goldLight)}
      onMouseLeave={e => (e.currentTarget.style.background = C.gold)}>{children}</button>
  );
}
function SecondaryBtn({ children }: { children: React.ReactNode }) {
  return (
    <button style={{ background: "transparent", color: C.gold, border: `1px solid ${C.gold}`, padding: "12px 26px", borderRadius: 4, fontSize: 11, letterSpacing: "0.18em", textTransform: "uppercase", fontWeight: 700, cursor: "pointer" }}
      onMouseEnter={e => { e.currentTarget.style.background = C.gold; e.currentTarget.style.color = C.bg; }}
      onMouseLeave={e => { e.currentTarget.style.background = "transparent"; e.currentTarget.style.color = C.gold; }}>{children}</button>
  );
}
function SettingsDialog({ token, onSave, onClose }: { token: string; onSave: (v: string) => void; onClose: () => void; }) {
  const [v, setV] = useState(token);
  return (
    <div style={{ position: "fixed", inset: 0, background: "rgba(0,0,0,0.8)", zIndex: 100, display: "flex", alignItems: "center", justifyContent: "center", padding: 20 }} onClick={onClose}>
      <div onClick={e => e.stopPropagation()} style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 10, padding: 28, maxWidth: 500, width: "100%", color: C.text, position: "relative" }}>
        <button onClick={onClose} style={{ position: "absolute", top: 16, right: 16, background: "transparent", border: "none", color: C.muted, cursor: "pointer" }}><X size={18} /></button>
        <h3 style={{ fontFamily: "'Playfair Display',serif", fontSize: 22, marginBottom: 6 }}>AI Settings</h3>
        <p style={{ color: C.muted, fontSize: 13, lineHeight: 1.6, marginBottom: 20 }}>
          <strong style={{ color: C.text }}>Auto Detect</strong> runs NVIDIA SegFormer fully in your browser — no token needed, no data sent to any server.<br /><br />
          The <strong style={{ color: C.text }}>AI Texture</strong> button (on each tile card) uses Stable Diffusion to generate photorealistic tile textures. That feature needs a free Hugging Face token from{" "}
          <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer" style={{ color: C.gold }}>huggingface.co/settings/tokens</a>.
        </p>
        <label style={{ display: "block", fontSize: 10, letterSpacing: "0.18em", textTransform: "uppercase", color: C.muted, marginBottom: 8 }}>Hugging Face Token</label>
        <input type="password" value={v} onChange={e => setV(e.target.value)} placeholder="hf_xxxxxxxxxxxxxxxxxxxx"
          style={{ width: "100%", padding: "10px 12px", background: C.bg, border: `1px solid ${C.border}`, borderRadius: 4, color: C.text, fontSize: 13, marginBottom: 20, outline: "none" }} />
        <div style={{ display: "flex", gap: 10, justifyContent: "flex-end" }}>
          <button onClick={onClose} style={{ background: "transparent", border: `1px solid ${C.border}`, color: C.muted, padding: "8px 16px", borderRadius: 4, cursor: "pointer", fontSize: 11, letterSpacing: "0.14em", textTransform: "uppercase" }}>Cancel</button>
          <button onClick={() => onSave(v.trim())} style={{ background: C.gold, color: C.bg, border: "none", padding: "8px 20px", borderRadius: 4, cursor: "pointer", fontSize: 11, letterSpacing: "0.14em", textTransform: "uppercase", fontWeight: 700 }}>Save Token</button>
        </div>
      </div>
    </div>
  );
}