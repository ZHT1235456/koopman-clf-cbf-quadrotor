/**
 * Procedural real-world PBR textures (daylight 3K carbon fiber weave, camera-shutter prop blur,
 * mowed airfield grass turf + bump, weathered asphalt helipad, motorsport inflatable gate & pylon
 * ripstop fabrics, soft cumulus clouds, and ground contact shadow) generated via Canvas2D.
 */

import * as THREE from "three";

export interface TextureBundle {
  carbonMap: THREE.CanvasTexture;
  carbonBump: THREE.CanvasTexture;
  propBlurMap: THREE.CanvasTexture;
  grassMap: THREE.CanvasTexture;
  grassBump: THREE.CanvasTexture;
  asphaltMap: THREE.CanvasTexture;
  gateFabricMap: THREE.CanvasTexture;
  gateStartMap: THREE.CanvasTexture;
  gateRectMap: THREE.CanvasTexture;
  fabricBump: THREE.CanvasTexture;
  pylonStripeMap: THREE.CanvasTexture;
  cloudMap: THREE.CanvasTexture;
  contactShadowMap: THREE.CanvasTexture;
  lipoMap: THREE.CanvasTexture;
  kevlarStrapMap: THREE.CanvasTexture;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function createProceduralTextures(): TextureBundle {
  const rng = mulberry32(20261127);

  // 1. Daylight 3K Twill Carbon Fiber Weave (256x256 seamless tile)
  const cfCanvas = document.createElement("canvas");
  cfCanvas.width = 256;
  cfCanvas.height = 256;
  const cfCtx = cfCanvas.getContext("2d")!;

  const cfBumpCanvas = document.createElement("canvas");
  cfBumpCanvas.width = 256;
  cfBumpCanvas.height = 256;
  const cfBumpCtx = cfBumpCanvas.getContext("2d")!;

  const cell = 16;
  for (let y = 0; y < 256; y += cell) {
    for (let x = 0; x < 256; x += cell) {
      const ix = x / cell;
      const iy = y / cell;
      const twill = (ix + iy) % 4 < 2;

      const grad = twill
        ? cfCtx.createLinearGradient(x, y, x + cell, y)
        : cfCtx.createLinearGradient(x, y, x, y + cell);
      if (twill) {
        grad.addColorStop(0, "#222730");
        grad.addColorStop(0.5, "#586374");
        grad.addColorStop(1, "#222730");
      } else {
        grad.addColorStop(0, "#191d24");
        grad.addColorStop(0.5, "#3a4250");
        grad.addColorStop(1, "#191d24");
      }
      cfCtx.fillStyle = grad;
      cfCtx.fillRect(x, y, cell, cell);

      const bGrad = twill
        ? cfBumpCtx.createLinearGradient(x, y, x + cell, y)
        : cfBumpCtx.createLinearGradient(x, y, x, y + cell);
      bGrad.addColorStop(0, "#505050");
      bGrad.addColorStop(0.5, twill ? "#dadada" : "#9c9c9c");
      bGrad.addColorStop(1, "#505050");
      cfBumpCtx.fillStyle = bGrad;
      cfBumpCtx.fillRect(x, y, cell, cell);
    }
  }

  const carbonMap = new THREE.CanvasTexture(cfCanvas);
  carbonMap.wrapS = THREE.RepeatWrapping;
  carbonMap.wrapT = THREE.RepeatWrapping;
  carbonMap.repeat.set(6, 6);
  carbonMap.colorSpace = THREE.SRGBColorSpace;

  const carbonBump = new THREE.CanvasTexture(cfBumpCanvas);
  carbonBump.wrapS = THREE.RepeatWrapping;
  carbonBump.wrapT = THREE.RepeatWrapping;
  carbonBump.repeat.set(6, 6);

  // 2. Realistic Camera-Shutter Propeller Motion-Blur Disc (256x256, NormalBlending)
  const propCanvas = document.createElement("canvas");
  propCanvas.width = 256;
  propCanvas.height = 256;
  const pCtx = propCanvas.getContext("2d")!;
  const cx = 128;
  const cy = 128;

  const radial = pCtx.createRadialGradient(cx, cy, 16, cx, cy, 126);
  radial.addColorStop(0.0, "rgba(30, 35, 42, 0.0)");
  radial.addColorStop(0.22, "rgba(45, 52, 62, 0.28)");
  radial.addColorStop(0.75, "rgba(55, 62, 72, 0.16)");
  radial.addColorStop(0.94, "rgba(255, 255, 255, 0.34)");
  radial.addColorStop(1.0, "rgba(255, 255, 255, 0.0)");
  pCtx.fillStyle = radial;
  pCtx.beginPath();
  pCtx.arc(cx, cy, 126, 0, Math.PI * 2);
  pCtx.fill();

  // Two soft sunlight glint wedges across the spinning disc
  for (let w = 0; w < 2; w++) {
    pCtx.save();
    pCtx.translate(cx, cy);
    pCtx.rotate(w * Math.PI + 0.4);
    const wedge = pCtx.createLinearGradient(0, -18, 120, 18);
    wedge.addColorStop(0, "rgba(255, 255, 255, 0.0)");
    wedge.addColorStop(0.5, "rgba(255, 255, 255, 0.36)");
    wedge.addColorStop(1, "rgba(255, 255, 255, 0.0)");
    pCtx.fillStyle = wedge;
    pCtx.beginPath();
    pCtx.moveTo(14, 0);
    pCtx.arc(0, 0, 122, -0.35, 0.35);
    pCtx.closePath();
    pCtx.fill();
    pCtx.restore();
  }
  const propBlurMap = new THREE.CanvasTexture(propCanvas);
  propBlurMap.colorSpace = THREE.SRGBColorSpace;

  // 3. Mowed Sports / Airfield Grass Turf (1024x1024) + Micro-Blade Bump (512x512)
  const grassCanvas = document.createElement("canvas");
  grassCanvas.width = 1024;
  grassCanvas.height = 1024;
  const gCtx = grassCanvas.getContext("2d")!;

  const stripeW = 128;
  for (let x = 0; x < 1024; x += stripeW) {
    const even = (x / stripeW) % 2 === 0;
    gCtx.fillStyle = even ? "#4d7c32" : "#58893b";
    gCtx.fillRect(x, 0, stripeW, 1024);
  }
  // Organic grass patches & individual blade strokes
  for (let i = 0; i < 6500; i++) {
    const x = rng() * 1024;
    const y = rng() * 1024;
    const len = 3 + rng() * 6;
    const shade = rng();
    gCtx.strokeStyle =
      shade < 0.33
        ? "rgba(56, 98, 34, 0.45)"
        : shade < 0.72
          ? "rgba(107, 156, 70, 0.42)"
          : "rgba(136, 178, 86, 0.32)";
    gCtx.lineWidth = 1 + rng() * 1.4;
    gCtx.beginPath();
    gCtx.moveTo(x, y);
    gCtx.lineTo(x + (rng() - 0.5) * 3, y - len);
    gCtx.stroke();
  }
  // Subtle soil/clover variation
  for (let i = 0; i < 420; i++) {
    const x = rng() * 1024;
    const y = rng() * 1024;
    const r = 4 + rng() * 14;
    gCtx.fillStyle = rng() < 0.5 ? "rgba(63, 104, 40, 0.14)" : "rgba(122, 166, 72, 0.11)";
    gCtx.beginPath();
    gCtx.arc(x, y, r, 0, Math.PI * 2);
    gCtx.fill();
  }

  const grassMap = new THREE.CanvasTexture(grassCanvas);
  grassMap.wrapS = THREE.RepeatWrapping;
  grassMap.wrapT = THREE.RepeatWrapping;
  grassMap.repeat.set(6, 5);
  grassMap.anisotropy = 8;
  grassMap.colorSpace = THREE.SRGBColorSpace;

  const grassBumpCanvas = document.createElement("canvas");
  grassBumpCanvas.width = 512;
  grassBumpCanvas.height = 512;
  const gbCtx = grassBumpCanvas.getContext("2d")!;
  gbCtx.fillStyle = "#7a7a7a";
  gbCtx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 9000; i++) {
    const x = rng() * 512;
    const y = rng() * 512;
    const v = Math.round(90 + rng() * 140);
    gbCtx.fillStyle = `rgb(${v},${v},${v})`;
    gbCtx.fillRect(x, y, 2, 3);
  }
  const grassBump = new THREE.CanvasTexture(grassBumpCanvas);
  grassBump.wrapS = THREE.RepeatWrapping;
  grassBump.wrapT = THREE.RepeatWrapping;
  grassBump.repeat.set(24, 20);

  // 4. Weathered Asphalt FPV Helipad Launch Pad (512x512)
  const aspCanvas = document.createElement("canvas");
  aspCanvas.width = 512;
  aspCanvas.height = 512;
  const aCtx = aspCanvas.getContext("2d")!;
  aCtx.fillStyle = "#3f444c";
  aCtx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 12000; i++) {
    const x = rng() * 512;
    const y = rng() * 512;
    const lum = Math.round(45 + rng() * 48);
    aCtx.fillStyle = `rgba(${lum},${lum + 2},${lum + 5},0.55)`;
    aCtx.fillRect(x, y, 2, 2);
  }
  // Yellow/black hazard perimeter border
  aCtx.lineWidth = 18;
  aCtx.strokeStyle = "#eab308";
  aCtx.strokeRect(12, 12, 488, 488);
  aCtx.setLineDash([24, 24]);
  aCtx.strokeStyle = "#18181b";
  aCtx.strokeRect(12, 12, 488, 488);
  aCtx.setLineDash([]);

  // White launch circle + H stencil
  aCtx.strokeStyle = "#f8fafc";
  aCtx.lineWidth = 12;
  aCtx.beginPath();
  aCtx.arc(256, 256, 152, 0, Math.PI * 2);
  aCtx.stroke();

  aCtx.fillStyle = "#f8fafc";
  aCtx.fillRect(190, 170, 26, 172);
  aCtx.fillRect(296, 170, 26, 172);
  aCtx.fillRect(190, 243, 132, 26);

  const asphaltMap = new THREE.CanvasTexture(aspCanvas);
  asphaltMap.anisotropy = 8;
  asphaltMap.colorSpace = THREE.SRGBColorSpace;

  // 5. Inflatable Motorsport Gate Ripstop Fabrics + Seam Bump
  const makeGateFabric = (isStart: boolean): THREE.CanvasTexture => {
    const c = document.createElement("canvas");
    c.width = 512;
    c.height = 512;
    const ctx = c.getContext("2d")!;
    if (isStart) {
      const sq = 32;
      for (let y = 0; y < 512; y += sq) {
        for (let x = 0; x < 512; x += sq) {
          const blk = ((x / sq) + (y / sq)) % 2 === 0;
          ctx.fillStyle = blk ? "#111827" : "#f8fafc";
          ctx.fillRect(x, y, sq, sq);
        }
      }
      ctx.fillStyle = "#e11d48";
      ctx.fillRect(0, 0, 512, 36);
      ctx.fillRect(0, 476, 512, 36);
    } else {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(0, 0, 512, 512);
      ctx.save();
      for (let i = -512; i < 1024; i += 96) {
        ctx.fillStyle = "#e11d48";
        ctx.beginPath();
        ctx.moveTo(i, 0);
        ctx.lineTo(i + 38, 0);
        ctx.lineTo(i + 294, 512);
        ctx.lineTo(i + 256, 512);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = "#0284c7";
        ctx.beginPath();
        ctx.moveTo(i + 48, 0);
        ctx.lineTo(i + 74, 0);
        ctx.lineTo(i + 330, 512);
        ctx.lineTo(i + 304, 512);
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }
    // Stitched inflatable tube seam lines
    ctx.strokeStyle = "rgba(15, 23, 42, 0.25)";
    ctx.lineWidth = 3;
    for (let y = 64; y < 512; y += 64) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(512, y);
      ctx.stroke();
    }
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(4, 1);
    tex.anisotropy = 8;
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  };

  const gateFabricMap = makeGateFabric(false);
  const gateStartMap = makeGateFabric(true);

  // High-visibility Amber-Gold / Slate-Carbon & Cyan Chevron Ripstop for Tilted Rect Attitude Gates
  const rectCanvas = document.createElement("canvas");
  rectCanvas.width = 512;
  rectCanvas.height = 512;
  const rCtx = rectCanvas.getContext("2d")!;
  rCtx.fillStyle = "#1e293b";
  rCtx.fillRect(0, 0, 512, 512);
  rCtx.save();
  for (let i = -512; i < 1024; i += 96) {
    rCtx.fillStyle = "#f59e0b";
    rCtx.beginPath();
    rCtx.moveTo(i, 0);
    rCtx.lineTo(i + 42, 0);
    rCtx.lineTo(i + 298, 512);
    rCtx.lineTo(i + 256, 512);
    rCtx.closePath();
    rCtx.fill();

    rCtx.fillStyle = "#38bdf8";
    rCtx.beginPath();
    rCtx.moveTo(i + 54, 0);
    rCtx.lineTo(i + 74, 0);
    rCtx.lineTo(i + 330, 512);
    rCtx.lineTo(i + 310, 512);
    rCtx.closePath();
    rCtx.fill();
  }
  rCtx.restore();
  rCtx.strokeStyle = "rgba(15, 23, 42, 0.35)";
  rCtx.lineWidth = 3;
  for (let y = 64; y < 512; y += 64) {
    rCtx.beginPath();
    rCtx.moveTo(0, y);
    rCtx.lineTo(512, y);
    rCtx.stroke();
  }
  const gateRectMap = new THREE.CanvasTexture(rectCanvas);
  gateRectMap.wrapS = THREE.RepeatWrapping;
  gateRectMap.wrapT = THREE.RepeatWrapping;
  gateRectMap.repeat.set(3, 1);
  gateRectMap.anisotropy = 8;
  gateRectMap.colorSpace = THREE.SRGBColorSpace;

  const fabBumpCanvas = document.createElement("canvas");
  fabBumpCanvas.width = 256;
  fabBumpCanvas.height = 256;
  const fbCtx = fabBumpCanvas.getContext("2d")!;
  fbCtx.fillStyle = "#808080";
  fbCtx.fillRect(0, 0, 256, 256);
  fbCtx.strokeStyle = "rgba(255,255,255,0.12)";
  for (let i = 0; i < 256; i += 8) {
    fbCtx.beginPath();
    fbCtx.moveTo(i, 0);
    fbCtx.lineTo(i, 256);
    fbCtx.stroke();
    fbCtx.beginPath();
    fbCtx.moveTo(0, i);
    fbCtx.lineTo(256, i);
    fbCtx.stroke();
  }
  const fabricBump = new THREE.CanvasTexture(fabBumpCanvas);
  fabricBump.wrapS = THREE.RepeatWrapping;
  fabricBump.wrapT = THREE.RepeatWrapping;
  fabricBump.repeat.set(8, 2);

  // 6. High-Visibility Red & White Air-Pylon Stripes (256x512)
  const pyCanvas = document.createElement("canvas");
  pyCanvas.width = 256;
  pyCanvas.height = 512;
  const pyCtx = pyCanvas.getContext("2d")!;
  pyCtx.fillStyle = "#f8fafc";
  pyCtx.fillRect(0, 0, 256, 512);
  pyCtx.fillStyle = "#ef4444";
  for (let y = -256; y < 768; y += 110) {
    pyCtx.beginPath();
    pyCtx.moveTo(0, y);
    pyCtx.lineTo(256, y + 55);
    pyCtx.lineTo(256, y + 110);
    pyCtx.lineTo(0, y + 55);
    pyCtx.closePath();
    pyCtx.fill();
  }
  const pylonStripeMap = new THREE.CanvasTexture(pyCanvas);
  pylonStripeMap.wrapS = THREE.RepeatWrapping;
  pylonStripeMap.wrapT = THREE.RepeatWrapping;
  pylonStripeMap.anisotropy = 8;
  pylonStripeMap.colorSpace = THREE.SRGBColorSpace;

  // 7. Sunlit Cumulus Cloud Puff (256x128)
  const clCanvas = document.createElement("canvas");
  clCanvas.width = 256;
  clCanvas.height = 128;
  const clCtx = clCanvas.getContext("2d")!;
  const puffs: [number, number, number][] = [
    [128, 66, 48],
    [82, 74, 36],
    [174, 74, 36],
    [52, 84, 24],
    [204, 84, 24],
  ];
  for (const [px, py, pr] of puffs) {
    const gr = clCtx.createRadialGradient(px, py - pr * 0.2, pr * 0.1, px, py, pr);
    gr.addColorStop(0, "rgba(255, 255, 255, 0.92)");
    gr.addColorStop(0.6, "rgba(244, 248, 255, 0.55)");
    gr.addColorStop(1, "rgba(255, 255, 255, 0.0)");
    clCtx.fillStyle = gr;
    clCtx.beginPath();
    clCtx.arc(px, py, pr, 0, Math.PI * 2);
    clCtx.fill();
  }
  const cloudMap = new THREE.CanvasTexture(clCanvas);
  cloudMap.colorSpace = THREE.SRGBColorSpace;

  // 8. Soft Ground Contact Shadow (128x128)
  const shCanvas = document.createElement("canvas");
  shCanvas.width = 128;
  shCanvas.height = 128;
  const shCtx = shCanvas.getContext("2d")!;
  const shGrad = shCtx.createRadialGradient(64, 64, 6, 64, 64, 62);
  shGrad.addColorStop(0, "rgba(10, 18, 10, 0.58)");
  shGrad.addColorStop(0.55, "rgba(10, 18, 10, 0.22)");
  shGrad.addColorStop(1, "rgba(10, 18, 10, 0.0)");
  shCtx.fillStyle = shGrad;
  shCtx.fillRect(0, 0, 128, 128);
  const contactShadowMap = new THREE.CanvasTexture(shCanvas);

  // 9. 6S LiPo Racing Pack Shrink-Wrap & Gold Stripes (512x256)
  const lpCanvas = document.createElement("canvas");
  lpCanvas.width = 512;
  lpCanvas.height = 256;
  const lpCtx = lpCanvas.getContext("2d")!;
  lpCtx.fillStyle = "#171b23";
  lpCtx.fillRect(0, 0, 512, 256);
  // Subtle matte polymer sheen & diagonal technical hatch
  const lpSheen = lpCtx.createLinearGradient(0, 0, 0, 256);
  lpSheen.addColorStop(0, "rgba(255,255,255,0.06)");
  lpSheen.addColorStop(0.5, "rgba(0,0,0,0)");
  lpSheen.addColorStop(1, "rgba(0,0,0,0.22)");
  lpCtx.fillStyle = lpSheen;
  lpCtx.fillRect(0, 0, 512, 256);
  // Twin metallic gold-yellow racing bands
  for (const bandY of [54, 154]) {
    const gGrad = lpCtx.createLinearGradient(0, bandY, 512, bandY);
    gGrad.addColorStop(0, "#b98722");
    gGrad.addColorStop(0.35, "#f0c857");
    gGrad.addColorStop(0.65, "#f7dc84");
    gGrad.addColorStop(1, "#b98722");
    lpCtx.fillStyle = gGrad;
    lpCtx.fillRect(22, bandY, 468, 22);
    lpCtx.fillStyle = "#151921";
    lpCtx.fillRect(22, bandY + 26, 468, 5);
  }
  lpCtx.fillStyle = "#f2ce63";
  lpCtx.font = "bold 24px monospace";
  lpCtx.fillText("6S LiPo  1300mAh  150C", 34, 130);
  lpCtx.fillStyle = "rgba(226, 232, 240, 0.55)";
  lpCtx.font = "14px sans-serif";
  lpCtx.fillText("22.2V HIGH-DISCHARGE RACING PACK", 34, 212);
  const lipoMap = new THREE.CanvasTexture(lpCanvas);
  lipoMap.colorSpace = THREE.SRGBColorSpace;

  // 10. Woven Cobalt-Blue Kevlar Battery Strap (256x128)
  const stCanvas = document.createElement("canvas");
  stCanvas.width = 256;
  stCanvas.height = 128;
  const stCtx = stCanvas.getContext("2d")!;
  stCtx.fillStyle = "#1746b3";
  stCtx.fillRect(0, 0, 256, 128);
  for (let y = 0; y < 128; y += 8) {
    for (let x = 0; x < 256; x += 8) {
      const diag = ((x + y) / 8) % 2 === 0;
      stCtx.fillStyle = diag ? "rgba(96, 165, 250, 0.34)" : "rgba(15, 23, 60, 0.38)";
      stCtx.fillRect(x, y, 6, 4);
    }
  }
  stCtx.strokeStyle = "rgba(15, 23, 42, 0.45)";
  stCtx.lineWidth = 4;
  stCtx.strokeRect(2, 6, 252, 116);
  const kevlarStrapMap = new THREE.CanvasTexture(stCanvas);
  kevlarStrapMap.wrapS = THREE.RepeatWrapping;
  kevlarStrapMap.wrapT = THREE.RepeatWrapping;
  kevlarStrapMap.repeat.set(3, 1);
  kevlarStrapMap.colorSpace = THREE.SRGBColorSpace;

  return {
    carbonMap,
    carbonBump,
    propBlurMap,
    grassMap,
    grassBump,
    asphaltMap,
    gateFabricMap,
    gateStartMap,
    gateRectMap,
    fabricBump,
    pylonStripeMap,
    cloudMap,
    contactShadowMap,
    lipoMap,
    kevlarStrapMap,
  };
}
