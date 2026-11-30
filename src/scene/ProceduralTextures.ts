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
  barkMap: THREE.CanvasTexture;
  barkBump: THREE.CanvasTexture;
  birchBarkMap: THREE.CanvasTexture;
  broadleafClusterMap: THREE.CanvasTexture;
  pineBoughMap: THREE.CanvasTexture;
  meadowMap: THREE.CanvasTexture;
  meadowBump: THREE.CanvasTexture;
  grassTuftMap: THREE.CanvasTexture;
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

  // 3. Natural Mowed Sports / Airfield Grass Turf (1024x1024) + Micro-Blade Bump (512x512)
  const grassCanvas = document.createElement("canvas");
  grassCanvas.width = 1024;
  grassCanvas.height = 1024;
  const gCtx = grassCanvas.getContext("2d")!;

  const stripeW = 128;
  for (let x = 0; x < 1024; x += stripeW) {
    const even = (x / stripeW) % 2 === 0;
    // Subtle, realistic mower-direction sheen instead of harsh stripes
    gCtx.fillStyle = even ? "#4c7a33" : "#538239";
    gCtx.fillRect(x, 0, stripeW, 1024);
  }
  // Organic earth/clover undertones breaking up artificial flatness
  for (let i = 0; i < 650; i++) {
    const x = rng() * 1024;
    const y = rng() * 1024;
    const r = 6 + rng() * 20;
    gCtx.fillStyle =
      rng() < 0.35
        ? "rgba(56, 84, 34, 0.16)"
        : rng() < 0.75
          ? "rgba(88, 128, 52, 0.14)"
          : "rgba(118, 154, 68, 0.12)";
    gCtx.beginPath();
    gCtx.arc(x, y, r, 0, Math.PI * 2);
    gCtx.fill();
  }
  // Dense multi-directional micro-blade turf carpet (24,000 strokes wrapping cleanly)
  for (let i = 0; i < 24000; i++) {
    const x = rng() * 1024;
    const y = rng() * 1024;
    const len = 3 + rng() * 7;
    const dx = (rng() - 0.5) * 4.5;
    const shade = rng();
    gCtx.strokeStyle =
      shade < 0.28
        ? "rgba(46, 82, 28, 0.45)"
        : shade < 0.68
          ? "rgba(92, 138, 54, 0.44)"
          : shade < 0.92
            ? "rgba(128, 170, 74, 0.38)"
            : "rgba(164, 174, 86, 0.32)";
    gCtx.lineWidth = 0.9 + rng() * 1.3;
    gCtx.beginPath();
    gCtx.moveTo(x, y);
    gCtx.lineTo(x + dx, y - len);
    gCtx.stroke();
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
  for (let i = 0; i < 16000; i++) {
    const x = rng() * 512;
    const y = rng() * 512;
    const v = Math.round(70 + rng() * 165);
    gbCtx.strokeStyle = `rgb(${v},${v},${v})`;
    gbCtx.lineWidth = 1 + rng() * 1.4;
    gbCtx.beginPath();
    gbCtx.moveTo(x, y);
    gbCtx.lineTo(x + (rng() - 0.5) * 3, y - 3 - rng() * 4);
    gbCtx.stroke();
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

  // 11. Natural Oak/Pine Fissured Bark & Height Bump (512x512, Seamless Repeat)
  const barkCanvas = document.createElement("canvas");
  barkCanvas.width = 512;
  barkCanvas.height = 512;
  const bkCtx = barkCanvas.getContext("2d")!;
  const barkBumpCanvas = document.createElement("canvas");
  barkBumpCanvas.width = 512;
  barkBumpCanvas.height = 512;
  const bbCtx = barkBumpCanvas.getContext("2d")!;

  bkCtx.fillStyle = "#4b3b2f";
  bkCtx.fillRect(0, 0, 512, 512);
  bbCtx.fillStyle = "#7a7a7a";
  bbCtx.fillRect(0, 0, 512, 512);

  for (let i = 0; i < 420; i++) {
    const bx = rng() * 512;
    const by = rng() * 512;
    const len = 36 + rng() * 90;
    const width = 2.5 + rng() * 6.5;
    const ridge = rng() > 0.42;
    const col = ridge
      ? rng() > 0.5
        ? "rgba(98, 80, 64, 0.58)"
        : "rgba(116, 98, 79, 0.45)"
      : "rgba(32, 23, 18, 0.72)";
    const bCol = ridge ? "rgba(215, 215, 215, 0.52)" : "rgba(28, 28, 28, 0.65)";

    for (const dy of [-512, 0, 512]) {
      bkCtx.strokeStyle = col;
      bkCtx.lineWidth = width;
      bkCtx.lineCap = "round";
      bkCtx.beginPath();
      bkCtx.moveTo(bx, by + dy);
      bkCtx.bezierCurveTo(
        bx + (rng() - 0.5) * 14,
        by + dy + len * 0.35,
        bx + (rng() - 0.5) * 14,
        by + dy + len * 0.7,
        bx + (rng() - 0.5) * 8,
        by + dy + len
      );
      bkCtx.stroke();

      bbCtx.strokeStyle = bCol;
      bbCtx.lineWidth = width;
      bbCtx.lineCap = "round";
      bbCtx.beginPath();
      bbCtx.moveTo(bx, by + dy);
      bbCtx.lineTo(bx + (rng() - 0.5) * 8, by + dy + len);
      bbCtx.stroke();
    }
  }
  // Subtle mossy/lichen flecks for natural woodland realism
  for (let i = 0; i < 160; i++) {
    bkCtx.fillStyle = rng() > 0.5 ? "rgba(86, 102, 62, 0.25)" : "rgba(62, 50, 40, 0.28)";
    bkCtx.beginPath();
    bkCtx.ellipse(rng() * 512, rng() * 512, 3 + rng() * 7, 6 + rng() * 14, rng() * Math.PI, 0, Math.PI * 2);
    bkCtx.fill();
  }
  const barkMap = new THREE.CanvasTexture(barkCanvas);
  barkMap.wrapS = THREE.RepeatWrapping;
  barkMap.wrapT = THREE.RepeatWrapping;
  barkMap.colorSpace = THREE.SRGBColorSpace;
  const barkBump = new THREE.CanvasTexture(barkBumpCanvas);
  barkBump.wrapS = THREE.RepeatWrapping;
  barkBump.wrapT = THREE.RepeatWrapping;

  // 12. Silver Birch Papery Bark with Charcoal Lenticel Dashes (512x512)
  const birCanvas = document.createElement("canvas");
  birCanvas.width = 512;
  birCanvas.height = 512;
  const brCtx = birCanvas.getContext("2d")!;
  brCtx.fillStyle = "#dfd9ce";
  brCtx.fillRect(0, 0, 512, 512);
  for (let y = 0; y < 512; y += 6) {
    brCtx.fillStyle = rng() > 0.5 ? "rgba(250, 246, 238, 0.35)" : "rgba(182, 174, 162, 0.32)";
    brCtx.fillRect(0, y, 512, 2 + rng() * 3);
  }
  for (let i = 0; i < 240; i++) {
    const lx = rng() * 512;
    const ly = rng() * 512;
    const lw = 14 + rng() * 54;
    const lh = 2 + rng() * 4.5;
    brCtx.fillStyle = rng() > 0.28 ? "rgba(38, 34, 31, 0.85)" : "rgba(74, 64, 56, 0.65)";
    brCtx.beginPath();
    brCtx.ellipse(lx, ly, lw * 0.5, lh * 0.5, (rng() - 0.5) * 0.12, 0, Math.PI * 2);
    brCtx.fill();
  }
  for (let i = 0; i < 18; i++) {
    const kx = rng() * 512;
    const ky = rng() * 512;
    brCtx.fillStyle = "rgba(30, 27, 25, 0.9)";
    brCtx.beginPath();
    brCtx.ellipse(kx, ky, 14 + rng() * 16, 7 + rng() * 7, 0, 0, Math.PI * 2);
    brCtx.fill();
  }
  const birchBarkMap = new THREE.CanvasTexture(birCanvas);
  birchBarkMap.wrapS = THREE.RepeatWrapping;
  birchBarkMap.wrapT = THREE.RepeatWrapping;
  birchBarkMap.colorSpace = THREE.SRGBColorSpace;

  // 13. Botanical Broadleaf Branchlet Spray (512x512 RGBA Alpha-Cutout)
  const blCanvas = document.createElement("canvas");
  blCanvas.width = 512;
  blCanvas.height = 512;
  const blCtx = blCanvas.getContext("2d")!;
  blCtx.clearRect(0, 0, 512, 512);

  // Woody central twigs radiating outward
  const twigs: [number, number, number, number, number][] = [
    [256, 470, 256, 110, 6.5],
    [256, 360, 118, 225, 4.2],
    [256, 340, 392, 215, 4.2],
    [256, 250, 145, 130, 3.6],
    [256, 240, 372, 128, 3.6],
    [256, 180, 195, 76, 2.8],
    [256, 175, 318, 78, 2.8],
  ];
  blCtx.strokeStyle = "#3c2e22";
  blCtx.lineCap = "round";
  for (const [x0, y0, x1, y1, lw] of twigs) {
    blCtx.lineWidth = lw;
    blCtx.beginPath();
    blCtx.moveTo(x0, y0);
    blCtx.quadraticCurveTo((x0 + x1) * 0.5 + (rng() - 0.5) * 18, (y0 + y1) * 0.5, x1, y1);
    blCtx.stroke();
  }

  const drawBotanicalLeaf = (
    lx: number,
    ly: number,
    ang: number,
    len: number,
    wid: number,
    baseColor: string,
    veinColor: string
  ) => {
    blCtx.save();
    blCtx.translate(lx, ly);
    blCtx.rotate(ang);
    blCtx.fillStyle = baseColor;
    blCtx.beginPath();
    blCtx.moveTo(0, 0);
    blCtx.bezierCurveTo(wid, -len * 0.25, wid * 0.85, -len * 0.78, 0, -len);
    blCtx.bezierCurveTo(-wid * 0.85, -len * 0.78, -wid, -len * 0.25, 0, 0);
    blCtx.closePath();
    blCtx.fill();
    blCtx.strokeStyle = veinColor;
    blCtx.lineWidth = 1.1;
    blCtx.beginPath();
    blCtx.moveTo(0, -2);
    blCtx.lineTo(0, -len * 0.88);
    blCtx.stroke();
    blCtx.restore();
  };

  // Back shadowed leaves -> mid leaves -> bright sunlit outer crown leaves
  const leafPalette = [
    ["#1d4220", "#2f5e32"],
    ["#2a5c2a", "#417a3d"],
    ["#397332", "#559445"],
    ["#4d883a", "#6ba64e"],
    ["#629e44", "#82bc5c"],
  ];
  for (let i = 0; i < 165; i++) {
    const r = 28 + Math.pow(rng(), 0.75) * 185;
    const th = rng() * Math.PI * 2;
    const lx = 256 + Math.cos(th) * r * 0.96;
    const ly = 248 + Math.sin(th) * r * 0.94;
    if (lx < 46 || lx > 466 || ly < 46 || ly > 466) continue;
    const len = 28 + rng() * 26;
    const wid = len * (0.36 + rng() * 0.14);
    const outAng = Math.atan2(ly - 260, lx - 256) + Math.PI * 0.5 + (rng() - 0.5) * 1.15;
    const layerIdx = Math.min(4, Math.floor((i / 165) * 5));
    const [fillC, veinC] = leafPalette[layerIdx];
    drawBotanicalLeaf(lx, ly, outAng, len, wid, fillC, veinC);
  }
  const broadleafClusterMap = new THREE.CanvasTexture(blCanvas);
  broadleafClusterMap.colorSpace = THREE.SRGBColorSpace;

  // 14. Botanical Conifer Spruce/Pine Needle Bough Fan (512x512 RGBA Alpha-Cutout)
  const pnCanvas = document.createElement("canvas");
  pnCanvas.width = 512;
  pnCanvas.height = 512;
  const pnCtx = pnCanvas.getContext("2d")!;
  pnCtx.clearRect(0, 0, 512, 512);

  // Main woody shoot spine & fuller feathery side branchlets
  const boughRibs: [number, number, number, number, number][] = [
    [256, 492, 256, 52, 6.2],
    [256, 420, 88, 300, 4.0],
    [256, 420, 424, 300, 4.0],
    [256, 345, 76, 210, 3.6],
    [256, 345, 436, 210, 3.6],
    [256, 265, 108, 132, 3.2],
    [256, 265, 404, 132, 3.2],
    [256, 188, 152, 76, 2.8],
    [256, 188, 360, 76, 2.8],
    [256, 128, 198, 48, 2.3],
    [256, 128, 314, 48, 2.3],
  ];
  pnCtx.strokeStyle = "#483324";
  pnCtx.lineCap = "round";
  for (const [x0, y0, x1, y1, lw] of boughRibs) {
    pnCtx.lineWidth = lw;
    pnCtx.beginPath();
    pnCtx.moveTo(x0, y0);
    pnCtx.lineTo(x1, y1);
    pnCtx.stroke();

    const steps = 48;
    const dx = x1 - x0;
    const dy = y1 - y0;
    const baseAng = Math.atan2(dy, dx);
    for (let s = 1; s < steps; s++) {
      const t = s / steps;
      const sx = x0 + dx * t;
      const sy = y0 + dy * t;
      for (const side of [-1, 1]) {
        for (let k = 0; k < 2; k++) {
          const needleLen = (26 + rng() * 18) * (1 - 0.32 * t);
          const nAng = baseAng + side * (0.42 + rng() * 0.56);
          const shade = rng();
          pnCtx.strokeStyle =
            shade < 0.25
              ? "#14301e"
              : shade < 0.58
                ? "#214d2e"
                : shade < 0.86
                  ? "#30663b"
                  : "#478048";
          pnCtx.lineWidth = 2.0 + rng() * 1.1;
          pnCtx.beginPath();
          pnCtx.moveTo(sx, sy);
          pnCtx.lineTo(sx + Math.cos(nAng) * needleLen, sy + Math.sin(nAng) * needleLen);
          pnCtx.stroke();
        }
      }
    }
  }
  const pineBoughMap = new THREE.CanvasTexture(pnCanvas);
  pineBoughMap.colorSpace = THREE.SRGBColorSpace;

  // 15. Stripe-Free Wild Meadow / Hillside Pasture Texture & Bump (1024x1024)
  const mwCanvas = document.createElement("canvas");
  mwCanvas.width = 1024;
  mwCanvas.height = 1024;
  const mwCtx = mwCanvas.getContext("2d")!;
  mwCtx.fillStyle = "#4d7134";
  mwCtx.fillRect(0, 0, 1024, 1024);

  // Seamless wrapping organic moss, clover, and fertile soil mottling
  for (let i = 0; i < 720; i++) {
    const px = rng() * 1024;
    const py = rng() * 1024;
    const rad = 14 + rng() * 34;
    const pick = rng();
    const col =
      pick < 0.3
        ? "rgba(54, 72, 36, 0.24)"
        : pick < 0.65
          ? "rgba(78, 114, 48, 0.22)"
          : pick < 0.88
            ? "rgba(108, 134, 60, 0.18)"
            : "rgba(92, 82, 52, 0.18)";
    mwCtx.fillStyle = col;
    for (const ox of [-1024, 0, 1024]) {
      for (const oy of [-1024, 0, 1024]) {
        if (px + ox < -rad || px + ox > 1024 + rad || py + oy < -rad || py + oy > 1024 + rad) continue;
        mwCtx.beginPath();
        mwCtx.arc(px + ox, py + oy, rad, 0, Math.PI * 2);
        mwCtx.fill();
      }
    }
  }
  // 28,000 wild pasture grass blades + dry golden meadow wisps
  for (let i = 0; i < 28000; i++) {
    const gx = rng() * 1024;
    const gy = rng() * 1024;
    const len = 4 + rng() * 11;
    const dx = (rng() - 0.5) * 6;
    const pick = rng();
    mwCtx.strokeStyle =
      pick < 0.28
        ? "rgba(42, 70, 26, 0.48)"
        : pick < 0.68
          ? "rgba(86, 124, 48, 0.45)"
          : pick < 0.9
            ? "rgba(122, 152, 66, 0.38)"
            : "rgba(176, 162, 82, 0.36)";
    mwCtx.lineWidth = 1.0 + rng() * 1.5;
    mwCtx.beginPath();
    mwCtx.moveTo(gx, gy);
    mwCtx.lineTo(gx + dx, gy - len);
    mwCtx.stroke();
  }
  // Tiny scattered meadow wildflower flecks
  for (let i = 0; i < 160; i++) {
    mwCtx.fillStyle = rng() < 0.65 ? "rgba(245, 240, 210, 0.55)" : "rgba(235, 198, 66, 0.55)";
    mwCtx.beginPath();
    mwCtx.arc(rng() * 1024, rng() * 1024, 1.4 + rng() * 1.6, 0, Math.PI * 2);
    mwCtx.fill();
  }
  const meadowMap = new THREE.CanvasTexture(mwCanvas);
  meadowMap.wrapS = THREE.RepeatWrapping;
  meadowMap.wrapT = THREE.RepeatWrapping;
  meadowMap.anisotropy = 8;
  meadowMap.colorSpace = THREE.SRGBColorSpace;

  const mwBumpCanvas = document.createElement("canvas");
  mwBumpCanvas.width = 512;
  mwBumpCanvas.height = 512;
  const mbCtx = mwBumpCanvas.getContext("2d")!;
  mbCtx.fillStyle = "#787878";
  mbCtx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 14000; i++) {
    const v = Math.round(55 + rng() * 185);
    const x = rng() * 512;
    const y = rng() * 512;
    mbCtx.strokeStyle = `rgb(${v},${v},${v})`;
    mbCtx.lineWidth = 1.2 + rng() * 1.6;
    mbCtx.beginPath();
    mbCtx.moveTo(x, y);
    mbCtx.lineTo(x + (rng() - 0.5) * 4, y - 4 - rng() * 7);
    mbCtx.stroke();
  }
  const meadowBump = new THREE.CanvasTexture(mwBumpCanvas);
  meadowBump.wrapS = THREE.RepeatWrapping;
  meadowBump.wrapT = THREE.RepeatWrapping;

  // 16. 3D Botanical Grass Clump Alpha-Cutout Texture (256x256 RGBA)
  const gtCanvas = document.createElement("canvas");
  gtCanvas.width = 256;
  gtCanvas.height = 256;
  const gtCtx = gtCanvas.getContext("2d")!;
  gtCtx.clearRect(0, 0, 256, 256);

  for (let b = 0; b < 28; b++) {
    const baseX = 44 + (b / 27) * 168 + (rng() - 0.5) * 8;
    const baseY = 254;
    const tipX = baseX + (baseX - 128) * 0.42 + (rng() - 0.5) * 34;
    const tipY = 28 + rng() * 92;
    const ctrlX = (baseX + tipX) * 0.5 + (rng() - 0.5) * 20;
    const ctrlY = (baseY + tipY) * 0.52;
    const wBase = 5.5 + rng() * 4.5;

    const bGrad = gtCtx.createLinearGradient(baseX, baseY, tipX, tipY);
    const isStraw = b % 11 === 0;
    if (isStraw) {
      bGrad.addColorStop(0.0, "#5e6a32");
      bGrad.addColorStop(0.5, "#9ea24d");
      bGrad.addColorStop(1.0, "#d8c972");
    } else {
      bGrad.addColorStop(0.0, "#47752f");
      bGrad.addColorStop(0.45, "#60963e");
      bGrad.addColorStop(1.0, "#8ec456");
    }
    gtCtx.fillStyle = bGrad;
    gtCtx.beginPath();
    gtCtx.moveTo(baseX - wBase * 0.5, baseY);
    gtCtx.quadraticCurveTo(ctrlX - wBase * 0.25, ctrlY, tipX, tipY);
    gtCtx.quadraticCurveTo(ctrlX + wBase * 0.25, ctrlY, baseX + wBase * 0.5, baseY);
    gtCtx.closePath();
    gtCtx.fill();
  }
  const grassTuftMap = new THREE.CanvasTexture(gtCanvas);
  grassTuftMap.colorSpace = THREE.SRGBColorSpace;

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
    barkMap,
    barkBump,
    birchBarkMap,
    broadleafClusterMap,
    pineBoughMap,
    meadowMap,
    meadowBump,
    grassTuftMap,
  };
}
