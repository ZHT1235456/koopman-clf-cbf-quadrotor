import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

const outDir = path.resolve("src-tauri/icons");
fs.mkdirSync(outDir, { recursive: true });

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = (c >>> 1) ^ (c & 1 ? 0xedb88320 : 0);
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, "ascii");
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function drawQuadIconRGBA(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const cx = size * 0.5;
  const cy = size * 0.5;
  const r = size * 0.44;

  const setPixel = (x, y, red, green, blue, alpha) => {
    if (x < 0 || y < 0 || x >= size || y >= size) return;
    const idx = (y * size + x) * 4;
    const a = alpha / 255;
    const inv = 1 - a;
    rgba[idx] = Math.round(rgba[idx] * inv + red * a);
    rgba[idx + 1] = Math.round(rgba[idx + 1] * inv + green * a);
    rgba[idx + 2] = Math.round(rgba[idx + 2] * inv + blue * a);
    rgba[idx + 3] = Math.min(255, Math.round(rgba[idx + 3] + alpha * (1 - rgba[idx + 3] / 255)));
  };

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = x - cx;
      const dy = y - cy;
      const d = Math.hypot(dx, dy);
      const ax = Math.abs(dx);
      const ay = Math.abs(dy);
      const box = Math.max(ax, ay);
      if (box <= r) {
        // Rounded square dark aerospace backdrop
        const corner = Math.max(0, ax - (r - size * 0.12));
        const cornerY = Math.max(0, ay - (r - size * 0.12));
        const cd = Math.hypot(corner, cornerY);
        if (cd <= size * 0.12) {
          const t = d / (r * 1.2);
          const bgR = Math.round(10 + 14 * (1 - t));
          const bgG = Math.round(18 + 26 * (1 - t));
          const bgB = Math.round(32 + 44 * (1 - t));
          setPixel(x, y, bgR, bgG, bgB, 255);
        }
      }

      // Outer glowing cyan ring (CBF safety envelope motif)
      const ringDist = Math.abs(d - size * 0.34);
      if (ringDist < size * 0.032) {
        const k = 1 - ringDist / (size * 0.032);
        setPixel(x, y, 24, 218, 255, Math.round(230 * k));
      }

      // X-frame arms
      const diag1 = Math.abs(dx - dy) / Math.SQRT2;
      const diag2 = Math.abs(dx + dy) / Math.SQRT2;
      const armReach = size * 0.27;
      if ((diag1 < size * 0.028 || diag2 < size * 0.028) && d < armReach) {
        setPixel(x, y, 215, 228, 242, 245);
      }

      // 4 rotor discs at +-45 deg
      const off = size * 0.19;
      const rotors = [
        [cx + off, cy - off],
        [cx - off, cy - off],
        [cx - off, cy + off],
        [cx + off, cy + off],
      ];
      for (let i = 0; i < rotors.length; i++) {
        const rd = Math.hypot(x - rotors[i][0], y - rotors[i][1]);
        if (rd < size * 0.095 && rd > size * 0.072) {
          const col = i === 0 || i === 1 ? [0, 240, 255] : [64, 255, 168];
          setPixel(x, y, col[0], col[1], col[2], 240);
        } else if (rd < size * 0.038) {
          setPixel(x, y, 240, 246, 255, 255);
        }
      }

      // Center fuselage diamond
      if (ax + ay < size * 0.11) {
        setPixel(x, y, 36, 196, 255, 255);
      }
    }
  }
  return rgba;
}

function encodePNG(size, rgba) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const raw = Buffer.alloc(size * (1 + size * 4));
  for (let y = 0; y < size; y++) {
    const rowStart = y * (1 + size * 4);
    raw[rowStart] = 0;
    rgba.copy(raw, rowStart + 1, y * size * 4, (y + 1) * size * 4);
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([sig, pngChunk("IHDR", ihdr), pngChunk("IDAT", idat), pngChunk("IEND", Buffer.alloc(0))]);
}

function encodeICO(entries) {
  const count = entries.length;
  const header = Buffer.alloc(6 + count * 16);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2); // ICO
  header.writeUInt16LE(count, 4);
  let offset = 6 + count * 16;
  const payloads = [];
  entries.forEach((entry, i) => {
    const pos = 6 + i * 16;
    header[pos] = entry.size >= 256 ? 0 : entry.size;
    header[pos + 1] = entry.size >= 256 ? 0 : entry.size;
    header[pos + 2] = 0;
    header[pos + 3] = 0;
    header.writeUInt16LE(1, pos + 4);
    header.writeUInt16LE(32, pos + 6);
    header.writeUInt32LE(entry.png.length, pos + 8);
    header.writeUInt32LE(offset, pos + 12);
    offset += entry.png.length;
    payloads.push(entry.png);
  });
  return Buffer.concat([header, ...payloads]);
}

const sizes = [16, 32, 48, 128, 256];
const rendered = sizes.map((s) => ({ size: s, png: encodePNG(s, drawQuadIconRGBA(s)) }));

fs.writeFileSync(path.join(outDir, "32x32.png"), rendered.find((e) => e.size === 32).png);
fs.writeFileSync(path.join(outDir, "128x128.png"), rendered.find((e) => e.size === 128).png);
fs.writeFileSync(path.join(outDir, "icon.png"), rendered.find((e) => e.size === 256).png);
fs.writeFileSync(path.join(outDir, "icon.ico"), encodeICO(rendered));
console.log("Generated Tauri icons in", outDir);
