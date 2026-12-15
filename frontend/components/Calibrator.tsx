"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { COURT_CORNERS, COURT_L, COURT_W, Pt, apply, homography } from "@/lib/homography";

const NAMES = ["xa-trái", "xa-phải", "gần-phải", "gần-trái"];
// Vùng xám quanh video, theo tỉ lệ kích thước video. Phía dưới rộng nhất: camera ở góc sân thường để góc gần
// nằm xa dưới đáy khung. Backend nhận góc lệch tới 100% kích thước khung mỗi phía.
const PAD = { side: 0.4, top: 0.25, bottom: 0.75 };
const MAX_CANVAS_W = 1800; // độ phân giải vẽ tối đa, đủ nét mà không nặng
const LOUPE = 0.2; // đường kính kính lúp theo chiều rộng canvas
const ZOOM = 3;

// Các vạch của sân đôi (mét, gốc ở góc xa-trái): [x1, y1, x2, y2]
const MID = COURT_L / 2;
const SHORT = 1.98; // vạch giao cầu ngắn cách lưới
const LONG_D = 0.76; // vạch giao cầu dài đánh đôi cách biên cuối
const SINGLES = 0.46; // biên dọc đánh đơn cách biên dọc đánh đôi
const COURT_LINES: [number, number, number, number][] = [
  [0, 0, COURT_W, 0], [0, COURT_L, COURT_W, COURT_L], [0, 0, 0, COURT_L], [COURT_W, 0, COURT_W, COURT_L],
  [SINGLES, 0, SINGLES, COURT_L], [COURT_W - SINGLES, 0, COURT_W - SINGLES, COURT_L],
  [0, LONG_D, COURT_W, LONG_D], [0, COURT_L - LONG_D, COURT_W, COURT_L - LONG_D],
  [0, MID - SHORT, COURT_W, MID - SHORT], [0, MID + SHORT, COURT_W, MID + SHORT],
  [COURT_W / 2, 0, COURT_W / 2, MID - SHORT], [COURT_W / 2, MID + SHORT, COURT_W / 2, COURT_L],
];

interface Props {
  imageUrl: string;
  onChange: (corners: Pt[] | null) => void;
}

export default function Calibrator({ imageUrl, onChange }: Props) {
  const boxRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [pts, setPts] = useState<Pt[]>([]); // toạ độ pixel của ảnh gốc, có thể âm hoặc vượt kích thước ảnh
  const [drag, setDrag] = useState<number | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const [full, setFull] = useState(false);
  const [cursor, setCursor] = useState<Pt | null>(null); // vị trí con trỏ (pixel canvas) khi đang đặt/kéo điểm

  useEffect(() => {
    const img = new Image();
    img.onload = () => { imgRef.current = img; setLoaded(true); };
    img.onerror = () => setFailed(true);
    img.src = imageUrl;
  }, [imageUrl]);

  useEffect(() => { onChange(pts.length === 4 ? pts : null); }, [pts, onChange]);

  useEffect(() => {
    const f = () => setFull(document.fullscreenElement === boxRef.current);
    document.addEventListener("fullscreenchange", f);
    return () => document.removeEventListener("fullscreenchange", f);
  }, []);

  // ảnh gốc -> canvas: dịch theo vùng xám rồi thu theo độ phân giải vẽ
  const geom = useCallback(() => {
    const img = imgRef.current!;
    const w = img.naturalWidth, h = img.naturalHeight;
    const ox = w * PAD.side, oy = h * PAD.top, ob = h * PAD.bottom;
    const k = Math.min(1, MAX_CANVAS_W / (w + 2 * ox));
    return { w, h, ox, oy, ob, k, cw: Math.round((w + 2 * ox) * k), ch: Math.round((h + oy + ob) * k) };
  }, []);

  const draw = useCallback(() => {
    const cv = canvasRef.current, img = imgRef.current;
    if (!cv || !img) return;
    const g = geom();
    cv.width = g.cw; cv.height = g.ch;
    const ctx = cv.getContext("2d")!;
    const T = ([x, y]: Pt): Pt => [(x + g.ox) * g.k, (y + g.oy) * g.k];
    const s = g.cw / 1000; // nét vẽ theo độ phân giải canvas

    ctx.fillStyle = "#262b33";
    ctx.fillRect(0, 0, g.cw, g.ch);
    ctx.drawImage(img, g.ox * g.k, g.oy * g.k, g.w * g.k, g.h * g.k);
    ctx.setLineDash([6 * s, 5 * s]);
    ctx.strokeStyle = "rgba(255,255,255,0.55)"; ctx.lineWidth = 1.5 * s;
    ctx.strokeRect(g.ox * g.k, g.oy * g.k, g.w * g.k, g.h * g.k);
    ctx.setLineDash([]);

    const line = (a: Pt, b: Pt, color: string, w: number) => {
      ctx.strokeStyle = color; ctx.lineWidth = w * s; ctx.beginPath();
      ctx.moveTo(...T(a)); ctx.lineTo(...T(b)); ctx.stroke();
    };
    if (pts.length === 4) {
      const hm = homography(COURT_CORNERS, pts);
      if (hm) {
        const P = (x: number, y: number) => apply(hm, [x, y]);
        ctx.fillStyle = "rgba(255,211,61,0.08)";
        ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...T(p)) : ctx.moveTo(...T(p)))); ctx.closePath(); ctx.fill();
        for (const [x1, y1, x2, y2] of COURT_LINES) line(P(x1, y1), P(x2, y2), "#ffd33d", 2);
        line(P(-0.3, MID), P(COURT_W + 0.3, MID), "#ffffff", 3); // lưới
      }
    } else if (pts.length > 1) {
      for (let i = 1; i < pts.length; i++) line(pts[i - 1], pts[i], "#ffd33d", 2);
    }
    pts.forEach((p, i) => {
      const [x, y] = T(p), r = 11 * s;
      if (i === drag) {
        // Điểm đang kéo: vòng rỗng để nhìn xuyên xuống góc vạch, số đẩy lên trên
        ctx.strokeStyle = "#ff8a3d"; ctx.lineWidth = 2 * s;
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = "#ff8a3d"; ctx.font = `bold ${13 * s}px sans-serif`;
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), x, y - r - 9 * s);
        return;
      }
      ctx.fillStyle = "#ffd33d";
      ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
      ctx.lineWidth = 2 * s; ctx.strokeStyle = "#111"; ctx.stroke();
      ctx.fillStyle = "#111"; ctx.font = `bold ${13 * s}px sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(i + 1), x, y + 0.5 * s);
    });

    // Kính lúp: phóng to quanh con trỏ để đặt góc trúng mép vạch, đặt ở góc trên phía không có con trỏ.
    if (cursor && (drag !== null || pts.length < 4)) {
      const snap = document.createElement("canvas");
      snap.width = g.cw; snap.height = g.ch;
      snap.getContext("2d")!.drawImage(cv, 0, 0);
      const d = LOUPE * g.cw, r = d / 2, src = d / ZOOM, m = 12 * s;
      const cx = cursor[0] < g.cw / 2 ? g.cw - m - r : m + r, cy = m + r;
      ctx.save();
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.clip();
      ctx.fillStyle = "#262b33"; ctx.fillRect(cx - r, cy - r, d, d);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(snap, cursor[0] - src / 2, cursor[1] - src / 2, src, src, cx - r, cy - r, d, d);
      ctx.strokeStyle = "rgba(255,90,54,0.9)"; ctx.lineWidth = 1.5 * s;
      ctx.beginPath(); ctx.moveTo(cx - r, cy); ctx.lineTo(cx - 6 * s, cy); ctx.moveTo(cx + 6 * s, cy); ctx.lineTo(cx + r, cy);
      ctx.moveTo(cx, cy - r); ctx.lineTo(cx, cy - 6 * s); ctx.moveTo(cx, cy + 6 * s); ctx.lineTo(cx, cy + r); ctx.stroke();
      ctx.restore();
      ctx.strokeStyle = "#ffd33d"; ctx.lineWidth = 3 * s;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
    }
  }, [pts, drag, geom, cursor]);

  useEffect(() => { if (loaded) draw(); }, [loaded, draw, full]);

  // màn hình -> pixel ảnh gốc, giới hạn trong vùng xám
  const toImg = (e: React.PointerEvent): Pt => {
    const cv = canvasRef.current!, r = cv.getBoundingClientRect(), g = geom();
    const cx = ((e.clientX - r.left) / r.width) * g.cw, cy = ((e.clientY - r.top) / r.height) * g.ch;
    const x = cx / g.k - g.ox, y = cy / g.k - g.oy;
    return [Math.min(Math.max(x, -g.ox), g.w + g.ox), Math.min(Math.max(y, -g.oy), g.h + g.ob)];
  };

  const onDown = (e: React.PointerEvent) => {
    const p = toImg(e), cv = canvasRef.current!, g = geom();
    const reach = (28 / cv.getBoundingClientRect().width) * (g.cw / g.k); // 28px trên màn hình
    let hit = -1, best = reach;
    pts.forEach((q, i) => { const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < best) { best = d; hit = i; } });
    setCursor(toCanvas(p));
    if (hit >= 0) { setDrag(hit); cv.setPointerCapture(e.pointerId); }
    else if (pts.length < 4) setPts([...pts, p]);
  };
  const toCanvas = (p: Pt): Pt => {
    const g = geom();
    return [(p[0] + g.ox) * g.k, (p[1] + g.oy) * g.k];
  };
  const onMove = (e: React.PointerEvent) => {
    const p = toImg(e);
    setCursor(toCanvas(p));
    if (drag === null) return;
    setPts(pts.map((q, i) => (i === drag ? p : q)));
  };
  const onUp = (e: React.PointerEvent) => {
    setDrag(null);
    if (e.pointerType !== "mouse") setCursor(null); // cảm ứng: nhấc tay thì ẩn kính lúp
  };

  const toggleFull = () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else boxRef.current?.requestFullscreen();
  };

  if (failed) return <p className="err">Không tải được khung hình.</p>;
  return (
    <div ref={boxRef} className={`calib-box${full ? " full" : ""}`}>
      <div className="row">
        <span className="muted small">
          {pts.length < 4
            ? `Bấm góc ${pts.length + 1} · ${NAMES[pts.length]} của sân đôi (mép ngoài vạch). Góc nằm ngoài video thì bấm vào vùng xám, theo hướng của vạch.`
            : "Kéo các điểm cho vạch vàng trùng vạch sân thật, vạch trắng trùng lưới."}
        </span>
        <span className="spacer" />
        <button className="btn ghost" onClick={toggleFull}>{full ? "Thoát toàn màn hình" : "Toàn màn hình"}</button>
      </div>
      <div className="calib-stage">
        <canvas ref={canvasRef} className="calib" onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}
          onPointerLeave={() => { if (drag === null) setCursor(null); }} />
      </div>
      <div className="row">
        <button className="btn ghost" disabled={!pts.length} onClick={() => setPts(pts.slice(0, -1))}>Xoá điểm cuối</button>
        <button className="btn ghost" disabled={!pts.length} onClick={() => setPts([])}>Đặt lại điểm</button>
        <span className="spacer" />
        <span className="muted small">{pts.length}/4 điểm</span>
      </div>
    </div>
  );
}
