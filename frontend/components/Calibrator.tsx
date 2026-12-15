"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { COURT_CORNERS, COURT_L, COURT_W, Pt, apply, homography } from "@/lib/homography";

const LABELS = ["1 · Xa-trái", "2 · Xa-phải", "3 · Gần-phải", "4 · Gần-trái"];

interface Props {
  imageUrl: string;
  onChange: (corners: Pt[] | null) => void;
}

export default function Calibrator({ imageUrl, onChange }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [pts, setPts] = useState<Pt[]>([]);
  const [drag, setDrag] = useState<number | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const img = new Image();
    img.onload = () => { imgRef.current = img; setLoaded(true); };
    img.onerror = () => setFailed(true);
    img.src = imageUrl;
  }, [imageUrl]);

  useEffect(() => { onChange(pts.length === 4 ? pts : null); }, [pts, onChange]);

  const draw = useCallback(() => {
    const cv = canvasRef.current, img = imgRef.current;
    if (!cv || !img) return;
    cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    const ctx = cv.getContext("2d")!;
    ctx.drawImage(img, 0, 0);
    const s = img.naturalWidth / 1000; // hệ số theo độ phân giải để nét vẽ không quá nhỏ
    const line = (a: Pt, b: Pt, color: string, w = 2) => {
      ctx.strokeStyle = color; ctx.lineWidth = w * s; ctx.beginPath();
      ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
    };
    if (pts.length === 4) {
      const h = homography(COURT_CORNERS, pts);
      if (h) {
        const P = (x: number, y: number) => apply(h, [x, y]);
        ctx.fillStyle = "rgba(60,160,255,0.13)";
        ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p))); ctx.closePath(); ctx.fill();
        const mid = COURT_L / 2;
        line(P(0, mid), P(COURT_W, mid), "#ffffff", 3); // lưới
        for (const y of [mid - 1.98, mid + 1.98]) line(P(0, y), P(COURT_W, y), "rgba(255,255,255,0.7)"); // đường giao cầu ngắn
        line(P(COURT_W / 2, 0), P(COURT_W / 2, mid - 1.98), "rgba(255,255,255,0.7)");
        line(P(COURT_W / 2, mid + 1.98), P(COURT_W / 2, COURT_L), "rgba(255,255,255,0.7)");
        for (const x of [0.46, COURT_W - 0.46]) line(P(x, 0), P(x, COURT_L), "rgba(255,255,255,0.7)"); // biên đơn
      }
    }
    if (pts.length > 1) {
      ctx.strokeStyle = "#ffd33d"; ctx.lineWidth = 3 * s; ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(...p) : ctx.moveTo(...p)));
      if (pts.length === 4) ctx.closePath();
      ctx.stroke();
    }
    pts.forEach((p, i) => {
      ctx.fillStyle = i === drag ? "#ff5a36" : "#ffd33d";
      ctx.beginPath(); ctx.arc(p[0], p[1], 9 * s, 0, Math.PI * 2); ctx.fill();
      ctx.lineWidth = 2 * s; ctx.strokeStyle = "#000"; ctx.stroke();
      ctx.font = `${16 * s}px sans-serif`; ctx.lineWidth = 4 * s; ctx.strokeStyle = "#000";
      ctx.strokeText(LABELS[i], p[0] + 14 * s, p[1] - 12 * s);
      ctx.fillStyle = "#fff"; ctx.fillText(LABELS[i], p[0] + 14 * s, p[1] - 12 * s);
    });
  }, [pts, drag]);

  useEffect(() => { if (loaded) draw(); }, [loaded, draw]);

  const toImg = (e: React.PointerEvent): Pt => {
    const cv = canvasRef.current!, r = cv.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * cv.width, ((e.clientY - r.top) / r.height) * cv.height];
  };

  const onDown = (e: React.PointerEvent) => {
    const p = toImg(e), cv = canvasRef.current!;
    const reach = (28 * cv.width) / cv.getBoundingClientRect().width; // 28px trên màn hình
    let hit = -1, best = reach;
    pts.forEach((q, i) => { const d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < best) { best = d; hit = i; } });
    if (hit >= 0) { setDrag(hit); cv.setPointerCapture(e.pointerId); }
    else if (pts.length < 4) setPts([...pts, p]);
  };
  const onMove = (e: React.PointerEvent) => {
    if (drag === null) return;
    const p = toImg(e), cv = canvasRef.current!;
    p[0] = Math.min(Math.max(p[0], 0), cv.width); p[1] = Math.min(Math.max(p[1], 0), cv.height);
    setPts(pts.map((q, i) => (i === drag ? p : q)));
  };
  const onUp = () => setDrag(null);

  if (failed) return <p className="err">Không tải được khung hình.</p>;
  return (
    <div>
      <canvas ref={canvasRef} className="calib" onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} />
      <div className="row">
        <span className="muted">
          {pts.length < 4 ? `Bấm góc ${LABELS[pts.length]} (4 góc ngoài cùng của sân đôi)` : "Kéo các chấm để chỉnh cho khớp. Đường lưới trắng phải trùng lưới thật."}
        </span>
        <span className="spacer" />
        <button className="btn ghost" disabled={!pts.length} onClick={() => setPts(pts.slice(0, -1))}>Xoá điểm cuối</button>
        <button className="btn ghost" disabled={!pts.length} onClick={() => setPts([])}>Làm lại</button>
      </div>
    </div>
  );
}
