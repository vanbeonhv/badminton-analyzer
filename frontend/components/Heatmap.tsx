"use client";
import { useEffect, useRef } from "react";
import { COURT_L, COURT_W } from "@/lib/homography";

export default function Heatmap({ grid, color }: { grid: number[][]; color: [number, number, number] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!; const W = 180, H = Math.round((W * COURT_L) / COURT_W);
    cv.width = W; cv.height = H;
    const ctx = cv.getContext("2d")!;
    ctx.fillStyle = "#1f3b1f"; ctx.fillRect(0, 0, W, H);
    const nx = grid.length, ny = grid[0]?.length ?? 0;
    const max = Math.max(1, ...grid.flat());
    for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) {
      const v = grid[x][y] / max;
      if (v <= 0) continue;
      ctx.fillStyle = `rgba(${color[0]},${color[1]},${color[2]},${0.12 + 0.88 * Math.sqrt(v)})`;
      ctx.fillRect((x * W) / nx, (y * H) / ny, W / nx + 1, H / ny + 1);
    }
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect(1, 1, W - 2, H - 2);
    ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.lineWidth = 3; ctx.stroke();
    ctx.lineWidth = 1; ctx.strokeStyle = "rgba(255,255,255,.6)";
    for (const f of [0.46 / COURT_W, 1 - 0.46 / COURT_W]) { ctx.beginPath(); ctx.moveTo(f * W, 0); ctx.lineTo(f * W, H); ctx.stroke(); }
    for (const yy of [(COURT_L / 2 - 1.98) / COURT_L, (COURT_L / 2 + 1.98) / COURT_L]) { ctx.beginPath(); ctx.moveTo(0, yy * H); ctx.lineTo(W, yy * H); ctx.stroke(); }
  }, [grid, color]);
  return <canvas ref={ref} className="heat" aria-label="Heatmap di chuyển" />;
}
