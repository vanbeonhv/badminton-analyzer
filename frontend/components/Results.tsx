"use client";
import { useRef } from "react";
import { api, Result } from "@/lib/api";
import Heatmap from "./Heatmap";

const COLORS: Record<"P1" | "P2", [number, number, number]> = { P1: [255, 150, 60], P2: [60, 200, 230] };
const fmt = (v: number | null, unit = "") => (v == null ? "—" : `${v}${unit}`);

export default function Results({ id, data }: { id: string; data: Result }) {
  const vref = useRef<HTMLVideoElement>(null);
  const seek = (t: number) => { const v = vref.current; if (v) { v.currentTime = Math.max(0, t - 1); v.play(); } };
  const ps = (["P1", "P2"] as const).map((k) => ({ k, s: data.stats.players[k] }));

  return (
    <div className="stack">
      <video ref={vref} src={api.videoUrl(id)} controls playsInline className="player" />
      <div className="row">
        <a className="btn" href={api.videoUrl(id, true)}>Tải video về</a>
        <span className="muted">{data.stats.total_shots} cú đánh · {data.stats.rallies.length} pha cầu · {data.video.duration_s}s</span>
      </div>

      <div className="grid2">
        {ps.map(({ k, s }) => (
          <section key={k} className="card">
            <h3 style={{ color: `rgb(${COLORS[k].join(",")})` }}>{s.name}</h3>
            <dl className="kv">
              <dt>Số cú</dt><dd>{s.shots}</dd>
              <dt>Quãng đường</dt><dd>{s.distance_m} m</dd>
              <dt>Tốc độ chạy TB</dt><dd>{s.avg_move_speed_ms} m/s</dd>
              <dt>Tốc độ cầu TB*</dt><dd>{fmt(s.avg_shot_speed_kmh, " km/h")}</dd>
              <dt>Tốc độ cầu cao nhất*</dt><dd>{fmt(s.max_shot_speed_kmh, " km/h")}</dd>
            </dl>
            <Heatmap grid={s.heatmap} color={COLORS[k]} />
          </section>
        ))}
      </div>
      <p className="muted small">* {data.stats.speed_note}</p>

      <section className="card">
        <h3>Các cú đánh</h3>
        {data.hits.length === 0 ? <p className="muted">Không phát hiện được cú đánh nào. Kiểm tra lại góc quay và 4 góc sân.</p> : (
          <table className="tbl">
            <thead><tr><th>Pha</th><th>Cú</th><th>Thời điểm</th><th>Người đánh</th><th>Tốc độ ước lượng</th></tr></thead>
            <tbody>
              {data.hits.map((h) => (
                <tr key={h.frame} onClick={() => seek(h.time_s)} className="click">
                  <td>{h.rally}</td><td>{h.shot_no}</td><td>{h.time_s.toFixed(1)}s</td>
                  <td style={{ color: `rgb(${COLORS[h.player].join(",")})` }}>{data.names[h.player]}</td>
                  <td>{fmt(h.speed_kmh, " km/h")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
}
