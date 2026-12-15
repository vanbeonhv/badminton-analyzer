"use client";
import { useRef } from "react";
import { api, DoublesResult, ShotType, Slot } from "@/lib/api";
import Heatmap from "./Heatmap";

const SLOTS: Slot[] = ["1", "2", "3", "4"];
const COLORS: Record<Slot, [number, number, number]> = {
  "1": [255, 150, 60], "2": [255, 210, 80], "3": [60, 200, 230], "4": [150, 140, 255],
};
const TYPE_VI: Record<ShotType, string> = {
  serve: "Giao cầu", smash: "Đập", lift: "Lốp", drop: "Bỏ nhỏ", net: "Lưới", drive: "Tạt", auto: "Chưa rõ",
};
const fmt = (v: number | null | undefined, unit = "") => (v == null || v === 0 ? "—" : `${v}${unit}`);
const rgb = (s: Slot) => `rgb(${COLORS[s].join(",")})`;

export default function DoublesResults({ id, data }: { id: string; data: DoublesResult }) {
  const vref = useRef<HTMLVideoElement>(null);
  const seek = (t: number) => { const v = vref.current; if (v) { v.currentTime = Math.max(0, t - 1); v.play(); } };
  const shots = data.shots.filter((s) => !s.deleted);
  const P = data.stats.players;

  return (
    <div className="stack">
      <video ref={vref} src={data.has_video ? api.videoUrl(id) : api.sourceUrl(id)} controls playsInline className="player" />
      <div className="row">
        {data.has_video && <a className="btn" href={api.videoUrl(id, true)}>Tải video về</a>}
        <span className="muted">{data.stats.total_shots} cú đánh · {data.stats.rallies.length} pha cầu</span>
      </div>

      {[["Phía gần camera", ["1", "2"]], ["Phía xa camera", ["3", "4"]]].map(([label, pair]) => (
        <div key={label as string} className="stack">
          <h3 style={{ margin: 0 }}>{label as string}</h3>
          <div className="grid2">
            {(pair as Slot[]).map((k) => {
              const s = P[k];
              const types = (Object.entries(s.shots_by_type) as [ShotType, number][]).filter(([, n]) => n > 0);
              return (
                <section key={k} className="card">
                  <h3 style={{ color: rgb(k) }}>{s.name}</h3>
                  <dl className="kv">
                    <dt>Số cú</dt><dd>{s.shots}</dd>
                    <dt>Quãng đường</dt><dd>{s.distance_m} m</dd>
                    <dt>Tốc độ chạy TB</dt><dd>{s.avg_move_speed_ms} m/s</dd>
                    <dt>Calo*</dt><dd>{s.calories_kcal} kcal</dd>
                    <dt>Tốc độ cầu TB*</dt><dd>{fmt(s.avg_shot_speed_kmh, " km/h")}</dd>
                    <dt>Tốc độ cầu cao nhất*</dt><dd>{fmt(s.max_shot_speed_kmh, " km/h")}</dd>
                  </dl>
                  {types.length > 0 && (
                    <p className="small muted" style={{ margin: "10px 0 0" }}>
                      {types.map(([t, n]) => `${TYPE_VI[t]} ${n}`).join(" · ")}
                    </p>
                  )}
                  <Heatmap grid={s.heatmap} color={COLORS[k]} />
                </section>
              );
            })}
          </div>
        </div>
      ))}
      <p className="muted small">* {data.stats.note}</p>

      <section className="card">
        <h3>Các cú đánh</h3>
        {shots.length === 0 ? <p className="muted">Không phát hiện được cú đánh nào. Kiểm tra lại góc quay và 4 góc sân.</p> : (
          <table className="tbl">
            <thead><tr><th>Pha</th><th>Thời điểm</th><th>Người đánh</th><th>Loại cú</th><th>Tốc độ ước lượng</th></tr></thead>
            <tbody>
              {shots.map((h) => {
                const k = String(h.player) as Slot;
                return (
                  <tr key={h.id} onClick={() => seek(h.t)} className="click">
                    <td>{h.rally}</td><td>{h.t.toFixed(1)}s</td>
                    <td style={{ color: rgb(k) }}>{P[k]?.name ?? `P${k}`}</td>
                    <td>{TYPE_VI[h.type] ?? h.type}</td>
                    <td>{fmt(h.speed_kmh, " km/h")}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
      </section>
    </div>
  );
}
