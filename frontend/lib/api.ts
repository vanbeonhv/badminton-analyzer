export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Status = "uploading" | "preparing" | "ready" | "queued" | "running" | "done" | "error";

export interface VideoMeta { width: number; height: number; fps: number; n_frames: number; duration_s: number }

export interface Job {
  id: string;
  status: Status;
  progress: number;
  stage: string;
  filename?: string;
  created?: number;
  error?: string | null;
  logs?: string[];
  video?: VideoMeta;
  names?: { P1: string; P2: string };
  mode?: "single" | "doubles";
  slot_names?: string[];
}

export interface PlayerStats {
  name: string;
  shots: number;
  distance_m: number;
  avg_move_speed_ms: number;
  max_shot_speed_kmh: number | null;
  avg_shot_speed_kmh: number | null;
  heatmap: number[][]; // [x bin][y bin]
}

export interface HitRow {
  frame: number; time_s: number; player: "P1" | "P2"; rally: number; shot_no: number;
  speed_kmh: number | null; court_m: [number, number];
}

export interface Result {
  video: VideoMeta;
  names: { P1: string; P2: string };
  stats: {
    players: { P1: PlayerStats; P2: PlayerStats };
    rallies: { rally: number; start_s: number; end_s: number; shots: number }[];
    total_shots: number;
    speed_note: string;
  };
  hits: HitRow[];
}

export type ShotType = "serve" | "smash" | "lift" | "drop" | "net" | "drive" | "auto";
export type Slot = "1" | "2" | "3" | "4";

export interface DoublesPlayer {
  name: string;
  shots: number;
  shots_by_type: Record<ShotType, number>;
  distance_m: number;
  avg_move_speed_ms: number;
  calories_kcal: number;
  max_shot_speed_kmh: number;
  avg_shot_speed_kmh: number;
  heatmap: number[][]; // [x bin][y bin]
}

export interface DoublesShot {
  id: number; t: number; frame: number; player: number; type: ShotType;
  source: "model" | "manual"; deleted: boolean; speed_kmh: number | null; rally: number;
}

export interface DoublesResult {
  shots: DoublesShot[];
  rallies: { id: number; start_frame: number; end_frame: number; shot_ids: number[] }[];
  stats: {
    players: Record<Slot, DoublesPlayer>;
    rallies: { rally: number; start_s: number; end_s: number; shots: number }[];
    total_shots: number;
    note: string;
  };
  has_video?: boolean;
}

export type StartBody =
  | { mode?: "single"; corners: number[][]; name_p1: string; name_p2: string }
  | { mode: "doubles"; corners: number[][]; slot_names: string[]; weight_kg?: number };

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `Lỗi ${r.status}`;
    try { const b = await r.json(); if (b?.detail) msg = typeof b.detail === "string" ? b.detail : JSON.stringify(b.detail); } catch {}
    throw new Error(msg);
  }
  return r.json();
}

export const api = {
  health: () => fetch(`${API}/api/health`).then(j<{ ok: boolean; mock: boolean }>),
  list: () => fetch(`${API}/api/jobs`, { cache: "no-store" }).then(j<Job[]>),
  get: (id: string) => fetch(`${API}/api/jobs/${id}`, { cache: "no-store" }).then(j<Job>),
  result: (id: string) => fetch(`${API}/api/jobs/${id}/result`).then(j<Result>),
  analysis: (id: string) => fetch(`${API}/api/jobs/${id}/analysis`).then(j<DoublesResult>),
  start: (id: string, body: StartBody) =>
    fetch(`${API}/api/jobs/${id}/start`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(j<Job>),
  remove: (id: string) => fetch(`${API}/api/jobs/${id}`, { method: "DELETE" }).then(j<{ ok: boolean }>),
  frameUrl: (id: string) => `${API}/api/jobs/${id}/frame`,
  sourceUrl: (id: string) => `${API}/api/jobs/${id}/source`,
  videoUrl: (id: string, download = false) => `${API}/api/jobs/${id}/video${download ? "?download=true" : ""}`,
  upload: (file: File, onProgress: (f: number) => void) =>
    new Promise<{ id: string }>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API}/api/jobs`);
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
      xhr.onload = () => {
        try {
          const b = JSON.parse(xhr.responseText);
          xhr.status >= 200 && xhr.status < 300 ? resolve(b) : reject(new Error(b.detail ?? `Lỗi ${xhr.status}`));
        } catch { reject(new Error(`Lỗi ${xhr.status}`)); }
      };
      xhr.onerror = () => reject(new Error("Không kết nối được backend. Backend đã chạy chưa?"));
      const fd = new FormData();
      fd.append("file", file);
      xhr.send(fd);
    }),
};
