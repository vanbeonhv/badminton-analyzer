"use client";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import Calibrator from "@/components/Calibrator";
import DoublesResults from "@/components/DoublesResults";
import Results from "@/components/Results";
import { api, DoublesResult, Job, Result } from "@/lib/api";
import type { Pt } from "@/lib/homography";

export default function JobPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [job, setJob] = useState<Job | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [dres, setDres] = useState<DoublesResult | null>(null);
  const [mode, setMode] = useState<"single" | "doubles">("doubles");
  const [names4, setNames4] = useState(["Người chơi 1", "Người chơi 2", "Người chơi 3", "Người chơi 4"]);
  const [weight, setWeight] = useState("65");
  const [corners, setCorners] = useState<Pt[] | null>(null);
  const [p1, setP1] = useState("Người chơi 1");
  const [p2, setP2] = useState("Người chơi 2");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const onCorners = useCallback((c: Pt[] | null) => setCorners(c), []);

  // "busy" gom các trạng thái đang chạy lại thành một giá trị, để vòng hỏi trạng thái
  // chỉ khởi động lại khi job chuyển sang/ra khỏi nhóm này
  const settled = job && ["uploading", "preparing", "queued", "running"].includes(job.status) ? "busy" : (job?.status ?? "none");

  useEffect(() => {
    let stop = false;
    const tick = async () => {
      try {
        const j = await api.get(id);
        if (stop) return;
        setJob(j);
        if (j.status === "done" && !result && !dres) {
          if (j.mode === "doubles") setDres(await api.analysis(id));
          else setResult(await api.result(id));
        }
        if (["uploading", "preparing", "queued", "running"].includes(j.status)) setTimeout(tick, 1000);
      } catch (e) { if (!stop) setErr((e as Error).message); }
    };
    tick();
    return () => { stop = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, settled]);

  const start = async () => {
    if (!corners) return;
    setBusy(true); setErr(null);
    try {
      const body = mode === "doubles"
        ? { mode, corners, slot_names: names4.map((n, i) => n.trim() || `Người chơi ${i + 1}`),
            weight_kg: Number(weight) > 20 && Number(weight) < 300 ? Number(weight) : 65 }
        : { mode, corners, name_p1: p1.trim() || "P1", name_p2: p2.trim() || "P2" };
      setResult(null); setDres(null);
      setJob(await api.start(id, body));
    }
    catch (e) { setErr((e as Error).message); }
    finally { setBusy(false); }
  };
  const remove = async () => { if (confirm("Xoá video này?")) { await api.remove(id); router.push("/"); } };

  if (err && !job) return <p className="err">{err}</p>;
  if (!job) return <p className="muted">Đang tải…</p>;

  return (
    <div className="stack">
      <div className="row"><h2>{job.filename}</h2><span className="spacer" /><button className="btn ghost" onClick={remove} disabled={job.status === "running"}>Xoá</button></div>
      {err && <p className="err">{err}</p>}

      {(job.status === "uploading" || job.status === "preparing") && <Busy label={job.stage} />}

      {job.status === "ready" && (
        <section className="card stack">
          <h3>Bước 1 · Chọn 4 góc sân</h3>
          <Calibrator imageUrl={api.frameUrl(id)} onChange={onCorners} />
          <h3>Bước 2 · Người chơi</h3>
          <div className="row">
            <div className="seg" role="radiogroup" aria-label="Chế độ">
              {(["doubles", "single"] as const).map((m) => (
                <button key={m} role="radio" aria-checked={mode === m} className={`btn${mode === m ? " on" : ""}`} onClick={() => setMode(m)}>
                  {m === "doubles" ? "Đánh đôi" : "Đánh đơn"}
                </button>
              ))}
            </div>
          </div>
          {mode === "doubles" ? (<>
            {[["Phía gần camera", [0, 1]], ["Phía xa camera", [2, 3]]].map(([label, idx]) => (
              <div key={label as string} className="grid2">
                {(idx as number[]).map((i) => (
                  <label key={i}>{label as string} · {i % 2 === 0 ? "bên trái" : "bên phải"}
                    <input value={names4[i]} maxLength={30} onChange={(e) => setNames4(names4.map((n, j) => (j === i ? e.target.value : n)))} />
                  </label>
                ))}
              </div>
            ))}
            <p className="muted small" style={{ margin: 0 }}>Trái/phải theo vị trí trên khung hình ở đầu video. Hệ thống tự bám theo từng người khi họ đổi chỗ.</p>
            <label style={{ maxWidth: 340 }}>Cân nặng trung bình (kg, để ước lượng calo)
              <input type="number" min={21} max={299} value={weight} onChange={(e) => setWeight(e.target.value)} />
            </label>
          </>) : (
            <div className="grid2">
              <label>Phía gần camera<input value={p1} maxLength={30} onChange={(e) => setP1(e.target.value)} /></label>
              <label>Phía xa camera<input value={p2} maxLength={30} onChange={(e) => setP2(e.target.value)} /></label>
            </div>
          )}
          <div className="row"><button className="btn primary" disabled={!corners || busy} onClick={start}>{busy ? "Đang gửi…" : "Bắt đầu phân tích"}</button>
            {!corners && <span className="muted">Cần bấm đủ 4 góc sân</span>}</div>
        </section>
      )}

      {(job.status === "queued" || job.status === "running") && (<>
        <Busy label={job.stage} value={job.status === "running" ? job.progress : undefined} />
        {job.logs && job.logs.length > 0 && <pre className="log">{job.logs.slice(-8).join("\n")}</pre>}
      </>)}

      {job.status === "error" && (
        <section className="card stack">
          <p className="err">Lỗi: {job.error}</p>
          {job.video && <button className="btn" onClick={() => setJob({ ...job, status: "ready" })}>Chọn lại góc sân và chạy lại</button>}
        </section>
      )}

      {job.status === "done" && (job.mode === "doubles"
        ? (dres ? <DoublesResults id={id} data={dres} /> : <p className="muted">Đang tải kết quả…</p>)
        : (result ? <Results id={id} data={result} /> : <p className="muted">Đang tải kết quả…</p>))}
    </div>
  );
}

function Busy({ label, value }: { label: string; value?: number }) {
  return (
    <section className="card stack">
      <strong>{label}{value !== undefined ? ` · ${Math.round(value * 100)}%` : "…"}</strong>
      {value !== undefined ? <progress value={value} max={1} /> : <progress />}
    </section>
  );
}
