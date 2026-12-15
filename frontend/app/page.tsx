"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { api, Job } from "@/lib/api";

const STATUS: Record<string, string> = {
  uploading: "Đang tải lên", preparing: "Chuẩn hoá video", ready: "Chờ chọn góc sân", queued: "Xếp hàng",
  running: "Đang phân tích", done: "Hoàn tất", error: "Lỗi",
};

export default function Home() {
  const router = useRouter();
  const input = useRef<HTMLInputElement>(null);
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [mock, setMock] = useState(false);
  const [up, setUp] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [over, setOver] = useState(false);

  useEffect(() => {
    api.list().then(setJobs).catch((e) => { setJobs([]); setErr(e.message === "Failed to fetch" ? "Không kết nối được backend (http://localhost:8000). Hãy chạy backend trước." : e.message); });
    api.health().then((h) => setMock(h.mock)).catch(() => {});
  }, []);

  const send = async (file: File | undefined | null) => {
    if (!file) return;
    setErr(null); setUp(0);
    try { const { id } = await api.upload(file, setUp); router.push(`/jobs/${id}`); }
    catch (e) { setErr((e as Error).message); setUp(null); }
  };

  return (
    <div className="stack">
      {mock && <p className="banner">Backend đang ở chế độ MOCK (dữ liệu giả lập, không dùng model thật).</p>}
      <section
        className={`drop ${over ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); send(e.dataTransfer.files?.[0]); }}
        onClick={() => up === null && input.current?.click()}
      >
        <input ref={input} type="file" accept="video/*,.mkv" hidden onChange={(e) => send(e.target.files?.[0])} />
        {up === null ? (<>
          <strong>Kéo thả video vào đây hoặc bấm để chọn</strong>
          <span className="muted">Quay bằng chân máy, đặt sau biên cuối nhìn dọc sân, thấy rõ 4 góc sân và cả hai người chơi. Đánh đơn.</span>
        </>) : (<>
          <strong>Đang tải lên… {Math.round(up * 100)}%</strong>
          <progress value={up} max={1} />
        </>)}
      </section>
      {err && <p className="err">{err}</p>}

      <section className="card">
        <h3>Video gần đây</h3>
        {jobs === null ? <p className="muted">Đang tải…</p> : jobs.length === 0 ? <p className="muted">Chưa có video nào.</p> : (
          <ul className="list">
            {jobs.map((j) => (
              <li key={j.id}>
                <Link href={`/jobs/${j.id}`}>{j.filename ?? j.id.slice(0, 8)}</Link>
                <span className={`tag ${j.status}`}>{STATUS[j.status] ?? j.status}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
