import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = { title: "Phân tích cầu lông", description: "Phân tích video cầu lông: cú đánh, tốc độ, di chuyển" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="vi">
      <body>
        <header className="top"><Link href="/" className="brand">🏸 Phân tích cầu lông</Link></header>
        <main className="wrap">{children}</main>
      </body>
    </html>
  );
}
