import type { Metadata } from "next";
import type { ReactNode } from "react";

import "./globals.css";

export const metadata: Metadata = {
  title: "DSRT AI — Noitra V5 Dynamic Chunking Preview",
  description:
    "Interactive browser-based Dynamic Chunking (H-Net) architecture preview powered by quantized INT8 ONNX weights via WebAssembly.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#0b0f17] text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}
