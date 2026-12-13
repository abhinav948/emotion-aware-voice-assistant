import "./globals.css";
import type { ReactNode } from "react";

export const metadata = { title: "Emotion-Aware Avatar", description: "A voice avatar that adapts to how you feel." };

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
