import type { Metadata } from "next";
import type { ReactNode } from "react";
// Shipped with the package rather than fetched from Google at build time: the
// image is built on hosts whose egress is intercepted, and a build must not
// depend on reaching a font CDN.
import { GeistSans } from "geist/font/sans";
import localFont from "next/font/local";
import "./globals.css";

// The package's GeistMono preloads its 71 KB file on every page, yet mono
// text (ids, paths, code) is never what a page first shows. Same file and
// fallbacks, fetched when something first uses it.
const GeistMono = localFont({
  src: "../../node_modules/geist/dist/fonts/geist-mono/GeistMono-Variable.woff2",
  variable: "--font-geist-mono",
  adjustFontFallback: false,
  preload: false,
  fallback: [
    "ui-monospace",
    "SFMono-Regular",
    "Roboto Mono",
    "Menlo",
    "Monaco",
    "Liberation Mono",
    "DejaVu Sans Mono",
    "Courier New",
    "monospace",
  ],
  weight: "100 900",
});

export const metadata: Metadata = {
  title: {
    default: "FlakeGraph",
    template: "%s · FlakeGraph",
  },
  description: "Operator control plane for local, Kubernetes, and Snowflake graph runs.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable} h-full antialiased`}>
      <body className="min-h-full bg-background text-foreground">{children}</body>
    </html>
  );
}
