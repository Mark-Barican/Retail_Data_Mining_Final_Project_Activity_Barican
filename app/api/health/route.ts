import { NextResponse } from "next/server";

export const dynamic = "force-static";

export function GET() {
  return NextResponse.json({
    ok: true,
    service: "retail-insights-dashboard",
    timestamp: new Date().toISOString(),
  });
}
