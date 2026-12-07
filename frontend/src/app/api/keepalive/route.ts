import { handleSchedule } from "@vercel/schedules";
import { healthCheckHealthGet } from "@/api/queries/health/health";

/**
 * Daily keepalive, run by Vercel Schedules (declared in vercel.json).
 *
 * The backend's /health reads from the free-tier Supabase database, which
 * pauses after about a week without activity. GitHub Actions pings it too
 * (.github/workflows/keepalive.yml), but GitHub disables scheduled workflows
 * in a repository without recent activity, and that is how the database
 * paused once already. This second pinger does not depend on the repository.
 *
 * The schedule/v1beta trigger keeps this function private, and handleSchedule
 * answers 400 to anything that is not a schedule run. A failed ping throws,
 * which shows as a failed run in the project's Schedules history.
 */
const HEALTH_TIMEOUT_MS = 30_000;

export const POST = handleSchedule(async () => {
  await healthCheckHealthGet({
    cache: "no-store",
    signal: AbortSignal.timeout(HEALTH_TIMEOUT_MS),
  });
});
