/**
 * Background work OpenCode is running for each session, from its job list.
 *
 * OpenCode lists background work as jobs (`experimental.job.updated`): a shell started with
 * `background: true` or moved to the background when its timeout ran out, a subagent (subagents
 * always run in the background), a Code Mode script, an image or video generation. A job belongs to
 * the session whose conversation its completion notice continues: the parent session, for a
 * subagent. The `experimental.idle` hook lists what is still running when a session goes idle, which
 * corrects a missed update.
 */

/** The fields of OpenCode's `JobInfo` this tracker reads. */
export interface JobUpdate {
  readonly id: string
  readonly kind: string
  readonly sessionID: string
  readonly status: string
  readonly time?: { readonly started?: number }
  readonly shellID?: string
  readonly childSessionID?: string
  readonly path?: string
}

/** An entry of `experimental.idle`'s `background` list. */
export type IdleBackground =
  | { readonly kind: "codemode"; readonly sessionID: string; readonly jobID: string }
  | { readonly kind: "shell"; readonly sessionID: string; readonly shellID: string }
  | { readonly kind: "subagent"; readonly sessionID: string; readonly childSessionID: string }
  | { readonly kind: "image" | "video"; readonly sessionID: string; readonly path: string }

interface RunningJob {
  sessionID: string
  started: number
  /** What the idle hook names this job by. */
  handle: string
}

const handleOf = (kind: string, ref: string | undefined, id: string) => `${kind}:${ref ?? id}`

export class BackgroundJobs {
  private readonly running = new Map<string, RunningJob>()
  /** True while the job event stream is connected; until then the job list is unknown. */
  live = false

  constructor(private readonly now: () => number = Date.now) {}

  update(job: JobUpdate): void {
    if (job.status !== "running") {
      this.running.delete(job.id)
      return
    }
    const ref = job.kind === "shell" ? job.shellID : job.kind === "subagent" ? job.childSessionID : job.kind === "image" || job.kind === "video" ? job.path : undefined
    this.running.set(job.id, { sessionID: job.sessionID, started: job.time?.started ?? this.now(), handle: handleOf(job.kind, ref, job.id) })
  }

  /** Drops the session's jobs that the idle hook no longer lists as running. */
  reconcile(sessionID: string, background: readonly IdleBackground[]): void {
    const listed = new Set(
      background
        .filter((b) => b.sessionID === sessionID)
        .map((b) => handleOf(b.kind, b.kind === "codemode" ? undefined : b.kind === "shell" ? b.shellID : b.kind === "subagent" ? b.childSessionID : b.path, b.kind === "codemode" ? b.jobID : "")),
    )
    for (const [id, job] of this.running) if (job.sessionID === sessionID && !listed.has(job.handle)) this.running.delete(id)
  }

  /**
   * Jobs of the session that started at or after `since` and are still running; undefined while the
   * job list is not observed.
   */
  count(sessionID: string, since = 0): number | undefined {
    if (!this.live) return undefined
    let n = 0
    for (const job of this.running.values()) if (job.sessionID === sessionID && job.started >= since) n += 1
    return n
  }

  /** Forgets every job, when the event stream drops and updates may have been missed. */
  disconnect(): void {
    this.live = false
    this.running.clear()
  }
}
