import { describe, expect, test } from "bun:test"
import { BackgroundJobs, type JobUpdate } from "../src/core/jobs.ts"

const shell = (id: string, status: string, started = 100, sessionID = "s1"): JobUpdate => ({ id, kind: "shell", sessionID, status, time: { started }, shellID: `sh_${id}` })
const subagent = (id: string, status: string, started = 100): JobUpdate => ({ id, kind: "subagent", sessionID: "s1", status, time: { started }, childSessionID: `child_${id}` })

describe("background jobs", () => {
  test("unknown until the job stream is live", () => {
    const jobs = new BackgroundJobs()
    jobs.update(shell("a", "running"))
    expect(jobs.count("s1")).toBeUndefined()
    jobs.live = true
    expect(jobs.count("s1")).toBe(1)
  })

  test("counts the session's running jobs started since the turn began", () => {
    const jobs = new BackgroundJobs()
    jobs.live = true
    jobs.update(shell("old", "running", 50))
    jobs.update(shell("new", "running", 150))
    jobs.update(subagent("sub", "running", 160))
    jobs.update(shell("other", "running", 150, "s2"))
    expect(jobs.count("s1", 100)).toBe(2)
    expect(jobs.count("s1")).toBe(3)
    jobs.update(shell("new", "completed", 150))
    jobs.update(subagent("sub", "cancelled", 160))
    expect(jobs.count("s1", 100)).toBe(0)
    expect(jobs.count("s2", 100)).toBe(1)
  })

  test("the idle hook's list of running work corrects a missed update", () => {
    const jobs = new BackgroundJobs()
    jobs.live = true
    jobs.update(shell("a", "running"))
    jobs.update(shell("b", "running"))
    jobs.update(subagent("c", "running"))
    jobs.update({ id: "d", kind: "codemode", sessionID: "s1", status: "running", time: { started: 100 } })
    jobs.reconcile("s1", [
      { kind: "shell", sessionID: "s1", shellID: "sh_b" },
      { kind: "codemode", sessionID: "s1", jobID: "d" },
      // Work a descendant owns is listed for information; it is not this session's.
      { kind: "shell", sessionID: "child_c", shellID: "sh_x" },
    ])
    expect(jobs.count("s1")).toBe(2)
  })

  test("a dropped stream forgets what it saw", () => {
    const jobs = new BackgroundJobs()
    jobs.live = true
    jobs.update(shell("a", "running"))
    jobs.disconnect()
    expect(jobs.count("s1")).toBeUndefined()
    jobs.live = true
    expect(jobs.count("s1")).toBe(0)
  })
})
