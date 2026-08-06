/// <reference path="./lib/fresh.d.ts" />
import { FloatingWidgetPanel, button, col, hintBar, textArea } from "./lib/widgets.ts";
const editor = getEditor();

/**
 * Herdr Selection Send — Phase 1
 *
 * Sends the primary non-empty selection of an ordinary, real, indexed file
 * buffer to a matching Herdr agent pane, via `herdr pane send-text`
 * (literal injection, no Enter / auto-submit). The agent is resolved host-side
 * from `herdr agent list` + `herdr worktree list --json`, using the same
 * strong-match (ExactRoot/WithinRoot) → workspace-fallback tiering. Multiple
 * matches use the native Fresh Finder and the chosen identity is remembered
 * only in the current editor window.
 *
 * Safety: argv arrays only (no shell), defensive pane-id validation, reject
 * virtual/terminal/unnamed/unindexed buffers and oversized selection/payload,
 * exclude this pane via `$HERDR_PANE_ID` so self-targeting cannot occur, and
 * reject duplicate agent identities (duplicate pane_id OR duplicate session
 * fingerprint, mirroring herdr-file-explore `has_duplicate_identity`).
 * `HERDR_BIN_PATH` overrides the binary, falling back to `herdr` on PATH.
 *
 * ponytail: matching uses LEXICAL path compare (no host canonicalize seam in
 * the plugin API). `editor.getCwd()` is already canonicalized by the host, so
 * the root side is canonical; only an agent's reported cwd could be a
 * non-canonical symlink that fails to match (e.g. macOS `/tmp` vs
 * `/private/tmp`). Add host canonicalize if symlink mismatch is observed.
 */

// ---------------------------------------------------------------------------
// Limits (mirror herdr-file-explore's defensive caps)
// ---------------------------------------------------------------------------

/** Pre-check on the selection's BYTE span: reject a pathologically large
 *  selection before reading its text. Byte offsets from the cursor are already
 *  UTF-8 byte counts, so this is byte-accurate. This is a coarse "don't read
 *  absurd" guard; the real, tight cap is MAX_PAYLOAD_BYTES below. */
const MAX_SELECTION_BYTES = 4 * 1024 * 1024; // "don't read more than a draft"
/** The real cap on the assembled payload, in UTF-8 BYTES (computed via
 *  `editor.utf8ByteLength`, NOT JS `.length` which counts UTF-16 code units).
 *  The payload is passed as a SINGLE argv element to `herdr pane send-text`, so
 *  it must fit in one argument: Linux `MAX_ARG_STRLEN` is 128 KiB (one page) and
 *  the total argv+env is bounded by `MAX_ARG_PAGES` (25 × 4 KiB = 100 KiB). A
 *  64 KiB cap stays well under the single-arg limit and leaves headroom for the
 *  argv + env of the spawn. (herdr-file-explore's per-snippet limit is the
 *  looser 256 KiB `MAX_SNIPPET_BYTES`; we tighten here for the argv constraint.) */
const MAX_PAYLOAD_BYTES = 64 * 1024;
const DEFAULT_TIMEOUT_MS = 10_000;
/** Pane-id length cap in BYTES. herdr-file-explore ValidatedPaneId::MAX_PANE_ID_BYTES.
 *  The validated charset is ASCII, so JS `.length` (UTF-16 code units) equals
 *  the UTF-8 byte count — the ASCII invariant is what makes the comparison a
 *  byte comparison. */
const MAX_PANE_ID_BYTES = 256;

function translated(key: string, args?: Record<string, string>): string {
  return editor.t(key, args) || key;
}

function translatedError(error: string): string {
  // Errors from the CLI helpers are already localized before they reach a
  // caller catch block. Do not wrap those messages in the generic send error.
  if (error.endsWith(" timed out") || error.includes(" timed out:")) return error;
  const exact: Record<string, string> = {
    "no active buffer": "status.no_active_buffer",
    "no buffer info for active buffer": "status.no_buffer_info",
    "virtual buffers are not supported": "status.virtual_buffer",
    "terminal buffers are not supported": "status.terminal_buffer",
    "unnamed buffers are not supported": "status.unnamed_buffer",
    "buffer is not indexed (line count unknown)": "status.unindexed_buffer",
    "no cursor in active buffer": "status.no_cursor",
    "no selection (select a non-empty range first)": "status.no_selection",
    "selection extends past buffer end": "status.selection_past_end",
  };
  const key = exact[error];
  if (key) return translated(key);
  const selection = /^selection is (\d+) bytes \(max (\d+)\)$/.exec(error);
  if (selection) return translated("status.selection_too_large", { bytes: selection[1], max: selection[2] });
  const payload = /^payload is (\d+) bytes \(max (\d+)(?: bytes)?\)$/.exec(error);
  if (payload) return translated("status.payload_too_large_bytes", { bytes: payload[1], max: payload[2] });
  return translated("status.send_failed", {
    agent: "Herdr",
    pane: "?",
    detail: `: ${error}`,
  });
}

// ---------------------------------------------------------------------------
// Path + pane-id helpers
// ---------------------------------------------------------------------------

/** Lexical path normalization: collapse a single trailing slash (not for
 *  `/` itself). */
function normalizePath(p: string): string {
  if (p.length > 1 && p.endsWith("/")) return p.slice(0, -1);
  return p;
}

function isAbsolutePath(p: string): boolean {
  return p.startsWith("/");
}

/** `child === dir` or `child` is inside `dir`. Both must be normalized. */
function startsWithDir(child: string, dir: string): boolean {
  if (child === dir) return true;
  if (dir === "/") return child.startsWith("/");
  return child.startsWith(dir + "/");
}

/** herdr-file-explore ValidatedPaneId::parse — flag-safe, bounded charset.
 *  Charset is ASCII, so `.length` == UTF-8 byte count (see MAX_PANE_ID_BYTES). */
function validPaneId(v: unknown): string | null {
  if (typeof v !== "string") return null;
  if (v.length === 0 || v.length > MAX_PANE_ID_BYTES || v.startsWith("-")) {
    return null;
  }
  for (let i = 0; i < v.length; i++) {
    const c = v.charCodeAt(i);
    const ok =
      (c >= 0x30 && c <= 0x39) || // 0-9
      (c >= 0x41 && c <= 0x5a) || // A-Z
      (c >= 0x61 && c <= 0x7a) || // a-z
      c === 0x5f || // _
      c === 0x2d || // -
      c === 0x3a || // :
      c === 0x2e; // .
    if (!ok) return null;
  }
  return v;
}

function nonEmpty(value: unknown): string | null {
  return typeof value === "string" && value.length > 0 ? value : null;
}

// ---------------------------------------------------------------------------
// Agent session fingerprint — port of herdr-file-explore `AgentSessionFingerprint`
// ---------------------------------------------------------------------------

/** Stable identity for an agent's session, used for duplicate detection.
 *  Faithful port of herdr-file-explore `AgentSessionFingerprint`: the `agent`
 *  name is part of the fingerprint, so two different agents sharing a session
 *  value are NOT duplicates; only same-agent + same-session is. */
interface AgentSessionFingerprint {
  agent: string;
  kind: string | null;
  source: string | null;
  value: string | null;
}

/** Canonical key for set-based dedup. NUL can't appear in these JSON string
 *  values, so it's a safe delimiter. */
function sessionKey(f: AgentSessionFingerprint): string {
  return `${f.agent}\u0000${f.kind ?? ""}\u0000${f.source ?? ""}\u0000${
    f.value ?? ""
  }`;
}

function stringField(m: Record<string, unknown>, key: string): string | null {
  const v = m[key];
  return typeof v === "string" && v.length > 0 ? v : null;
}

/** Port of herdr-file-explore `fingerprint(agent, session)`. */
function fingerprint(
  agent: string,
  session: unknown,
): AgentSessionFingerprint | null {
  if (session === null || session === undefined) return null;
  if (typeof session === "string") {
    return session.length > 0
      ? { agent, kind: null, source: null, value: session }
      : null;
  }
  if (typeof session === "object" && !Array.isArray(session)) {
    const m = session as Record<string, unknown>;
    const kind = stringField(m, "kind");
    const source = stringField(m, "source");
    const value = stringField(m, "value") ?? stringField(m, "id");
    if (kind !== null || source !== null || value !== null) {
      return { agent, kind, source, value };
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Matching — faithful tiering port of herdr-file-explore `review::context`
// ---------------------------------------------------------------------------

type MatchKind =
  | "ExactRoot"
  | "WithinRoot"
  | "WorkspaceWithoutUsableCwd"
  | "ConflictingCwd"
  | "IndeterminateCwd"
  | "Unmatched";

interface AgentCandidate {
  paneId: string;
  agent: string;
  agentKind: string | null;
  session: AgentSessionFingerprint | null;
  workspaceId: string | null;
  cwd: string | null;
  foregroundCwd: string | null;
  matchKind: MatchKind;
}

interface RawAgent {
  agent?: string;
  agent_kind?: string;
  kind?: string;
  agent_session?: unknown;
  cwd?: string;
  foreground_cwd?: string;
  pane_id?: string;
  workspace_id?: string;
}

interface RawWorktree {
  path?: string;
  open_workspace_id?: string;
}

/** Defensive parse of a herdr `{"id":..,"result":{<key>:[..]}}` envelope. */
function parseResultArray<T>(json: string, key: string): T[] {
  try {
    const o = JSON.parse(json) as { result?: Record<string, unknown> } | null;
    const arr = o?.result?.[key];
    if (Array.isArray(arr)) return arr as T[];
  } catch {
    // malformed → empty (defensive, AC-15)
  }
  return [];
}

/** herdr-file-explore `classify_match` (workspace_fallback = false). */
function classifyMatch(
  root: string,
  cwd: string | null,
  foregroundCwd: string | null,
): MatchKind {
  const supplied = [cwd, foregroundCwd].filter(
    (x): x is string => x !== null,
  );
  if (supplied.length === 0) return "Unmatched";
  const r = normalizePath(root);
  let exact = false;
  for (const raw of supplied) {
    if (!isAbsolutePath(raw)) return "IndeterminateCwd";
    const p = normalizePath(raw);
    if (!startsWithDir(p, r)) return "ConflictingCwd";
    if (p === r) exact = true;
  }
  return exact ? "ExactRoot" : "WithinRoot";
}

/** herdr-file-explore `apply_workspace_match`: a cwd-less agent whose
 *  workspace_id is the one bound to our root counts as a weak match. */
function applyWorkspaceMatch(
  c: AgentCandidate,
  contextWorkspace: string | null,
): void {
  if (
    c.cwd === null &&
    c.foregroundCwd === null &&
    c.workspaceId !== null &&
    contextWorkspace !== null &&
    c.workspaceId === contextWorkspace
  ) {
    c.matchKind = "WorkspaceWithoutUsableCwd";
  }
}

/** herdr-file-explore `workspace_for_root`: the open_workspace_id of the
 *  unique worktree entry whose path equals our root. */
function workspaceForRoot(
  worktrees: RawWorktree[],
  root: string,
): string | null {
  const r = normalizePath(root);
  let found: string | null = null;
  let count = 0;
  for (const w of worktrees) {
    const path = nonEmpty(w.path);
    const ws = nonEmpty(w.open_workspace_id);
    if (path === null || ws === null) continue;
    if (normalizePath(path) === r) {
      found = ws;
      count++;
    }
  }
  return count === 1 ? found : null;
}

/** Port of herdr-file-explore `has_duplicate_identity`: a duplicate pane_id
 *  OR a duplicate session fingerprint (same agent + same session) makes the
 *  agent set ambiguous. */
function hasDuplicateIdentity(agents: AgentCandidate[]): boolean {
  const panes = new Set<string>();
  const sessions = new Set<string>();
  for (const a of agents) {
    if (panes.has(a.paneId)) return true;
    panes.add(a.paneId);
    if (a.session !== null) {
      const k = sessionKey(a.session);
      if (sessions.has(k)) return true;
      sessions.add(k);
    }
  }
  return false;
}

/** Target decision. Duplicate identities are never made selectable. */
type Decision =
  | { kind: "Unique"; candidate: AgentCandidate }
  | { kind: "NoAgents" }
  | { kind: "NoMatch"; root: string }
  | { kind: "Multiple"; candidates: AgentCandidate[] }
  | { kind: "Duplicate"; count: number };

function decideTarget(
  root: string,
  agents: AgentCandidate[],
): Decision {
  if (agents.length === 0) return { kind: "NoAgents" };
  if (hasDuplicateIdentity(agents)) {
    return { kind: "Duplicate", count: agents.length };
  }

  const strong = agents.filter(
    (a) => a.matchKind === "ExactRoot" || a.matchKind === "WithinRoot",
  );
  if (strong.length === 1) return { kind: "Unique", candidate: strong[0] };
  if (strong.length > 1) return { kind: "Multiple", candidates: strong };

  const workspace = agents.filter(
    (a) => a.matchKind === "WorkspaceWithoutUsableCwd",
  );
  if (workspace.length === 1) return { kind: "Unique", candidate: workspace[0] };
  if (workspace.length > 1) return { kind: "Multiple", candidates: workspace };

  return { kind: "NoMatch", root };
}

// ---------------------------------------------------------------------------
// Line math — async binary search over `editor.getLineStartPosition`
// ---------------------------------------------------------------------------

/** 0-based line index of byte offset `pos` in the ACTIVE buffer, found by an
 *  async binary search over `editor.getLineStartPosition` (line starts are
 *  monotonically non-decreasing byte offsets). Returns the largest line `i`
 *  with `start(i) <= pos`.
 *
 *  This reads line-start METADATA only — never buffer text — so a tiny
 *  selection near the end of a huge indexed file does not copy the whole
 *  prefix `[0, end)` into the JS heap (the prior `computeLineByteStarts`
 *  approach did). It is O(log lineCount) host round-trips (~20 for a
 *  million-line file), trivial for an interactive command.
 *
 *  `getLineStartPosition` operates on the active buffer; `captureSelection`
 *  only calls this when the selection is in the active buffer (it reads the
 *  cursor from the active buffer), so the buffer is the right one. A `null`
 *  return (line out of range, e.g. a stale `line_count`) narrows the search
 *  downward. */
async function lineOf(pos: number, lineCount: number): Promise<number> {
  let lo = 0;
  let hi = lineCount - 1;
  let ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const s = await editor.getLineStartPosition(mid);
    if (s === null) {
      hi = mid - 1; // line out of range (stale count) → search lower
      continue;
    }
    if (s <= pos) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

// ---------------------------------------------------------------------------
// Herdr CLI
// ---------------------------------------------------------------------------

/** Resolve the herdr binary: `$HERDR_BIN_PATH` if set & non-empty, else `herdr`. */
function herdrBin(): string {
  const v = editor.getEnv("HERDR_BIN_PATH");
  return v && v.length > 0 ? v : "herdr";
}

type TimedResult = SpawnResult | { timedOut: true };

function timeoutMs(): number {
  const raw = editor.getEnv("HERDR_TIMEOUT_MS");
  const value = raw ? Number(raw) : NaN;
  return Number.isFinite(value) && value >= 1
    ? Math.min(value, 120_000)
    : DEFAULT_TIMEOUT_MS;
}

/** Every Herdr process has a deadline and is killed before the timeout path returns. */
async function spawnTimed(args: string[], root: string): Promise<TimedResult> {
  const handle = editor.spawnHostProcess(herdrBin(), args, root);
  let settled = false;
  const processResult = (async () => await handle.result)().then(result => {
    settled = true;
    return result;
  });
  const timeout = editor.delay(timeoutMs()).then(async () => {
    if (settled) return { timedOut: false } as const;
    try {
      await handle.kill();
    } catch {
      // The host may have already completed the process between the race
      // check and kill; the timeout result remains authoritative.
    }
    return { timedOut: true } as const;
  });
  const result = await Promise.race([processResult, timeout]);
  if ("timedOut" in result) {
    if (result.timedOut) try { await processResult; } catch {}
    return result.timedOut ? result : await processResult;
  }
  return result;
}

/** This pane's id, if herdr set `$HERDR_PANE_ID` (the editor runs inside a
 *  herdr pane). An agent whose pane_id matches is this very pane and is
 *  excluded so self-targeting cannot occur. `null` when unset/invalid. */
function selfPaneId(): string | null {
  return validPaneId(editor.getEnv("HERDR_PANE_ID"));
}

function firstLine(s: string): string {
  const i = s.indexOf("\n");
  return i === -1 ? s : s.slice(0, i);
}

/** Run a read-only herdr subcommand in `cwd`; throws on non-zero exit. */
async function herdrJson(root: string, args: string[]): Promise<string> {
  const res = await spawnTimed(args, root);
  if ("timedOut" in res) throw new Error(translated("status.cli_timeout", { command: args.join(" ") }));
  if (res.exit_code !== 0) {
    throw new Error(translated("status.cli_failed", {
      command: args.join(" "), exit: String(res.exit_code),
      detail: res.stderr ? `: ${firstLine(res.stderr)}` : "",
    }));
  }
  return res.stdout;
}

function parseResultObject(json: string, key: string): Record<string, unknown> | null {
  try {
    const o = JSON.parse(json) as { result?: Record<string, unknown> } | null;
    const value = o?.result?.[key];
    return value && typeof value === "object" && !Array.isArray(value)
      ? value as Record<string, unknown> : null;
  } catch { return null; }
}

function rawAgentFromGet(json: string): RawAgent | null {
  const direct = parseResultObject(json, "agent");
  if (direct) return direct as RawAgent;
  try {
    const o = JSON.parse(json) as { result?: { agents?: unknown[] } } | null;
    const first = o?.result?.agents?.[0];
    return first && typeof first === "object" ? first as RawAgent : null;
  } catch { return null; }
}

function candidateFromRaw(raw: RawAgent, root: string): AgentCandidate | null {
  const paneId = validPaneId(raw.pane_id);
  const agent = nonEmpty(raw.agent);
  if (!paneId || !agent) return null;
  const cwd = nonEmpty(raw.cwd);
  const foregroundCwd = nonEmpty(raw.foreground_cwd);
  return {
    paneId,
    agent,
    agentKind: nonEmpty(raw.agent_kind) ?? nonEmpty(raw.kind),
    session: fingerprint(agent, raw.agent_session),
    workspaceId: nonEmpty(raw.workspace_id),
    cwd,
    foregroundCwd,
    matchKind: classifyMatch(root, cwd, foregroundCwd),
  };
}

function sameIdentity(expected: AgentCandidate, actual: AgentCandidate): boolean {
  const expectedSession = expected.session ? sessionKey(expected.session) : "";
  const actualSession = actual.session ? sessionKey(actual.session) : "";
  return expected.paneId === actual.paneId &&
    expected.agent === actual.agent &&
    expected.agentKind === actual.agentKind &&
    expectedSession === actualSession &&
    expected.cwd === actual.cwd &&
    expected.foregroundCwd === actual.foregroundCwd &&
    expected.workspaceId === actual.workspaceId;
}

async function revalidateTarget(root: string, target: AgentCandidate): Promise<void> {
  const result = await spawnTimed(["agent", "get", target.paneId], root);
  if ("timedOut" in result) throw new Error(translated("status.identity_timeout"));
  if (result.exit_code !== 0) throw new Error(translated("status.agent_disappeared"));
  const raw = rawAgentFromGet(result.stdout);
  const actual = raw ? candidateFromRaw(raw, root) : null;
  if (!actual || !sameIdentity(target, actual)) {
    throw new Error(translated("status.identity_changed"));
  }
}

interface RememberedTarget { root: string; target: AgentCandidate; }

function rememberedTarget(root: string, candidates: AgentCandidate[]): AgentCandidate | null {
  const saved = editor.getWindowState("herdr_context_target") as RememberedTarget | null;
  if (!saved || saved.root !== root || !saved.target) return null;
  return candidates.find(candidate => sameIdentity(saved.target, candidate)) ?? null;
}

function rememberTarget(root: string, target: AgentCandidate): void {
  editor.setWindowState("herdr_context_target", { root, target });
}

/** Build candidates from the two JSON blobs + our root, excluding the self
 *  pane (if `$HERDR_PANE_ID` is set). */
function buildCandidates(
  root: string,
  agentJson: string,
  worktreeJson: string,
  selfPane: string | null,
): AgentCandidate[] {
  const rawAgents = parseResultArray<RawAgent>(agentJson, "agents");
  const worktrees = parseResultArray<RawWorktree>(worktreeJson, "worktrees");
  const contextWs = workspaceForRoot(worktrees, root);

  const candidates: AgentCandidate[] = [];
  for (const raw of rawAgents) {
    const agent = nonEmpty(raw.agent);
    const paneId = validPaneId(raw.pane_id);
    if (agent === null || paneId === null) continue; // not a real agent / bad id
    if (selfPane !== null && paneId === selfPane) continue; // self-target guard
    const c: AgentCandidate = {
      paneId,
      agent,
      agentKind: nonEmpty(raw.agent_kind) ?? nonEmpty(raw.kind),
      session: fingerprint(agent, raw.agent_session),
      workspaceId: nonEmpty(raw.workspace_id),
      cwd: nonEmpty(raw.cwd),
      foregroundCwd: nonEmpty(raw.foreground_cwd),
      matchKind: classifyMatch(
        root,
        nonEmpty(raw.cwd),
        nonEmpty(raw.foreground_cwd),
      ),
    };
    applyWorkspaceMatch(c, contextWs);
    candidates.push(c);
  }
  return candidates;
}

// ---------------------------------------------------------------------------
// Selection capture + payload
// ---------------------------------------------------------------------------

interface Selection {
  path: string;
  startLine: number; // 1-based
  endLine: number; // 1-based
  text: string;
}

/** Validate the active buffer and capture its primary selection. Returns
 *  the `Selection`, or an error string on any rejection. Returning the
 *  error (rather than throwing) keeps the async function's promise from
 *  rejecting on a synchronous validation failure — the host invokes command
 *  handlers without awaiting their result, and a pre-`await` throw in an
 *  async function surfaces as an unhandled rejection that terminates the
 *  plugin thread. */
async function captureSelection(): Promise<Selection | string> {
  const bufferId = editor.getActiveBufferId();
  if (bufferId === 0) return "no active buffer";

  const info = editor.getBufferInfo(bufferId);
  if (info === null) return "no buffer info for active buffer";

  // Ordinary, real, indexed file buffer only.
  if (info.is_virtual) return "virtual buffers are not supported";
  if (info.is_terminal) return "terminal buffers are not supported";
  if (info.path.length === 0) return "unnamed buffers are not supported";
  if (info.line_count === null) {
    return "buffer is not indexed (line count unknown)";
  }

  const cursor = editor.getPrimaryCursor();
  if (cursor === null) return "no cursor in active buffer";
  const sel = cursor.selection;
  if (sel === null || sel.start === sel.end) {
    return "no selection (select a non-empty range first)";
  }

  // Normalize direction (selection may be backward).
  const start = Math.min(sel.start, sel.end);
  const end = Math.max(sel.start, sel.end);

  const length = editor.getBufferLength(bufferId);
  if (end > length) return "selection extends past buffer end";
  const spanBytes = end - start;
  if (spanBytes > MAX_SELECTION_BYTES) {
    return `selection is ${spanBytes} bytes (max ${MAX_SELECTION_BYTES})`;
  }

  // Line numbers via async binary search over line-start positions — read
  // line-start METADATA only, NOT the buffer prefix `[0, end)`. The last
  // selected byte is `end - 1`; a selection ending exactly at the next line's
  // start (i.e. it includes the previous line's trailing newline) still
  // reports the line containing `end - 1` (the newline), matching editor
  // conventions (a whole-line selection reports the line, not the next one).
  // The two searches and the single text read are independent — run them
  // concurrently. `lineCount` is narrowed to `number` by the null check above.
  const lineCount: number = info.line_count;
  const [startLine0, endLine0, text] = await Promise.all([
    lineOf(start, lineCount),
    lineOf(end - 1, lineCount),
    editor.getBufferText(bufferId, start, end),
  ]);
  return { path: info.path, startLine: startLine0 + 1, endLine: endLine0 + 1, text };
}

type PayloadResult = { ok: true; payload: string } | { ok: false; error: string };

/** Build the send payload, or return an error. Never throws, so the caller
 *  needs no pre-`await` try/catch (see `captureSelection`). The size check
 *  uses `editor.utf8ByteLength` (UTF-8 bytes), NOT JS `.length` (UTF-16 code
 *  units) — a payload of multi-byte chars has fewer code units than bytes. */
function buildPayload(sel: Selection, comment = ""): PayloadResult {
  // Lean payload: only the file locator + optional comment, NOT the
  // selection text. The agent already lives in the same workspace and can
  // open the file at the given lines itself, so shipping the code body
  // would just bloat the injected context. `captureSelection` still reads
  // the text (for draft identity + the absurd-selection guard), but the
  // payload stays tiny. No trailing newline — Phase 1 forbids auto-submit
  // (the agent must press Enter itself).
  const header = `File: ${sel.path} (lines ${sel.startLine}-${sel.endLine})`;
  const payload = comment.length > 0 ? `${header}\n\nComment: ${comment}` : header;
  const payloadBytes = editor.utf8ByteLength(payload);
  if (payloadBytes > MAX_PAYLOAD_BYTES) {
    return {
      ok: false,
      error: `payload is ${payloadBytes} bytes (max ${MAX_PAYLOAD_BYTES})`,
    };
  }
  return { ok: true, payload };
}

interface SendResult {
  ok: boolean;
  error?: string;
  target?: AgentCandidate;
}

async function discoverTarget(root: string): Promise<AgentCandidate | SendResult> {
  let agentJson: string;
  let worktreeJson: string;
  try {
    [agentJson, worktreeJson] = await Promise.all([
      herdrJson(root, ["agent", "list"]),
      herdrJson(root, ["worktree", "list", "--json"]),
    ]);
  } catch (e) {
    return { ok: false, error: translatedError(errMsg(e)) };
  }

  const candidates = buildCandidates(root, agentJson, worktreeJson, selfPaneId());
  const decision = decideTarget(root, candidates);
  if (decision.kind === "NoAgents") return { ok: false, error: translated("status.no_agents") };
  if (decision.kind === "NoMatch") return { ok: false, error: translated("status.no_match", { root: decision.root }) };
  if (decision.kind === "Duplicate") return { ok: false, error: translated("status.duplicate_identity", { count: String(decision.count) }) };

  const remembered = rememberedTarget(root, candidates);
  if (remembered) return remembered;
  if (decision.kind === "Unique") return decision.candidate;

  return await new Promise<AgentCandidate | SendResult>((resolve) => {
    let finished = false;
    const finish = (value: AgentCandidate | SendResult): void => {
      if (finished) return;
      finished = true;
      editor.off("prompt_confirmed", "herdr_context_picker_confirm");
      editor.off("prompt_cancelled", "herdr_context_picker_cancel");
      resolve(value);
    };
    registerHandler("herdr_context_picker_confirm", (args: {
      prompt_type: string; selected_index: number | null;
    }) => {
      if (args.prompt_type !== "herdr-agent-picker") return true;
      if (args.selected_index === null || !candidates[args.selected_index]) {
        finish({ ok: false, error: translated("status.cancelled") });
      } else {
        const candidate = candidates[args.selected_index];
        rememberTarget(root, candidate);
        finish(candidate);
      }
      return true;
    });
    registerHandler("herdr_context_picker_cancel", (args: { prompt_type: string }) => {
      if (args.prompt_type === "herdr-agent-picker") finish({ ok: false, error: translated("status.cancelled") });
      return true;
    });
    editor.on("prompt_confirmed", "herdr_context_picker_confirm");
    editor.on("prompt_cancelled", "herdr_context_picker_cancel");
    editor.startPrompt(
      translated("picker.agent"),
      "herdr-agent-picker",
      true,
    );
    editor.setPromptSuggestions(candidates.map(candidate => ({
      text: `${candidate.agent} (${candidate.paneId})`,
      description: candidate.cwd ?? candidate.workspaceId ?? translated("picker.workspace_context"),
      value: candidate.paneId,
    })));
  });
}

async function sendPayload(root: string, payload: string): Promise<SendResult> {
  const target = await discoverTarget(root);
  if ("ok" in target) return target;
  try {
    await revalidateTarget(root, target);
    const result = await spawnTimed(["pane", "send-text", target.paneId, payload], root);
    if ("timedOut" in result) return { ok: false, error: translated("status.send_timeout") };
    if (result.exit_code !== 0) {
      return { ok: false, error: translated("status.send_failed", {
        agent: target.agent, pane: target.paneId, detail: firstLine(result.stderr),
      }) };
    }
    return { ok: true, target };
  } catch (e) {
    return { ok: false, error: translatedError(errMsg(e)) };
  }
}

// ---------------------------------------------------------------------------
// Command
// ---------------------------------------------------------------------------

/** Sync wrapper around the async send logic. The host invokes registered
 *  command handlers without awaiting their result (the non-answerable
 *  palette path attaches no `.catch`), so an `async` handler whose promise
 *  rejects — e.g. a pre-`await` throw — surfaces as an unhandled rejection
 *  that terminates the plugin thread. Returning `undefined` here keeps the
 *  host's call promise-free; the async worker catches its own errors and
 *  reports them via the status bar. */
function herdrSendSelectionHandler(): void {
  void herdrSendSelectionAsync().catch((e: unknown) => {
    editor.setStatus(translatedError(errMsg(e)));
  });
}

async function herdrSendSelectionAsync(): Promise<void> {
  let sel: Selection;
  const captured = await captureSelection();
  if (typeof captured === "string") {
    editor.setStatus(translated("status.with_prefix", { detail: translatedError(captured) }));
    return;
  }
  sel = captured;
  const built = buildPayload(sel);
  if (!built.ok) {
    editor.setStatus(translated("status.with_prefix", { detail: translatedError(built.error) }));
    return;
  }
  const payload = built.payload;

  const root = editor.getCwd();
  const sent = await sendPayload(root, payload);
  if (!sent.ok) {
    editor.setStatus(translated("status.with_prefix", {
      detail: sent.error ?? translated("status.send_failed", { agent: "agent", pane: "?", detail: "" }),
    }));
    return;
  }
  const target = sent.target;
  editor.setStatus(
    translated("status.sent_lines", {
      start: String(sel.startLine),
      end: String(sel.endLine),
      agent: target?.agent ?? "agent",
      pane: target?.paneId ?? "?",
    }),
  );
}

interface SelectionDraft {
  root: string;
  identity: string;
  text: string;
  updatedAt: number;
}

const MAX_DRAFTS = 16;

function readDrafts(): SelectionDraft[] {
  const saved = editor.getWindowState("herdr_context_drafts");
  if (!Array.isArray(saved)) return [];
  return saved.filter((draft): draft is SelectionDraft =>
    !!draft && typeof draft === "object" &&
    typeof draft.root === "string" && typeof draft.identity === "string" &&
    typeof draft.text === "string" && typeof draft.updatedAt === "number"
  );
}

function writeDraft(root: string, identity: string, text: string): void {
  const drafts = readDrafts().filter(
    draft => !(draft.root === root && draft.identity === identity),
  );
  drafts.push({ root, identity, text, updatedAt: Date.now() });
  drafts.sort((a, b) => a.updatedAt - b.updatedAt);
  editor.setWindowState("herdr_context_drafts", drafts.slice(-MAX_DRAFTS));
}

function removeDraft(root: string, identity: string): void {
  editor.setWindowState(
    "herdr_context_drafts",
    readDrafts().filter(
      draft => !(draft.root === root && draft.identity === identity),
    ),
  );
}

function selectionIdentity(sel: Selection): string {
  return `${sel.path}\0${sel.startLine}\0${sel.endLine}\0${sel.text}`;
}

async function herdrComposeSelectionAsync(): Promise<void> {
  const captured = await captureSelection();
  if (typeof captured === "string") {
    editor.setStatus(translated("status.with_prefix", { detail: translatedError(captured) }));
    return;
  }
  const root = editor.getCwd();
  const identity = selectionIdentity(captured);
  const saved = readDrafts().find(
    draft => draft.root === root && draft.identity === identity,
  );
  const initial = saved?.text ?? "";
  const panel = new FloatingWidgetPanel();
  let value = initial;
  let finished = false;
  const widgetHandler = "herdr_context_composer_widget_event";
  let handlerRegistered = false;
  const unregister = (): void => {
    if (!handlerRegistered) return;
    editor.off("widget_event", widgetHandler);
    handlerRegistered = false;
  };
  const finish = async (comment: string | null): Promise<void> => {
    if (finished) return;
    finished = true;
    unregister();
    panel.unmount();
    if (comment === null) return;
    writeDraft(root, identity, comment);
    const built = buildPayload(captured, comment);
    if (!built.ok) {
      editor.setStatus(translated("status.with_prefix", { detail: translatedError(built.error) }));
      return;
    }
    const result = await sendPayload(root, built.payload);
    if (result.ok) {
      removeDraft(root, identity);
      editor.setStatus(translated("status.sent"));
    } else {
      editor.setStatus(translated("status.with_prefix", {
        detail: result.error ?? translated("status.send_failed", { agent: "agent", pane: "?", detail: "" }),
      }));
    }
  };
  const render = () => col(
    textArea({ value, rows: 7, fullWidth: true, focused: true, key: "comment" }),
    button(translated("prompt.compose_submit"), { key: "send", intent: "primary" }),
    hintBar([{ keys: "Tab", label: translated("prompt.compose_submit") }, { keys: "Esc", label: translated("prompt.compose_cancel") }]),
  );
  registerHandler(widgetHandler, (event: {
    panel_id: number;
    widget_key: string;
    event_type: string;
    payload?: { value?: unknown };
  }) => {
    if (event.panel_id !== panel.id()) return;
    if (event.widget_key === "comment" && event.event_type === "change" && typeof event.payload?.value === "string") {
      value = event.payload.value;
      writeDraft(root, identity, value);
      return;
    }
    if ((event.widget_key === "send" && event.event_type === "activate") || event.event_type === "cancel") {
      void finish(event.event_type === "cancel" ? null : value);
    }
  });
  handlerRegistered = true;
  editor.on("widget_event", widgetHandler);
  try {
    panel.mount(render(), {
      widthPct: 76,
      heightPct: 48,
      title: translated("prompt.compose"),
      closable: true,
    });
  } catch (error) {
    unregister();
    panel.unmount();
    throw error;
  }
}
registerHandler("herdr_compose_selection", () => {
  void herdrComposeSelectionAsync().catch(e => editor.setStatus(translatedError(errMsg(e))));
});

function errMsg(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

registerHandler("herdr_send_selection", herdrSendSelectionHandler);

export interface HerdrBatchItem {
  file: string;
  startLine?: number;
  endLine?: number;
  version?: string;
  lineContent?: string;
  comment: string;
}

export interface HerdrBatch {
  root: string;
  range?: string;
  note?: string;
  items: HerdrBatchItem[];
}

export interface HerdrContextApi {
  sendBatch(batch: HerdrBatch): Promise<{ ok: boolean; error?: string }>;
}

declare global {
  interface FreshPluginRegistry {
    "herdr-context": HerdrContextApi;
  }
}

async function sendBatch(batch: HerdrBatch): Promise<{ ok: boolean; error?: string }> {
  if (!batch.root || !Array.isArray(batch.items)) {
    return { ok: false, error: translated("status.invalid_batch") };
  }
  const chunks: string[] = [];
  chunks.push(`Root: ${batch.root}\n`);
  if (batch.range) chunks.push(`Review: ${batch.range}\n`);
  if (batch.note) chunks.push(`Overall note: ${batch.note}\n`);
  for (const item of batch.items) {
    const range = item.startLine === undefined ? "" :
      ` (lines ${item.startLine}-${item.endLine ?? item.startLine})`;
    chunks.push(`\nFile: ${item.file}${range}`);
    if (item.version) chunks.push(` [${item.version}]`);
    chunks.push("\n");
    if (item.lineContent) chunks.push(`Line: ${item.lineContent}\n`);
    chunks.push(`Comment: ${item.comment}\n`);
  }
  const payload = chunks.join("");
  if (editor.utf8ByteLength(payload) > MAX_PAYLOAD_BYTES) {
    return { ok: false, error: translated("status.payload_too_large", {
      bytes: String(editor.utf8ByteLength(payload)),
      max: String(MAX_PAYLOAD_BYTES),
    }) };
  }
  return sendPayload(batch.root, payload);
}

editor.exportPluginApi("herdr-context", { sendBatch });

editor.registerCommand(
  translated("cmd.send_selection"),
  translated("cmd.send_selection_desc"),
  "herdr_send_selection",
);

editor.registerCommand(
  translated("cmd.compose_selection"),
  translated("cmd.compose_selection_desc"),
  "herdr_compose_selection",
);
