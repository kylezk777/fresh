//! Phase-1 `herdr_context` plugin tests — hermetic, never send to a real pane.
//!
//! A fake `herdr` shim (`tests/fixtures/fake-herdr/herdr`) is put on PATH via
//! `HERDR_BIN_PATH` (the plugin resolves the binary from that env var, falling
//! back to `herdr`). The shim reads a per-test `herdr_scenario.json` from its
//! cwd — which the plugin sets to `editor.getCwd()` (the harness project root)
//! — and records every argv to `herdr_calls.log`. So the assertions run
//! against the REAL plugin code paths (real `spawnHostProcess`, real argv
//! arrays, real JSON parsing) with only the herdr binary substituted.
//!
//! Coverage:
//!  - unique strong (ExactRoot) match → `pane send-text` with the literal
//!    payload, NO Enter/newline auto-submit beyond what's in the payload
//!  - workspace-fallback unique match (agent has no cwd; same workspace_id)
//!  - multiline selection reports the full line range (async line-start search)
//!  - selection ending at the next line's start reports the prior line
//!    (the line of the trailing newline, not the next line)
//!  - no selection → status, no spawn
//!  - unnamed buffer → status, no spawn
//!  - no agents → status
//!  - ambiguous (two agents in root) → status, no send
//!  - no matching agent → status, no send
//!  - `pane send-text` non-zero exit → failure status
//!  - UTF-8 payload byte cap rejects when `.length` (UTF-16 units) is under it
//!  - invalid pane-id charset → agent dropped → no agents
//!  - duplicate agent-session fingerprint (independent of cwd) → ambiguous
//!  - self-pane (`$HERDR_PANE_ID`) excluded from candidates
//!  - env-var guards restore on drop (no pollution of sibling tests)

use crate::common::harness::{copy_plugin, copy_plugin_lib, EditorTestHarness};
use crossterm::event::{KeyCode, KeyModifiers};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use tempfile::TempDir;

/// Absolute path to the fake-herdr shim (baked at compile time).
fn fake_herdr_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake-herdr/herdr")
}

/// Process-wide lock. herdr_context tests mutate process-global env vars
/// (`HERDR_BIN_PATH`/`HERDR_TIMEOUT_MS` in every test; `HERDR_PANE_ID` in the self-pane test).
/// The plugin reads them via `editor.getEnv` (→ `std::env::var`) mid-test, so
/// concurrent `set_var`/`var` across test threads would race and leak values
/// into siblings — and the AMBIENT `HERDR_PANE_ID` (e.g. `wC:pJ` when this
/// editor runs inside a herdr pane) would make `selfPaneId()` exclude the
/// target agent of tests that send to `wC:pJ`, hanging them. So `Env::new`
/// CLEARS `HERDR_PANE_ID` by default under this lock (restoring it on drop):
/// the default test environment has NO self-pane exclusion, so a test's
/// chosen target pane always matches. The `self_pane_is_excluded` test opts
/// back IN by setting `HERDR_PANE_ID` inside the locked `Env`. We serialize all
/// herdr_context tests around this lock and restore the prior values on drop
/// (see `EnvVarGuard`), so the suite is race-free and unrelated tests (e.g.
/// `goto_with_selection`) are never polluted. The 15 tests are fast (~6s
/// serial total), so this costs little. `unwrap_or_else(into_inner)` recovers
/// from poisoning if a test panics while holding the lock, so one failure
/// doesn't cascade.
static HERDR_ENV_LOCK: Mutex<()> = Mutex::new(());

/// RAII env-var guard: remember the prior value, set a new one, and restore
/// the prior value (or unset the var) on drop. Used under `HERDR_ENV_LOCK`.
struct EnvVarGuard {
    key: &'static str,
    old: Option<String>,
}

struct LocaleGuard {
    old: String,
}

impl LocaleGuard {
    fn set(locale: &str) -> Self {
        let old = fresh::i18n::current_locale();
        fresh::i18n::set_locale(locale);
        Self { old }
    }
}

impl Drop for LocaleGuard {
    fn drop(&mut self) {
        fresh::i18n::set_locale(&self.old);
    }
}

impl EnvVarGuard {
    fn set(key: &'static str, val: &str) -> Self {
        let old = std::env::var(key).ok();
        std::env::set_var(key, val);
        Self { key, old }
    }
    /// Remove the var for the guard's lifetime, restoring the prior value on
    /// drop. Used by `Env::new` to clear `HERDR_PANE_ID` by default so the
    /// ambient self-pane id can't exclude a test's target agent.
    fn clear(key: &'static str) -> Self {
        let old = std::env::var(key).ok();
        std::env::remove_var(key);
        Self { key, old }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match &self.old {
            Some(v) => std::env::set_var(self.key, v),
            None => std::env::remove_var(self.key),
        }
    }
}

/// Per-test setup: temp project root with the plugin copied in, the fake
/// `herdr` shim installed via `HERDR_BIN_PATH`, and a `herdr_scenario.json`
/// describing the canned `agent list` / `worktree list` JSON the shim emits.
struct Env {
    /// Keep the temp dir alive for the test duration.
    _tmp: TempDir,
    root: PathBuf,
    /// Restore `HERDR_BIN_PATH` to its prior value on drop. Declared before
    /// `_lock` so it drops first (restoring the var) WHILE the lock is still
    /// held — the lock then releases, and the next waiter sees the restored env.
    _bin: EnvVarGuard,
    _timeout: EnvVarGuard,
    /// CLEARS `HERDR_PANE_ID` for the test, restored to its prior (ambient)
    /// value on drop. Declared after `_bin` and before `_lock`, so struct drop
    /// order restores BOTH vars (bin, then pane) BEFORE the lock releases —
    /// the next waiter sees a fully restored env. Clearing by default means
    /// the ambient self-pane id (e.g. `wC:pJ`) can't exclude a test's target
    /// agent; `self_pane_is_excluded` overrides this with its own guard.
    _pane: EnvVarGuard,
    /// Held for the whole test body: serializes env mutation across tests and
    /// spans the plugin's mid-test env reads and the on-drop restore above.
    _lock: MutexGuard<'static, ()>,
}

impl Env {
    /// Build with a scenario. `agent_list`/`worktree_list` are the raw JSON
    /// strings the shim emits verbatim for those subcommands.
    fn new(agent_list: &str, worktree_list: &str) -> Self {
        // Acquire the process-wide lock BEFORE touching env vars; it stays held
        // for the whole test (returned in `Env`) so concurrent herdr_context
        // tests can't race our `set_var`/`var` or be polluted by our restore.
        let _lock = HERDR_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());

        let tmp = TempDir::new().unwrap();
        let raw = tmp.path().join("project");
        fs::create_dir_all(&raw).unwrap();
        // Canonicalize so the path the editor reports via getCwd() (which
        // canonicalizes its working dir) and the path we embed in the
        // scenario JSON agree — on macOS TempDir returns /var/... but the
        // editor reports /private/var/... (`/var` -> `/private/var`).
        let root = raw.canonicalize().unwrap_or(raw);

        let plugins_dir = root.join("plugins");
        fs::create_dir_all(&plugins_dir).unwrap();
        copy_plugin_lib(&plugins_dir);
        copy_plugin(&plugins_dir, "herdr_context");

        // Point the plugin at the fake shim via an RAII guard (restored on
        // drop). The plugin reads `HERDR_BIN_PATH` via `editor.getEnv`, which
        // maps to `std::env::var`; we set it under the lock and restore it so
        // the process-global var never leaks into sibling tests.
        let bin = fake_herdr_bin();
        assert!(bin.exists(), "fake herdr shim missing at {}", bin.display());
        let _bin = EnvVarGuard::set("HERDR_BIN_PATH", &bin.to_string_lossy());
        let _timeout = EnvVarGuard::clear("HERDR_TIMEOUT_MS");
        // Clear the ambient `HERDR_PANE_ID` for this test (restored on drop), so
        // the plugin's `selfPaneId()` returns null and can't exclude a test's
        // chosen target pane. Critical when this editor runs inside a real
        // herdr pane (ambient `HERDR_PANE_ID=wC:pJ` would otherwise hang every
        // test that sends to `wC:pJ`). `self_pane_is_excluded` re-sets it.
        let _pane = EnvVarGuard::clear("HERDR_PANE_ID");

        write_scenario(&root, agent_list, worktree_list);

        Self {
            _tmp: tmp,
            root,
            _bin,
            _timeout,
            _pane,
            _lock,
        }
    }

    fn harness(&self) -> EditorTestHarness {
        self.harness_with_locale("en")
    }

    fn harness_with_locale(&self, locale: &str) -> EditorTestHarness {
        let mut config = fresh::config::Config::default();
        config.locale = fresh::config::LocaleName(Some(locale.to_string()));
        EditorTestHarness::with_config_and_working_dir(140, 30, config, self.root.clone()).unwrap()
    }
}

/// Write `herdr_scenario.json` into `dir` (the harness project root / spawn cwd).
fn write_scenario(dir: &Path, agent_list: &str, worktree_list: &str) {
    let scenario = format!(
        r#"{{"agent_list":{a},"worktree_list":{w}}}"#,
        a = json_string_literal(agent_list),
        w = json_string_literal(worktree_list),
    );
    fs::write(dir.join("herdr_scenario.json"), scenario).unwrap();
}

/// Embed an arbitrary JSON string as a JSON string literal (escapes quotes +
/// backslashes + newlines) so the scenario file is itself valid JSON.
fn json_string_literal(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Reconstruct argv from the shim's call log. The shim (when python3 is
/// available, which the test env guarantees) appends ONE JSON line per
/// invocation — its argv as a JSON array, written in a single `os.write` to an
/// O_APPEND fd so concurrent invocations never interleave. We split on '\n'
/// and JSON-parse each non-empty line. Without python3 the shim falls back to a
/// NUL-record format (empty token = record boundary), handled here too.
fn group_calls(log_bytes: &[u8]) -> Vec<Vec<String>> {
    // JSON-lines path (primary): one json argv array per line.
    if let Ok(text) = std::str::from_utf8(log_bytes) {
        if text.contains('\n') || text.trim_start().starts_with('[') {
            let mut groups: Vec<Vec<String>> = Vec::new();
            let mut all_json = true;
            for line in text.split('\n') {
                if line.is_empty() {
                    continue;
                }
                match serde_json::from_str::<Vec<String>>(line) {
                    Ok(argv) => groups.push(argv),
                    Err(_) => {
                        all_json = false;
                        break;
                    }
                }
            }
            if all_json {
                return groups;
            }
        }
    }
    // NUL-record fallback (no python3): argv NUL-joined, empty token = record.
    let mut groups: Vec<Vec<String>> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for tok in log_bytes.split(|&b| b == 0) {
        if tok.is_empty() {
            if !cur.is_empty() {
                groups.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(String::from_utf8_lossy(tok).into_owned());
        }
    }
    if !cur.is_empty() {
        groups.push(cur);
    }
    groups
}

/// Recorded argv (one vector per herdr invocation).
fn recorded_argv(root: &Path) -> Vec<Vec<String>> {
    let log = root.join("herdr_calls.log");
    if !log.exists() {
        return Vec::new();
    }
    group_calls(&fs::read(&log).unwrap())
}

fn wait_for_call_count(harness: &mut EditorTestHarness, root: &Path, count: usize) {
    harness
        .wait_until(|_| recorded_argv(root).len() >= count)
        .unwrap();
}

/// Open a file with `n` numbered lines and let the plugin settle.
fn open_numbered_file(harness: &mut EditorTestHarness, root: &Path, n: usize) {
    let path = root.join("snippet.txt");
    let mut s = String::new();
    for i in 1..=n {
        s.push_str(&format!("LINE{i}\n"));
    }
    fs::write(&path, s).unwrap();
    harness.open_file(&path).unwrap();
    harness.render().unwrap();
    harness.render().unwrap();
}

/// Select `count` characters starting at the beginning of the buffer.
fn select_from_start(harness: &mut EditorTestHarness, count: usize) {
    harness.send_key(KeyCode::Home, KeyModifiers::NONE).unwrap();
    for _ in 0..count {
        harness
            .send_key(KeyCode::Right, KeyModifiers::SHIFT)
            .unwrap();
    }
    harness.render().unwrap();
}

/// Select `count` characters from the start of the current file. Different
/// counts are distinct selection identities and avoid coupling this test to
/// the editor's visual-line/down navigation behavior.
fn select_count(harness: &mut EditorTestHarness, count: usize) {
    harness.send_key(KeyCode::Home, KeyModifiers::NONE).unwrap();
    for _ in 0..count {
        harness
            .send_key(KeyCode::Right, KeyModifiers::SHIFT)
            .unwrap();
    }
    harness.render().unwrap();
}

/// Run the plugin's command via the command palette.
fn run_send_command(harness: &mut EditorTestHarness) {
    harness
        .send_key(KeyCode::Char('p'), KeyModifiers::CONTROL)
        .unwrap();
    harness.type_text("Herdr: Send Selection to Agent").unwrap();
    harness
        .wait_until(|h| h.screen_to_string().contains("Send Selection to Agent"))
        .unwrap();
    harness
        .send_key(KeyCode::Enter, KeyModifiers::NONE)
        .unwrap();
    // Phase 2 adds an optional comment prompt, but rejected selections return
    // directly with a status. Wait for either state so negative tests do not
    // hang waiting for a prompt that must not exist.
    harness
        .wait_until(|h| {
            h.editor().is_prompting()
                || h.get_status_bar().contains("no selection")
                || h.get_status_bar().contains("not supported")
                || h.get_status_bar().contains("payload is")
        })
        .unwrap();
    if harness.editor().is_prompting() {
        harness
            .send_key(KeyCode::Enter, KeyModifiers::NONE)
            .unwrap();
    }
}

/// Run the quick-send command and answer its optional comment prompt.
fn run_send_command_with_comment(harness: &mut EditorTestHarness, comment: &str) {
    harness
        .send_key(KeyCode::Char('p'), KeyModifiers::CONTROL)
        .unwrap();
    harness.type_text("Herdr: Send Selection to Agent").unwrap();
    harness
        .wait_until(|h| h.screen_to_string().contains("Send Selection to Agent"))
        .unwrap();
    harness
        .send_key(KeyCode::Enter, KeyModifiers::NONE)
        .unwrap();
    harness.wait_for_prompt().unwrap();
    harness.type_text(comment).unwrap();
    harness
        .send_key(KeyCode::Enter, KeyModifiers::NONE)
        .unwrap();
}

fn run_compose_command(harness: &mut EditorTestHarness) {
    harness
        .send_key(KeyCode::Char('p'), KeyModifiers::CONTROL)
        .unwrap();
    harness
        .type_text("Herdr: Compose and Send Selection")
        .unwrap();
    harness
        .wait_until(|h| h.screen_to_string().contains("Compose and Send Selection"))
        .unwrap();
    harness
        .send_key(KeyCode::Enter, KeyModifiers::NONE)
        .unwrap();
    harness
        .wait_until(|h| h.screen_to_string().contains("Compose comment"))
        .unwrap();
}

/// Wait for a status-bar message containing `needle`.
fn wait_for_status(harness: &mut EditorTestHarness, needle: &str) {
    harness
        .wait_until(|h| h.get_status_bar().contains(needle))
        .unwrap();
}

/// `agent list` JSON for `agents`, a raw array of agent objects (no envelope).
fn agents_json(agents: &str) -> String {
    format!(r#"{{"id":2,"result":{{"agents":[{agents}]}}}}"#)
}

/// `worktree list` JSON for one worktree at `root` bound to `workspace_id`.
fn worktree_json(root: &Path, workspace_id: &str) -> String {
    format!(
        r#"{{"id":1,"result":{{"worktrees":[{{"path":"{root}","open_workspace_id":"{ws}"}}]}}}}"#,
        root = root.display(),
        ws = workspace_id,
    )
}

/// The two read queries the plugin issues (concurrently via Promise.all, so
/// their recorded order is non-deterministic — assert as a SET).
const READ_QUERIES: &[&[&str]] = &[&["agent", "list"], &["worktree", "list", "--json"]];

/// Assert `calls` ends with identity revalidation + `pane send-text`, preceded
/// by exactly the two discovery queries in any order.
fn assert_send_argv(calls: &[Vec<String>], expected_pane: &str) {
    assert!(calls.len() >= 4, "expected 2 reads + get + send: {calls:?}");
    let send = &calls[calls.len() - 1];
    assert_eq!(send[0], "pane", "last call is a send: {calls:?}");
    assert_eq!(send[1], "send-text", "last call is send-text: {calls:?}");
    assert_eq!(send[2], expected_pane, "send target pane id: {calls:?}");
    assert_eq!(calls[calls.len() - 2], vec!["agent", "get", expected_pane]);
    // The calls before identity revalidation are the read queries, in any order.
    let mut reads: Vec<Vec<String>> = calls[..calls.len() - 2].to_vec();
    reads.sort();
    let mut expected: Vec<Vec<String>> = READ_QUERIES
        .iter()
        .map(|a| a.iter().map(|s| s.to_string()).collect())
        .collect();
    expected.sort();
    assert_eq!(reads, expected, "read queries mismatch: {calls:?}");
}

/// Assert only the two read queries ran (no send), in any order.
fn assert_only_read_queries(calls: &[Vec<String>]) {
    assert_eq!(calls.len(), 2, "should query but not send: {calls:?}");
    let mut reads: Vec<Vec<String>> = calls.to_vec();
    reads.sort();
    let mut expected: Vec<Vec<String>> = READ_QUERIES
        .iter()
        .map(|a| a.iter().map(|s| s.to_string()).collect())
        .collect();
    expected.sort();
    assert_eq!(reads, expected, "read queries mismatch: {calls:?}");
}

#[test]
fn sends_to_unique_strong_match_without_enter() {
    let env = Env::new("", ""); // overwritten below with the real root
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 5);
    select_from_start(&mut h, 5); // "LINE1"
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: sent lines 1-1 to claude (wC:pJ)");

    let calls = recorded_argv(&root);
    assert_eq!(
        calls.len(),
        4,
        "agent list + worktree list + get + send: {calls:?}"
    );
    assert_send_argv(&calls, "wC:pJ");
    let send = &calls[3];

    // Payload carries the header + literal selection, and crucially NO
    // trailing Enter/newline the plugin added for auto-submit (Phase 1
    // forbids auto-submit — the agent must press Enter itself).
    let payload = &send[3];
    assert!(
        payload.starts_with("File: ") && payload.contains("(lines 1-1)"),
        "payload header missing/lines wrong: {payload:?}"
    );
    assert!(
        payload.ends_with("LINE1"),
        "payload must end with the literal selection: {payload:?}"
    );
    assert!(
        !payload.ends_with('\n'),
        "plugin must NOT append Enter/newline (auto-submit forbidden): {payload:?}"
    );
}

/// A selection spanning multiple lines reports the FULL line range. This
/// exercises `lineOf` via the async `getLineStartPosition` binary search
/// (not the old prefix-read `computeLineByteStarts`) for a multi-line span:
/// line 1's start and the last selected byte (on line 2) must map to lines
/// 1 and 2. The selection "LINE1\nLINE2" (11 bytes) does not end in a newline.
#[test]
fn multiline_selection_reports_full_line_range() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3); // "LINE1\nLINE2\nLINE3\n"
    select_from_start(&mut h, 11); // "LINE1\nLINE2" (bytes 0..11)
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: sent lines 1-2 to claude (wC:pJ)");

    let calls = recorded_argv(&root);
    assert_send_argv(&calls, "wC:pJ");
    let payload = &calls[calls.len() - 1][3];
    assert!(
        payload.contains("(lines 1-2)"),
        "multiline range in header wrong: {payload:?}"
    );
    assert!(
        payload.ends_with("LINE2"),
        "payload must end with the literal selection: {payload:?}"
    );
    assert!(
        !payload.ends_with('\n'),
        "plugin must NOT append Enter/newline: {payload:?}"
    );
}

/// A selection ending EXACTLY at the start of the next line (i.e. it includes
/// the previous line's trailing newline) must report the line containing the
/// last byte — the newline — NOT the next line. So selecting "LINE1\n" (bytes
/// 0..6; `end` == start of line 2) reports lines 1-1, not lines 1-2. This is the
/// off-by-one the prefix-based line math could hide; the async line-start
/// search must reproduce it. The selection's own trailing newline is sent as-is
/// (Phase 1 forbids the plugin ADDING one, but a newline already in the
/// selection is preserved).
#[test]
fn selection_ending_at_next_line_start_reports_prior_line() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3); // "LINE1\nLINE2\nLINE3\n"
    select_from_start(&mut h, 6); // "LINE1\n" (bytes 0..6; end == start of line 2)
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: sent lines 1-1 to claude (wC:pJ)");

    let calls = recorded_argv(&root);
    assert_send_argv(&calls, "wC:pJ");
    let payload = &calls[calls.len() - 1][3];
    assert!(
        payload.contains("(lines 1-1)"),
        "end-at-next-line-start must report the line of the newline, not the next: {payload:?}"
    );
    // The selection's own trailing newline is preserved verbatim, and the
    // plugin did NOT append a second newline (which would be auto-submit).
    assert!(
        payload.ends_with("LINE1\n"),
        "payload must end with the literal selection (incl. its newline): {payload:?}"
    );
    assert!(
        !payload.ends_with("LINE1\n\n"),
        "plugin must NOT append an extra Enter/newline: {payload:?}"
    );
}

#[test]
fn sends_to_unique_workspace_fallback_match() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    // Agent has NO cwd/foreground_cwd, but its workspace_id == ws-1 → weak
    // (WorkspaceWithoutUsableCwd) match, unique.
    let agents = agents_json(r#"{"pane_id":"wC:pZ","agent":"codex","workspace_id":"ws-1"}"#);
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: sent lines 1-1 to codex (wC:pZ)");

    let calls = recorded_argv(&root);
    assert_eq!(calls.len(), 4);
    assert_send_argv(&calls, "wC:pZ");
}

#[test]
fn no_selection_status_and_no_spawn() {
    let env = Env::new("[]", "{}");
    let root = env.root.clone();
    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    // No selection made.
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: no selection");

    let calls = recorded_argv(&root);
    assert!(
        calls.is_empty(),
        "must not spawn herdr with no selection: {calls:?}"
    );
}

#[test]
fn unnamed_buffer_rejected() {
    let env = Env::new("[]", "{}");
    let root = env.root.clone();
    let mut h = env.harness();
    // Unnamed scratch buffer (empty path).
    h.new_buffer().unwrap();
    h.render().unwrap();
    h.type_text("hello").unwrap();
    h.send_key(KeyCode::Home, KeyModifiers::NONE).unwrap();
    h.send_key(KeyCode::Right, KeyModifiers::SHIFT).unwrap();
    h.send_key(KeyCode::Right, KeyModifiers::SHIFT).unwrap();
    h.render().unwrap();
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: unnamed buffers are not supported");

    let calls = recorded_argv(&root);
    assert!(
        calls.is_empty(),
        "must not spawn herdr for unnamed buffer: {calls:?}"
    );
}

#[test]
fn no_agents_status_and_no_send() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(""); // empty agents list
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: no agents running");

    let calls = recorded_argv(&root);
    assert_only_read_queries(&calls);
}

#[test]
fn ambiguous_agents_status_and_no_send() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    // Two agents, BOTH with cwd == root → two strong matches → ambiguous.
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pA","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}},
            {{"pane_id":"wC:pB","agent":"codex","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    // Normal ambiguity is now a picker. Esc must cancel without sending.
    h.wait_until(|h| h.screen_to_string().contains("claude (wC:pA)"))
        .unwrap();
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();

    let calls = recorded_argv(&root);
    assert_only_read_queries(&calls);
}

#[test]
fn no_matching_agent_status_and_no_send() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let elsewhere = env._tmp.path().join("elsewhere");
    fs::create_dir_all(&elsewhere).unwrap();
    let wt = worktree_json(&root, "ws-1");
    // The only agent runs in a different worktree (different cwd + workspace).
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pX","agent":"claude","cwd":"{else}","workspace_id":"ws-2"}}"#,
        else = elsewhere.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: no agent found in");

    let calls = recorded_argv(&root);
    assert_only_read_queries(&calls);
}

#[test]
fn send_text_nonzero_exit_failure_status() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    // One env: build the send-failure scenario from THIS env's root and write
    // it once (the agent cwd == the harness cwd == the canonical root).
    let a = json_string_literal(&agents);
    let w = json_string_literal(&wt);
    let s = json_string_literal("no such pane");
    let scenario =
        format!(r#"{{"agent_list":{a},"worktree_list":{w},"send_exit":1,"send_stderr":{s}}}"#,);
    fs::write(root.join("herdr_scenario.json"), scenario).unwrap();

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: send to claude (wC:pJ) failed");

    let calls = recorded_argv(&root);
    assert_eq!(calls.len(), 4);
    assert_send_argv(&calls, "wC:pJ");
}

#[test]
fn utf8_payload_cap_rejects_on_byte_count() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    // 🎉 is 1 codepoint = 2 UTF-16 code units (a surrogate pair) = 4 UTF-8
    // bytes. 24000 of them: UTF-16 code units = 48000 (UNDER the 64 KiB cap),
    // UTF-8 bytes = 96000 (OVER it). So a correct UTF-8-BYTE check rejects
    // (no send) while a naive JS `.length` (UTF-16 code units) check would
    // wrongly PASS and send — this is exactly the bug the cap guards against.
    // The numbers below make the boundary explicit and self-checking.
    let content = "🎉".repeat(24_000);
    assert_eq!(
        content.encode_utf16().count(),
        48_000,
        "UTF-16 units under cap"
    );
    assert_eq!(content.len(), 96_000, "UTF-8 bytes over cap");
    let _f = h.load_buffer_from_text_named("big.txt", &content).unwrap();
    h.render().unwrap();
    h.send_key(KeyCode::Char('a'), KeyModifiers::CONTROL)
        .unwrap();
    h.render().unwrap();
    run_send_command(&mut h);
    wait_for_status(&mut h, "payload is");
    // The byte cap (65536), not the code-unit count, is what tripped.
    assert!(
        h.get_status_bar().contains("max 65536"),
        "expected byte-cap message: {}",
        h.get_status_bar()
    );

    // buildPayload rejects BEFORE any herdr query, so no spawn happened.
    let calls = recorded_argv(&root);
    assert!(
        calls.is_empty(),
        "must not spawn herdr on payload cap: {calls:?}"
    );
}

#[test]
fn invalid_pane_id_agent_is_dropped() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    // One agent whose pane_id has a space (invalid charset) → dropped in
    // buildCandidates → NoAgents, even though its cwd would otherwise match.
    let agents = agents_json(&format!(
        r#"{{"pane_id":"bad id","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: no agents running");
    assert_only_read_queries(&recorded_argv(&root));
}

#[test]
fn duplicate_session_fingerprint_is_ambiguous() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let elsewhere = env._tmp.path().join("elsewhere");
    fs::create_dir_all(&elsewhere).unwrap();
    let elsewhere2 = env._tmp.path().join("elsewhere2");
    fs::create_dir_all(&elsewhere2).unwrap();
    let wt = worktree_json(&root, "ws-1");
    // Two agents, DIFFERENT pane_ids, SAME agent+agent_session, NON-matching
    // cwds (both Unmatched). Without the duplicate-session check these fall
    // through to NoMatch; WITH it the shared session fingerprint makes them
    // Ambiguous — proving the session check fires independent of cwd match.
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pS1","agent":"claude","agent_session":"sess-1","cwd":"{e1}","workspace_id":"ws-2"}},
            {{"pane_id":"wC:pS2","agent":"claude","agent_session":"sess-1","cwd":"{e2}","workspace_id":"ws-3"}}"#,
        e1 = elsewhere.display(),
        e2 = elsewhere2.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "duplicate identity");
    assert_only_read_queries(&recorded_argv(&root));
}

#[test]
fn self_pane_is_excluded() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    // Two agents, both cwd==root (strong). The one whose pane_id ==
    // $HERDR_PANE_ID is this pane and is excluded; the survivor is the unique
    // match → send to the non-self pane. `Env::new` already CLEARED
    // `HERDR_PANE_ID` for this test (under the lock, restored on drop); this
    // guard opts back IN by setting it to `wC:SELF`. Declared AFTER `env`, so it
    // drops BEFORE `env` (reverse local-declaration order): the override
    // restores to the cleared baseline, then `env`'s `_pane` guard restores the
    // AMBIENT value (e.g. `wC:pJ`) — all before `env`'s `_lock` releases. So the
    // process-global var never leaks into a sibling test even though we set it.
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:SELF","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}},
            {{"pane_id":"wC:OTHER","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);
    let _self_pane = EnvVarGuard::set("HERDR_PANE_ID", "wC:SELF");

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "Herdr: sent lines 1-1 to claude (wC:OTHER)");
    assert_send_argv(&recorded_argv(&root), "wC:OTHER");
}

/// Direct proof that the env-var guards restore the prior values on drop, so
/// the process-global `HERDR_BIN_PATH` / `HERDR_PANE_ID` never leak into
/// sibling tests. Holds the lock for the whole snapshot → mutate → drop →
/// verify cycle (so the reads/writes don't race a concurrent test). This is
/// the hygiene the review required: restore-on-drop + safe parallelism.
#[test]
fn env_guard_restores_on_drop() {
    let _lock = HERDR_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pre_bin = std::env::var("HERDR_BIN_PATH").ok();
    let pre_pane = std::env::var("HERDR_PANE_ID").ok();
    {
        let _bin = EnvVarGuard::set("HERDR_BIN_PATH", "/tmp/herdr-probe-bin");
        let _pane = EnvVarGuard::set("HERDR_PANE_ID", "wC:PROBE");
        // Set values are visible while the guards are alive.
        assert_eq!(
            std::env::var("HERDR_BIN_PATH").ok(),
            Some("/tmp/herdr-probe-bin".to_string())
        );
        assert_eq!(
            std::env::var("HERDR_PANE_ID").ok(),
            Some("wC:PROBE".to_string())
        );
        // Guards drop here (inner scope ends): vars restored to pre-state.
    }
    assert_eq!(
        std::env::var("HERDR_BIN_PATH").ok(),
        pre_bin,
        "HERDR_BIN_PATH must be restored on drop"
    );
    assert_eq!(
        std::env::var("HERDR_PANE_ID").ok(),
        pre_pane,
        "HERDR_PANE_ID must be restored on drop"
    );
}

#[test]
fn comment_payload_is_sent_and_not_reused() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command_with_comment(&mut h, "explain the race");
    wait_for_call_count(&mut h, &root, 4);
    let calls = recorded_argv(&root);
    let first_payload = calls.last().unwrap()[3].clone();
    assert!(first_payload.contains("Comment: explain the race"));

    run_send_command(&mut h);
    wait_for_call_count(&mut h, &root, 8);
    let calls = recorded_argv(&root);
    assert_eq!(calls.len(), 8, "two complete sends expected: {calls:?}");
    assert!(!calls.last().unwrap()[3].contains("explain the race"));
}

#[test]
fn picker_selection_and_remembered_target_reuse() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pA","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}},
           {{"pane_id":"wC:pB","agent":"codex","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    h.wait_until(|h| h.screen_to_string().contains("claude (wC:pA)"))
        .unwrap();
    h.send_key(KeyCode::Down, KeyModifiers::NONE).unwrap();
    h.send_key(KeyCode::Enter, KeyModifiers::NONE).unwrap();
    wait_for_status(&mut h, "codex (wC:pB)");
    let calls_after_picker = recorded_argv(&root);
    assert_send_argv(&calls_after_picker, "wC:pB");

    run_send_command(&mut h);
    wait_for_call_count(&mut h, &root, 8);
    let calls = recorded_argv(&root);
    assert_eq!(
        calls.len(),
        8,
        "remembered target should skip the picker: {calls:?}"
    );
    assert_send_argv(&calls[4..], "wC:pB");
}

#[test]
fn stale_remembered_target_falls_back_to_current_unique_agent() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let first = agents_json(&format!(
        r#"{{"pane_id":"wC:pA","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}},
           {{"pane_id":"wC:pB","agent":"codex","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &first, &wt);
    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    h.wait_until(|h| h.screen_to_string().contains("claude (wC:pA)"))
        .unwrap();
    h.send_key(KeyCode::Enter, KeyModifiers::NONE).unwrap();
    wait_for_status(&mut h, "claude (wC:pA)");

    let replacement = agents_json(&format!(
        r#"{{"pane_id":"wC:pC","agent":"gemini","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &replacement, &wt);
    run_send_command(&mut h);
    wait_for_call_count(&mut h, &root, 8);
    assert_send_argv(&recorded_argv(&root)[4..], "wC:pC");
}

#[test]
fn identity_change_blocks_send() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    let changed = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"codex","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    let scenario = format!(
        r#"{{"agent_list":{a},"worktree_list":{w},"agent_get":{g}}}"#,
        a = json_string_literal(&agents),
        w = json_string_literal(&wt),
        g = json_string_literal(
            &serde_json::from_str::<serde_json::Value>(&changed)
                .unwrap()
                .to_string()
        ),
    );
    fs::write(root.join("herdr_scenario.json"), scenario).unwrap();
    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "identity changed");
    assert_eq!(
        recorded_argv(&root).len(),
        3,
        "identity failure must not send"
    );
}

#[test]
fn comment_counts_toward_utf8_payload_cap() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);
    let mut h = env.harness();
    let content = "a".repeat(65_000);
    let _ = h.load_buffer_from_text_named("cap.txt", &content).unwrap();
    h.render().unwrap();
    h.send_key(KeyCode::Char('a'), KeyModifiers::CONTROL)
        .unwrap();
    h.send_key(KeyCode::Char('p'), KeyModifiers::CONTROL)
        .unwrap();
    h.type_text("Herdr: Send Selection to Agent").unwrap();
    h.wait_until(|h| h.screen_to_string().contains("Send Selection to Agent"))
        .unwrap();
    h.send_key(KeyCode::Enter, KeyModifiers::NONE).unwrap();
    h.wait_for_prompt().unwrap();
    let _locale = LocaleGuard::set("es");
    h.type_text(&"b".repeat(2_000)).unwrap();
    h.send_key(KeyCode::Enter, KeyModifiers::NONE).unwrap();
    h.wait_until(|h| h.get_status_bar().contains("la carga"))
        .unwrap();
    assert!(!h.get_status_bar().contains("payload is"));
    assert_eq!(
        recorded_argv(&root).len(),
        0,
        "cap must reject before discovery"
    );
}

#[test]
fn timeout_kills_fake_herdr_and_does_not_send() {
    let env = Env::new("", "");
    let _timeout = EnvVarGuard::set("HERDR_TIMEOUT_MS", "20");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    let scenario = format!(
        r#"{{"agent_list":{a},"worktree_list":{w},"delay_ms":200}}"#,
        a = json_string_literal(&agents),
        w = json_string_literal(&wt),
    );
    fs::write(root.join("herdr_scenario.json"), scenario).unwrap();
    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_send_command(&mut h);
    wait_for_status(&mut h, "timed out");
    assert!(!recorded_argv(&root)
        .iter()
        .any(|call| call.first() == Some(&"pane".into())));
    assert!(
        !root.join("fake-herdr.active").exists(),
        "killed fake must clean up"
    );
}

#[test]
fn composer_cancel_restores_draft_and_success_consumes_it() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);
    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_compose_command(&mut h);
    h.type_text("keep this draft").unwrap();
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();
    run_compose_command(&mut h);
    assert!(h.screen_to_string().contains("keep this draft"));
    h.send_key(KeyCode::Tab, KeyModifiers::NONE).unwrap();
    h.send_key(KeyCode::Enter, KeyModifiers::NONE).unwrap();
    wait_for_status(&mut h, "Herdr selection sent");
    run_compose_command(&mut h);
    assert!(!h.screen_to_string().contains("keep this draft"));
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();
}

#[test]
fn composer_failure_keeps_draft() {
    let env = Env::new("", "");
    let _timeout = EnvVarGuard::set("HERDR_TIMEOUT_MS", "20");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    let scenario = format!(
        r#"{{"agent_list":{a},"worktree_list":{w},"delay_ms":200}}"#,
        a = json_string_literal(&agents),
        w = json_string_literal(&wt),
    );
    fs::write(root.join("herdr_scenario.json"), scenario).unwrap();
    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);
    select_from_start(&mut h, 5);
    run_compose_command(&mut h);
    h.type_text("retry me").unwrap();
    h.send_key(KeyCode::Tab, KeyModifiers::NONE).unwrap();
    h.send_key(KeyCode::Enter, KeyModifiers::NONE).unwrap();
    wait_for_status(&mut h, "timed out");
    run_compose_command(&mut h);
    assert!(h.screen_to_string().contains("retry me"));
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();
}

#[test]
fn composer_drafts_are_isolated_by_selection_identity() {
    let env = Env::new("", "");
    let root = env.root.clone();
    let wt = worktree_json(&root, "ws-1");
    let agents = agents_json(&format!(
        r#"{{"pane_id":"wC:pJ","agent":"claude","cwd":"{root}","workspace_id":"ws-1"}}"#,
        root = root.display(),
    ));
    write_scenario(&root, &agents, &wt);

    let mut h = env.harness();
    open_numbered_file(&mut h, &root, 3);

    let other = root.join("other.txt");
    fs::write(&other, "OTHER1\nOTHER2\n").unwrap();

    // Draft for one real file, then cancel. It must remain available after
    // opening a different file/selection and creating another draft there.
    select_count(&mut h, 5);
    run_compose_command(&mut h);
    h.type_text("draft for first file").unwrap();
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();

    h.open_file(&other).unwrap();
    h.render().unwrap();
    select_count(&mut h, 6);
    run_compose_command(&mut h);
    h.type_text("draft for second file").unwrap();
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();

    h.open_file(&root.join("snippet.txt")).unwrap();
    h.render().unwrap();
    select_count(&mut h, 5);
    run_compose_command(&mut h);
    assert!(h.screen_to_string().contains("draft for first file"));
    assert!(!h.screen_to_string().contains("draft for second file"));
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();

    h.open_file(&other).unwrap();
    h.render().unwrap();
    select_count(&mut h, 6);
    run_compose_command(&mut h);
    assert!(h.screen_to_string().contains("draft for second file"));
    assert!(!h.screen_to_string().contains("draft for first file"));
    h.send_key(KeyCode::Esc, KeyModifiers::NONE).unwrap();
}
