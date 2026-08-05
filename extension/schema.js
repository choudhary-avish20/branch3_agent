/**
 * schema.js
 *
 * Shared event schema for the Demo Recorder extension.
 * No DOM/window dependency -- safe to load in content scripts (as a plain
 * <script> before content.js) AND in the background service worker
 * (via importScripts('schema.js')).
 *
 * All timestamps in events are milliseconds relative to recording start
 * (t0), NOT wall-clock time. t0 is established the moment MediaRecorder
 * actually starts in recorder.js.
 *
 * IMPORTANT: everything is wrapped in an IIFE so nothing is declared
 * directly in the shared top-level scope. Service workers can re-evaluate
 * importScripts()'d files more than once (retries, dev-mode reloads), and a
 * top-level `const`/`let` declared twice in the SAME global scope throws
 * "Identifier has already been declared" -- which then fails the whole
 * service worker registration. Only the final
 * `self.DemoRecorderSchema = {...}` assignment touches the shared scope,
 * and plain property assignment is safe to repeat.
 */

(function () {
  // ---- Event type constants -------------------------------------------------

  const EVENT_TYPES = Object.freeze({
    CLICK: "click",
    INPUT: "input", // text typed into a field (value may be redacted)
    NAVIGATION: "navigation", // full page load or SPA route change
    SCROLL: "scroll",
    FOCUS: "focus",
    VIEWPORT: "viewport", // page viewport dimensions, sent once -- used
    // to calibrate click coordinates against the
    // recorded video's pixel dimensions in Phase 6
    RECORDING_STARTED: "recording_started",
    RECORDING_STOPPED: "recording_stopped",
    RECORDING_PAUSED: "recording_paused",
    RECORDING_RESUMED: "recording_resumed",
  });

  // ---- Runtime message types --------------------------------------------------
  //
  // NOTE: capture (chooseDesktopMedia + getUserMedia + MediaRecorder) all
  // happens directly inside recorder.js now -- there is no offscreen
  // document in this architecture. A stream ID from chrome.desktopCapture
  // must be consumed via getUserMedia() from the SAME context that
  // requested it; handing it off to a separate offscreen document caused a
  // persistent "AbortError: Error starting tab capture" that had nothing to
  // do with which source type (screen/window/tab) was picked. background.js
  // now only tracks recording state/timing and buffers the event log --
  // it never touches media APIs at all.

  const MESSAGE_TYPES = Object.freeze({
    LOG_EVENT: "LOG_EVENT", // content.js -> background.js
    START_RECORDING: "START_RECORDING", // recorder.js -> background.js (recording has begun, here's t0)
    STOP_RECORDING: "STOP_RECORDING", // recorder.js -> background.js
    GET_RECORDING_STATE: "GET_RECORDING_STATE",
    RECORDING_STARTED: "RECORDING_STARTED", // background.js -> content scripts (broadcast)
    RECORDING_STOPPED: "RECORDING_STOPPED", // background.js -> content scripts (broadcast)
  });

  // ---- Element descriptor shape (attached to click/input events) -----------
  //
  // {
  //   tag: "button",
  //   text: "Create Workspace",       // trimmed, truncated to ~80 chars
  //   ariaLabel: "Create Workspace",  // aria-label if present
  //   role: "button",
  //   testId: "create-workspace-btn", // data-testid if present
  //   id: "create-ws",                // element id if present
  //   selector: "div.sidebar > button#create-ws", // fallback CSS path
  //   boundingBox: { x, y, width, height } // for later zoom/highlight logic
  // }

  // ---- Event factory ---------------------------------------------------------

  /**
   * Builds a well-formed event object. Every event produced anywhere in the
   * extension should go through this function so downstream consumers
   * (Stage 3 LLM, debugging tools) can rely on a single consistent shape.
   *
   * @param {string} type - one of EVENT_TYPES
   * @param {number} timestampMs - ms since recording start (t0)
   * @param {object} payload - type-specific data (see per-type shapes below)
   * @param {object} [context] - frame/page context
   */
  function createEvent(type, timestampMs, payload, context) {
    return {
      type,
      timestamp: Math.round(timestampMs),
      payload: payload || {},
      context: context || null, // { url, frameId, isTopFrame }
    };
  }

  // ---- Payload shape reference (documentation only, not enforced at runtime)
  //
  // CLICK:      { element: <ElementDescriptor> }
  // INPUT:      { element: <ElementDescriptor>, value: string|"[REDACTED]", redacted: boolean }
  // NAVIGATION: { url: string, title: string, navType: "load"|"spa" }
  // SCROLL:     { x: number, y: number }
  // FOCUS:      { element: <ElementDescriptor> }
  // RECORDING_STARTED/STOPPED/PAUSED/RESUMED: {}

  // Expose to both contexts:
  // - Content script / tab page world: attaches to `self` (== window)
  // - Service worker world: attaches to `self` (the worker global scope)
  self.DemoRecorderSchema = {
    EVENT_TYPES,
    MESSAGE_TYPES,
    createEvent,
  };
})();
