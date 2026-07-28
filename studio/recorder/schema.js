(function () {
  // ---- Event type constants -------------------------------------------------

  const EVENT_TYPES = Object.freeze({
    CLICK: "click",
    INPUT: "input", // text typed into a field (value may be redacted)
    NAVIGATION: "navigation", // full page load or SPA route change
    SCROLL: "scroll",
    FOCUS: "focus",
    RECORDING_STARTED: "recording_started",
    RECORDING_STOPPED: "recording_stopped",
    RECORDING_PAUSED: "recording_paused",
    RECORDING_RESUMED: "recording_resumed",
  });

  // ---- Runtime message types (content <-> background <-> offscreen) --------

  const MESSAGE_TYPES = Object.freeze({
    LOG_EVENT: "LOG_EVENT", // content.js -> background.js
    START_RECORDING: "START_RECORDING", // popup.js -> background.js
    STOP_RECORDING: "STOP_RECORDING", // popup.js -> background.js
    GET_RECORDING_STATE: "GET_RECORDING_STATE",

    // background.js <-> offscreen.js
    OFFSCREEN_START: "OFFSCREEN_START",
    OFFSCREEN_STOP: "OFFSCREEN_STOP",
    OFFSCREEN_READY: "OFFSCREEN_READY",
    RECORDING_COMPLETE: "RECORDING_COMPLETE", // offscreen.js -> background.js, carries the final blob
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
  // - Content script world: attaches to `self` (== window in content scripts)
  // - Service worker world: attaches to `self` (the worker global scope)
  self.DemoRecorderSchema = {
    EVENT_TYPES,
    MESSAGE_TYPES,
    createEvent,
  };
})();
