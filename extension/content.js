/**
 * content.js
 *
 * Injected into every frame of every page (see manifest.json).
 * Relies on schema.js being loaded first (exposes self.DemoRecorderSchema).
 *
 * Responsibilities:
 *  1. Track recording state + t0 (recording start time) for this frame.
 *  2. Listen for click / input / scroll / focus / navigation events.
 *  3. Build a stable "element descriptor" for click/input/focus targets.
 *  4. Redact sensitive input values.
 *  5. Forward well-formed events to background.js via chrome.runtime.sendMessage.
 *
 * NOTE (v1 known limitations, flagged intentionally rather than silently
 * ignored):
 *  - Cross-origin iframes are invisible to us; only same-origin frames get
 *    this script injected with a working accessible ancestor chain.
 *  - Shadow DOM piercing is basic (open shadow roots only, closed roots are
 *    invisible to content scripts entirely).
 */

(function () {
  // Guard against double-injection: if background.js explicitly injects this
  // script into an already-open tab (see background.js's injectContentScriptIntoAllTabs),
  // AND the manifest's declarative content_scripts also injected it on page
  // load, we'd otherwise end up with duplicate event listeners firing twice
  // per action. This flag makes re-injection into the same frame a no-op.
  if (self.__demoRecorderContentInjected) return;
  self.__demoRecorderContentInjected = true;

  const { EVENT_TYPES, MESSAGE_TYPES, createEvent } = self.DemoRecorderSchema;

  // ---- Recording state for this frame -------------------------------------

  let isRecording = false;
  let t0 = null; // epoch ms when recording started, set via message from background

  function now() {
    return Date.now();
  }

  function relativeTimestamp() {
    if (t0 === null) return 0;
    return now() - t0;
  }

  function getFrameContext() {
    return {
      url: location.href,
      isTopFrame: window === window.top,
    };
  }

  function sendEvent(type, payload) {
    if (!isRecording) return;
    const evt = createEvent(
      type,
      relativeTimestamp(),
      payload,
      getFrameContext(),
    );
    chrome.runtime
      .sendMessage({
        type: MESSAGE_TYPES.LOG_EVENT,
        event: evt,
      })
      .catch(() => {
        // Background may not be ready yet (e.g. extension just reloaded) —
        // drop silently in v1. A retry queue can be added later if event
        // loss becomes a real problem in testing.
      });
  }

  // ---- Viewport calibration event (sent once per frame) --------------------
  // Phase 6 (rendering) needs to map click coordinates (CSS px, relative to
  // this page's viewport) onto actual video pixel coordinates. It can't do
  // that without knowing the viewport size at recording time -- the video
  // capture includes browser chrome the click coordinates know nothing
  // about. Sent once, top frame only (a single browser window has one
  // viewport size regardless of which frame within it fired this).

  let viewportSent = false;

  function sendViewportInfoOnce() {
    if (viewportSent || window !== window.top) return;
    viewportSent = true;
    sendEvent(EVENT_TYPES.VIEWPORT, {
      innerWidth: window.innerWidth,
      innerHeight: window.innerHeight,
      devicePixelRatio: window.devicePixelRatio,
    });
  }

  // ---- Ask background for current recording state on load -----------------
  // Handles the case where this frame loads *after* recording already
  // started (e.g. user opens a new tab mid-demo).

  chrome.runtime
    .sendMessage({ type: MESSAGE_TYPES.GET_RECORDING_STATE })
    .then((state) => {
      if (state && state.isRecording) {
        isRecording = true;
        t0 = state.t0;
        sendViewportInfoOnce();
      }
    })
    .catch(() => {});

  // ---- Listen for live start/stop broadcasts from background ---------------

  chrome.runtime.onMessage.addListener((message) => {
    if (message.type === MESSAGE_TYPES.RECORDING_STARTED) {
      isRecording = true;
      t0 = message.t0;
      sendViewportInfoOnce();
    }
    if (message.type === MESSAGE_TYPES.RECORDING_STOPPED) {
      isRecording = false;
      t0 = null;
    }
  });

  // ---- Element descriptor builder ------------------------------------------

  const SENSITIVE_INPUT_PATTERNS = [
    /password/i,
    /passwd/i,
    /^cc-/i,
    /card.?number/i,
    /cvv/i,
    /cvc/i,
    /ssn/i,
    /social.?security/i,
  ];

  function isSensitiveField(el) {
    if (!el) return false;
    if (el.type === "password") return true;
    const attrsToCheck = [
      el.name,
      el.id,
      el.autocomplete,
      el.getAttribute && el.getAttribute("data-testid"),
      el.getAttribute && el.getAttribute("aria-label"),
    ].filter(Boolean);
    return attrsToCheck.some((attr) =>
      SENSITIVE_INPUT_PATTERNS.some((pattern) => pattern.test(attr)),
    );
  }

  function truncate(str, max) {
    if (!str) return "";
    const trimmed = str.trim().replace(/\s+/g, " ");
    return trimmed.length > max ? trimmed.slice(0, max) + "…" : trimmed;
  }

  /**
   * Generates a best-effort CSS selector path for an element, piercing open
   * shadow roots. This is a fallback identifier — prefer aria-label/testId/
   * text content when present, since class-based selectors are brittle
   * against dynamically-generated class names (styled-components, Tailwind
   * JIT hashes, etc.).
   */
  function generateSelector(el) {
    const parts = [];
    let node = el;
    let depth = 0;
    const MAX_DEPTH = 6;

    while (node && node.nodeType === Node.ELEMENT_NODE && depth < MAX_DEPTH) {
      let part = node.tagName.toLowerCase();
      if (node.id) {
        part += `#${node.id}`;
        parts.unshift(part);
        break; // ID is unique enough, stop climbing
      } else {
        const parent = node.parentElement || node.getRootNode().host;
        if (parent) {
          const siblings = Array.from(parent.children || []).filter(
            (sib) => sib.tagName === node.tagName,
          );
          if (siblings.length > 1) {
            const index = siblings.indexOf(node) + 1;
            part += `:nth-of-type(${index})`;
          }
        }
        parts.unshift(part);
        // Climb through shadow root boundary if present
        node =
          node.parentElement ||
          (node.getRootNode() && node.getRootNode().host) ||
          null;
      }
      depth++;
    }
    return parts.join(" > ");
  }

  function getElementDescriptor(el) {
    if (!el || el.nodeType !== Node.ELEMENT_NODE) return null;

    const rect = el.getBoundingClientRect();
    return {
      tag: el.tagName.toLowerCase(),
      text: truncate(el.innerText || el.value || "", 80),
      ariaLabel: el.getAttribute("aria-label") || null,
      role: el.getAttribute("role") || null,
      testId: el.getAttribute("data-testid") || null,
      id: el.id || null,
      selector: generateSelector(el),
      boundingBox: {
        x: Math.round(rect.x),
        y: Math.round(rect.y),
        width: Math.round(rect.width),
        height: Math.round(rect.height),
      },
    };
  }

  // ---- Click listener (capture phase, so app-level stopPropagation cannot
  // hide the click from us) --------------------------------------------------

  document.addEventListener(
    "click",
    (e) => {
      const descriptor = getElementDescriptor(e.target);
      if (!descriptor) return;
      sendEvent(EVENT_TYPES.CLICK, { element: descriptor });
    },
    true,
  );

  // ---- Input listener (debounced per-field, fires after a pause in typing
  // to avoid spamming an event per keystroke) --------------------------------

  const pendingInputTimers = new WeakMap();

  document.addEventListener(
    "input",
    (e) => {
      const el = e.target;
      if (
        !el ||
        (el.tagName !== "INPUT" &&
          el.tagName !== "TEXTAREA" &&
          !el.isContentEditable)
      ) {
        return;
      }
      // Debounce: reset a per-element timer, only log after 800ms of no typing
      if (pendingInputTimers.has(el)) {
        clearTimeout(pendingInputTimers.get(el));
      }
      const timer = setTimeout(() => {
        const descriptor = getElementDescriptor(el);
        const sensitive = isSensitiveField(el);
        const rawValue = el.isContentEditable ? el.innerText : el.value;
        sendEvent(EVENT_TYPES.INPUT, {
          element: descriptor,
          value: sensitive ? "[REDACTED]" : truncate(rawValue, 200),
          redacted: sensitive,
        });
        pendingInputTimers.delete(el);
      }, 800);
      pendingInputTimers.set(el, timer);
    },
    true,
  );

  // ---- Scroll listener (throttled) ------------------------------------------

  let lastScrollLog = 0;
  const SCROLL_THROTTLE_MS = 1000;

  document.addEventListener(
    "scroll",
    () => {
      const t = now();
      if (t - lastScrollLog < SCROLL_THROTTLE_MS) return;
      lastScrollLog = t;
      sendEvent(EVENT_TYPES.SCROLL, {
        x: Math.round(window.scrollX),
        y: Math.round(window.scrollY),
      });
    },
    true,
  );

  // ---- Focus listener --------------------------------------------------------

  document.addEventListener(
    "focus",
    (e) => {
      const descriptor = getElementDescriptor(e.target);
      if (!descriptor) return;
      sendEvent(EVENT_TYPES.FOCUS, { element: descriptor });
    },
    true,
  );

  // ---- Navigation detection: full loads + SPA route changes -----------------

  // This script re-injects on every new document, so logging on injection
  // effectively captures both full page loads and iframe (re)loads.
  sendEvent(EVENT_TYPES.NAVIGATION, {
    url: location.href,
    title: document.title,
    navType: "load",
  });

  // SPA navigation: monkey-patch pushState/replaceState (popstate alone
  // misses programmatic navigation, which is most SPA routing).
  function patchHistoryMethod(methodName) {
    const original = history[methodName];
    history[methodName] = function (...args) {
      const result = original.apply(this, args);
      sendEvent(EVENT_TYPES.NAVIGATION, {
        url: location.href,
        title: document.title,
        navType: "spa",
      });
      return result;
    };
  }
  patchHistoryMethod("pushState");
  patchHistoryMethod("replaceState");

  window.addEventListener("popstate", () => {
    sendEvent(EVENT_TYPES.NAVIGATION, {
      url: location.href,
      title: document.title,
      navType: "spa",
    });
  });

  // Title changes often accompany client-side route changes even without
  // history API calls — catch these too as a supplementary signal.
  const titleObserver = new MutationObserver(() => {
    sendEvent(EVENT_TYPES.NAVIGATION, {
      url: location.href,
      title: document.title,
      navType: "spa",
    });
  });
  const titleEl = document.querySelector("title");
  if (titleEl) {
    titleObserver.observe(titleEl, { childList: true });
  }
})();
