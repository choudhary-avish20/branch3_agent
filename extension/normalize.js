/**
 * normalize.js
 *
 * Cleans up a raw event log before it's saved/consumed downstream:
 *
 *  1. Collapses bursts of duplicate NAVIGATION events (same URL, fired
 *     within a short window) into a single entry. content.js deliberately
 *     uses three independent detection mechanisms (pushState/replaceState
 *     patch, popstate listener, <title> MutationObserver) to make sure SPA
 *     navigation isn't missed -- but for a single real navigation, this
 *     often means 2-5 near-simultaneous NAVIGATION events reach the log.
 *     That redundancy is fine for capture (better to over-detect than
 *     miss a route change) but noisy for anything downstream, so we
 *     collapse it here rather than in content.js.
 *
 *  2. Drops FOCUS events on elements that aren't genuinely interactive --
 *     e.g. a "Page is loading..." status placeholder that happens to be
 *     focusable but was never something the user intentionally clicked
 *     into. Kept narrow: only tags/roles that represent real controls
 *     survive.
 *
 * Deliberately kept separate from content.js: the recorder itself should
 * stay a faithful, unopinionated capture of what happened, and cleanup /
 * interpretation should be an independent, easily-iterable step -- if we
 * decide the dedupe window or the interactive-role list needs tuning
 * later, that shouldn't require touching capture logic at all.
 */

(function () {
  const NAVIGATION_DEDUPE_WINDOW_MS = 800;

  const INTERACTIVE_TAGS = new Set([
    "a",
    "button",
    "input",
    "textarea",
    "select",
  ]);
  const INTERACTIVE_ROLES = new Set([
    "button",
    "combobox",
    "option",
    "listbox",
    "checkbox",
    "radio",
    "tab",
    "menuitem",
    "menuitemcheckbox",
    "textbox",
    "link",
    "switch",
  ]);

  function isInteractiveElement(element) {
    if (!element) return false;
    if (INTERACTIVE_TAGS.has(element.tag)) return true;
    if (element.role && INTERACTIVE_ROLES.has(element.role)) return true;
    return false;
  }

  function dedupeNavigationBursts(events) {
    const result = [];
    let lastNav = null;

    for (const event of events) {
      if (event.type !== "navigation") {
        result.push(event);
        continue;
      }

      const isDuplicateOfLast =
        lastNav &&
        lastNav.payload.url === event.payload.url &&
        event.timestamp - lastNav.timestamp <= NAVIGATION_DEDUPE_WINDOW_MS;

      if (isDuplicateOfLast) {
        // Same real navigation, re-detected by a different mechanism.
        // Prefer whichever entry has a more complete (non-empty, and
        // different) title -- a transient "Page is loading..." title
        // loses to the real page title once it's available.
        if (
          event.payload.title &&
          event.payload.title !== lastNav.payload.title
        ) {
          const idx = result.lastIndexOf(lastNav);
          if (idx !== -1) result[idx] = event;
          lastNav = event;
        }
        continue; // drop this duplicate, don't push a second entry
      }

      result.push(event);
      lastNav = event;
    }

    return result;
  }

  function filterLowSignalFocusEvents(events) {
    return events.filter((event) => {
      if (event.type !== "focus") return true;
      return isInteractiveElement(event.payload.element);
    });
  }

  function sortByTimestamp(events) {
    // Events from different frames/tabs can reach background.js in a
    // slightly different arrival order than they actually happened in --
    // each event's own timestamp is still correct, but array order isn't
    // guaranteed to match it. Anything downstream that assumes array order
    // == chronological order (Stage 3's outline builder, video seeking,
    // etc.) needs this guaranteed, so we sort once here rather than making
    // every consumer re-derive it.
    return [...events].sort((a, b) => a.timestamp - b.timestamp);
  }

  function normalizeEventLog(events) {
    let normalized = events;
    normalized = sortByTimestamp(normalized);
    normalized = dedupeNavigationBursts(normalized);
    normalized = filterLowSignalFocusEvents(normalized);
    return normalized;
  }

  self.DemoRecorderNormalize = { normalizeEventLog };
})();
