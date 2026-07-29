/**
 * background.js (MV3 service worker)
 *
 * Responsibilities (deliberately narrow -- see recorder.js header for why
 * media capture does NOT happen here or in an offscreen document):
 *  1. Own the single source of truth for recording state (isRecording, t0).
 *     t0 is reported directly by recorder.js, which knows the exact moment
 *     its own MediaRecorder started -- no cross-context timing correction
 *     needed anymore.
 *  2. Actively inject content.js into every already-open tab when recording
 *     starts (the manifest's declarative content_scripts only covers tabs
 *     that load AFTER an extension reload -- see injectContentScriptIntoAllTabs).
 *  3. Receive LOG_EVENT messages from content scripts in every tab, buffer
 *     them in memory, and save the full event log as JSON on stop.
 *  4. Broadcast RECORDING_STARTED / RECORDING_STOPPED to every tab.
 *  5. Open (or focus) the recorder tab when the toolbar icon is clicked.
 *
 * KNOWN v1 LIMITATION: the event buffer lives in memory (`state.events`).
 * MV3 service workers can be killed after ~30s of inactivity -- but
 * incoming LOG_EVENT messages reset the idle timer, so in practice an
 * actively-narrated demo keeps the worker alive. If long silent pauses
 * turn out to be a real problem in testing, the fix is to flush
 * `state.events` to chrome.storage.local incrementally instead of holding
 * them purely in memory.
 */

importScripts("schema.js", "normalize.js");
const { MESSAGE_TYPES } = self.DemoRecorderSchema;

// ---- In-memory recording state ---------------------------------------------

let state = {
  isRecording: false,
  t0: null,
  sessionId: null,
  events: [],
};

// ---- Active content script injection ---------------------------------------
//
// The manifest's declarative content_scripts entry only injects into pages
// that load AFTER the extension (re)loads. Any tab that was already open
// before that never gets content.js at all. Rather than relying on
// "remember to refresh your tabs first," we actively inject into every open
// tab the moment recording starts.

async function injectContentScriptIntoAllTabs() {
  const tabs = await chrome.tabs.query({});
  for (const tab of tabs) {
    if (!tab.id || !tab.url) continue;
    if (!/^https?:\/\//.test(tab.url)) continue; // skip chrome://, Web Store, etc.

    try {
      await chrome.scripting.executeScript({
        target: { tabId: tab.id, allFrames: true },
        files: ["schema.js", "content.js"],
      });
    } catch (err) {
      console.warn(`[background] Could not inject into tab ${tab.id}:`, err);
    }
  }
}

// ---- Broadcast helpers ------------------------------------------------------

async function broadcastToAllTabs(message) {
  const tabs = await chrome.tabs.query({});
  for (const tab of tabs) {
    if (!tab.id) continue;
    chrome.tabs.sendMessage(tab.id, message).catch(() => {
      // Expected for tabs where content scripts can't run -- safe to ignore.
    });
  }
}

// ---- Save event log to disk -------------------------------------------------

async function saveEventLog(events, sessionId) {
  const json = JSON.stringify(events, null, 2);
  const base64 = btoa(unescape(encodeURIComponent(json)));
  const dataUrl = `data:application/json;base64,${base64}`;
  // Same folder as the video (see recorder.js), named after the shared
  // sessionId, so the two files are programmatically pairable downstream
  // instead of relying on two independently-generated timestamps that
  // never quite match.
  const filename = `demo-recorder/${sessionId}/event-log.json`;

  await chrome.downloads.download({
    url: dataUrl,
    filename,
    saveAs: false,
  });
}

// ---- Message handling --------------------------------------------------------

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  switch (message.type) {
    case MESSAGE_TYPES.GET_RECORDING_STATE: {
      sendResponse({ isRecording: state.isRecording, t0: state.t0 });
      return false;
    }

    case MESSAGE_TYPES.LOG_EVENT: {
      if (state.isRecording) {
        state.events.push(message.event);
        console.log(
          "[background] Logged event:",
          message.event.type,
          message.event,
        );
      }
      return false;
    }

    case MESSAGE_TYPES.START_RECORDING: {
      // message.t0 and message.sessionId come from recorder.js -- t0 is the
      // exact moment ITS MediaRecorder started; sessionId is shared with
      // the video filename so the two files can be paired downstream.
      handleStartRecording(message.t0, message.sessionId)
        .then(() => sendResponse({ ok: true }))
        .catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true;
    }

    case MESSAGE_TYPES.STOP_RECORDING: {
      handleStopRecording()
        .then(() => sendResponse({ ok: true }))
        .catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true;
    }

    default:
      return false;
  }
});

async function handleStartRecording(t0, sessionId) {
  state.events = [];
  state.isRecording = true;
  state.t0 = t0;
  state.sessionId = sessionId;

  await injectContentScriptIntoAllTabs();

  await broadcastToAllTabs({
    type: MESSAGE_TYPES.RECORDING_STARTED,
    t0: state.t0,
  });
}

async function handleStopRecording() {
  await broadcastToAllTabs({ type: MESSAGE_TYPES.RECORDING_STOPPED });

  const normalized = self.DemoRecorderNormalize.normalizeEventLog(state.events);
  console.log(
    `[background] Normalized event log: ${state.events.length} -> ${normalized.length} events`,
  );
  await saveEventLog(normalized, state.sessionId);

  state.isRecording = false;
  state.t0 = null;
  state.sessionId = null;
  state.events = [];
}

// ---- Toolbar icon click: open (or focus) the recorder tab -------------------
// No default_popup is set in the manifest, so clicking the toolbar icon
// fires this instead.

chrome.action.onClicked.addListener(async () => {
  const recorderUrl = chrome.runtime.getURL("recorder.html");
  const existing = await chrome.tabs.query({ url: recorderUrl });

  if (existing.length > 0) {
    await chrome.tabs.update(existing[0].id, { active: true });
    await chrome.windows.update(existing[0].windowId, { focused: true });
  } else {
    await chrome.tabs.create({ url: recorderUrl });
  }
});
