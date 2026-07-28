/**
 * background.js (MV3 service worker)
 *
 * Responsibilities:
 *  1. Own the single source of truth for recording state (isRecording, t0).
 *  2. Create/manage the offscreen document that does the actual MediaRecorder
 *     work (service workers cannot use getUserMedia/getDisplayMedia directly).
 *  3. Relay start/stop commands between popup.js <-> offscreen.js.
 *  4. Receive LOG_EVENT messages from content scripts in every tab, buffer
 *     them in memory, and save the full event log as JSON on stop.
 *  5. Broadcast RECORDING_STARTED / RECORDING_STOPPED to every tab so content
 *     scripts know whether to start/stop logging.
 *
 * KNOWN v1 LIMITATION: the event buffer lives in memory (`state.events`).
 * MV3 service workers can be killed after ~30s of inactivity, which WOULD
 * lose this buffer -- but incoming LOG_EVENT messages reset the idle timer,
 * so in practice an actively-narrated demo keeps the worker alive. If this
 * becomes a real problem in testing (e.g. long silent pauses), the fix is
 * to flush `state.events` to chrome.storage.local incrementally instead of
 * holding them purely in memory. Flagging now rather than over-building
 * for a problem we haven't confirmed yet.
 */

importScripts("schema.js");
const { MESSAGE_TYPES } = self.DemoRecorderSchema;

const OFFSCREEN_DOCUMENT_PATH = "offscreen.html";

// ---- In-memory recording state ---------------------------------------------

let state = {
  isRecording: false,
  t0: null, // epoch ms, established when offscreen confirms MediaRecorder actually started
  events: [],
};

// ---- Offscreen document lifecycle ------------------------------------------

async function hasOffscreenDocument() {
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
  });
  return contexts.length > 0;
}

async function ensureOffscreenDocument() {
  if (await hasOffscreenDocument()) return;
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_DOCUMENT_PATH,
    reasons: ["USER_MEDIA"],
    justification: "Recording screen + mic via MediaRecorder for demo capture.",
  });
}

async function closeOffscreenDocumentIfExists() {
  if (await hasOffscreenDocument()) {
    await chrome.offscreen.closeDocument();
  }
}

// ---- Broadcast helpers ------------------------------------------------------

async function broadcastToAllTabs(message) {
  const tabs = await chrome.tabs.query({});
  for (const tab of tabs) {
    if (!tab.id) continue;
    // Omitting frameId sends to every frame in the tab (top + same-origin
    // iframes), which is what we want since content.js is injected all_frames.
    chrome.tabs.sendMessage(tab.id, message).catch(() => {
      // Expected for tabs where content scripts can't run (chrome://, the
      // Web Store, PDF viewer, etc.) -- safe to ignore.
    });
  }
}

// ---- Save event log to disk -------------------------------------------------

async function saveEventLog(events) {
  const json = JSON.stringify(events, null, 2);
  // Service workers can't use URL.createObjectURL reliably in all Chrome
  // versions, so we base64-encode into a data URL instead -- fine for the
  // JSON sizes we're dealing with in a prototype.
  const base64 = btoa(unescape(encodeURIComponent(json)));
  const dataUrl = `data:application/json;base64,${base64}`;
  const filename = `demo-recorder/event-log-${Date.now()}.json`;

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
      return false; // synchronous response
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
      // message.streamId comes from recorder.js, which called
      // chrome.desktopCapture.chooseDesktopMedia() from a real tab context
      // (required for the picker to actually show -- see recorder.js header
      // comment for why this can't be called from here instead).
      handleStartRecording(message.streamId)
        .then(() => sendResponse({ ok: true }))
        .catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true; // async response
    }

    case MESSAGE_TYPES.STOP_RECORDING: {
      handleStopRecording()
        .then(() => sendResponse({ ok: true }))
        .catch((err) => sendResponse({ ok: false, error: String(err) }));
      return true; // async response
    }

    // offscreen.js confirms MediaRecorder actually started, giving us the
    // real t0 (avoids drift from permission-dialog delay). We correct our
    // state and rebroadcast so every content script re-anchors to the same
    // corrected t0.
    case MESSAGE_TYPES.OFFSCREEN_READY: {
      const drift = message.startTime - state.t0;
      if (Math.abs(drift) > 50) {
        console.log(
          `[background] Correcting t0 by ${drift}ms based on actual recording start.`,
        );
      }
      state.t0 = message.startTime;
      broadcastToAllTabs({
        type: MESSAGE_TYPES.RECORDING_STARTED,
        t0: state.t0,
      });
      return false;
    }

    case MESSAGE_TYPES.RECORDING_COMPLETE: {
      handleRecordingComplete();
      return false;
    }

    default:
      return false;
  }
});

// ---- Active content script injection ---------------------------------------
//
// The manifest's declarative content_scripts entry only injects into pages
// that load AFTER the extension (re)loads. Any tab that was already open
// before that never gets content.js at all -- a very easy thing to trip over
// during development (reload the extension, then switch to an old tab to
// test, and get zero events with no error anywhere). Rather than relying on
// "remember to refresh your tabs first," we actively inject into every open
// tab the moment recording starts.

async function injectContentScriptIntoAllTabs() {
  const tabs = await chrome.tabs.query({});
  for (const tab of tabs) {
    if (!tab.id || !tab.url) continue;
    // Skip schemes executeScript can't target anyway (chrome://, the Web
    // Store, etc.) -- these would just throw and are safe to ignore.
    if (!/^https?:\/\//.test(tab.url)) continue;

    try {
      await chrome.scripting.executeScript({
        target: { tabId: tab.id, allFrames: true },
        files: ["schema.js", "content.js"],
      });
    } catch (err) {
      // Some frames within an otherwise-valid tab can still reject (e.g.
      // cross-origin iframes, PDF viewers embedded in a page) -- log and
      // move on rather than failing the whole recording start.
      console.warn(`[background] Could not inject into tab ${tab.id}:`, err);
    }
  }
}

async function handleStartRecording(streamId) {
  await ensureOffscreenDocument();

  state.events = [];
  state.isRecording = true;
  state.t0 = Date.now(); // best-effort; refined once offscreen confirms actual start

  // Make sure every already-open tab actually has content.js running before
  // we tell everyone recording has started.
  await injectContentScriptIntoAllTabs();

  // Tell offscreen doc to begin capturing with the given desktop stream id.
  await chrome.runtime.sendMessage({
    type: MESSAGE_TYPES.OFFSCREEN_START,
    streamId,
  });

  // Let every content script in every tab know recording has begun.
  await broadcastToAllTabs({
    type: MESSAGE_TYPES.RECORDING_STARTED,
    t0: state.t0,
  });
}

async function handleStopRecording() {
  await chrome.runtime.sendMessage({ type: MESSAGE_TYPES.OFFSCREEN_STOP });

  await broadcastToAllTabs({ type: MESSAGE_TYPES.RECORDING_STOPPED });

  await saveEventLog(state.events);

  state.isRecording = false;
  state.t0 = null;
  state.events = [];

  await closeOffscreenDocumentIfExists();
}

function handleRecordingComplete() {
  // offscreen.js has already triggered the video file download itself
  // (see offscreen.js) -- this handler exists as a hook for anything
  // background needs to do once the video is finalized (e.g. later:
  // kicking off an upload to a backend instead of a local download).
  console.log("[background] Recording complete, video saved by offscreen doc.");
}

// ---- Toolbar icon click: open (or focus) the recorder tab -------------------
// No default_popup is set in the manifest, so clicking the toolbar icon
// fires this instead. We open recorder.html as a normal tab rather than a
// popup -- see recorder.js header comment for why.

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
