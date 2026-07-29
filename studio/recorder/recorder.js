/**
 * recorder.js
 *
 * UI + capture logic for the recorder tab (recorder.html). This runs as a
 * normal extension tab, NOT a toolbar popup, and NOT relayed through an
 * offscreen document -- both of those were tried and hit real Chrome
 * limitations:
 *
 *  1. Toolbar popups auto-close the instant they lose focus, which killed
 *     the pending chooseDesktopMedia() callback the moment the native
 *     picker took focus.
 *  2. Offscreen documents can't reliably consume a streamId obtained by
 *     chooseDesktopMedia() in a DIFFERENT context -- this produced a
 *     persistent "AbortError: Error starting tab capture" regardless of
 *     which source type was selected.
 *
 * So: everything media-related (chooseDesktopMedia, getUserMedia,
 * MediaRecorder, triggering the download) happens directly in THIS script,
 * in the SAME tab/context, start to finish. background.js is only told
 * "recording started at time X" / "recording stopped" -- it never touches
 * media APIs itself. It still owns: broadcasting state to content scripts,
 * injecting content.js into already-open tabs, and buffering + saving the
 * event log.
 *
 * Practical implication: this recorder tab must stay open for the entire
 * duration of the recording (closing it stops capture, same as most
 * in-tab recording widgets). That's an intentional, reasonable trade-off,
 * not an oversight.
 */

const { MESSAGE_TYPES } = self.DemoRecorderSchema;

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("errorMsg");

let mediaRecorder = null;
let recordedChunks = [];
let combinedStream = null;
let audioContext = null;
let currentSessionId = null;

function generateSessionId() {
  // Time-prefixed so sessions sort chronologically in the downloads folder,
  // plus a short random suffix to avoid collisions if two recordings
  // somehow start in the same millisecond.
  const rand = Math.random().toString(36).slice(2, 8);
  return `session-${Date.now()}-${rand}`;
}

// ---- UI helpers --------------------------------------------------------------

function showError(message) {
  errorEl.textContent = message;
  errorEl.style.display = "block";
}

function clearError() {
  errorEl.style.display = "none";
  errorEl.textContent = "";
}

function setUIRecording(isRecording) {
  startBtn.style.display = isRecording ? "none" : "block";
  stopBtn.style.display = isRecording ? "block" : "none";
  statusEl.textContent = isRecording ? "Recording…" : "Idle";
}

// ---- Reflect current state on load ------------------------------------------
// (mostly relevant if this tab got reloaded while background still thinks a
// recording is active -- rare given capture now lives here, but harmless
// to keep for consistency)

chrome.runtime
  .sendMessage({ type: MESSAGE_TYPES.GET_RECORDING_STATE })
  .then((state) => {
    setUIRecording(!!(state && state.isRecording));
  });

// ---- Start recording ---------------------------------------------------------

startBtn.addEventListener("click", () => {
  clearError();
  statusEl.textContent = "Waiting for source selection…";

  // NOTE: "tab" intentionally excluded. See file header / prior debugging --
  // desktop capture streamIds have context restrictions that made tab-type
  // sources unreliable in this architecture during testing. Screen/window
  // sources are what's been verified to work.
  chrome.desktopCapture.chooseDesktopMedia(["screen", "window"], (streamId) => {
    if (!streamId) {
      statusEl.textContent = "Idle";
      return;
    }
    currentSessionId = generateSessionId();
    beginCapture(streamId).catch((err) => {
      showError("Failed to start recording: " + err);
      statusEl.textContent = "Idle";
      cleanupStreams();
    });
  });
});

async function beginCapture(streamId) {
  const desktopStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: "desktop",
        chromeMediaSourceId: streamId,
      },
    },
    video: {
      mandatory: {
        chromeMediaSource: "desktop",
        chromeMediaSourceId: streamId,
      },
    },
  });

  // Mic audio, requested separately. If denied, proceed with system audio
  // only rather than failing the whole recording.
  let micStream = null;
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    console.warn(
      "[recorder] Mic unavailable, continuing with system audio only:",
      err,
    );
  }

  combinedStream = buildCombinedStream(desktopStream, micStream);

  recordedChunks = [];
  mediaRecorder = new MediaRecorder(combinedStream, {
    mimeType: pickSupportedMimeType(),
  });
  mediaRecorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) recordedChunks.push(e.data);
  };
  mediaRecorder.onstop = handleRecordingStopped;

  // 1s chunks so a crash loses at most ~1s, not the whole recording.
  mediaRecorder.start(1000);

  const t0 = Date.now();

  // Tell background.js recording has begun (for content-script coordination
  // and event-log buffering) -- it does NOT touch media APIs itself.
  const response = await chrome.runtime.sendMessage({
    type: MESSAGE_TYPES.START_RECORDING,
    t0,
    sessionId: currentSessionId,
  });

  if (!response || !response.ok) {
    throw new Error(
      (response && response.error) ||
        "background.js failed to acknowledge start",
    );
  }

  setUIRecording(true);
}

function buildCombinedStream(desktopStream, micStream) {
  const videoTrack = desktopStream.getVideoTracks()[0];
  const desktopAudioTracks = desktopStream.getAudioTracks();

  if (!micStream && desktopAudioTracks.length === 0) {
    return new MediaStream([videoTrack]);
  }
  if (!micStream) {
    return new MediaStream([videoTrack, ...desktopAudioTracks]);
  }

  audioContext = new AudioContext();
  const destination = audioContext.createMediaStreamDestination();

  if (desktopAudioTracks.length > 0) {
    const desktopSource = audioContext.createMediaStreamSource(
      new MediaStream(desktopAudioTracks),
    );
    desktopSource.connect(destination);
  }
  const micSource = audioContext.createMediaStreamSource(micStream);
  micSource.connect(destination);

  const mixedAudioTrack = destination.stream.getAudioTracks()[0];
  return new MediaStream([videoTrack, mixedAudioTrack]);
}

function pickSupportedMimeType() {
  const candidates = [
    "video/webm;codecs=vp9,opus",
    "video/webm;codecs=vp8,opus",
    "video/webm",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function cleanupStreams() {
  if (combinedStream) {
    combinedStream.getTracks().forEach((t) => t.stop());
    combinedStream = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
}

// ---- Stop recording -----------------------------------------------------------

stopBtn.addEventListener("click", () => {
  clearError();
  statusEl.textContent = "Stopping…";

  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.stop(); // triggers handleRecordingStopped via onstop
  } else {
    // Nothing was actually recording -- just reset state/UI.
    finishStop();
  }
});

async function handleRecordingStopped() {
  const blob = new Blob(recordedChunks, { type: "video/webm" });
  const url = URL.createObjectURL(blob);

  // Same folder as the event log (see background.js's saveEventLog),
  // named after the sessionId shared at recording start -- this is what
  // actually pairs the two files, rather than two independently-generated
  // timestamps that never quite matched. Using chrome.downloads.download
  // (rather than the earlier hidden-<a> trick) because we already know it
  // reliably supports the "folder/filename" path structure -- the anchor
  // download attribute's subdirectory support is less consistently
  // documented behavior.
  const filename = `demo-recorder/${currentSessionId}/recording.webm`;

  try {
    await chrome.downloads.download({ url, filename, saveAs: false });
  } catch (err) {
    showError("Recording finished, but saving the video failed: " + err);
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  cleanupStreams();
  finishStop();
}

async function finishStop() {
  try {
    const response = await chrome.runtime.sendMessage({
      type: MESSAGE_TYPES.STOP_RECORDING,
    });
    if (!response || !response.ok) {
      showError(
        "Stopped, but background cleanup failed: " +
          (response && response.error),
      );
    }
  } catch (err) {
    showError("Stopped, but couldn't reach background script: " + err);
  }
  setUIRecording(false);
}
