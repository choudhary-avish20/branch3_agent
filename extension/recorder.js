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
let recordingStartedAt = null;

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
  recordingStartedAt = t0;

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

// ---- WebM duration metadata -------------------------------------------------
//
// Chrome's MediaRecorder commonly writes a valid, playable WebM with an
// unknown segment duration. Browsers can still play it, but ffprobe cannot
// reliably report its length later, which the Python editing pipeline needs.
// Add the standard EBML Info/Duration field before saving. This changes only
// container metadata -- it does not re-encode or otherwise alter the captured
// audio/video bytes.

const WEBM_IDS = {
  segment: [0x18, 0x53, 0x80, 0x67],
  info: [0x15, 0x49, 0xa9, 0x66],
  timecodeScale: [0x2a, 0xd7, 0xb1],
  duration: [0x44, 0x89],
};

function sameBytes(bytes, offset, expected) {
  return expected.every((value, i) => bytes[offset + i] === value);
}

function readVint(bytes, offset) {
  const first = bytes[offset];
  if (first === undefined || first === 0) return null;

  let length = 1;
  let mask = 0x80;
  while ((first & mask) === 0 && length <= 8) {
    mask >>= 1;
    length += 1;
  }
  if (length > 8 || offset + length > bytes.length) return null;

  let value = first & (mask - 1);
  for (let i = 1; i < length; i += 1) value = value * 256 + bytes[offset + i];
  const unknownValue = 2 ** (7 * length) - 1;
  return { length, value, unknown: value === unknownValue };
}

function writeVint(bytes, offset, value, length) {
  // We only alter an existing size field, so its encoded length is preserved.
  if (value >= 2 ** (7 * length) - 1) return false;
  for (let i = length - 1; i >= 0; i -= 1) {
    bytes[offset + i] = value & 0xff;
    value = Math.floor(value / 256);
  }
  bytes[offset] |= 1 << (8 - length);
  return true;
}

function readUnsigned(bytes, offset, length) {
  let value = 0;
  for (let i = 0; i < length; i += 1) value = value * 256 + bytes[offset + i];
  return value;
}

async function addDurationMetadata(blob, durationMs) {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let segmentStart = -1;
  let segmentEnd = bytes.length;

  // Locate the Segment among the top-level EBML elements.
  for (let cursor = 0; cursor < bytes.length;) {
    const idLength = readVint(bytes, cursor);
    if (!idLength) return blob;
    const idEnd = cursor + idLength.length;
    const size = readVint(bytes, idEnd);
    if (!size) return blob;
    const payloadStart = idEnd + size.length;
    if (sameBytes(bytes, cursor, WEBM_IDS.segment)) {
      segmentStart = payloadStart;
      if (!size.unknown) segmentEnd = payloadStart + size.value;
      break;
    }
    if (size.unknown) return blob;
    cursor = payloadStart + size.value;
  }
  if (segmentStart < 0 || segmentEnd > bytes.length) return blob;

  // Locate Info and its TimecodeScale (WebM's default is 1,000,000 ns).
  let info = null;
  for (let cursor = segmentStart; cursor < segmentEnd;) {
    const id = readVint(bytes, cursor);
    if (!id) return blob;
    const idEnd = cursor + id.length;
    const size = readVint(bytes, idEnd);
    if (!size || size.unknown) return blob;
    const payloadStart = idEnd + size.length;
    const payloadEnd = payloadStart + size.value;
    if (payloadEnd > segmentEnd) return blob;
    if (sameBytes(bytes, cursor, WEBM_IDS.info)) {
      info = { sizeOffset: idEnd, sizeLength: size.length, payloadStart, payloadEnd, size: size.value };
      break;
    }
    cursor = payloadEnd;
  }
  if (!info) return blob;

  let timecodeScale = 1000000;
  for (let cursor = info.payloadStart; cursor < info.payloadEnd;) {
    const id = readVint(bytes, cursor);
    if (!id) return blob;
    const idEnd = cursor + id.length;
    const size = readVint(bytes, idEnd);
    if (!size || size.unknown) return blob;
    const payloadStart = idEnd + size.length;
    const payloadEnd = payloadStart + size.value;
    if (payloadEnd > info.payloadEnd) return blob;
    if (sameBytes(bytes, cursor, WEBM_IDS.timecodeScale)) {
      timecodeScale = readUnsigned(bytes, payloadStart, size.value);
    }
    cursor = payloadEnd;
  }
  if (!Number.isFinite(timecodeScale) || timecodeScale <= 0) return blob;

  // Duration is a Float64 in Segment timecode units. An 11-byte addition
  // (ID + EBML size + Float64) fits the usual one-byte Info-size field; if a
  // recording uses an unusual layout where it does not, retain the original.
  const durationElement = new Uint8Array(11);
  durationElement.set(WEBM_IDS.duration, 0);
  durationElement[2] = 0x88; // EBML VINT: payload length 8
  new DataView(durationElement.buffer).setFloat64(3, (durationMs * 1000000) / timecodeScale, false);
  if (info.payloadEnd - info.payloadStart + durationElement.length >= 2 ** (7 * info.sizeLength) - 1) return blob;

  const output = new Uint8Array(bytes.length + durationElement.length);
  output.set(bytes.subarray(0, info.payloadEnd));
  output.set(durationElement, info.payloadEnd);
  output.set(bytes.subarray(info.payloadEnd), info.payloadEnd + durationElement.length);
  if (!writeVint(output, info.sizeOffset, info.size + durationElement.length, info.sizeLength)) return blob;
  return new Blob([output], { type: blob.type });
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
  const rawBlob = new Blob(recordedChunks, { type: "video/webm" });
  const elapsedMs = recordingStartedAt ? Date.now() - recordingStartedAt : 0;
  let blob = rawBlob;
  if (elapsedMs > 0) {
    try {
      blob = await addDurationMetadata(rawBlob, elapsedMs);
    } catch (err) {
      // A recording should never be lost just because metadata enrichment
      // failed; preserve the established download behavior as the fallback.
      console.warn("[recorder] Could not add WebM duration metadata:", err);
    }
  }
  const url = URL.createObjectURL(blob);

  const filename = `sessions/${currentSessionId}/recording.webm`;

  try {
    await chrome.downloads.download({ url, filename, saveAs: false });
  } catch (err) {
    showError("Recording finished, but saving the video failed: " + err);
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  cleanupStreams();
  recordingStartedAt = null;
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
