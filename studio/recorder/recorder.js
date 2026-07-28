/**
 * recorder.js
 *
 * UI logic for the recorder tab (recorder.html). This runs as a normal
 * extension tab, NOT a toolbar popup -- deliberately, for two reasons:
 *
 *  1. chrome.desktopCapture.chooseDesktopMedia() needs a genuine foreground
 *     window/tab context to anchor its picker UI to. Calling it from a
 *     service worker (no window at all) causes it to silently resolve with
 *     an empty streamId instead of showing the picker.
 *  2. Toolbar popups auto-close the instant they lose focus -- and the
 *     native picker taking focus would kill the popup (and its pending
 *     callback) before a real tab-based UI has that problem, since normal
 *     tabs don't auto-close on blur.
 *
 * So: this tab calls chooseDesktopMedia() directly (real user gesture, real
 * window context), then hands the resulting streamId to background.js to
 * kick off the actual recording.
 */

const { MESSAGE_TYPES } = self.DemoRecorderSchema;

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("errorMsg");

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

chrome.runtime
  .sendMessage({ type: MESSAGE_TYPES.GET_RECORDING_STATE })
  .then((state) => {
    setUIRecording(!!(state && state.isRecording));
  });

// ---- Start recording ---------------------------------------------------------

startBtn.addEventListener("click", () => {
  clearError();
  statusEl.textContent = "Waiting for source selection…";

  chrome.desktopCapture.chooseDesktopMedia(
    ["screen", "window", "tab"],
    (streamId) => {
      if (!streamId) {
        // User closed the picker without choosing a source.
        statusEl.textContent = "Idle";
        return;
      }

      chrome.runtime
        .sendMessage({ type: MESSAGE_TYPES.START_RECORDING, streamId })
        .then((response) => {
          if (response && response.ok) {
            setUIRecording(true);
          } else {
            showError("Failed to start: " + (response && response.error));
            statusEl.textContent = "Idle";
          }
        })
        .catch((err) => {
          showError("Failed to reach background script: " + err);
          statusEl.textContent = "Idle";
        });
    },
  );
});

// ---- Stop recording -----------------------------------------------------------

stopBtn.addEventListener("click", () => {
  clearError();
  statusEl.textContent = "Stopping…";

  chrome.runtime
    .sendMessage({ type: MESSAGE_TYPES.STOP_RECORDING })
    .then((response) => {
      if (response && response.ok) {
        setUIRecording(false);
      } else {
        showError("Failed to stop cleanly: " + (response && response.error));
        setUIRecording(false);
      }
    })
    .catch((err) => {
      showError("Failed to reach background script: " + err);
      setUIRecording(false);
    });
});
