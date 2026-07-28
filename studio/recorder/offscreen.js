(function () {
  const { MESSAGE_TYPES } = self.DemoRecorderSchema;

  let mediaRecorder = null;
  let recordedChunks = [];
  let combinedStream = null;
  let audioContext = null;

  chrome.runtime.onMessage.addListener((message) => {
    if (message.type === MESSAGE_TYPES.OFFSCREEN_START) {
      startRecording(message.streamId).catch((err) => {
        console.error("[offscreen] Failed to start recording:", err);
      });
      return false;
    }
    if (message.type === MESSAGE_TYPES.OFFSCREEN_STOP) {
      stopRecording();
      return false;
    }
  });

  async function startRecording(streamId) {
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
    let micStream = null;
    try {
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      console.warn(
        "[offscreen] Mic unavailable, continuing with system audio only:",
        err,
      );
    }

    combinedStream = buildCombinedStream(desktopStream, micStream);

    recordedChunks = [];
    mediaRecorder = new MediaRecorder(combinedStream, {
      mimeType: pickSupportedMimeType(),
    });

    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) {
        recordedChunks.push(e.data);
      }
    };
    mediaRecorder.onstop = handleRecordingStopped;
    mediaRecorder.start(1000);

    chrome.runtime.sendMessage({
      type: MESSAGE_TYPES.OFFSCREEN_READY,
      startTime: Date.now(),
    });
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

  function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
      mediaRecorder.stop();
    }
    // Stop every track so the browser's "this tab/screen is being shared"
    // indicator actually goes away.
    if (combinedStream) {
      combinedStream.getTracks().forEach((track) => track.stop());
    }
  }

  function handleRecordingStopped() {
    const blob = new Blob(recordedChunks, { type: "video/webm" });
    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");
    a.href = url;
    a.download = `demo-recording-${Date.now()}.webm`;
    document.body.appendChild(a);
    a.click();
    a.remove();

    // Give the download a moment to actually start before revoking.
    setTimeout(() => URL.revokeObjectURL(url), 5000);

    if (audioContext) {
      audioContext.close();
      audioContext = null;
    }

    chrome.runtime.sendMessage({ type: MESSAGE_TYPES.RECORDING_COMPLETE });
  }
})();
