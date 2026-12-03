const input = document.getElementById("image");
const preview = document.getElementById("preview");
const video = document.getElementById("camera");
const startButton = document.getElementById("start-camera");
const captureButton = document.getElementById("capture");
const stopButton = document.getElementById("stop-camera");
const message = document.getElementById("camera-message");

function showPreview(file) {
  if (!preview) {
    return;
  }
  if (!file) {
    preview.hidden = true;
    preview.removeAttribute("src");
    return;
  }
  preview.src = URL.createObjectURL(file);
  preview.alt = "Selected photo preview";
  preview.hidden = false;
}

function showMessage(text) {
  if (!message) {
    return;
  }
  message.textContent = text;
  message.hidden = !text;
}

function stopCamera() {
  const stream = video && video.srcObject;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    video.srcObject = null;
  }
  if (video) {
    video.hidden = true;
  }
  if (captureButton) {
    captureButton.hidden = true;
  }
  if (stopButton) {
    stopButton.hidden = true;
  }
}

if (input) {
  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    showPreview(file);
  });
}

if (startButton && video && input) {
  startButton.addEventListener("click", async () => {
    showMessage("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showMessage("Camera needs localhost or https.");
      return;
    }
    stopCamera();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user" },
        audio: false,
      });
      video.srcObject = stream;
      video.hidden = false;
      captureButton.hidden = false;
      stopButton.hidden = false;
    } catch (error) {
      showMessage("Camera permission was blocked.");
    }
  });
}

if (captureButton && video && input) {
  captureButton.addEventListener("click", () => {
    if (!video.videoWidth) {
      showMessage("The camera is not ready yet.");
      return;
    }
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) {
        showMessage("Could not capture a photo.");
        return;
      }
      const file = new File([blob], "capture.jpg", { type: "image/jpeg" });
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;
      showPreview(file);
      showMessage("");
    }, "image/jpeg");
  });
}

if (stopButton) {
  stopButton.addEventListener("click", () => {
    stopCamera();
    showMessage("");
  });
}