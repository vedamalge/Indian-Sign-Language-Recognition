// ==========================================
// DOM ELEMENTS
// ==========================================

const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const labelElem = document.getElementById("label");
const confElem = document.getElementById("confidence");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");

const cameraScreen = document.querySelector(".camera-screen");
const cameraPlaceholder = document.querySelector(".camera-placeholder");
const cameraIndicator = document.querySelector(".camera-indicator");
const predictionBox = document.querySelector(".prediction-box");


// ==========================================
// DETECTION VARIABLES
// ==========================================

let detecting = false;
let intervalId = null;
let stream = null;
let isProcessing = false;

// Confidence threshold is used only for speech.
// All valid model predictions are displayed.
const SPEECH_CONFIDENCE_THRESHOLD = 0.65;

// Prevent repeated error notifications.
let lastErrorMessage = "";
let lastErrorTime = 0;


// ==========================================
// TEXT-TO-SPEECH VARIABLES
// ==========================================

let speechEnabled = true;
let previousGesture = "";


// ==========================================
// TEXT-TO-SPEECH BUTTON
// ==========================================

const speechBtn = document.createElement("button");

speechBtn.type = "button";
speechBtn.className = "detection-start-btn";
speechBtn.innerHTML = '<i class="fas fa-volume-up"></i> Voice: ON';
speechBtn.style.marginLeft = "10px";
speechBtn.setAttribute("aria-pressed", "true");

if (stopBtn && stopBtn.parentElement) {
    stopBtn.insertAdjacentElement("afterend", speechBtn);
}

speechBtn.addEventListener("click", () => {

    speechEnabled = !speechEnabled;

    if (!speechEnabled) {

        if ("speechSynthesis" in window) {
            window.speechSynthesis.cancel();
        }

        speechBtn.innerHTML =
            '<i class="fas fa-volume-mute"></i> Voice: OFF';

        speechBtn.setAttribute("aria-pressed", "false");

    } else {

        speechBtn.innerHTML =
            '<i class="fas fa-volume-up"></i> Voice: ON';

        speechBtn.setAttribute("aria-pressed", "true");
    }
});


// ==========================================
// SPEAK RECOGNIZED GESTURE
// ==========================================

function speakGesture(gesture) {

    if (
        !speechEnabled ||
        !("speechSynthesis" in window) ||
        !gesture
    ) {
        return;
    }

    window.speechSynthesis.cancel();

    const speech = new SpeechSynthesisUtterance(gesture);

    speech.lang = "en-IN";
    speech.rate = 0.9;
    speech.pitch = 1;
    speech.volume = 1;

    const voices = window.speechSynthesis.getVoices();

    const indianVoice = voices.find(voice =>
        voice.lang.toLowerCase() === "en-in"
    );

    if (indianVoice) {
        speech.voice = indianVoice;
    }

    window.speechSynthesis.speak(speech);
}


// ==========================================
// RESET SPEECH STATE
// ==========================================

function resetSpeechState() {

    previousGesture = "";

}


// ==========================================
// LOADING INDICATOR
// ==========================================

const loadingIndicator = document.createElement("div");

loadingIndicator.className = "loading-indicator";

loadingIndicator.innerHTML = `
    <i class="fas fa-spinner fa-spin"></i>
    <p>Initializing camera...</p>
`;

if (cameraScreen) {
    cameraScreen.appendChild(loadingIndicator);
}


// ==========================================
// NOTIFICATION SYSTEM
// ==========================================

function showNotification(message, type = "info") {

    const notification = document.createElement("div");

    notification.className = `notification ${type}`;

    notification.innerHTML = `
        <div class="notification-content">
            <i class="fas ${
                type === "error"
                    ? "fa-exclamation-circle"
                    : "fa-info-circle"
            }"></i>
            <p></p>
        </div>

        <button class="notification-close" type="button">
            <i class="fas fa-times"></i>
        </button>
    `;

    notification.querySelector("p").textContent = message;

    document.body.appendChild(notification);

    setTimeout(() => {
        notification.classList.add("show");
    }, 10);

    const timeout = setTimeout(() => {
        dismissNotification(notification);
    }, 5000);

    notification
        .querySelector(".notification-close")
        .addEventListener("click", () => {
            clearTimeout(timeout);
            dismissNotification(notification);
        });
}


function dismissNotification(notification) {

    notification.classList.remove("show");

    setTimeout(() => {
        notification.remove();
    }, 300);
}


// ==========================================
// CAMERA STATUS
// ==========================================

function updateCameraStatus(status) {

    if (!cameraIndicator) return;

    if (status === "active") {

        cameraIndicator.innerHTML = `
            <i class="fas fa-circle"></i> Camera Active
        `;

        cameraIndicator.style.color = "var(--success)";

    } else if (status === "error") {

        cameraIndicator.innerHTML = `
            <i class="fas fa-circle"></i> Camera Error
        `;

        cameraIndicator.style.color = "var(--error)";

    } else {

        cameraIndicator.innerHTML = `
            <i class="fas fa-circle"></i> Ready
        `;

        cameraIndicator.style.color = "var(--success)";
    }
}


// ==========================================
// START CAMERA
// ==========================================

async function startCamera() {

    if (
        !navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia
    ) {

        if (loadingIndicator) {
            loadingIndicator.style.display = "none";
        }

        updateCameraStatus("error");

        showNotification(
            "Your browser does not support camera access. Please use HTTPS or localhost.",
            "error"
        );

        return;
    }

    try {

        if (loadingIndicator) {
            loadingIndicator.style.display = "flex";
        }

        stream = await navigator.mediaDevices.getUserMedia({

            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },

            audio: false
        });

        video.srcObject = stream;

        await video.play();

        if (loadingIndicator) {
            loadingIndicator.style.display = "none";
        }

        if (cameraPlaceholder) {
            cameraPlaceholder.style.display = "none";
        }

        updateCameraStatus("active");

        showNotification(
            "Camera connected successfully.",
            "info"
        );

    } catch (error) {

        console.error("Camera error:", error);

        if (loadingIndicator) {
            loadingIndicator.style.display = "none";
        }

        updateCameraStatus("error");

        let message = "Unable to access the camera.";

        if (error.name === "NotAllowedError") {

            message =
                "Camera permission was denied. Please allow camera access in your browser.";

        } else if (error.name === "NotFoundError") {

            message = "No camera was found on this device.";

        } else if (error.name === "NotReadableError") {

            message =
                "Your camera may already be in use by another application.";
        }

        showNotification(message, "error");
    }
}


// ==========================================
// STOP CAMERA
// ==========================================

function stopCamera() {

    if (stream) {

        stream.getTracks().forEach(track => {
            track.stop();
        });

        stream = null;
    }

    if (video) {
        video.srcObject = null;
    }

    if (cameraPlaceholder) {
        cameraPlaceholder.style.display = "flex";
    }

    updateCameraStatus("ready");
}


// ==========================================
// UPDATE PREDICTION DISPLAY
// ==========================================

function updatePrediction(label, confidence) {

    labelElem.textContent = label;
    confElem.textContent = confidence;

    if (predictionBox) {

        predictionBox.style.borderLeft = "none";

        predictionBox.classList.remove("error");
    }
}


// ==========================================
// HANDLE MODEL PREDICTION
// ==========================================

function handlePrediction(gesture, confidence) {

    // Display the latest model prediction immediately.
    updatePrediction(
        gesture,
        (confidence * 100).toFixed(1) + "%"
    );

    // Speak only when confidence is sufficiently high.
    if (confidence >= SPEECH_CONFIDENCE_THRESHOLD) {

        // Speak only when the predicted gesture changes.
        if (previousGesture !== gesture) {

            speakGesture(gesture);

            previousGesture = gesture;
        }

    } else {

        // Do not repeatedly speak low-confidence predictions.
        previousGesture = "";
    }
}


// ==========================================
// CAPTURE FRAME AND PREDICT
// ==========================================

async function captureAndPredict() {

    if (
        !detecting ||
        isProcessing ||
        !video.videoWidth ||
        !video.videoHeight
    ) {
        return;
    }

    isProcessing = true;

    try {

        const context = canvas.getContext("2d");

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        // Mirror the webcam frame.
        context.save();

        context.translate(canvas.width, 0);
        context.scale(-1, 1);

        context.drawImage(
            video,
            0,
            0,
            canvas.width,
            canvas.height
        );

        context.restore();

        // Convert frame to JPEG.
        const imageData = canvas.toDataURL(
            "image/jpeg",
            0.8
        );

        // Send frame to Flask prediction API.
        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                image: imageData,

                session_id: "webcam-session"
            })
        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.error || "Prediction failed."
            );
        }

        // Handle recognized gesture.
        if (
            data.label &&
            data.label !== "No Hand Detected"
        ) {

            const confidence = Number(data.confidence);

            if (
                !Number.isFinite(confidence) ||
                confidence < 0 ||
                confidence > 1
            ) {
                throw new Error(
                    "Invalid prediction confidence received."
                );
            }

            handlePrediction(
                data.label,
                confidence
            );

        } else {

            // No hand detected.
            resetSpeechState();

            updatePrediction(
                "No Hand Detected",
                "---"
            );
        }

    } catch (error) {

        console.error("Prediction error:", error);

        const now = Date.now();

        // Avoid displaying the same error repeatedly.
        if (
            error.message !== lastErrorMessage ||
            now - lastErrorTime > 5000
        ) {

            showNotification(
                error.message || "Unable to get prediction.",
                "error"
            );

            lastErrorMessage = error.message;
            lastErrorTime = now;
        }

    } finally {

        isProcessing = false;
    }
}


// ==========================================
// START DETECTION
// ==========================================

function startDetection() {

    if (!stream) {

        showNotification(
            "Camera is not available. Please check camera permissions.",
            "error"
        );

        return;
    }

    if (detecting) return;

    detecting = true;

    resetSpeechState();

    startBtn.style.display = "none";
    stopBtn.style.display = "inline-flex";

    updatePrediction("---", "---");

    showNotification(
        "Sign detection started.",
        "info"
    );

    captureAndPredict();

    intervalId = setInterval(
        captureAndPredict,
        700
    );
}


// ==========================================
// STOP DETECTION
// ==========================================

function stopDetection() {

    detecting = false;

    if (intervalId !== null) {

        clearInterval(intervalId);

        intervalId = null;
    }

    if ("speechSynthesis" in window) {
        window.speechSynthesis.cancel();
    }

    resetSpeechState();

    startBtn.style.display = "inline-flex";
    stopBtn.style.display = "none";

    updatePrediction("---", "---");

    showNotification(
        "Sign detection stopped.",
        "info"
    );
}


// ==========================================
// BUTTON EVENTS
// ==========================================

startBtn.addEventListener(
    "click",
    startDetection
);

stopBtn.addEventListener(
    "click",
    stopDetection
);


// ==========================================
// PAUSE WHEN PAGE IS HIDDEN
// ==========================================

document.addEventListener(
    "visibilitychange",
    () => {

        if (document.hidden && detecting) {

            stopDetection();

            showNotification(
                "Detection paused because the page is not visible.",
                "info"
            );
        }
    }
);


// ==========================================
// CLEAN UP WHEN LEAVING PAGE
// ==========================================

window.addEventListener(
    "beforeunload",
    () => {

        detecting = false;

        if (intervalId !== null) {
            clearInterval(intervalId);
        }

        if ("speechSynthesis" in window) {
            window.speechSynthesis.cancel();
        }

        stopCamera();
    }
);


// ==========================================
// INITIALIZE
// ==========================================

startBtn.disabled = false;
stopBtn.style.display = "none";

startCamera();