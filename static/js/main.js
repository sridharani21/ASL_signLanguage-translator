let video = document.getElementById('video');
let stream;
let sentence = '';
let currentModel = 'alphabet';
let lastTime = Date.now();

function setModel(model) {
  currentModel = model;
  sentence = '';
  document.getElementById('prediction').innerText = '';
  document.getElementById('translation').innerText = '';
}

async function startCamera() {
  await fetch('/start_camera');
  stream = await navigator.mediaDevices.getUserMedia({ video: true });
  video.srcObject = stream;
  video.play();
  console.log("Camera started");
  predictLoop();
}

async function stopCamera() {
  await fetch('/stop_camera');
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }
}

async function predictLoop() {
  if (!video.srcObject) return;

  let canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  let ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  let dataUrl = canvas.toDataURL('image/jpeg');
  let now = Date.now();

  if (now - lastTime > 3000) {
    lastTime = now;
    let lang = document.getElementById('lang').value;
    let res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl, type: currentModel, lang: lang })
    });

    let result = await res.json();
    console.log("Server response:", result);

    if (result.prediction) {
      document.getElementById('prediction').innerText = result.prediction;
      document.getElementById('translation').innerText = result.translated;

      if (currentModel === 'alphabet') sentence += result.prediction;
      else sentence = result.prediction;
    }
  }
  requestAnimationFrame(predictLoop);
}

function speakSentence() {
  fetch('/speak', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: sentence })
  });
}


function updateASLImages(sentence) {
    $.ajax({
        url: '/get_asl_images',
        method: 'POST',
        contentType: 'application/json',
        data: JSON.stringify({ letters: sentence }),
        success: function(data) {
            let container = $('#asl_images_container');
            container.empty();
            data.images.forEach(function(img_url) {
                let img = $('<img>').attr('src', img_url).css({width:'50px', height:'50px'});
                container.append(img);
            });
        }
    });
}

// Update ASL images whenever the sentence changes
setInterval(function() {
    let sentence = $('#asl_sentence').text();
    if (sentence !== "") {
        updateASLImages(sentence);
    } else {
        $('#asl_images_container').empty();
    }
}, 1000);


let recognition;
const micButton = document.getElementById('mic_button');

function initSpeechRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
        alert("Speech Recognition not supported in this browser. Use Chrome or Edge on HTTPS or localhost.");
        return null;
    }

    recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.lang = 'en-US';
    recognition.interimResults = false;

    recognition.onstart = function() {
        console.log("Listening...");
        micButton.innerText = "🎤 Listening...";
    };

    recognition.onend = function() {
        console.log("Stopped listening.");
        micButton.innerText = "🎤 Speak";
    };

    recognition.onresult = function(event) {
        let spokenLetter = event.results[0][0].transcript.trim().toUpperCase();
        if (spokenLetter.length > 1) spokenLetter = spokenLetter[0]; // only first char
        $('#letter_input').val(spokenLetter);
        displayASLImage(spokenLetter, 'input_asl_images');
    };

    recognition.onerror = function(event) {
        console.error("Speech recognition error:", event.error);
        micButton.innerText = "🎤 Speak";
    };

    return recognition;
}

// Initialize on page load
recognition = initSpeechRecognition();

// Mic button click
micButton.addEventListener('click', () => {
    if (recognition) {
        try {
            recognition.start();
        } catch (e) {
            console.error("Recognition start error:", e);
        }
    }
});
