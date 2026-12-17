var fileInput = document.getElementById("file");
var drop = document.getElementById("drop");
var beforeImg = document.getElementById("before");
var afterImg = document.getElementById("after");
var downloadLink = document.getElementById("download");
var statusText = document.getElementById("status");
var goBtn = document.getElementById("go");
var addNoiseBtn = document.getElementById("addNoise");
var resetBtn = document.getElementById("resetImg");
var sharpSlider = document.getElementById("sharp");
var sigmaSlider = document.getElementById("sigma");

var originalFile = null;   // what the user picked
var currentBlob = null;    // what will be sent (original or noise-added)

function setStatus(text, isError) {
  statusText.textContent = text;
  statusText.className = isError ? "error" : "";
}

function showInput(blob) {
  currentBlob = blob;
  beforeImg.src = URL.createObjectURL(blob);
  afterImg.removeAttribute("src");
  downloadLink.hidden = true;
}

function loadFile(file) {
  if (!file || file.type.indexOf("image/") !== 0) {
    setStatus("Please choose an image file.", true);
    return;
  }
  originalFile = file;
  showInput(file);
  goBtn.disabled = false;
  addNoiseBtn.disabled = false;
  resetBtn.disabled = false;
  setStatus("Image loaded.", false);
}

drop.addEventListener("click", function () { fileInput.click(); });
fileInput.addEventListener("change", function () { loadFile(fileInput.files[0]); });
drop.addEventListener("dragover", function (e) { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", function () { drop.classList.remove("over"); });
drop.addEventListener("drop", function (e) {
  e.preventDefault();
  drop.classList.remove("over");
  loadFile(e.dataTransfer.files[0]);
});

sharpSlider.addEventListener("input", function () {
  document.getElementById("sharpVal").textContent = sharpSlider.value;
});
sigmaSlider.addEventListener("input", function () {
  document.getElementById("sigmaVal").textContent = sigmaSlider.value;
});

// random number with normal distribution (Box-Muller)
function randn() {
  var u = 1 - Math.random();
  var v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

addNoiseBtn.addEventListener("click", function () {
  var img = new Image();
  img.onload = function () {
    var scale = Math.min(1, 1600 / Math.max(img.width, img.height));
    var w = Math.max(1, Math.round(img.width * scale));
    var h = Math.max(1, Math.round(img.height * scale));
    var canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    var ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);
    var data = ctx.getImageData(0, 0, w, h);
    var sigma = parseFloat(sigmaSlider.value);
    for (var i = 0; i < data.data.length; i += 4) {
      for (var c = 0; c < 3; c++) {
        var v = data.data[i + c] + randn() * sigma;
        data.data[i + c] = Math.max(0, Math.min(255, v));
      }
    }
    ctx.putImageData(data, 0, 0);
    canvas.toBlob(function (blob) {
      showInput(blob);
      setStatus("Test noise added (sigma " + sigma + ").", false);
    }, "image/png");
  };
  img.src = URL.createObjectURL(originalFile);
});

resetBtn.addEventListener("click", function () {
  showInput(originalFile);
  setStatus("Using the original image.", false);
});

goBtn.addEventListener("click", function () {
  if (!currentBlob) { return; }
  var form = new FormData();
  form.append("file", currentBlob, "image.png");
  form.append("model", document.getElementById("model").value);
  form.append("sharpen", sharpSlider.value);

  goBtn.disabled = true;
  setStatus("Denoising... this can take a few seconds on CPU.", false);

  fetch("/denoise", { method: "POST", body: form })
    .then(function (resp) {
      if (!resp.ok) {
        return resp.json().then(function (err) { throw new Error(err.detail || "Request failed"); });
      }
      var resized = resp.headers.get("X-Resized") === "yes";
      return resp.blob().then(function (blob) { return { blob: blob, resized: resized }; });
    })
    .then(function (result) {
      var url = URL.createObjectURL(result.blob);
      afterImg.src = url;
      downloadLink.href = url;
      downloadLink.hidden = false;
      var msg = "Done.";
      if (result.resized) { msg = "Done. The image was larger than 1600 px, so it was shrunk first."; }
      setStatus(msg, false);
    })
    .catch(function (err) {
      setStatus("Error: " + err.message, true);
    })
    .finally(function () {
      goBtn.disabled = false;
    });
});
