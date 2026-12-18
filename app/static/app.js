var $ = function (id) { return document.getElementById(id); };

var ui = {
  fileInput: $("file"),
  drop: $("drop"),
  dropLabel: $("dropLabel"),
  loadSampleBtn: $("loadSample"),
  activeModelLabel: $("activeModelLabel"),
  beforeImg: $("before"),
  afterImg: $("after"),
  sidePlaceholder: $("sidePlaceholder"),
  splitBefore: $("splitBefore"),
  splitAfter: $("splitAfter"),
  splitClip: $("splitClip"),
  splitHandle: $("splitHandle"),
  splitRange: $("splitRange"),
  splitCanvas: $("splitCanvas"),
  splitEmpty: $("splitEmpty"),
  afterTag: $("afterTag"),
  scanBeam: $("scanBeam"),
  scanBeamSide: $("scanBeamSide"),
  residualEmpty: $("residualEmpty"),
  residualWrap: $("residualWrap"),
  residualCanvas: $("residualCanvas"),
  statsRow: $("statsRow"),
  errorBox: $("errorBox"),
  downloadLink: $("download"),
  statusText: $("status"),
  goBtn: $("go"),
  goLabel: $("goLabel"),
  addNoiseBtn: $("addNoise"),
  resetBtn: $("resetImg"),
  sharpSlider: $("sharp"),
  sigmaSlider: $("sigma"),
  modelSelect: $("model"),
  splitView: $("splitView"),
  sideView: $("sideView"),
  residualView: $("residualView")
};

var MAX_BYTES = 10 * 1024 * 1024;
var originalFile = null;
var currentBlob = null;
var inputUrl = null;
var outputUrl = null;
var activeController = null;
var activeRequestId = 0;

// Stored when user applies synthetic noise so we can compute true PSNR recovery
var cleanRefData = null;   // { width, height, data: Uint8ClampedArray, noisyPsnr }

function setStatus(text, isError) {
  ui.statusText.textContent = text;
  ui.statusText.className = isError ? "error" : "";
}

function showError(msg) {
  ui.errorBox.textContent = msg;
  ui.errorBox.hidden = false;
  setStatus(msg, true);
}

function clearError() {
  ui.errorBox.hidden = true;
  ui.errorBox.textContent = "";
}

function updateSplitPosition(val) {
  var pct = Math.max(0, Math.min(100, Number(val)));
  ui.splitClip.style.clipPath = "inset(0 " + (100 - pct) + "% 0 0)";
  ui.splitHandle.style.left = pct + "%";
}

function updateNoiseGrainVisual() {
  var sigma = parseFloat(ui.sigmaSlider.value);
  var opacity = 0.03 + ((sigma - 5) / 75) * 0.13;
  document.documentElement.style.setProperty("--grain-opacity", opacity.toFixed(3));
}

function makeStatChip(label, value, highlight) {
  var li = document.createElement("li");
  if (highlight) { li.dataset.highlight = "true"; }
  li.appendChild(document.createTextNode(label + ": "));
  var strong = document.createElement("strong");
  strong.textContent = value;
  li.appendChild(strong);
  return li;
}

function computePsnrDb(aBytes, bBytes) {
  var sumSq = 0;
  var count = 0;
  for (var i = 0; i < aBytes.length; i += 4) {
    for (var c = 0; c < 3; c++) {
      var d = aBytes[i + c] - bBytes[i + c];
      sumSq += d * d;
      count += 1;
    }
  }
  var mse = sumSq / Math.max(1, count);
  if (mse <= 1e-10) { return 99.0; }
  return 10 * Math.log10((255 * 255) / mse);
}

function renderStats(modelName, sharpVal, outW, outH, resized, psnrInfo) {
  var frag = document.createDocumentFragment();
  frag.appendChild(makeStatChip("Model", modelName === "gan" ? "Conditional GAN" : "Autoencoder", true));
  frag.appendChild(makeStatChip("Sharpness", sharpVal, false));
  if (outW && outH) {
    frag.appendChild(makeStatChip("Output", outW + " × " + outH + " px", false));
  }
  if (psnrInfo) {
    frag.appendChild(makeStatChip("Noisy PSNR", psnrInfo.noisy.toFixed(2) + " dB", false));
    var delta = psnrInfo.denoised - psnrInfo.noisy;
    var sign = delta >= 0 ? "+" : "";
    frag.appendChild(makeStatChip(
      "Denoised PSNR",
      psnrInfo.denoised.toFixed(2) + " dB (" + sign + delta.toFixed(2) + ")",
      true
    ));
  }
  if (resized) {
    frag.appendChild(makeStatChip("Resized", "Capped to 1600 px", false));
  }
  ui.statsRow.replaceChildren(frag);
  ui.statsRow.hidden = false;
}

function renderResidualAndPsnr(modelName, sharpVal, outW, outH, resized) {
  var w = ui.splitAfter.naturalWidth;
  var h = ui.splitAfter.naturalHeight;
  if (!w || !h) { return; }
  if (!ui.splitBefore.complete || !ui.splitBefore.naturalWidth) {
    ui.splitBefore.addEventListener("load", function onInLoad() {
      ui.splitBefore.removeEventListener("load", onInLoad);
      renderResidualAndPsnr(modelName, sharpVal, outW, outH, resized);
    });
    return;
  }

  var cIn = document.createElement("canvas");
  cIn.width = w;
  cIn.height = h;
  var ctxIn = cIn.getContext("2d");
  ctxIn.drawImage(ui.splitBefore, 0, 0, w, h);
  var inBytes = ctxIn.getImageData(0, 0, w, h).data;

  var cOut = document.createElement("canvas");
  cOut.width = w;
  cOut.height = h;
  var ctxOut = cOut.getContext("2d");
  ctxOut.drawImage(ui.splitAfter, 0, 0, w, h);
  var outBytes = ctxOut.getImageData(0, 0, w, h).data;

  // Draw |Input - Denoised| * 3 residual map
  ui.residualCanvas.width = w;
  ui.residualCanvas.height = h;
  var rCtx = ui.residualCanvas.getContext("2d");
  var resImg = rCtx.createImageData(w, h);
  var rBytes = resImg.data;
  for (var i = 0; i < inBytes.length; i += 4) {
    rBytes[i] = Math.min(255, Math.abs(inBytes[i] - outBytes[i]) * 3);
    rBytes[i + 1] = Math.min(255, Math.abs(inBytes[i + 1] - outBytes[i + 1]) * 3);
    rBytes[i + 2] = Math.min(255, Math.abs(inBytes[i + 2] - outBytes[i + 2]) * 3);
    rBytes[i + 3] = 255;
  }
  rCtx.putImageData(resImg, 0, 0);
  ui.residualEmpty.hidden = true;
  ui.residualWrap.hidden = false;

  var psnrInfo = null;
  if (cleanRefData && cleanRefData.width === w && cleanRefData.height === h) {
    psnrInfo = {
      noisy: cleanRefData.noisyPsnr,
      denoised: computePsnrDb(cleanRefData.data, outBytes)
    };
  }
  renderStats(modelName, sharpVal, outW, outH, resized, psnrInfo);
}

function cancelPendingInference() {
  activeRequestId += 1;
  if (activeController) {
    activeController.abort();
    activeController = null;
  }
  delete ui.drop.dataset.scanning;
  ui.goBtn.classList.remove("busy");
  ui.goLabel.textContent = "Denoise Image";
  ui.scanBeam.hidden = true;
  ui.scanBeamSide.hidden = true;
}

function showInput(blob, keepCleanRef) {
  cancelPendingInference();
  clearError();
  currentBlob = blob;
  if (!keepCleanRef) { cleanRefData = null; }

  if (inputUrl) { URL.revokeObjectURL(inputUrl); }
  if (outputUrl) { URL.revokeObjectURL(outputUrl); outputUrl = null; }

  inputUrl = URL.createObjectURL(blob);
  ui.beforeImg.src = inputUrl;
  ui.afterImg.hidden = true;
  ui.afterImg.removeAttribute("src");
  ui.afterImg.classList.remove("revealed");
  ui.sidePlaceholder.hidden = false;

  ui.splitBefore.src = inputUrl;
  ui.splitAfter.onload = null;
  ui.splitAfter.src = inputUrl;
  ui.splitAfter.classList.remove("revealed");
  ui.splitEmpty.hidden = true;
  ui.splitCanvas.hidden = false;
  ui.splitRange.hidden = true;
  ui.splitHandle.hidden = true;
  ui.splitClip.style.clipPath = "inset(0 0 0 0)";
  ui.afterTag.hidden = true;

  ui.residualEmpty.hidden = false;
  ui.residualWrap.hidden = true;
  ui.statsRow.hidden = true;
  ui.downloadLink.hidden = true;
  ui.goBtn.disabled = false;
}

function loadFile(file) {
  if (!file || file.type.indexOf("image/") !== 0) {
    showError("Please choose a valid image file (PNG, JPG, WEBP).");
    return;
  }
  originalFile = file;
  ui.dropLabel.textContent = "Selected: " + file.name;
  showInput(file, false);
  ui.addNoiseBtn.disabled = false;
  ui.resetBtn.disabled = false;

  if (file.size > MAX_BYTES) {
    setStatus("Warning: file exceeds 10 MB limit. Click 'Add noise' to shrink or pick a smaller file.", true);
  } else {
    setStatus("Image ready. Add test noise or click Denoise Image.", false);
  }
}

// Built-in studio test card generator (smooth gradients + fine edges + swatches)
function generateTestCard() {
  var w = 512;
  var h = 384;
  var canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  var ctx = canvas.getContext("2d");

  var sky = ctx.createLinearGradient(0, 0, w, h);
  sky.addColorStop(0, "#1e3a5f");
  sky.addColorStop(0.55, "#3b82f6");
  sky.addColorStop(1, "#f59e0b");
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, h);

  // Subtle architectural silhouettes & diagonal stripes for edge testing
  ctx.fillStyle = "rgba(15, 23, 42, 0.72)";
  ctx.fillRect(42, 160, 110, 180);
  ctx.fillRect(172, 110, 95, 230);
  ctx.beginPath();
  ctx.arc(375, 145, 62, 0, Math.PI * 2);
  ctx.fillStyle = "#e2e8f0";
  ctx.fill();

  ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
  ctx.lineWidth = 1.5;
  for (var x = 290; x <= 470; x += 18) {
    ctx.beginPath();
    ctx.moveTo(x, 235);
    ctx.lineTo(x + 24, 330);
    ctx.stroke();
  }

  var swatches = ["#ef4444", "#22c55e", "#3b82f6", "#eab308", "#f8fafc", "#0f172a"];
  swatches.forEach(function (col, idx) {
    ctx.fillStyle = col;
    ctx.fillRect(42 + idx * 36, 40, 28, 28);
  });

  canvas.toBlob(function (blob) {
    if (!blob) { return; }
    var file = new File([blob], "studio_test_card.png", { type: "image/png" });
    loadFile(file);
    setStatus("Built-in test card loaded. Try 'Add noise' and Denoise!", false);
  }, "image/png");
}

// Dropzone click, keyboard, drag & drop
ui.drop.addEventListener("click", function () { ui.fileInput.click(); });
ui.drop.addEventListener("keydown", function (e) {
  if (e.target !== ui.drop) { return; }
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    ui.fileInput.click();
  }
});
ui.loadSampleBtn.addEventListener("click", function (e) {
  e.stopPropagation();
  generateTestCard();
});
ui.fileInput.addEventListener("change", function () {
  var file = ui.fileInput.files[0];
  if (file) { loadFile(file); }
  ui.fileInput.value = "";
});
ui.drop.addEventListener("dragover", function (e) {
  e.preventDefault();
  ui.drop.classList.add("over");
});
ui.drop.addEventListener("dragleave", function (e) {
  if (!ui.drop.contains(e.relatedTarget)) {
    ui.drop.classList.remove("over");
  }
});
ui.drop.addEventListener("drop", function (e) {
  e.preventDefault();
  ui.drop.classList.remove("over");
  var file = e.dataTransfer.files[0];
  if (file) { loadFile(file); }
});

// Segmented model selector + reactive theme accent
document.querySelectorAll(".seg-btn").forEach(function (btn) {
  btn.addEventListener("click", function () {
    document.querySelectorAll(".seg-btn").forEach(function (b) { b.classList.remove("active"); });
    btn.classList.add("active");
    var m = btn.getAttribute("data-model");
    ui.modelSelect.value = m;
    document.documentElement.setAttribute("data-model", m);
    ui.activeModelLabel.textContent = m === "gan" ? "Conditional GAN" : "Autoencoder (L1)";
  });
});

// View mode tabs (Split | Side by Side | Noise Residual)
document.querySelectorAll(".tab-btn").forEach(function (tab) {
  tab.addEventListener("click", function () {
    document.querySelectorAll(".tab-btn").forEach(function (t) {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    tab.classList.add("active");
    tab.setAttribute("aria-selected", "true");
    var mode = tab.getAttribute("data-view");
    ui.splitView.hidden = mode !== "split";
    ui.sideView.hidden = mode !== "side";
    ui.residualView.hidden = mode !== "residual";
  });
});

ui.splitRange.addEventListener("input", function () {
  updateSplitPosition(ui.splitRange.value);
});

ui.sharpSlider.addEventListener("input", function () {
  $("sharpVal").textContent = ui.sharpSlider.value;
});
ui.sigmaSlider.addEventListener("input", function () {
  $("sigmaVal").textContent = ui.sigmaSlider.value;
  updateNoiseGrainVisual();
});
updateNoiseGrainVisual();

// Box-Muller normal distribution sample
function randn() {
  var u = 1 - Math.random();
  var v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

ui.addNoiseBtn.addEventListener("click", function () {
  if (!originalFile) { return; }
  var img = new Image();
  var tempUrl = URL.createObjectURL(originalFile);

  img.onload = function () {
    URL.revokeObjectURL(tempUrl);
    var scale = Math.min(1, 1600 / Math.max(img.width, img.height));
    var w = Math.max(1, Math.round(img.width * scale));
    var h = Math.max(1, Math.round(img.height * scale));
    var canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    var ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, w, h);

    var cleanImgData = ctx.getImageData(0, 0, w, h);
    var cleanCopy = new Uint8ClampedArray(cleanImgData.data);
    var noisyBytes = cleanImgData.data;

    var sigma = parseFloat(ui.sigmaSlider.value);
    for (var i = 0; i < noisyBytes.length; i += 4) {
      for (var c = 0; c < 3; c++) {
        var v = noisyBytes[i + c] + randn() * sigma;
        noisyBytes[i + c] = Math.max(0, Math.min(255, v));
      }
    }
    var noisyPsnr = computePsnrDb(cleanCopy, noisyBytes);
    ctx.putImageData(cleanImgData, 0, 0);

    canvas.toBlob(function (blob) {
      if (!blob) {
        showError("Could not encode synthetic noisy image.");
        return;
      }
      cleanRefData = { width: w, height: h, data: cleanCopy, noisyPsnr: noisyPsnr };
      showInput(blob, true);
      setStatus("Gaussian noise added (sigma " + sigma + " · Noisy PSNR: " + noisyPsnr.toFixed(2) + " dB).", false);
    }, "image/png");
  };

  img.onerror = function () {
    URL.revokeObjectURL(tempUrl);
    showError("Could not decode this file as an image.");
  };

  img.src = tempUrl;
});

ui.resetBtn.addEventListener("click", function () {
  if (!originalFile) { return; }
  showInput(originalFile, false);
  if (originalFile.size > MAX_BYTES) {
    setStatus("Restored original (warning: exceeds 10 MB upload limit).", true);
  } else {
    setStatus("Restored original image.", false);
  }
});

ui.goBtn.addEventListener("click", function () {
  if (!currentBlob) { return; }
  if (currentBlob.size > MAX_BYTES) {
    showError("Image is larger than 10 MB. Use 'Add noise' to downscale it or pick a smaller image.");
    return;
  }

  cancelPendingInference();
  clearError();

  var requestId = ++activeRequestId;
  activeController = new AbortController();

  var chosenModel = ui.modelSelect.value;
  var chosenSharp = ui.sharpSlider.value;
  var form = new FormData();
  form.append("file", currentBlob, "image.png");
  form.append("model", chosenModel);
  form.append("sharpen", chosenSharp);

  ui.goBtn.disabled = true;
  ui.goBtn.classList.add("busy");
  ui.goLabel.textContent = "Denoising...";
  ui.drop.dataset.scanning = "true";
  ui.scanBeam.hidden = false;
  ui.scanBeamSide.hidden = false;
  setStatus("Running 128x128 tiled inference on CPU...", false);

  fetch("/denoise", { method: "POST", body: form, signal: activeController.signal })
    .then(function (resp) {
      if (!resp.ok) {
        return resp.text().then(function (txt) {
          var msg = "Request failed (" + resp.status + ")";
          try {
            var parsed = JSON.parse(txt);
            if (parsed && parsed.detail) { msg = parsed.detail; }
          } catch (_e) {
            if (txt) { msg = txt; }
          }
          throw new Error(msg);
        });
      }
      var resized = resp.headers.get("X-Resized") === "yes";
      var outW = resp.headers.get("X-Output-Width");
      var outH = resp.headers.get("X-Output-Height");
      return resp.blob().then(function (blob) {
        return { blob: blob, resized: resized, outW: outW, outH: outH };
      });
    })
    .then(function (result) {
      if (requestId !== activeRequestId) { return; }
      if (outputUrl) { URL.revokeObjectURL(outputUrl); }
      outputUrl = URL.createObjectURL(result.blob);

      ui.sidePlaceholder.hidden = true;
      ui.afterImg.hidden = false;
      ui.afterImg.src = outputUrl;

      ui.splitAfter.onload = function () {
        if (requestId !== activeRequestId) { return; }
        renderResidualAndPsnr(chosenModel, chosenSharp, result.outW, result.outH, result.resized);
      };
      ui.splitAfter.src = outputUrl;

      ui.afterImg.classList.remove("revealed");
      ui.splitAfter.classList.remove("revealed");
      void ui.afterImg.offsetWidth;
      ui.afterImg.classList.add("revealed");
      ui.splitAfter.classList.add("revealed");

      ui.splitRange.hidden = false;
      ui.splitHandle.hidden = false;
      ui.afterTag.hidden = false;
      ui.afterTag.textContent = chosenModel === "gan" ? "Denoised (GAN)" : "Denoised (AE)";
      ui.splitRange.value = 50;
      updateSplitPosition(50);

      renderStats(chosenModel, chosenSharp, result.outW, result.outH, result.resized, null);

      ui.downloadLink.href = outputUrl;
      ui.downloadLink.download = "denoised_" + chosenModel + ".png";
      ui.downloadLink.hidden = false;

      var msg = "Denoised with " + chosenModel.toUpperCase() + ".";
      if (result.resized) { msg += " Shrunk to max 1600 px before inference."; }
      setStatus(msg, false);
    })
    .catch(function (err) {
      if (err && err.name === "AbortError") { return; }
      if (requestId !== activeRequestId) { return; }
      showError("Error: " + err.message);
    })
    .finally(function () {
      if (requestId !== activeRequestId) { return; }
      activeController = null;
      ui.goBtn.disabled = false;
      ui.goBtn.classList.remove("busy");
      ui.goLabel.textContent = "Denoise Image";
      delete ui.drop.dataset.scanning;
      ui.scanBeam.hidden = true;
      ui.scanBeamSide.hidden = true;
    });
});
