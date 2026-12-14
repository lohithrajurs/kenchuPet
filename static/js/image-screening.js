(function () {
  'use strict';
  const csrf      = document.querySelector('meta[name="csrf-token"]').content;
  const form      = document.getElementById('screen-form');
  const fileInput = document.getElementById('file');
  const camFallback = document.getElementById('camera-fallback');
  const camBtn    = document.getElementById('camera-btn');
  const preview   = document.getElementById('preview');
  const resultBox = document.getElementById('result');
  const emergency = document.getElementById('emergency');
  const errBox    = document.getElementById('form-error');
  const btn       = document.getElementById('analyse');
  const species   = document.getElementById('species');
  const pet       = document.getElementById('pet');

  // Camera modal elements
  const camModal   = document.getElementById('camera-modal');
  const camVideo   = document.getElementById('camera-video');
  const camCanvas  = document.getElementById('camera-canvas');
  const camCapture = document.getElementById('camera-capture');
  const camCancel  = document.getElementById('camera-cancel');

  let chosen = null, objectUrl = null, cameraStream = null;

  // ---- Pre-select pet + species from ?pet= query param ----
  (function () {
    var params = new URLSearchParams(window.location.search);
    var petId = params.get('pet');
    if (petId && pet) {
      pet.value = petId;
      var t = pet.selectedOptions[0] && pet.selectedOptions[0].dataset.type;
      if (t === 'dog' || t === 'cat') species.value = t;
    }
  })();

  // ---- Helpers ----
  function el(tag, text, cls) {
    const n = document.createElement(tag);
    if (text) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }
  function showError(msg) { errBox.textContent = msg; errBox.hidden = !msg; }

  function setFile(f) {
    if (!f) return;
    chosen = f;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(f);
    preview.textContent = '';
    const img = document.createElement('img');
    img.src = objectUrl;
    img.alt = 'Preview of the photo you chose';
    preview.appendChild(img);
    showError('');
  }

  // ---- File input (choose from gallery) ----
  fileInput.addEventListener('change', function () {
    setFile(fileInput.files[0]);
    camFallback.value = '';
  });

  // ---- Camera fallback input (mobile capture attribute) ----
  camFallback.addEventListener('change', function () {
    setFile(camFallback.files[0]);
    fileInput.value = '';
  });

  // ---- Pet dropdown auto-fills species ----
  pet.addEventListener('change', function () {
    const t = pet.selectedOptions[0].dataset.type;
    if (t === 'dog' || t === 'cat') species.value = t;
  });

  // ================================================================
  // Camera button — getUserMedia on desktop/modern mobile,
  // or fallback to <input capture> on older mobile.
  // ================================================================
  camBtn.addEventListener('click', async function () {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      // Browser doesn't support camera API — use file input capture
      camFallback.click();
      return;
    }
    try {
      // Prefer rear camera on mobile, any camera on desktop
      const constraints = {
        video: {
          facingMode: { ideal: 'environment' },
          width:  { ideal: 1280 },
          height: { ideal: 960 }
        }
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      openCameraModal(stream);
    } catch (err) {
      if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
        // No camera found — fall back to file picker
        showError('No camera found on this device. Please choose a photo from your files instead.');
        camFallback.click();
      } else if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
        showError('Camera access was denied. Please allow camera access in your browser settings, or choose a photo from your files.');
      } else {
        // Any other error — fall back to file picker
        camFallback.click();
      }
    }
  });

  function openCameraModal(stream) {
    cameraStream = stream;
    camVideo.srcObject = stream;
    camModal.hidden = false;
    document.body.style.overflow = 'hidden';
    camCapture.focus();
  }

  function closeCameraModal() {
    if (cameraStream) {
      cameraStream.getTracks().forEach(function (t) { t.stop(); });
      cameraStream = null;
    }
    camVideo.srcObject = null;
    camModal.hidden = true;
    document.body.style.overflow = '';
    camBtn.focus();
  }

  camCancel.addEventListener('click', closeCameraModal);

  // Close on backdrop click
  camModal.addEventListener('click', function (e) {
    if (e.target === camModal) closeCameraModal();
  });

  // Close on Escape key
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && !camModal.hidden) closeCameraModal();
  });

  camCapture.addEventListener('click', function () {
    const vw = camVideo.videoWidth  || 1280;
    const vh = camVideo.videoHeight || 960;
    camCanvas.width  = vw;
    camCanvas.height = vh;
    const ctx = camCanvas.getContext('2d');
    ctx.drawImage(camVideo, 0, 0, vw, vh);
    camCanvas.toBlob(function (blob) {
      if (!blob) { showError('Could not capture photo. Please try again.'); return; }
      const file = new File([blob], 'camera_photo.jpg', { type: 'image/jpeg' });
      setFile(file);
      closeCameraModal();
    }, 'image/jpeg', 0.92);
  });

  // ================================================================
  // Render analysis result
  // ================================================================
  function renderResult(d) {
    resultBox.textContent = '';
    resultBox.hidden = false;

    // Species mismatch warning (soft — still show the result)
    if (d.species_warning) {
      const warn = el('div', null, 'notice warning-banner');
      warn.innerHTML = '<strong>Species mismatch detected.</strong> ' + d.species_warning;
      resultBox.appendChild(warn);
    }

    const title = {
      completed:        'Screening result',
      uncertain:        'Unable to assess confidently',
      unable_to_assess: 'Unable to assess this photo',
      unavailable:      'Analysis unavailable'
    }[d.status] || 'Result';
    resultBox.appendChild(el('h2', title));

    if (d.status === 'completed') {
      resultBox.appendChild(el('p', 'The photo may show: ' + d.category_label + '.'));
      resultBox.appendChild(el('span',
        'Model score: ' + d.model_score.toFixed(2) + ' (a model score, not the chance your pet has a disease)',
        'score muted'));
      if (d.next_step) resultBox.appendChild(el('p', d.next_step));
    } else {
      resultBox.appendChild(el('p', d.message));
      if (d.status === 'uncertain' || d.status === 'unable_to_assess')
        resultBox.appendChild(el('p', 'This does not mean nothing is wrong. If you are worried, ask a vet.'));
    }
    if (d.status === 'completed') resultBox.appendChild(el('p', d.disclaimer, 'muted'));

    const actions = el('div', null, 'result-actions');
    const book = el('a', 'Book a vet consultation', 'btn');
    book.href = '/consult';
    actions.appendChild(book);
    resultBox.appendChild(actions);
    resultBox.setAttribute('tabindex', '-1');
    resultBox.scrollIntoView({ behavior: 'smooth', block: 'start' });
    resultBox.focus();
  }

  // ================================================================
  // Form submit
  // ================================================================
  form.addEventListener('submit', async function (e) {
    e.preventDefault();
    showError('');
    if (!species.value) return showError('Choose dog or cat.');
    if (!chosen)        return showError('Choose or take a photo first.');
    if (!document.getElementById('consent').checked)
      return showError('Tick the box to agree to send the photo.');

    const fd = new FormData();
    fd.append('image', chosen, 'photo');
    fd.append('species', species.value);
    if (pet.value) fd.append('pet_id', pet.value);
    form.querySelectorAll('input[name="signs"]:checked').forEach(function (c) {
      fd.append('signs', c.value);
    });

    btn.disabled = true; btn.textContent = 'Analysing…';
    resultBox.hidden = false;
    resultBox.setAttribute('aria-busy', 'true');
    resultBox.textContent = 'Analysing your photo…';

    try {
      const res = await fetch('/api/ai/image-screening', {
        method: 'POST',
        headers: { 'X-CSRF-Token': csrf },
        body: fd
      });
      const d = await res.json().catch(function () { return {}; });
      if (!res.ok) {
        resultBox.hidden = true;
        return showError(d.error || 'Something went wrong. Please try again.');
      }
      emergency.hidden = !d.emergency;
      if (d.emergency) {
        emergency.textContent = '';
        emergency.appendChild(el('strong', 'This may be an emergency.'));
        d.emergency_message.split('\n\n').forEach(function (p) {
          emergency.appendChild(el('p', p));
        });
        emergency.scrollIntoView({ block: 'start' });
      }
      renderResult(d);
      loadHistory();
    } catch (err) {
      resultBox.hidden = true;
      showError('Could not reach PawLife. Check your internet connection and try again.');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Analyse photo';
      resultBox.setAttribute('aria-busy', 'false');
    }
  });

  // ================================================================
  // Screening history
  // ================================================================
  const labels = { completed: 'Result given', uncertain: 'Uncertain', unable_to_assess: 'Unable to assess' };

  async function loadHistory() {
    const box = document.getElementById('history');
    try {
      const res = await fetch('/api/ai/history');
      if (!res.ok) throw new Error();
      const items = (await res.json()).image_analyses;
      box.textContent = '';
      const clearBtn = document.getElementById('clear-history-btn');
      if (clearBtn) clearBtn.style.display = items.length ? '' : 'none';
      if (!items.length) {
        box.appendChild(el('p', 'No screenings yet. Your results will appear here.', 'muted'));
        return;
      }
      items.slice(0, 10).forEach(function (it) {
        const row = el('div', null, 'history-item');
        const cat = it.predicted_category ? ' - ' + it.predicted_category.replace(/_/g, ' ') : '';
        row.appendChild(el('span',
          it.created_at.replace('T', ' ') + ' | ' + it.species + ' | ' +
          (labels[it.status] || it.status) + cat));
        const del = el('button', 'Delete', 'link-btn');
        del.type = 'button';
        del.setAttribute('aria-label', 'Delete screening from ' + it.created_at);
        del.addEventListener('click', async function () {
          const r = await fetch('/api/ai/history/' + it.id, {
            method: 'DELETE', headers: { 'X-CSRF-Token': csrf }
          });
          if (r.ok || r.status === 404) loadHistory();
        });
        row.appendChild(del);
        box.appendChild(row);
      });
    } catch (e) {
      box.textContent = '';
      box.appendChild(el('p', 'Could not load your history.', 'muted'));
    }
  }

  // Clear all screenings button
  const clearBtn = document.getElementById('clear-history-btn');
  if (clearBtn) {
    clearBtn.addEventListener('click', async function () {
      if (!confirm('Delete all your screening history? This cannot be undone.')) return;
      clearBtn.disabled = true;
      clearBtn.textContent = 'Clearing…';
      try {
        const res = await fetch('/api/ai/history', {
          method: 'DELETE', headers: { 'X-CSRF-Token': csrf }
        });
        if (res.ok) {
          loadHistory();
        } else {
          alert('Could not clear history. Please try again.');
        }
      } catch (e) {
        alert('Network error. Please try again.');
      } finally {
        clearBtn.disabled = false;
        clearBtn.textContent = 'Clear all';
      }
    });
  }

  loadHistory();
})();
