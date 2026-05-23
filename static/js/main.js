/* ═══════════════════════════════════════════════
   WeedDetect AI — main.js
   ═══════════════════════════════════════════════ */

// ── Particles ───────────────────────────────────
(function initParticles() {
  const wrap = document.getElementById("particles");
  if (!wrap) return;
  const COLORS = ["#28a745","#2196f3","#ffd600","#ff6f00","#7c3aed","#00ff88"];
  const count  = window.innerWidth < 640 ? 18 : 38;
  for (let i = 0; i < count; i++) {
    const el = document.createElement("div");
    el.className = "particle";
    const size = Math.random() * 10 + 4;
    Object.assign(el.style, {
      width:            `${size}px`,
      height:           `${size}px`,
      left:             `${Math.random() * 100}%`,
      background:       COLORS[Math.floor(Math.random() * COLORS.length)],
      animationDuration:`${Math.random() * 16 + 8}s`,
      animationDelay:   `${Math.random() * 10}s`,
    });
    wrap.appendChild(el);
  }
})();


// ── Flash auto-close ─────────────────────────────
document.querySelectorAll(".flash").forEach(el => {
  const close = el.querySelector(".flash-close");
  if (close) close.addEventListener("click", () => fadeOut(el));
  setTimeout(() => fadeOut(el), 5500);
});

function fadeOut(el) {
  el.style.transition = "opacity 0.4s, transform 0.4s";
  el.style.opacity    = "0";
  el.style.transform  = "translateX(40px)";
  setTimeout(() => el.remove(), 420);
}


// ── Upload Zone ──────────────────────────────────
(function initUpload() {
  const zone    = document.getElementById("uploadZone");
  const input   = document.getElementById("imageInput");
  const preview = document.getElementById("imagePreview");
  const preWrap = document.getElementById("previewWrap");
  const btnUpload = document.getElementById("btnDetect");

  if (!zone) return;

  zone.addEventListener("click",   () => input.click());
  zone.addEventListener("dragover", e => { e.preventDefault(); zone.classList.add("dragover"); });
  zone.addEventListener("dragleave",()  => zone.classList.remove("dragover"));
  zone.addEventListener("drop",    e => {
    e.preventDefault(); zone.classList.remove("dragover");
    const file = e.dataTransfer.files[0];
    if (file) loadPreview(file, input);
  });

  input.addEventListener("change", () => {
    if (input.files[0]) loadPreview(input.files[0]);
  });

  function loadPreview(file) {
    if (!file.type.startsWith("image/")) {
      showToast("Please select an image file.", "error"); return;
    }
    const reader = new FileReader();
    reader.onload = e => {
      preview.src      = e.target.result;
      preWrap.style.display = "block";
      zone.style.padding    = "20px";
      if (btnUpload) btnUpload.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  // Drag and drop for file into input
  zone.addEventListener("drop", e => {
    const dt = e.dataTransfer;
    if (dt.files.length) {
      const fileList = dt.files;
      // Assign to file input
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(fileList[0]);
      input.files = dataTransfer.files;
    }
  });
})();


// ── Form submit → loading overlay ────────────────
(function initFormLoading() {
  const form    = document.getElementById("detectForm");
  const overlay = document.getElementById("loadingOverlay");
  if (!form || !overlay) return;
  form.addEventListener("submit", () => {
    overlay.classList.add("active");
  });
})();


// ── Animated counters ─────────────────────────────
function animateCounter(el) {
  const target = parseFloat(el.dataset.target) || parseInt(el.textContent);
  const suffix = el.dataset.suffix || "";
  const dur    = 1200;
  const start  = performance.now();
  const isFloat= el.dataset.float === "true";
  function step(ts) {
    const p   = Math.min((ts - start) / dur, 1);
    const val = target * easeOut(p);
    el.textContent = isFloat
      ? val.toFixed(1) + suffix
      : Math.round(val) + suffix;
    if (p < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function easeOut(t) { return 1 - Math.pow(1 - t, 3); }

const counterEls = document.querySelectorAll("[data-counter]");
if (counterEls.length) {
  const obs = new IntersectionObserver(entries => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        animateCounter(e.target);
        obs.unobserve(e.target);
      }
    });
  }, { threshold: 0.4 });
  counterEls.forEach(el => obs.observe(el));
}


// ── Confidence bar animation ─────────────────────
window.addEventListener("load", () => {
  const bar = document.getElementById("confBar");
  if (bar) {
    const pct = bar.dataset.pct || "0";
    setTimeout(() => { bar.style.width = pct + "%"; }, 200);
  }
});


// ── Toast helper ─────────────────────────────────
function showToast(msg, type = "info") {
  const wrap = document.querySelector(".flash-wrap") ||
    (() => {
      const w = document.createElement("div");
      w.className = "flash-wrap";
      document.body.appendChild(w);
      return w;
    })();
  const el = document.createElement("div");
  el.className = `flash flash-${type}`;
  el.innerHTML = `<span>${msg}</span><span class="flash-close" onclick="this.parentElement.remove()">✕</span>`;
  wrap.appendChild(el);
  setTimeout(() => fadeOut(el), 4000);
}


// ── Navbar scroll effect ─────────────────────────
window.addEventListener("scroll", () => {
  const nav = document.querySelector(".navbar");
  if (!nav) return;
  nav.style.background = window.scrollY > 40
    ? "rgba(7,15,26,0.98)"
    : "rgba(7,15,26,0.92)";
});


// ── Scroll reveal ─────────────────────────────────
const revealEls = document.querySelectorAll(".card, .feature-card, .stat-chip, .team-card");
if (revealEls.length) {
  const revealObs = new IntersectionObserver(entries => {
    entries.forEach((e, i) => {
      if (e.isIntersecting) {
        e.target.style.transition = `opacity 0.6s ${i * 0.06}s, transform 0.6s ${i * 0.06}s`;
        e.target.style.opacity    = "1";
        e.target.style.transform  = "translateY(0)";
        revealObs.unobserve(e.target);
      }
    });
  }, { threshold: 0.1 });
  revealEls.forEach(el => {
    el.style.opacity  = "0";
    el.style.transform= "translateY(24px)";
    revealObs.observe(el);
  });
}


// ── Active nav link ──────────────────────────────
const currentPath = window.location.pathname;
document.querySelectorAll(".nav-links a").forEach(a => {
  if (a.getAttribute("href") === currentPath) a.classList.add("active");
});


// ── Image lightbox (result images) ───────────────
document.querySelectorAll(".result-img-box img").forEach(img => {
  img.style.cursor = "zoom-in";
  img.addEventListener("click", () => {
    const lb = document.createElement("div");
    Object.assign(lb.style, {
      position: "fixed", inset: "0", background: "rgba(0,0,0,0.92)",
      display: "flex", alignItems: "center", justifyContent: "center",
      zIndex: "9999", cursor: "zoom-out", backdropFilter: "blur(8px)",
    });
    const i = document.createElement("img");
    i.src = img.src;
    Object.assign(i.style, {
      maxWidth: "90vw", maxHeight: "90vh",
      borderRadius: "16px", boxShadow: "0 0 60px rgba(0,255,136,0.2)",
    });
    lb.appendChild(i);
    lb.addEventListener("click", () => lb.remove());
    document.body.appendChild(lb);
  });
});
