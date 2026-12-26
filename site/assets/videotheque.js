/* videotheque.js -- la vidéo ne se charge qu'au clic ; chapitres cliquables ; recherche dans le catalogue. */
(function () {
  "use strict";
  function lancer(ecran, instant) {
    var video = ecran.querySelector("video"), bouton = ecran.querySelector(".vt-lancer");
    function aller() {
      if (instant != null) video.currentTime = instant;
      var p = video.play(); if (p && p.catch) p.catch(function () {});
    }
    if (ecran.dataset.pret) { aller(); return; }
    ecran.dataset.pret = "1";
    if (bouton) bouton.remove();
    video.controls = true;
    Array.prototype.forEach.call(document.querySelectorAll(".vt-ecran video"), function (v) { if (v !== video) v.pause(); });
    function erreur() { var e = ecran.parentNode.querySelector(".vt-erreur"); if (e) e.hidden = false; }
    var source = video.getAttribute("data-hls");
    if (window.Hls && window.Hls.isSupported()) {
      var hls = new window.Hls({ maxBufferLength: 40, startPosition: instant || -1 });
      hls.on(window.Hls.Events.ERROR, function (_e, d) {
        if (!d.fatal) return;
        if (d.type === window.Hls.ErrorTypes.MEDIA_ERROR) hls.recoverMediaError(); else { hls.destroy(); erreur(); }
      });
      hls.on(window.Hls.Events.MANIFEST_PARSED, function () { var p = video.play(); if (p && p.catch) p.catch(function () {}); });
      hls.loadSource(source); hls.attachMedia(video);
    } else if (video.canPlayType("application/vnd.apple.mpegurl")) {
      video.src = source; video.addEventListener("loadedmetadata", aller, { once: true }); video.load(); video.play().catch(function () {});
    } else erreur();
    video.focus();
  }
  Array.prototype.forEach.call(document.querySelectorAll(".vt-ecran"), function (e) {
    var b = e.querySelector(".vt-lancer"); if (b) b.addEventListener("click", function () { lancer(e, null); });
  });
  var grand = document.querySelector(".vt-scene .vt-ecran"), chap = [].slice.call(document.querySelectorAll("[data-t]"));
  if (grand && chap.length) {
    var film = grand.querySelector("video"), cadre = grand.querySelector("iframe");
    chap.forEach(function (b) {
      b.addEventListener("click", function () {
        var t = parseFloat(b.dataset.t) + 0.05;
        if (cadre) cadre.src = cadre.dataset.base + "?autoplay=1&start=" + Math.floor(t); else lancer(grand, t);
      });
    });
    if (film) film.addEventListener("timeupdate", function () {
      var k = 0; chap.forEach(function (b, i) { if (film.currentTime >= parseFloat(b.dataset.t)) k = i; });
      chap.forEach(function (b, i) { if (i === k) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current"); });
    });
  }
  var champ = document.querySelector("#vt-chercher");
  if (champ) {
    var net = function (s) { return s.toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, ""); };
    var fiches = [].slice.call(document.querySelectorAll("[data-cle]")), bilan = document.querySelector("#vt-bilan"), rien = document.querySelector(".vt-rien"), depart = bilan.textContent;
    champ.addEventListener("input", function () {
      var mots = net(champ.value).split(/\s+/).filter(Boolean), n = 0;
      fiches.forEach(function (f) { var c = net(f.dataset.cle), ok = mots.every(function (m) { return c.indexOf(m) >= 0; }); f.hidden = !ok; if (ok) n++; });
      [".vt-etape", ".vt-salle"].forEach(function (s) { Array.prototype.forEach.call(document.querySelectorAll(s), function (b) { b.hidden = !b.querySelector("[data-cle]:not([hidden])"); }); });
      rien.hidden = n > 0; bilan.textContent = mots.length ? n + " " + (n < 2 ? bilan.dataset.un : bilan.dataset.mot) : depart;
    });
  }
})();
