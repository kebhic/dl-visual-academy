/* lecteur.js -- lecture HLS (hls.js, ou lecture native sur Safari), vitesse, reprise. */
(function () {
  "use strict";
  var video = document.querySelector("video[data-hls]");
  if (!video) return;
  var source = video.getAttribute("data-hls");
  var ecran = video.closest(".ecran");
  var cle = "mlpva:" + location.pathname;

  function erreur() {
    var p = ecran && ecran.querySelector(".erreur-video");
    if (p) p.hidden = false;
  }

  if (window.Hls && window.Hls.isSupported()) {
    var hls = new window.Hls({ capLevelToPlayerSize: true, maxBufferLength: 30 });
    hls.on(window.Hls.Events.MANIFEST_PARSED, function () {
      document.documentElement.setAttribute("data-video", "prete");
    });
    hls.on(window.Hls.Events.ERROR, function (_e, d) {
      if (!d.fatal) return;
      if (d.type === window.Hls.ErrorTypes.NETWORK_ERROR) hls.startLoad();
      else if (d.type === window.Hls.ErrorTypes.MEDIA_ERROR) hls.recoverMediaError();
      else { hls.destroy(); erreur(); }
    });
    hls.loadSource(source);
    hls.attachMedia(video);
  } else if (video.canPlayType("application/vnd.apple.mpegurl")) {
    video.src = source;                       // Safari sur iPhone et iPad
  } else {
    erreur();
  }

  // Reprise de la lecture sur le même appareil (stockage local, s'il est permis).
  video.addEventListener("loadedmetadata", function () {
    var t = 0;
    try { t = parseFloat(localStorage.getItem(cle)) || 0; } catch (e) { t = 0; }
    if (t > 10 && t < video.duration - 15) {
      video.currentTime = t;
      var r = ecran && ecran.querySelector(".reprise");
      if (r) r.hidden = false;
    }
  }, { once: true });
  var derniere = 0;
  video.addEventListener("timeupdate", function () {
    if (Math.abs(video.currentTime - derniere) < 5) return;
    derniere = video.currentTime;
    try { localStorage.setItem(cle, String(Math.floor(derniere))); } catch (e) { /* stockage refusé */ }
  });
  video.addEventListener("ended", function () {
    try { localStorage.removeItem(cle); } catch (e) { /* rien */ }
  });

  // Vitesse de lecture.
  var boutons = ecran ? ecran.querySelectorAll("[data-vitesse]") : [];
  Array.prototype.forEach.call(boutons, function (b) {
    b.addEventListener("click", function () {
      video.playbackRate = parseFloat(b.getAttribute("data-vitesse"));
      Array.prototype.forEach.call(boutons, function (x) { x.setAttribute("aria-pressed", String(x === b)); });
    });
  });
})();
