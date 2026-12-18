(function () {
  var PAGES = [
    ["index.html", "Overview"],
    ["home.html", "Start"],
    ["live-system-design.html", "System design"],
    ["live-toastmasters.html", "Toastmasters"],
    ["review.html", "Review"],
  ];
  var THEMES = ["auto", "light", "dark"];

  function store(key, value) {
    try {
      if (value === undefined) return localStorage.getItem(key);
      localStorage.setItem(key, value);
    } catch (e) {
      return null;
    }
  }

  function applyTheme(theme) {
    var root = document.documentElement;
    if (theme === "light" || theme === "dark") root.setAttribute("data-theme", theme);
    else root.removeAttribute("data-theme");
  }

  var theme = store("va-theme") || "auto";
  applyTheme(theme);

  var mount = document.getElementById("topbar");
  if (mount) {
    var here = document.body.getAttribute("data-page");
    var links = PAGES.map(function (p) {
      var current = p[0] === here ? ' aria-current="page"' : "";
      return '<a href="' + p[0] + '"' + current + ">" + p[1] + "</a>";
    }).join("");
    mount.className = "topbar";
    mount.innerHTML =
      '<a class="brand" href="index.html"><i></i>Buddy</a><nav class="nav" aria-label="Screens">' +
      links +
      '</nav><button class="btn" id="theme-btn" type="button" aria-label="Colour theme"></button>';
    var btn = document.getElementById("theme-btn");
    var label = function () { btn.textContent = "Theme: " + theme; };
    label();
    btn.addEventListener("click", function () {
      theme = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
      store("va-theme", theme);
      applyTheme(theme);
      label();
    });
  }

  var SESSIONS = [
    { id: 1, mode: "toastmasters", title: "Why cities need night buses", when: "Today, 10:42", dur: "07:20", status: "ended", pill: ["ok", "Opus 14.2 MB"], stat: "6:12 speech · 149 wpm · 14 fillers", snip: "…a night route runs about four hundred thousand dollars a year, um, which is less than we spend on one underpass…" },
    { id: 2, mode: "system_design", title: "Design a link shortener", when: "Today, 09:15", dur: "41:05", status: "paused", pill: ["warn", "Paused"], stat: "In progress, not scored yet", snip: "…I would put a cache in front of the database, like Redis, with a least recently used eviction policy…" },
    { id: 3, mode: "system_design", title: "Design a rate limiter", when: "Yesterday, 20:30", dur: "36:48", status: "ended", pill: ["accent", "Compressing…"], stat: "Lean hire · weakest: capacity estimates", snip: "…token bucket per user, with the counters in Redis and a short TTL so cache eviction cleans up for us…" },
    { id: 4, mode: "toastmasters", title: "Table Topics: a place I'd go back to", when: "7 Dec, 18:02", dur: "01:48", status: "ended", pill: ["ok", "Opus 1.3 MB"], stat: "1:48 speech · 158 wpm · 5 fillers", snip: "…the market at six in the morning, when the fish arrives and nobody is talking yet…" },
    { id: 5, mode: "system_design", title: "Design a news feed", when: "5 Dec, 11:20", dur: "52:10", status: "ended", pill: ["ok", "Opus 19.8 MB"], stat: "Hire · weakest: reliability", snip: "…fan out on write for most users, but for accounts with millions of followers we switch to fan out on read…" },
    { id: 6, mode: "toastmasters", title: "The best advice I ignored", when: "2 Dec, 19:10", dur: "06:05", status: "ended", pill: ["ok", "Opus 11.6 MB"], stat: "5:48 speech · 141 wpm · 9 fillers", snip: "…my first manager told me to write things down, and I nodded, and I did not, for six years…" },
  ];

  var TOPICS = {
    system_design: [
      "Design a link shortener", "Design a rate limiter", "Design a news feed", "Design a chat app", "Design a notification service",
      "Design a web crawler", "Design a key-value store", "Design a ride-hailing dispatcher", "Design a video streaming service", "Design a distributed cache",
      "Design search autocomplete", "Design a file sync service", "Design a payment system", "Design a game leaderboard", "Design a ticket booking system",
      "Design a metrics and monitoring system", "Design a pastebin", "Design an API gateway", "Design a unique ID generator", "Design a food delivery service",
    ],
    tm_standard: [
      "Why cities need night buses", "The best advice I ignored", "A skill everyone should learn by thirty", "Why we should all write letters",
      "The case for boring technology", "What a bad boss taught me", "Why you should take the long way home", "The meeting that should have been an email",
      "Why curiosity beats talent", "A small habit that changed my year",
    ],
    tm_topics: [
      "A place I'd go back to", "A rule worth breaking", "Your first job", "Something you changed your mind about", "The best meal you have had",
      "A teacher you remember", "If you could live in another decade", "A thing you are bad at and enjoy anyway", "The last time you got lost", "An object you will never throw away",
    ],
  };

  window.VA = {
    SESSIONS: SESSIONS,
    TOPICS: TOPICS,
    norm: function (t) { return t.replace(/^Table Topics: /i, "").toLowerCase().replace(/[^a-z0-9 ]/g, "").replace(/\s+/g, " ").trim(); },
    done: function (title, mode) {
      var n = window.VA.norm(title);
      if (!n) return null;
      return SESSIONS.filter(function (s) { return s.mode === mode && window.VA.norm(s.title) === n; })[0] || null;
    },
    unused: function (kind, mode) {
      return TOPICS[kind].filter(function (t) { return !window.VA.done(t, mode); });
    },
    fmt: function (totalSeconds) {
      var s = Math.max(0, Math.floor(totalSeconds));
      var h = Math.floor(s / 3600);
      var m = Math.floor((s % 3600) / 60);
      var sec = s % 60;
      var mm = String(m).padStart(2, "0");
      var ss = String(sec).padStart(2, "0");
      return h > 0 ? h + ":" + mm + ":" + ss : mm + ":" + ss;
    },
    reduceMotion: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
    toast: function (text) {
      var old = document.querySelector(".toast");
      if (old) old.remove();
      var el = document.createElement("div");
      el.className = "toast";
      el.setAttribute("role", "status");
      el.textContent = text;
      document.body.appendChild(el);
      setTimeout(function () { el.remove(); }, 3200);
    },
    copy: function (text) {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(
          function () { window.VA.toast("Copied"); },
          function () { window.VA.toast("Select the text and copy it"); }
        );
      } else {
        window.VA.toast("Select the text and copy it");
      }
    },
  };
})();
