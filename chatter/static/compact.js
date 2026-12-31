// The compaction page. One click runs one range through the Compactor;
// while it runs the buttons are held and an elapsed clock ticks beside
// them. A stored result fetches the page again and swaps in its main
// section, so the budget, the counts and the review follow without a
// reload. A failure shows the reason and a Try again button. The log of
// this sitting's runs lives here and survives each swap.
(function () {
  "use strict";

  var history = [];
  var running = null;

  function main() {
    return document.getElementById("compact-main");
  }
  function byId(id) {
    return document.getElementById(id);
  }
  function clock(seconds) {
    var whole = Math.round(seconds);
    var rest = whole % 60;
    return Math.floor(whole / 60) + ":" + (rest < 10 ? "0" : "") + rest;
  }

  function paintLog() {
    var log = byId("compact-log");
    if (!log) {
      return;
    }
    log.textContent = "";
    history.forEach(function (text) {
      var item = document.createElement("li");
      item.textContent = text;
      log.appendChild(item);
    });
  }
  function note(text) {
    history.push(text);
    paintLog();
  }

  function hold(held) {
    ["compact-start", "l2-start"].forEach(function (id) {
      var button = byId(id);
      if (button) {
        button.disabled = held;
      }
    });
  }
  function live(text) {
    var span = byId("compact-live");
    if (span) {
      span.textContent = text;
    }
  }
  function failed(text, retry) {
    var box = byId("compact-failed");
    if (!box) {
      return;
    }
    box.textContent = "";
    if (!text) {
      box.classList.add("d-none");
      return;
    }
    box.appendChild(document.createTextNode(text + " "));
    if (retry) {
      var again = document.createElement("button");
      again.type = "button";
      again.className = "btn btn-sm btn-danger ms-2";
      again.textContent = "Try again";
      again.addEventListener("click", retry);
      box.appendChild(again);
    }
    box.classList.remove("d-none");
  }

  // Fetch the page again, newest digest in review, and swap the main
  // section. The query string is dropped so a reload shows the same.
  function refresh() {
    var url = window.location.pathname;
    return fetch(url, {headers: {Accept: "text/html"}}).then(function (response) {
      if (!response.ok) {
        throw new Error("HTTP " + response.status);
      }
      return response.text();
    }).then(function (html) {
      var fresh = new DOMParser().parseFromString(html, "text/html");
      var next = fresh.getElementById("compact-main");
      var current = main();
      if (next && current) {
        current.replaceWith(next);
        window.history.replaceState(null, "", url);
        paintLog();
      }
    });
  }

  function run(button) {
    if (running) {
      return;
    }
    var layer = button.dataset.layer;
    var anchor = button.dataset.anchor;
    var recent = button.dataset.recent;
    var path = layer === "L2" ? "/do-l2-compact" : "/do-compact";
    var started = Date.now();
    var what = layer + " on message " + anchor;
    var tail = (recent ? " " + recent : "") + " You can keep reviewing.";

    function tick() {
      live("Compacting " + what + " · " + clock((Date.now() - started) / 1000) + " elapsed." + tail);
    }
    hold(true);
    failed(null);
    tick();
    running = window.setInterval(tick, 1000);

    function done() {
      window.clearInterval(running);
      running = null;
    }
    function retry() {
      var again = byId(layer === "L2" ? "l2-start" : "compact-start");
      if (again) {
        run(again);
      }
    }
    function fail(text) {
      done();
      hold(false);
      live("");
      failed(what + " was not stored: " + text + " Nothing changed.", retry);
    }

    var body = new FormData();
    body.append("conversation_id", main().dataset.conversation);
    fetch(path, {method: "POST", body: body}).then(function (response) {
      return response.json().then(function (payload) {
        return {status: response.status, payload: payload};
      }, function () {
        return {status: response.status, payload: null};
      });
    }).then(function (reply) {
      var payload = reply.payload;
      if (!payload) {
        fail("the server answered HTTP " + reply.status + " with no result.");
        return;
      }
      if (payload.reason) {
        fail(payload.reason + ".");
        return;
      }
      done();
      var took = clock(payload.duration);
      var line = "Stored " + what + " in " + took + ". " + payload.saved + ".";
      if (layer === "L1") {
        line += " Folded " + payload.folded + " replies.";
      }
      note(line);
      live("Stored " + what + ". Updating the page.");
      return refresh().catch(function (error) {
        live("Stored " + what + ", but the page did not refresh: " + error.message + ". Reload to see it.");
        hold(false);
      });
    }).catch(function (error) {
      fail("the request did not complete: " + error.message + ".");
    });
  }

  document.addEventListener("click", function (event) {
    var button = event.target.closest("#compact-start, #l2-start");
    if (button && !button.disabled) {
      run(button);
    }
  });
})();
