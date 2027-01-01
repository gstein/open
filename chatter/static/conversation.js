// The conversation page. The shared Regenerate and Edit forms with their
// confirmations and model, the copy buttons, short times with a divider per day, the tool
// panels, the composer with its draft kept across a failed send, and
// opening the page at the latest user line.
(function () {
  "use strict";

  function show(el, display) {
    el.classList.remove("d-none");
    el.classList.add(display);
  }

  // One regenerate form for every reply. The reply's button carries the
  // message id as its own name and value, so it must stay enabled while
  // the browser reads the form; a flag guards against a second submit.
  var busy = false;
  document.getElementById("regen-form").addEventListener("submit", function (event) {
    if (busy || !confirm("Regenerate this reply as a new conversation? The original stays.")) {
      event.preventDefault();
      return;
    }
    busy = true;
    document.getElementById("regen-model").value = document.getElementById("model").value;
    show(document.getElementById("sending"), "d-flex");
  });

  // One edit form for every user line. Opening moves it under that line,
  // with the line's text in the box and the persona back at "prior".
  var editForm = document.getElementById("edit-form");
  var editText = document.getElementById("edit-text");
  document.querySelectorAll(".edit-open").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var entry = btn.closest(".copy-block");
      document.getElementById("edit-message").value = btn.dataset.message;
      document.getElementById("edit-prompt").value = "prior";
      editText.value = entry.querySelector(".copy-source").textContent;
      entry.append(editForm);
      editForm.classList.remove("d-none");
      editText.focus();
    });
  });
  document.getElementById("edit-cancel").addEventListener("click", function () {
    editForm.classList.add("d-none");
  });
  editForm.addEventListener("submit", function (event) {
    if (busy || !confirm("Edit this message as a new conversation? The original stays.")) {
      event.preventDefault();
      return;
    }
    busy = true;
    document.getElementById("edit-model").value = document.getElementById("model").value;
    editForm.querySelector("button[type=submit]").disabled = true;
    show(document.getElementById("sending"), "d-flex");
  });

  // Copy buttons: the icon becomes a checkmark (or an X) for two seconds.
  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    var icon = btn.querySelector("i");
    var timer;
    function flash(iconClass, label) {
      clearTimeout(timer);
      icon.className = "bi " + iconClass;
      btn.setAttribute("aria-label", label);
      timer = setTimeout(function () {
        icon.className = "bi bi-clipboard";
        btn.setAttribute("aria-label", "Copy");
      }, 2000);
    }
    btn.addEventListener("click", function () {
      var source = btn.closest(".copy-block").querySelector(".copy-source");
      var copied = navigator.clipboard
        ? navigator.clipboard.writeText(source.innerText)
        : Promise.reject();
      copied.then(
        function () { flash("bi-check-lg text-success", "Copied"); },
        function () { flash("bi-x-lg text-danger", "Copy failed"); }
      );
    });
  });

  // Short times, a divider per day, and the model only where it changes.
  // An unrecognized timestamp is left as the server wrote it.
  var stamp = /^(?<y>\d+)-(?<mo>\d+)-(?<d>\d+).(?<h>\d+):(?<mi>\d+)/;
  document.querySelectorAll(".log").forEach(function (log) {
    var lastDay = "";
    var lastModel = "";
    log.querySelectorAll(".entry").forEach(function (entry) {
      var time = entry.querySelector("time");
      var raw = time.textContent.trim();
      var match = stamp.exec(raw);
      if (match) {
        var g = match.groups;
        var when = new Date(+g.y, g.mo - 1, +g.d, +g.h, +g.mi);
        var day = when.toLocaleDateString(undefined,
          { weekday: "short", month: "short", day: "numeric", year: "numeric" });
        time.title = raw;
        time.textContent = when.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
        if (day !== lastDay) {
          var divider = document.createElement("div");
          divider.className = "divider small text-muted mb-3";
          divider.textContent = day;
          entry.before(divider);
          lastDay = day;
        }
      }
      var model = entry.querySelector(".model");
      if (model) {
        if (model.textContent === lastModel) model.classList.add("d-none");
        lastModel = model.textContent;
      }
    });
  });

  // The fork modal. The opener names the message, if any, and its role;
  // the words, the model field and the button follow from that. A fork
  // at a user line writes the reply now, so only it offers a model.
  var forkModal = document.getElementById("fork-modal");
  var forkIntro = {
    duplicate: "A new conversation with this whole log, under the persona you choose. " +
      "The next turn uses that persona plus this log; one that contradicts the log fights it.",
    user: "A new conversation cut at this line. The model you choose writes its reply now, " +
      "under the persona you choose.",
    assistant: "A new conversation cut at this reply. Your next line starts it, and you " +
      "choose the model then."
  };
  forkModal.addEventListener("show.bs.modal", function (event) {
    var opener = event.relatedTarget;
    var message = opener.dataset.message || "";
    var kind = message ? opener.dataset.role : "duplicate";
    document.getElementById("fork-message").value = message;
    document.getElementById("fork-title").textContent =
      message ? "Fork from message " + message : "Duplicate this conversation";
    document.getElementById("fork-intro").textContent = forkIntro[kind];
    document.getElementById("fork-model-field").classList.toggle("d-none", kind !== "user");
    var model = document.getElementById("fork-model");
    model.disabled = kind !== "user";
    model.value = document.getElementById("model").value;
    document.getElementById("fork-submit").textContent = message ? "Fork" : "Duplicate";
  });
  document.getElementById("fork-form").addEventListener("submit", function () {
    document.getElementById("fork-submit").disabled = true;
  });

  // Opening a tool puts the cursor in its field.
  document.getElementById("tools").addEventListener("shown.bs.collapse", function (event) {
    var field = event.target.querySelector(".tool-focus");
    if (field) field.focus();
  });

  var extractForm = document.getElementById("extract-form");
  var extracting = false;
  extractForm.addEventListener("submit", function (event) {
    if (extracting) {
      event.preventDefault();
      return;
    }
    extracting = true;
    document.getElementById("extract-button").disabled = true;
    show(document.getElementById("extracting"), "d-inline-flex");
  });

  var form = document.getElementById("send-form");
  var box = document.getElementById("text");
  var log = document.getElementById("log");
  var sending = false;

  function latestFromUser() {
    return Array.from(log.querySelectorAll(".from-user")).pop();
  }
  function squash(text) {
    return text.replace(/\s+/g, " ").trim();
  }

  // Keep the text across a failed send: restore it unless it reached the log.
  var draftKey = "chatter-draft-" + form.dataset.conversation;
  var draft = sessionStorage.getItem(draftKey);
  if (draft !== null) {
    var latest = latestFromUser();
    var logged = latest ? latest.querySelector(".copy-source").textContent : "";
    if (squash(logged) !== squash(draft)) box.value = draft;
    sessionStorage.removeItem(draftKey);
  }

  box.addEventListener("keydown", function (event) {
    if (event.key !== "Enter" || event.isComposing || event.shiftKey) return;
    event.preventDefault();
    if (event.ctrlKey || event.altKey || event.metaKey) {
      box.setRangeText("\n", box.selectionStart, box.selectionEnd, "end");
      return;
    }
    if (!sending) form.requestSubmit();
  });

  form.addEventListener("submit", function (event) {
    if (sending) {
      event.preventDefault();
      return;
    }
    sending = true;
    sessionStorage.setItem(draftKey, box.value);
    document.getElementById("send-button").disabled = true;
    box.readOnly = true;

    // Show the message at once. The real entry replaces it on the next page load.
    var entry = document.createElement("div");
    entry.className = "entry mb-3 text-end";
    var bubble = document.createElement("div");
    bubble.className = "bubble d-inline-block text-start message border rounded p-2 bg-primary-subtle";
    bubble.textContent = box.value;
    entry.append(bubble);
    log.append(entry);
    var wait = document.getElementById("sending");
    show(wait, "d-flex");
    window.scrollTo(0, document.documentElement.scrollHeight);

    // The browser reads the form after this handler returns, so clear it later.
    setTimeout(function () { box.value = ""; }, 0);
  });

  // Back button: reload, rather than revive a page that is still locked.
  window.addEventListener("pageshow", function (event) {
    if (event.persisted) location.reload();
  });

  // Open at your latest message, so a long reply starts at its top.
  history.scrollRestoration = "manual";
  document.addEventListener("DOMContentLoaded", function () {
    var target = latestFromUser();
    if (target) {
      var header = document.querySelector(".conv-header");
      target.style.scrollMarginTop = (header.offsetHeight + 16) + "px";
      target.scrollIntoView({ behavior: "instant", block: "start" });
    }
    box.focus({ preventScroll: true });
  });
})();
