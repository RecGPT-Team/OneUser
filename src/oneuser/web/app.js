const byId = id => document.getElementById(id);
let session, busy = false;
const names = {
  scroll_up: "Scroll up",
  scroll_down: "Scroll down",
  detail_scroll_up: "Detail scroll up",
  detail_scroll_down: "Detail scroll down",
  back: "Back to feed",
  like: "Like",
  save: "Save",
  add_to_cart: "Add to cart",
  purchase: "Purchase",
  open_reviews: "Open reviews",
  comment: "Post comment",
  end: "End session"
};

async function call(path, fields) {
  if (busy) return;
  busy = true;
  byId("error").textContent = "";
  try {
    const response = await fetch("/api/" + path, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({session, ...fields})
    });
    const data = await response.json();
    if (!response.ok) throw Error(data.error);
    if (data.session) session = data.session;
    render(data);
  } catch (e) {
    byId("error").textContent = e.message;
  } finally {
    busy = false;
  }
}

function button(text, fn) {
  const el = document.createElement("button");
  el.textContent = text;
  el.onclick = fn;
  return el;
}

function step(name, args = {}) {
  return call("step", {action: {name, arguments: args}});
}

function render(data) {
  const view = byId("view"), actions = byId("actions"), media = byId("media"), trace = byId("trace");
  view.replaceChildren();
  actions.replaceChildren();
  media.replaceChildren();
  trace.replaceChildren();
  byId("layout").value = data.layout;
  byId("modality").value = data.modality;

  for (const block of data.observation.content) {
    if (block.kind === "image") {
      const img = document.createElement("img");
      img.src = block.value;
      img.alt = data.page === "feed" ? "Feed view" : "Item detail";
      if (data.page === "feed" && !data.done) {
        img.className = "clickable";
        img.onclick = e => {
          const r = img.getBoundingClientRect();
          step("click", {
            x: Math.floor((e.clientX - r.left) * img.naturalWidth / r.width),
            y: Math.floor((e.clientY - r.top) * img.naturalHeight / r.height)
          });
        };
      }
      view.append(img);
    } else if (block.kind === "text") {
      const pre = document.createElement("pre");
      try {
        pre.textContent = JSON.stringify(JSON.parse(block.value), null, 2);
      } catch {
        pre.textContent = block.value;
      }
      view.append(pre);
    }
  }

  for (const item of data.media) {
    if (item.video) {
      const details = document.createElement("details"),
        summary = document.createElement("summary"),
        video = document.createElement("video");
      summary.textContent = "Play item video - " + item.title;
      video.src = item.video;
      video.controls = true;
      video.preload = "metadata";
      details.append(summary, video);
      media.append(details);
    }
    if (item.audio) {
      const details = document.createElement("details"),
        summary = document.createElement("summary"),
        audio = document.createElement("audio");
      summary.textContent = "Play item audio - " + item.title;
      audio.src = item.audio;
      audio.controls = true;
      audio.preload = "metadata";
      details.append(summary, audio);
      media.append(details);
    }
  }

  for (const spec of data.actions) {
    if (spec.name === "click") {
      for (const id of spec.parameters.item_id || []) {
        actions.append(button("Open " + id, () => step("click", {item_id: id})));
      }
    } else if (spec.name === "comment") {
      const field = document.createElement("input");
      field.setAttribute("aria-label", "Item comment");
      field.placeholder = "Item comment";
      actions.append(field, button(names.comment, () => step("comment", {text: field.value})));
    } else {
      actions.append(button(names[spec.name] || spec.name, () => step(spec.name)));
    }
  }

  byId("empty").hidden = data.trace.length > 0;
  for (const row of data.trace) {
    const li = document.createElement("li"), detail = document.createElement("small");
    li.textContent = names[row.action.name] || row.action.name;
    const ev = row.events.find(e => e.item_id);
    const firstTag = ev && typeof ev.first_time === "boolean" ? (ev.first_time ? "first" : "repeat") : null;
    detail.textContent = row.rejected || [ev?.item_id, firstTag, row.page].filter(Boolean).join(" / ");
    li.append(detail);
    trace.append(li);
  }
}

function reset() {
  return call("reset", {layout: byId("layout").value, modality: byId("modality").value});
}
byId("reset").onclick = reset;
byId("layout").onchange = e => call("layout", {layout: e.target.value});
byId("modality").onchange = e => call("modality", {modality: e.target.value});
reset();
