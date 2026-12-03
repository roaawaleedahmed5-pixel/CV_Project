"use strict";

const data = window.MILESTONE_DATA;
const main = document.querySelector("#content");
const navigation = document.querySelector("#navigation");
const pages = [
  ["overview", "Overview", "⌂", ""],
  ["dataset", "Dataset", "◫", "Meet the photos and the three data splits."],
  ["preprocessing", "Preprocessing", "◩", "See the pixels change and find out why C21 won."],
  ["features", "Feature extraction", "▤", "Compare the seven ways a photo becomes numbers."],
  ["predictions", "Classifier demo", "◎", "Inspect real guesses and the neighbours that voted."],
  ["results", "Results", "▥", "Compare feature sets, recipes, and K-NN settings."],
  ["selection", "Selection & costs", "◇", "Explore mRMR, storage, and measured runtime."],
];
const featureInfo = {
  colour: ["Colour", 88, "Member 1", "Summarises red, green, blue and HSV values. Six channels provide four statistics each, and four 16-bin histograms count how common different colours are."],
  lbp: ["LBP", 50, "Member 2", "Local Binary Patterns compare each pixel with eight neighbours. The method counts 10 patterns across the whole photo and each of four grid cells."],
  glcm: ["GLCM", 40, "Member 2", "A grey-level co-occurrence matrix counts pairs of brightness levels. Two distances, four directions and five statistics describe local texture."],
  hog: ["HOG", 1764, "Member 3", "Histograms of Oriented Gradients measure where brightness changes. On a 64 × 64 C21 image, 49 overlapping blocks yield 36 numbers each."],
  pooled_hog: ["Pooled HOG", 36, "Member 3", "Averages matching positions across HOG blocks. It gives a compact summary of edge directions and loses exact spatial location."],
  backbone: ["Swin-Tiny", 768, "Member 4", "An ImageNet-pretrained transformer describes image patches. Its original output layer was removed and its weights stayed frozen. The remaining network gives 768 numbers per photo."],
  bovw: ["SIFT BoVW", 100, "Member 4", "SIFT finds local keypoints. K-means on TRAIN learns a visual vocabulary, and each point votes for its closest visual word. The team selected 100 words on VAL."],
  all_handcrafted: ["All handcrafted", 1978, "Member 5", ""],
  all: ["ALL features", 2846, "Member 5", ""],
};
const names = Object.fromEntries(Object.entries(featureInfo).map(([key, info]) => [key, info[0]]));
const state = {
  preparation: "C21", feature: "colour", split: "test", recipe: "c21", model: "K-NN",
  gridFeature: "backbone", gallery: "all", sample: 0, subset: "100", demoClassifier: "knn",
};

const number = value => Number(value).toLocaleString("en-US");
const percent = value => `${(100 * Number(value)).toFixed(2)}%`;
const mib = value => `${(Number(value) / 1048576).toFixed(2)} MiB`;
const escape = value => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const heading = (area, title, description) => `
  <div class="page-head"><div class="eyebrow">${area}</div><h1>${title}</h1>
  <p class="subtitle">${description}</p></div>`;
const callout = (title, body) => `<div class="callout"><strong>${title}</strong><p>${body}</p></div>`;
const chips = (key, choices) => `<div class="controls">${choices.map(([value, label]) =>
  `<button class="chip" type="button" data-key="${key}" data-value="${value}" aria-pressed="${String(state[key]) === String(value)}">${label}</button>`).join("")}</div>`;
const select = (key, label, choices) => `<label class="control-label">${label}
  <select data-key="${key}">${choices.map(([value, name]) =>
    `<option value="${value}" ${String(state[key]) === String(value) ? "selected" : ""}>${escape(name)}</option>`).join("")}</select></label>`;
const table = (headers, rows, highlight = () => false) => `
  <div class="table-scroll"><table><thead><tr>${headers.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead>
  <tbody>${rows.map((row, i) => `<tr class="${highlight(i) ? "winner" : ""}">${row.map(v => `<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
const metrics = rows => `<div class="metrics">${rows.map(([value, label]) =>
  `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`).join("")}</div>`;
const figure = (src, caption) => `<a class="figure-link" href="${src}" target="_blank" rel="noopener">
  <img class="figure" src="${src}" alt="${escape(caption)}"></a><p class="caption">${caption}</p>`;
const bars = rows => `<div class="bars">${rows.map(([label, value]) =>
  `<div class="bar-row"><span>${label}</span><div class="bar-fill" aria-hidden="true"><span style="width:${Number(value)*100}%"></span></div><strong>${percent(value)}</strong></div>`).join("")}</div>`;

function overview() {
  return `<section class="hero">
    <div class="hero-copy"><div class="eyebrow">CSE480 · MILESTONE 1 WALKTHROUGH</div>
      <h1>From pixels to<br><em>pet breeds.</em></h1>
      <p>Follow a photograph through the project, from its first colour measurements to a breed prediction. Explore the choices that made a difference.</p>
      <div class="actions"><a class="button primary" href="#dataset">Start the walkthrough</a><a class="button" href="#predictions">Inspect predictions</a></div>
    </div>
    <div class="hero-art">
      <div class="hero-frame"><img src="${data.hero[0]}" alt="Beagle from the Oxford-IIIT Pet dataset"></div>
      <div class="portrait-frame"><img src="${data.hero[1]}" alt="Bombay cat from the Oxford-IIIT Pet dataset"></div>
      <span>Oxford-IIIT Pet photographs</span>
    </div>
  </section>
  ${metrics([["7,349", "Photos across all splits"], ["37", "Cat and dog breeds"], ["9", "Feature sets compared"], [percent(data.accuracy), "Best official TEST accuracy"]])}
  <div class="section-line"><h2>Follow the pipeline</h2><p>Open any step to explore it.</p></div>
  <div class="steps">${pages.slice(1).map(([id, label, , description], n) => `
    <a class="step-card" href="#${id}"><span class="step-number">0${n + 1}</span><h3>${label}</h3><p>${description}</p></a>`).join("")}</div>`;
}

function dataset() {
  const total = data.splits.reduce((sum, split) => sum + split.count, 0);
  const uses = ["Reference photos and TRAIN-only scaling, vocabulary fitting and mRMR.", "Choose preprocessing, vocabulary size, K, distance and feature count.", "Score the frozen choices on the official held-out photos."];
  return `${heading("Dataset · Member 1", "Start with the photographs", "Oxford-IIIT Pet contains labelled photographs of 37 cat and dog breeds. Everyone begins with the same saved photo IDs, labels and split membership.")}
  ${metrics(data.splits.map(split => [number(split.count), split.name.toUpperCase() + " images"]).concat([["42", "Stratified split seed"]]))}
  <section class="panel"><h2>Three groups, three jobs</h2>
    <div class="split-track" aria-label="Relative sizes of TRAIN, VAL and TEST">${data.splits.map(split => `<span style="flex:${split.count / total}"></span>`).join("")}</div>
    ${table(["Split", "Images", "How it’s used"], data.splits.map((split, i) => [split.name.toUpperCase(), number(split.count), uses[i]]))}
  </section>
  <div class="two"><section class="panel"><h2>What a row describes</h2><p>Each CSV row gives a photo ID, a breed label and a split. A feature matrix adds one row of measurements per photo. The ID checks make sure each measurement stays attached to the right label.</p></section>
  <section class="panel"><h2>Meet the breeds</h2><p>${data.breeds.join(" · ")}</p></section></div>
  ${callout("Keep TEST separate", "The official TEST photos measure how well a configuration works after the team has chosen its settings on VAL.")}`;
}

function preprocessing() {
  const option = data.preprocessing.find(row => row.config === state.preparation);
  const example = data.preparations[state.preparation];
  return `${heading("Preprocessing · Member 1", "See what changes before extraction", "Choose a recipe and compare the same Bombay cat photo before and after processing. The measurements below come from the full validation sweep.")}
  <div class="two wide-left">
    <section class="panel"><div class="controls">${select("preparation", "Photo recipe", Object.entries(data.preparations)
      .filter(([id]) => id !== "raw").map(([id]) => { const row = data.preprocessing.find(r => r.config === id); return [id, `${id} · ${row.resolution} × ${row.resolution} · ${row.recipe}`]; }))}</div>
      <div class="image-grid"><div><img src="${data.preparations.raw.image}" alt="Original Bombay cat example"><p class="caption">Original TRAIN photo</p></div>
      <div><img src="${example.image}" alt="Bombay cat after ${state.preparation} preparation"><p class="caption">${option.config} · ${option.recipe}</p></div></div>
      <div class="hist-grid"><canvas class="histogram" data-histogram="raw" role="img" aria-label="Original red green and blue intensity histograms"></canvas>
      <canvas class="histogram" data-histogram="${option.config}" role="img" aria-label="Prepared red green and blue histograms"></canvas></div>
      <p class="caption">RGB distributions before and after. C06 uses signed z-scores clipped to the plotted range. Its photo is mapped to visible colours for display.</p>
    </section>
    <div><section class="panel"><h2>${option.config}</h2><p>${option.resolution} × ${option.resolution} · ${option.recipe}</p>
      ${table(["Measurement", "VAL"], [["Standard 1-NN", percent(option.original_accuracy)], ["Correct guesses", `${option.original_correct} / ${option.val_count}`], ["Handcrafted columns", number(option.features)], ["Family-balanced 1-NN", percent(option.balanced_accuracy)]])}
    </section>${callout("Why the team picked C21", "64 × 64 bicubic resize followed by a 3 × 3 median filter. It gave the best standard handcrafted 1-NN score in the study, 86 of 736 correct on VAL.")}</div>
  </div>
  <section class="panel"><h2>The full preprocessing sweep</h2><p class="subtitle">The balanced column comes from a separate exploratory weighting rule.</p>
    ${table(["Recipe", "Size", "Operation", "Columns", "Standard VAL", "Balanced VAL"], data.preprocessing.map(r => [
      r.config, r.resolution, escape(r.recipe), number(r.features), percent(r.original_accuracy), percent(r.balanced_accuracy),
    ]), index => data.preprocessing[index].config === "C21")}
  </section>`;
}

function features() {
  const [name, width, member, description] = featureInfo[state.feature];
  const methods = Array.from(Object.keys(data.featureExamples));
  return `${heading("Feature extraction", "Turn a photo into numbers", "Each descriptor keeps a different kind of information. Choose one to see what it measures, how many columns it adds, and a real example.")}
  ${chips("feature", methods.map(key => [key, names[key]]))}
  <div class="two wide-left"><section class="panel">
    <div class="eyebrow">${member} · ${number(width)} columns</div><h2>${name}</h2><p>${description}</p>
    ${figure(data.figures[state.feature], `${name} illustration from the project. Open the figure to zoom.`)}
  </section><section class="panel"><h2>Inside the vector</h2><p>First 12 values from a real TRAIN photo, <strong>Bombay_125</strong>. The feature dictionary explains each column.</p>
    ${table(["Column", "Value"], data.featureExamples[state.feature].map(row => [escape(row.label), row.value.toFixed(5)]))}
  </section></div>
  ${callout("Member 5 joins matching rows", "Colour, LBP, GLCM, HOG and pooled HOG give 1,978 C21 handcrafted columns. Adding 768 Swin-Tiny and 100 BoVW columns makes 2,846 columns in ALL. The same image ID stays on each joined row.")}`;
}

function predictions() {
  const knn = state.demoClassifier === "knn";
  const gallery = data.gallery.map(photo => knn ? photo : {...photo, ...photo.one});
  const selected = gallery[state.sample];
  const label = selected.correct ? "Correct guess" : "Incorrect guess";
  const candidates = gallery.map((x, i) => [x, i]).filter(([x]) =>
    state.gallery === "all" || x.correct === (state.gallery === "correct"));
  const voteCounts = new Map();
  for (const item of selected.neighbours) voteCounts.set(item.breed, (voteCounts.get(item.breed) || 0) + 1);
  const votes = Array.from(voteCounts).map(([breed, count]) => `${breed} · ${count}`).join("  /  ");
  return `${heading("Classification · Member 5", "See the neighbours vote", "Swin-Tiny gives each photo 768 numbers. TRAIN-only scaling puts the columns on comparable scales. Compare the single closest example with the five-neighbour vote.")}
  ${chips("demoClassifier", [["knn", "Cosine K-NN · K=5"], ["one", "Euclidean 1-NN"]])}
  <div class="two"><section class="panel"><img class="prediction-hero" src="${selected.image}" alt="TEST photo of ${selected.actual}">
    <div class="section-line"><h2 class="prediction-title">${selected.prediction}</h2><span class="pill ${selected.correct ? "" : "error"}">${label}</span></div>
    <p><strong>Actual breed</strong> · ${selected.actual}</p><p class="caption">Official TEST image · ${escape(selected.id)}</p>
  </section><section class="panel"><h2>Closest TRAIN examples</h2>
    ${table(["Rank", "Breed", knn ? "Cosine similarity" : "Euclidean distance"], selected.neighbours.map((item, i) => [i + 1, item.breed, (knn ? item.similarity : item.distance).toFixed(4)]))}
    <p><strong>Votes</strong> · ${votes}</p>
    <p class="caption">${knn ? "The majority wins. If votes tie, the closest neighbour among the tied breeds decides." : "The single nearest TRAIN example under Euclidean distance supplies the prediction."}</p>
  </section></div>
  <section class="panel"><h2>Pick a TEST photo</h2>
    ${chips("gallery", [["all", "All examples"], ["correct", "Correct"], ["incorrect", "Incorrect"]])}
    <div class="gallery">${candidates.map(([photo, i]) => `<button class="sample" type="button" data-key="sample" data-value="${i}" aria-pressed="${i === Number(state.sample)}">
      <img loading="lazy" src="${photo.image}" alt=""><strong>${photo.actual}</strong><small>Guess · ${photo.prediction}</small></button>`).join("")}</div>
    <p class="caption">Twelve real TEST examples sampled for inspection. The neighbours and guesses use saved embeddings.</p>
  </section>`;
}

function results() {
  const results = data.results[state.recipe];
  const scores = results.sets.filter(row => row.classifier === state.model);
  const accuracy = `${state.split}_accuracy`;
  const sorted = [...scores].sort((a, b) => Number(b[accuracy]) - Number(a[accuracy]));
  const winner = sorted[0];
  const grid = results.grid.filter(row => row.feature_set === state.gridFeature);
  return `${heading("Evaluation · Member 5", "Compare the experiments", "Each feature set has its own score. The headline result is 90.57% on official TEST for Swin-Tiny with cosine K-NN and five neighbours.")}
    <div class="two"><section class="panel"><h2>Accuracy by feature set</h2>
      ${chips("recipe", [["c21", "C21"], ["baseline", "128 × 128 baseline"]])}
      ${chips("split", [["val", "VAL"], ["test", "TEST"]])}
      ${chips("model", [["1-NN", "1-NN"], ["K-NN", "Tuned K-NN"]])}
      ${bars(sorted.map(row => [names[row.feature_set], row[accuracy]]))}
      <p class="caption">${state.split.toUpperCase()} scores · ${names[winner.feature_set]} leads this comparison.</p>
    </section><section class="panel"><h2>K-NN validation grid</h2>
      <div class="controls">${select("gridFeature", "Feature set", Object.entries(names))}</div>
      ${table(["Distance", "K", "VAL", "Chosen"], grid.map(r => [
        r.distance, r.k, percent(r.val_accuracy), r.chosen_knn === "True" ? "Yes" : "",
      ]), i => grid[i].chosen_knn === "True")}
      <p class="caption">Settings were picked on VAL. TEST measures the frozen choice.</p>
    </section></div>
    <section class="panel"><h2>Full score table</h2>
      ${table(["Feature set", "Columns", "Distance", "K", "VAL accuracy", "TEST accuracy", "TEST macro-F1"], scores.map(r => [
        names[r.feature_set], number(r.features), r.distance, r.k, percent(r.val_accuracy), percent(r.test_accuracy), percent(r.test_macro_f1),
      ]), i => scores[i] === winner)}
    </section>
    <section class="panel"><h2>${state.recipe === "c21" ? "C21" : "128 × 128"} ${state.split.toUpperCase()} confusion matrices</h2>
      ${figure(data.figures[`${state.split}${state.recipe === "baseline" ? "_baseline" : ""}_confusion`], "Tuned K-NN. Rows are true breeds and columns are predicted breeds. Diagonals count correct guesses.")}
    </section>`;
}

function selection() {
  const results = data.results[state.recipe];
  const row = results.mrmr.find(item => item.selected_features === state.subset);
  const all = results.sets.find(r => r.feature_set === "all" && r.classifier === "K-NN");
  const winner = results.sets.find(r => r.feature_set === "backbone" && r.classifier === "K-NN");
  const cost = results.cost.filter(r => r.feature_set === state.gridFeature);
  return `${heading("Feature selection · Member 5", "Keep the measurements that help", "mRMR chooses columns using TRAIN. It looks for features that help distinguish breeds and avoids repeating information already selected.")}
    ${chips("recipe", [["c21", "C21"], ["baseline", "128 × 128 baseline"]])}
    <div class="two"><section class="panel"><h2>Choose a subset size</h2>
      ${chips("subset", [["20", "20 columns"], ["50", "50 columns"], ["100", "100 columns"]])}
      ${table(["Measurement", "Result"], [["VAL accuracy", percent(row.val_accuracy)], ["TEST accuracy", percent(row.test_accuracy)], ["Selection time", `${Number(row.selection_seconds).toFixed(2)} s`], ["Columns came from", "Swin-Tiny"]])}
      <p class="caption">100 columns won on VAL for both recipes. They retained the same coordinates.</p>
    </section><section class="panel"><h2>Official TEST comparison</h2>
      ${bars([["Swin-Tiny alone", winner.test_accuracy], [`mRMR · ${row.selected_features}`, row.test_accuracy], ["Full ALL", all.test_accuracy]])}
      <p class="caption">The full ALL and mRMR rows use cosine K-NN with K=15. Swin-Tiny alone uses K=5.</p>
    </section></div>
    <section class="panel"><h2>Extraction and storage costs</h2>
      ${table(["Method", "VAL ms per image", "TRAIN features", "VAL features"], results.extraction.map(r => [
        names[r.feature_set], Number(r.val_extraction_ms_per_image).toFixed(2), mib(r.train_feature_bytes), mib(r.val_feature_bytes),
      ]))}
      <p class="caption">These timings came from different machines. HOG and pooled HOG share computation, and LBP and GLCM share preparation. Matrix sizes exclude model weights.</p>
    </section>
    <section class="panel"><h2>Classifier runtime</h2>
      <div class="controls">${select("gridFeature", "Feature set", Object.entries(names))}</div>
      ${table(["Distance", "K", "VAL evaluation ms per image"], cost.map(r => [
        r.distance, r.k, Number(r.evaluation_ms_per_image).toFixed(3),
      ]))}
      <p class="caption">Includes scaling, distances, ranking and voting. Excludes file I/O.</p>
    </section>`;
}

const views = { overview, dataset, preprocessing, features, predictions, results, selection };
const pageId = () => {
  const id = location.hash.slice(1);
  return Object.hasOwn(views, id) ? id : "overview";
};

function drawHistograms() {
  const colours = ["#ad4d47", "#59744f", "#576a8d"];
  for (const canvas of main.querySelectorAll("canvas[data-histogram]")) {
    const series = data.preparations[canvas.dataset.histogram].histogram;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.fillStyle = "#fbf0e7";
    ctx.fillRect(0, 0, width, height);
    const max = Math.max(...series.flat());
    const step = (width - 12) / series[0].length;
    series.forEach((channel, i) => {
      ctx.strokeStyle = colours[i];
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      channel.forEach((value, j) => {
        const x = 6 + j * step;
        const y = height - 7 - (height - 16) * value / max;
        if (j === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }
}

function render(moveFocus = false) {
  const id = pageId();
  const index = pages.findIndex(page => page[0] === id);
  document.querySelector("#breadcrumb").textContent = pages[index][1];
  navigation.innerHTML = pages.map(([id, label, icon], i) =>
    `<a href="#${id}" ${i === index ? 'aria-current="page"' : ""}><span class="nav-icon" aria-hidden="true">${icon}</span>${label}</a>`).join("");
  main.innerHTML = views[id]() + (index === 0 ? "" : `
    <div class="nav-footer"><a class="button" href="#${pages[index - 1][0]}">${pages[index - 1][1]}</a>
    ${index < pages.length - 1 ? `<a class="button primary" href="#${pages[index + 1][0]}">Next · ${pages[index + 1][1]}</a>` : ""}</div>`);
  if (moveFocus) {
    window.scrollTo(0, 0);
    main.focus({ preventScroll: true });
  }
  drawHistograms();
}

function update(key, value) {
  state[key] = value;
  if (key === "demoClassifier") state.gallery = "all";
  const correct = sample => state.demoClassifier === "knn" ? sample.correct : sample.one.correct;
  if (key === "gallery" && value !== "all" &&
      correct(data.gallery[state.sample]) !== (value === "correct")) {
    state.sample = data.gallery.findIndex(sample => correct(sample) === (value === "correct"));
  }
  render();
  const controls = Array.from(main.querySelectorAll("[data-key]"));
  const replacement = controls.find(control => control.dataset.key === key &&
    (control.tagName === "SELECT" || control.dataset.value === value));
  replacement?.focus({ preventScroll: true });
}

main.addEventListener("click", event => {
  const button = event.target.closest("button[data-key]");
  if (button) update(button.dataset.key, button.dataset.value);
});
main.addEventListener("change", event => {
  const select = event.target.closest("select[data-key]");
  if (select) update(select.dataset.key, select.value);
});
window.addEventListener("hashchange", () => {
  if (location.hash !== "#content") render(true);
});
window.addEventListener("resize", drawHistograms);
render();
