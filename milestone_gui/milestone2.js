"use strict";

const data = window.MILESTONE_TWO;
const byId = id => document.getElementById(id);
const percent = value => `${(Number(value) * 100).toFixed(2)}%`;
const integer = value => Number(value).toLocaleString("en-US");
const breed = value => value.replaceAll("_", " ");
const safe = value => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");

const table = (headers, rows, selected = -1) => `
  <table><thead><tr>${headers.map(label => `<th scope="col">${safe(label)}</th>`).join("")}</tr></thead>
  <tbody>${rows.map((row, index) => `<tr${index === selected ? ' class="winner"' : ""}>
    <th scope="row">${safe(row[0])}</th>${row.slice(1).map(cell => `<td>${safe(cell)}</td>`).join("")}
  </tr>`).join("")}</tbody></table>`;

function switches(target, choices, draw) {
  const buttons = choices.map(([key, label]) => {
    const button = document.createElement("button");
    button.className = "chip";
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => select(key));
    target.append(button);
    return [key, button];
  });
  function select(key) {
    buttons.forEach(([id, button]) => button.setAttribute("aria-pressed", id === key));
    draw(key);
  }
  select(choices[0][0]);
}

function bars(target, items) {
  target.innerHTML = items.map(([label, value]) => `
    <div class="bar-row"><span>${safe(label)}</span><span class="bar-fill" aria-hidden="true">
      <span style="width:${percent(value)}"></span></span><strong>${percent(value)}</strong></div>`).join("");
}

const initial = data.classifiers.find(row => row.classifier === "ConvNeXt-Tiny");
const tuned = data.tuned;
const semanticTest = data.semantic.find(row => row.split === "TEST");
byId("milestone2-metrics").innerHTML = [
  [percent(initial.val_accuracy), "ConvNeXt best initial VAL"],
  [percent(initial.test_accuracy), "ConvNeXt initial TEST"],
  [percent(tuned.accuracy), "ConvNeXt tuned TEST"],
  [percent(semanticTest.mean_iou), "U-Net TEST mean IoU"],
].map(([value, label]) => `<div class="metric"><strong>${value}</strong><span>${label}</span></div>`).join("");

switches(byId("classifier-controls"), [
  ["test_accuracy", "TEST accuracy"], ["val_accuracy", "VAL accuracy"], ["test_macro_f1", "TEST macro-F1"],
], key => {
  const ranked = [...data.classifiers].sort((a, b) => Number(b[key]) - Number(a[key]));
  bars(byId("classifier-bars"), ranked.map(row => [row.classifier, row[key]]));
});
byId("classifier-table").innerHTML = table(
  ["Classifier", "VAL", "TEST", "Macro-F1", "Correct", "Parameters", "Size", "Training", "CPU forward"],
  data.classifiers.map(row => [
    row.classifier, percent(row.val_accuracy), percent(row.test_accuracy), percent(row.test_macro_f1),
    integer(row.test_correct), integer(row.parameters), `${(Number(row.size_bytes) / 1048576).toFixed(2)} MiB`,
    Number(row.training_seconds) ? `${(Number(row.training_seconds) / 60).toFixed(2)} min (${row.training_device})` : "Frozen weights",
    row.inference_ms_per_image ? `${Number(row.inference_ms_per_image).toFixed(2)} ms/image`
      : "125.12 ms extraction (TEST); 0.48 ms voting (VAL)",
  ]),
  data.classifiers.indexOf(initial),
);

const settings = [
  ["lr", "Learning rate"], ["weight_decay", "Weight decay"], ["dropout", "Dropout"],
  ["label_smoothing", "Label smoothing"], ["augmentation_strength", "Augmentation strength"],
];
const settingSelect = byId("tuning-setting");
settings.forEach(([key, label]) => settingSelect.add(new Option(label, key)));
function showGroups() {
  const key = settingSelect.value;
  const groups = new Map();
  data.trials.forEach(trial => {
    const value = Number(trial[key]);
    if (!groups.has(value)) groups.set(value, []);
    groups.get(value).push(trial);
  });
  byId("tuning-groups").innerHTML = [...groups].sort(([a], [b]) => a - b).map(([value, trials]) => `
    <div class="m2-group"><strong>${value}</strong><span class="muted">${trials.length} trial${trials.length === 1 ? "" : "s"}</span>
    <div class="m2-trials">${trials.map(trial => `<span${trial.trial_id === data.winner ? ' class="selected"' : ""}>
      ${safe(trial.trial_id.replace("trial_", ""))} · ${percent(trial.best_val_accuracy)}</span>`).join("")}</div></div>`).join("");
}
settingSelect.addEventListener("change", showGroups);
showGroups();
byId("tuning-table").innerHTML = table(
  ["Trial", ...settings.map(([, label]) => label), "Best epoch", "VAL accuracy"],
  data.trials.map(trial => [trial.trial_id.replace("trial_", ""), ...settings.map(([key]) => trial[key]),
    trial.best_epoch, percent(trial.best_val_accuracy)]),
  data.trials.findIndex(trial => trial.trial_id === data.winner),
);
byId("tuned-score").textContent = `${percent(tuned.accuracy)} TEST accuracy`;
byId("tuned-detail").textContent = `${integer(tuned.correct)}/${integer(tuned.samples)} correct, with ${percent(tuned.macro_f1)} macro-F1. The checkpoint was selected at ${percent(tuned.val_accuracy)} VAL accuracy.`;

const gallery = byId("test-gallery");
const exampleButtons = data.examples.map((example, index) => {
  const button = document.createElement("button");
  const learned = example.predictions["Tuned ConvNeXt"];
  button.type = "button";
  button.className = "sample";
  button.innerHTML = `<img loading="lazy" src="${safe(example.image)}" alt=""><strong>${safe(breed(example.actual))}</strong>
    <small>${learned === example.actual ? "Tuned model correct" : "Tuned model missed"}</small>`;
  button.addEventListener("click", () => showExample(index));
  gallery.append(button);
  return button;
});
function showExample(index) {
  const example = data.examples[index];
  exampleButtons.forEach((button, i) => button.setAttribute("aria-pressed", i === index));
  const photo = byId("test-photo");
  photo.src = example.image;
  photo.alt = `Oxford-IIIT Pet TEST photo of a ${breed(example.actual)}`;
  byId("test-photo-id").textContent = example.id;
  byId("test-predictions").innerHTML = `<div class="eyebrow">Annotated breed</div><h2>${safe(breed(example.actual))}</h2>`
    + Object.entries(example.predictions).map(([model, predicted]) => `
      <div class="m2-prediction"><span>${safe(model)}</span><span class="pill${predicted === example.actual ? "" : " error"}">
        ${safe(breed(predicted))} · ${predicted === example.actual ? "Correct" : "Miss"}</span></div>`).join("");
}
showExample(0);

switches(byId("segmentation-controls"), [["TEST", "Official TEST"], ["VAL", "Validation"]], split => {
  const row = data.semantic.find(item => item.split === split);
  bars(byId("segmentation-bars"), [
    ["Mean IoU", row.mean_iou], ["Pet IoU", row.pet_iou], ["Background IoU", row.background_iou],
    ["Border IoU", row.border_iou], ["Pixel accuracy", row.pixel_accuracy],
  ]);
});
