import fs from "node:fs/promises";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";

import { Presentation, PresentationFile } from "@oai/artifact-tool";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_DIR = path.resolve(HERE, "..");
const BUILD_DIR = path.join(PROJECT_DIR, ".presentation-build");
const FINAL_PPTX = path.join(HERE, "traffic_detection_presentation.pptx");
const SKILL_DIR = "/home/shadownair/.codex/plugins/cache/openai-primary-runtime/presentations/26.1203.11240/skills/presentations";
const RUNTIME_PYTHON = "/home/shadownair/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3";

const {
  applyPresentationChartFont,
  finalizePresentation,
  makeNativeBulletParagraphs,
  makeSpeakerNotesParagraphs,
  resolvePresentationFont,
} = await import(pathToFileURL(path.join(SKILL_DIR, "container_tools/artifact_tool_utils.mjs")).href);
const {
  addSlideNumber,
  defineLayoutSlot,
  fillLayoutSlot,
} = await import(pathToFileURL(path.join(SKILL_DIR, "container_tools/native_layout_slots.mjs")).href);

const FONT = resolvePresentationFont();
const COLORS = {
  navy: "#0B1F33",
  navy2: "#123B5D",
  cyan: "#1F9DB4",
  cyanLight: "#DDF2F5",
  orange: "#E48632",
  orangeLight: "#FBE9D8",
  green: "#3E8E68",
  red: "#C84B4B",
  ink: "#142334",
  muted: "#5B6B7A",
  light: "#F4F7FA",
  white: "#FFFFFF",
  line: "#D7E0E8",
  pale: "#EAF0F5",
};

const statsPath = path.join(PROJECT_DIR, "docs/assets/report/dataset_statistics.json");
const cvPath = path.join(PROJECT_DIR, "docs/assets/report/cross_validation_summary.json");
const diagnosticsPath = path.join(PROJECT_DIR, "docs/assets/evaluation/evaluation_diagnostics.json");
const confusionPath = path.join(PROJECT_DIR, "docs/assets/evaluation/confusion_pairs.csv");
const stats = JSON.parse(await fs.readFile(statsPath, "utf8"));
const cv = JSON.parse(await fs.readFile(cvPath, "utf8"));
const diagnostics = JSON.parse(await fs.readFile(diagnosticsPath, "utf8"));
const confusionRows = (await fs.readFile(confusionPath, "utf8"))
  .trim()
  .split(/\r?\n/)
  .slice(1)
  .map((line) => {
    const [truth, predicted, count, share] = line.split(",");
    return { truth, predicted, count: Number(count), share: Number(share) };
  });

const presentation = Presentation.create({ slideSize: { width: 1280, height: 720 } });

const noLine = { style: "solid", fill: "none", width: 0 };
const thinLine = { style: "solid", fill: COLORS.line, width: 1 };

function addText(slide, text, position, style = {}, name = undefined) {
  const box = slide.shapes.add({
    name,
    geometry: "textbox",
    position,
    fill: "none",
    line: noLine,
  });
  box.text = text;
  box.text.style = {
    fontFamily: FONT,
    fontSize: "17pt",
    color: COLORS.ink,
    verticalAlignment: "top",
    insets: 0,
    ...style,
  };
  return box;
}

function addRect(slide, position, fill, options = {}) {
  return slide.shapes.add({
    geometry: options.geometry ?? "rect",
    position,
    fill,
    line: options.line ?? noLine,
    ...(options.name ? { name: options.name } : {}),
  });
}

function addPanel(slide, position, options = {}) {
  return addRect(slide, position, options.fill ?? COLORS.white, {
    geometry: "roundRect",
    line: options.line ?? { style: "solid", fill: COLORS.line, width: 1 },
    name: options.name,
  });
}

function addMetric(slide, { value, label, x, y, width, accent = COLORS.cyan, suffix = "" }) {
  addRect(slide, { left: x, top: y, width: 6, height: 82 }, accent);
  addText(slide, `${value}${suffix}`, { left: x + 20, top: y + 3, width: width - 20, height: 42 }, {
    fontSize: "25pt",
    bold: true,
    color: COLORS.navy,
  });
  addText(slide, label, { left: x + 20, top: y + 48, width: width - 20, height: 34 }, {
    fontSize: "12.5pt",
    color: COLORS.muted,
  });
}

function addBulletList(slide, items, position, options = {}) {
  const box = addText(slide, "", position, {
    fontSize: options.fontSize ?? "16pt",
    color: options.color ?? COLORS.ink,
    lineSpacing: options.lineSpacing ?? 1.05,
  });
  box.text = makeNativeBulletParagraphs(items, {
    marginLeftPoints: 17,
    hangingPoints: 8,
    spaceAfterPoints: options.spaceAfterPoints ?? 8,
  });
  return box;
}

function addTag(slide, text, position, fill, color = COLORS.white) {
  addRect(slide, position, fill, { geometry: "roundRect" });
  addText(slide, text, position, {
    fontSize: "11pt",
    bold: true,
    color,
    alignment: "center",
    verticalAlignment: "middle",
  });
}

function addNotes(slide, speech, sources) {
  slide.speakerNotes.text = makeSpeakerNotesParagraphs({
    cues: [speech],
    sources,
  });
}

function addChartTitle(slide, text, x, y, w) {
  addText(slide, text, { left: x, top: y, width: w, height: 26 }, {
    fontSize: "13pt",
    bold: true,
    color: COLORS.navy,
  }, "Panel heading");
}

function styleChart(chart) {
  applyPresentationChartFont(chart, { fontFamily: FONT });
  return chart;
}

async function addEmbeddedPng(slide, imagePath, alt, position) {
  const bytes = await fs.readFile(imagePath);
  const blob = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  return slide.images.add({
    blob,
    contentType: "image/png",
    alt,
    fit: "contain",
    position,
  });
}

// Shared PowerPoint masters and editable title/subtitle/source slots.
const coverMaster = presentation.masters.add("Cover master");
coverMaster.background.fill = COLORS.navy;
addRect(coverMaster, { left: 0, top: 0, width: 18, height: 720 }, COLORS.orange);

const coverLayout = presentation.layouts.add("Academic cover");
coverLayout.setParentLayoutId(coverMaster.id);
const coverTitle = defineLayoutSlot(coverLayout, {
  name: "Title",
  type: "title",
  index: 0,
  position: { left: 78, top: 130, width: 790, height: 190 },
  style: { fontFamily: FONT, fontSize: "38pt", bold: true, color: COLORS.white, verticalAlignment: "middle" },
});
const coverSubtitle = defineLayoutSlot(coverLayout, {
  name: "Subtitle",
  type: "subtitle",
  index: 1,
  position: { left: 82, top: 346, width: 650, height: 74 },
  style: { fontFamily: FONT, fontSize: "19pt", color: "#D4E4EF", verticalAlignment: "top" },
});
const coverDate = defineLayoutSlot(coverLayout, {
  name: "Date",
  type: "body",
  index: 2,
  position: { left: 82, top: 624, width: 420, height: 28 },
  style: { fontFamily: FONT, fontSize: "13pt", italic: true, color: "#B7C9D6" },
});

const bodyMaster = presentation.masters.add("Body master");
bodyMaster.background.fill = COLORS.light;
addRect(bodyMaster, { left: 0, top: 0, width: 14, height: 720 }, COLORS.navy2);
addRect(bodyMaster, { left: 72, top: 665, width: 1134, height: 1 }, COLORS.line);
addSlideNumber(bodyMaster, {
  position: { left: 1188, top: 678, width: 42, height: 18 },
  style: { fontFamily: FONT, fontSize: "9pt", color: COLORS.muted, alignment: "right" },
});

const bodyLayout = presentation.layouts.add("Research result");
bodyLayout.setParentLayoutId(bodyMaster.id);
const bodyTitle = defineLayoutSlot(bodyLayout, {
  name: "Title",
  type: "title",
  index: 0,
  position: { left: 72, top: 42, width: 1135, height: 52 },
  style: { fontFamily: FONT, fontSize: "28pt", bold: true, color: COLORS.navy, verticalAlignment: "middle" },
});
const bodySubtitle = defineLayoutSlot(bodyLayout, {
  name: "Subtitle",
  type: "subtitle",
  index: 1,
  position: { left: 74, top: 99, width: 1128, height: 42 },
  style: { fontFamily: FONT, fontSize: "14pt", color: COLORS.muted, verticalAlignment: "top" },
});
const bodySource = defineLayoutSlot(bodyLayout, {
  name: "Source",
  type: "body",
  index: 2,
  position: { left: 74, top: 676, width: 1085, height: 18 },
  style: { fontFamily: FONT, fontSize: "8.5pt", italic: true, color: COLORS.muted, verticalAlignment: "middle" },
});

function createBodySlide(title, subtitle, source) {
  const slide = presentation.slides.add({ layoutId: bodyLayout.id });
  fillLayoutSlot(slide, bodyTitle, title);
  fillLayoutSlot(slide, bodySubtitle, subtitle);
  fillLayoutSlot(slide, bodySource, source);
  return slide;
}

// Slide 1: cover.
{
  const slide = presentation.slides.add({ layoutId: coverLayout.id });
  fillLayoutSlot(slide, coverTitle, "Детектирование приложений\nв зашифрованном TCP-трафике");
  fillLayoutSlot(slide, coverSubtitle, "Курсовой проект по машинному обучению\n252 класса, до 30 пакетов на поток");
  fillLayoutSlot(slide, coverDate, "Декабрь 2026");

  // Abstract packet-flow motif.
  addRect(slide, { left: 885, top: 92, width: 1, height: 512 }, "#36536B");
  const packetHeights = [70, 125, 52, 165, 94, 205, 78, 148, 108, 184, 62, 132];
  packetHeights.forEach((height, i) => {
    const positive = i % 3 !== 1;
    addRect(slide, {
      left: 922 + i * 25,
      top: positive ? 348 - height : 348,
      width: 13,
      height,
    }, positive ? COLORS.cyan : COLORS.orange);
  });
  addText(slide, "metadata fingerprint", { left: 914, top: 574, width: 292, height: 28 }, {
    fontSize: "12pt",
    color: "#AFC7D7",
    alignment: "center",
  });
  addNotes(
    slide,
    "Здравствуйте. Тема проекта - детектирование приложений в зашифрованном TCP-трафике. Мы не читаем содержимое пакетов. Модель использует только последовательность размеров первых тридцати пакетов и их направление. Цель работы - определить приложение среди 252 классов и получить устойчивое качество на скрытой выборке соревнования Kaggle.",
    ["Формулировка задачи и формат данных: описание соревнования Who’s Talking? - Classify Encrypted TCP Traffic S2."],
  );
}

// Slide 2: task and representation.
{
  const slide = createBodySlide(
    "Зашифрованный поток сохраняет форму",
    "Каждая запись содержит первые 30 размеров TCP-пакетов со знаком направления",
    "Источник: описание соревнования; docs/assets/report/dataset_statistics.json",
  );

  addPanel(slide, { left: 74, top: 166, width: 360, height: 454 }, { fill: COLORS.navy });
  addTag(slide, "ЗАДАЧА", { left: 102, top: 194, width: 92, height: 28 }, COLORS.orange);
  addText(slide, "Предсказать app_service", { left: 102, top: 242, width: 295, height: 55 }, {
    fontSize: "23pt",
    bold: true,
    color: COLORS.white,
  });
  addBulletList(slide, [
    "payload зашифрован и не используется",
    "один объект соответствует одному TCP-потоку",
    "целевой показатель - macro-F1 по 252 классам",
  ], { left: 104, top: 326, width: 282, height: 210 }, {
    fontSize: "15pt",
    color: "#DCE8F0",
    spaceAfterPoints: 12,
  });

  addPanel(slide, { left: 466, top: 166, width: 738, height: 454 }, { fill: COLORS.white });
  addText(slide, "Пример кодирования одного потока", { left: 500, top: 194, width: 490, height: 30 }, {
    fontSize: "16pt",
    bold: true,
    color: COLORS.navy,
  }, "Panel heading");
  const baselineY = 386;
  addRect(slide, { left: 510, top: baselineY, width: 650, height: 2 }, COLORS.line);
  const values = [90, -1460, 64, 512, -86, -1300, 1460, -72, 310, 0, 0, 0];
  const maxAbs = 1460;
  values.forEach((value, i) => {
    const x = 530 + i * 50;
    if (value === 0) {
      addRect(slide, { left: x, top: baselineY - 3, width: 22, height: 6 }, "#B9C4CE");
    } else {
      const h = 24 + Math.abs(value) / maxAbs * 118;
      addRect(slide, {
        left: x,
        top: value > 0 ? baselineY - h : baselineY + 2,
        width: 22,
        height: h,
      }, value > 0 ? COLORS.cyan : COLORS.orange);
    }
    addText(slide, String(i + 1), { left: x - 3, top: 548, width: 28, height: 18 }, {
      fontSize: "8.5pt",
      color: COLORS.muted,
      alignment: "center",
    });
  });
  addTag(slide, "+ клиент → сервер", { left: 518, top: 494, width: 170, height: 30 }, COLORS.cyan);
  addTag(slide, "− сервер → клиент", { left: 704, top: 494, width: 174, height: 30 }, COLORS.orange);
  addTag(slide, "0 - padding", { left: 894, top: 494, width: 132, height: 30 }, "#B9C4CE", COLORS.ink);
  addText(slide, "Знак кодирует направление, модуль - размер пакета в байтах", { left: 518, top: 574, width: 610, height: 26 }, {
    fontSize: "12.5pt",
    color: COLORS.muted,
    alignment: "center",
  });

  addNotes(
    slide,
    "В исходных данных каждая строка - усеченный TCP-поток длиной до тридцати пакетов. Положительный размер означает пакет от клиента к серверу, отрицательный - ответ сервера клиенту. Если поток короче, остаток дополняется нулями. Поэтому даже без payload остаются три сигнала: размер, направление и порядок пакетов. Именно их и должна использовать модель.",
    ["Описание соревнования.", "Статистика проверок padding: docs/assets/report/dataset_statistics.json."],
  );
}

// Slide 3: data scale and imbalance.
{
  const slide = createBodySlide(
    "Размер классов различается в 95 раз",
    "В обучении 8,25 млн потоков, в тесте 4,73 млн; медианный класс содержит 12 299 объектов",
    "Источник: docs/assets/report/dataset_statistics.json",
  );

  addMetric(slide, { value: "8,25 млн", label: "обучающих потоков", x: 76, y: 158, width: 235, accent: COLORS.cyan });
  addMetric(slide, { value: "4,73 млн", label: "тестовых потоков", x: 330, y: 158, width: 225, accent: COLORS.orange });
  addMetric(slide, { value: "252", label: "класса приложений", x: 580, y: 158, width: 210, accent: COLORS.green });
  addMetric(slide, { value: "95,4×", label: "отношение max к min", x: 825, y: 158, width: 260, accent: COLORS.red });

  const frequent = ["yandex_video", "mts", "avito", "Skype", "sber_online", "holst"];
  const rare = ["upto-like", "appdynamics", "Instagram", "tech-target", "razer-online", "gitbook"];
  addChartTitle(slide, "Крупные классы, число потоков", 76, 274, 500);
  const largeChart = slide.charts.add("bar", {
    position: { left: 76, top: 306, width: 520, height: 312 },
    categories: frequent,
    series: [{ name: "Потоки", values: frequent.map((name) => stats.class_counts[name]), fill: COLORS.cyan }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 38 },
    hasLegend: false,
    xAxis: { min: 0, max: 105000, numberFormatCode: "0", majorGridlines: { style: "solid", fill: COLORS.line, width: 1 }, textStyle: { fontSize: "10pt" } },
    yAxis: { textStyle: { fontSize: "11pt" }, line: thinLine },
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0", textStyle: { fontSize: "10pt", bold: true } },
  });
  styleChart(largeChart);

  addChartTitle(slide, "Редкие классы, число потоков", 660, 274, 480);
  const rareChart = slide.charts.add("bar", {
    position: { left: 660, top: 306, width: 520, height: 312 },
    categories: rare,
    series: [{ name: "Потоки", values: rare.map((name) => stats.class_counts[name]), fill: COLORS.orange }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 38 },
    hasLegend: false,
    xAxis: { min: 0, max: 1300, numberFormatCode: "0", majorGridlines: { style: "solid", fill: COLORS.line, width: 1 }, textStyle: { fontSize: "10pt" } },
    yAxis: { textStyle: { fontSize: "11pt" }, line: thinLine },
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0", textStyle: { fontSize: "10pt", bold: true } },
  });
  styleChart(rareChart);

  addNotes(
    slide,
    "Набор большой: более восьми миллионов обучающих потоков и 252 класса. При этом классы сильно несбалансированы. Крупнейшие содержат по сто тысяч примеров, а самый редкий - только 1048. Поэтому обычная accuracy могла бы скрыть ошибки на редких приложениях. Мы используем stratified-разбиение и оцениваем macro-F1, который дает каждому классу одинаковый вес.",
    ["docs/assets/report/dataset_statistics.json."],
  );
}

// Slide 4: application patterns.
{
  const slide = createBodySlide(
    "Приложения различаются по размеру и направлению",
    "Показатели стандартизованы относительно среднего по 252 классам",
    "Источник: docs/assets/data_analysis/selected_application_heatmap.png; docs/assets/data_analysis/selected_application_profiles.csv",
  );

  addPanel(slide, { left: 72, top: 158, width: 825, height: 482 }, { fill: COLORS.white });
  await addEmbeddedPng(
    slide,
    path.join(PROJECT_DIR, "docs/assets/data_analysis/selected_application_heatmap.png"),
    "Тепловая карта поведенческих профилей выбранных приложений",
    { left: 86, top: 174, width: 796, height: 448 },
  );

  const cards = [
    { y: 164, color: COLORS.cyan, title: "Telegram", value: "78,7%", text: "потоков достигают 30 пакетов; 89,8% байтов идут от сервера" },
    { y: 318, color: COLORS.orange, title: "Teams", value: "44,3%", text: "пакетов имеют размер не меньше 1400 байт" },
    { y: 472, color: COLORS.green, title: "DoH / DoT", value: "11,95", text: "пакета в среднем; полные потоки встречаются лишь в 7,9% случаев" },
  ];
  for (const card of cards) {
    addPanel(slide, { left: 922, top: card.y, width: 282, height: 132 }, { fill: COLORS.white });
    addRect(slide, { left: 922, top: card.y, width: 7, height: 132 }, card.color);
    addText(slide, card.title, { left: 946, top: card.y + 16, width: 226, height: 24 }, {
      fontSize: "14pt",
      bold: true,
      color: COLORS.navy,
    });
    addText(slide, card.value, { left: 946, top: card.y + 46, width: 96, height: 38 }, {
      fontSize: "24pt",
      bold: true,
      color: card.color,
    });
    addText(slide, card.text, { left: 946, top: card.y + 86, width: 230, height: 38 }, {
      fontSize: "10.5pt",
      color: COLORS.muted,
    });
  }

  addNotes(
    slide,
    "Исследовательский анализ подтвердил, что приложения действительно различаются. У Telegram большинство потоков доходят до тридцатого пакета, и почти девяносто процентов байтов идут от сервера. Teams часто использует пакеты, близкие к MTU. У защищенного DNS потоки заметно короче. Тепловая карта показывает, что полезен не один признак, а сочетание длины, размеров, направлений и смен направления.",
    ["docs/assets/data_analysis/selected_application_heatmap.png.", "docs/assets/data_analysis/selected_application_profiles.csv."],
  );
}

// Slide 5: preprocessing.
{
  const slide = createBodySlide(
    "int16 сохраняет порядок и уменьшает объем данных",
    "Последовательности хранятся как int16, затем модели получают исходные позиции и производные признаки",
    "Источник: scripts/data/prepare_data.py; src/traffic_detection/features.py; docs/assets/report/dataset_statistics.json",
  );

  const steps = [
    { x: 76, w: 210, color: COLORS.navy2, n: "1", title: "CSV", text: "id, app_service и до 30 signed packet sizes" },
    { x: 322, w: 220, color: COLORS.cyan, n: "2", title: "Парсинг", text: "проверка tail padding и диапазона значений" },
    { x: 578, w: 220, color: COLORS.orange, n: "3", title: "int16 memmap", text: "30 значений × 2 байта = 60 байт на поток" },
    { x: 834, w: 210, color: COLORS.green, n: "4", title: "Разбиение", text: "stratified train/validation без утечки меток" },
  ];
  steps.forEach((step, index) => {
    addPanel(slide, { left: step.x, top: 188, width: step.w, height: 176 }, { fill: COLORS.white });
    addTag(slide, step.n, { left: step.x + 18, top: 208, width: 34, height: 34 }, step.color);
    addText(slide, step.title, { left: step.x + 18, top: 258, width: step.w - 36, height: 28 }, {
      fontSize: "17pt",
      bold: true,
      color: COLORS.navy,
    });
    addText(slide, step.text, { left: step.x + 18, top: 302, width: step.w - 36, height: 50 }, {
      fontSize: "11.5pt",
      color: COLORS.muted,
    });
    if (index < steps.length - 1) {
      addRect(slide, { left: step.x + step.w + 10, top: 271, width: 26, height: 5 }, COLORS.line);
      addRect(slide, { left: step.x + step.w + 30, top: 265, width: 8, height: 17 }, COLORS.line);
    }
  });

  addPanel(slide, { left: 76, top: 404, width: 535, height: 210 }, { fill: COLORS.cyanLight });
  addText(slide, "Ветка CNN", { left: 102, top: 430, width: 180, height: 28 }, {
    fontSize: "18pt",
    bold: true,
    color: COLORS.navy,
  });
  addBulletList(slide, [
    "модуль размера пакета",
    "направление: клиент, сервер или padding",
    "позиция пакета от 1 до 30",
  ], { left: 104, top: 474, width: 458, height: 120 }, { fontSize: "14pt" });

  addPanel(slide, { left: 650, top: 404, width: 530, height: 210 }, { fill: COLORS.orangeLight });
  addText(slide, "Ветка CatBoost", { left: 676, top: 430, width: 220, height: 28 }, {
    fontSize: "18pt",
    bold: true,
    color: COLORS.navy,
  });
  addBulletList(slide, [
    "30 исходных signed positions",
    "33 агрегата: длина, квантили, доли направлений",
    "число смен направления и крупные пакеты",
  ], { left: 678, top: 474, width: 458, height: 120 }, { fontSize: "14pt" });

  addNotes(
    slide,
    "Сначала CSV преобразуется в компактную матрицу int16. Этого типа достаточно, потому что размеры лежат примерно между минус 1464 и плюс 1460. Один поток занимает 60 байт без учета метаданных, поэтому массив можно обрабатывать через memory map. Для CNN мы отдельно кодируем абсолютный размер, направление и позицию. Для CatBoost сохраняем тридцать исходных значений и добавляем 33 статистических признака.",
    ["scripts/data/prepare_data.py.", "src/traffic_detection/features.py.", "docs/assets/report/dataset_statistics.json."],
  );
}

// Slide 6: model architecture.
{
  const slide = createBodySlide(
    "CNN использует порядок, CatBoost усиливает агрегаты",
    "Ансамбль объединяет вероятности моделей с весами 0,8 и 0,2",
    "Источник: src/traffic_detection/models/packet_cnn.py; scripts/main_task/train_catboost.py; scripts/main_task/tune_ensemble.py",
  );

  addPanel(slide, { left: 74, top: 166, width: 520, height: 402 }, { fill: COLORS.cyanLight });
  addTag(slide, "CNN", { left: 102, top: 190, width: 72, height: 30 }, COLORS.cyan);
  addText(slide, "Последовательная модель", { left: 192, top: 192, width: 330, height: 28 }, {
    fontSize: "17pt",
    bold: true,
    color: COLORS.navy,
  });
  const cnnStages = [
    ["Embeddings", "размер + направление + позиция"],
    ["Conv1D", "локальные шаблоны соседних пакетов"],
    ["Pooling", "сжатие признаков всего потока"],
    ["Softmax", "вероятности 252 приложений"],
  ];
  cnnStages.forEach(([title, text], i) => {
    const y = 246 + i * 70;
    addRect(slide, { left: 112, top: y, width: 138, height: 44 }, COLORS.white, { geometry: "roundRect" });
    addText(slide, title, { left: 120, top: y + 10, width: 122, height: 24 }, {
      fontSize: "13pt",
      bold: true,
      color: COLORS.cyan,
      alignment: "center",
      verticalAlignment: "middle",
    });
    addText(slide, text, { left: 276, top: y + 8, width: 270, height: 35 }, {
      fontSize: "12pt",
      color: COLORS.ink,
      verticalAlignment: "middle",
    });
    if (i < cnnStages.length - 1) addRect(slide, { left: 178, top: y + 45, width: 4, height: 24 }, COLORS.cyan);
  });

  addPanel(slide, { left: 624, top: 166, width: 580, height: 402 }, { fill: COLORS.orangeLight });
  addTag(slide, "CatBoost", { left: 652, top: 190, width: 102, height: 30 }, COLORS.orange);
  addText(slide, "Градиентный бустинг", { left: 776, top: 192, width: 360, height: 28 }, {
    fontSize: "17pt",
    bold: true,
    color: COLORS.navy,
  });
  addBulletList(slide, [
    "деревья находят пороги по размерам и долям пакетов",
    "агрегаты устойчивы к небольшим сдвигам внутри потока",
    "модель дает ошибки, отличающиеся от ошибок CNN",
  ], { left: 660, top: 252, width: 492, height: 190 }, { fontSize: "15pt", spaceAfterPoints: 14 });
  addText(slide, "30 позиций + 33 агрегата", { left: 682, top: 476, width: 440, height: 42 }, {
    fontSize: "20pt",
    bold: true,
    color: COLORS.orange,
    alignment: "center",
  });

  addPanel(slide, { left: 266, top: 590, width: 746, height: 58 }, { fill: COLORS.navy });
  addText(slide, "P = 0,8 × P(CNN) + 0,2 × P(CatBoost)", { left: 292, top: 605, width: 694, height: 28 }, {
    fontSize: "20pt",
    bold: true,
    color: COLORS.white,
    alignment: "center",
  });

  addNotes(
    slide,
    "CNN выбрана потому, что порядок пакетов важен. Таблицы embeddings превращают размер, направление и позицию в обучаемые векторы. Свертки ищут локальные шаблоны, например чередование запроса и серии ответов. CatBoost решает другую часть задачи: он хорошо находит пороги и комбинации агрегатов. Затем мы усредняем вероятности, отдавая CNN вес 0,8; вес выбран на validation. Разные представления дают небольшой выигрыш ансамбля, подтвержденный на отдельной test-части.",
    ["src/traffic_detection/models/packet_cnn.py.", "scripts/main_task/train_catboost.py.", "scripts/main_task/tune_ensemble.py."],
  );
}

// Slide 7: cross-validation and the separate test part.
{
  const slide = createBodySlide(
    "Ансамбль даёт macro-F1 0,9419 на test",
    "Пять stratified folds измеряют устойчивость; итог — на отдельной test-части, вес ансамбля выбран на validation",
    "Источник: docs/assets/report/cross_validation_summary.json; docs/assets/evaluation/holdout_evaluation.json",
  );

  addChartTitle(slide, "5-fold cross-validation, macro-F1", 74, 160, 540);
  const cvChart = slide.charts.add("line", {
    position: { left: 74, top: 194, width: 555, height: 360 },
    categories: ["1", "2", "3", "4", "5"],
    series: [
      { name: "CatBoost", values: cv.CatBoost.fold_macro_f1, line: { style: "solid", fill: COLORS.orange, width: 3 }, marker: { symbol: "circle", size: 7 } },
      { name: "CNN", values: cv.CNN.fold_macro_f1, line: { style: "solid", fill: COLORS.cyan, width: 3 }, marker: { symbol: "circle", size: 7 } },
    ],
    legend: { position: "bottom", overlay: false, textStyle: { fontSize: "11pt" } },
    xAxis: { title: { text: "Fold", textStyle: { fontSize: "10pt" } }, textStyle: { fontSize: "10pt" }, line: thinLine },
    yAxis: { min: 0.89, max: 0.915, majorUnit: 0.005, numberFormatCode: "0.000", majorGridlines: { style: "solid", fill: COLORS.line, width: 1 }, textStyle: { fontSize: "10pt" } },
  });
  styleChart(cvChart);
  addText(slide, "Среднее: CNN 0,9105 ± 0,0009; CatBoost 0,8943 ± 0,0013", { left: 92, top: 560, width: 520, height: 34 }, {
    fontSize: "11pt",
    color: COLORS.muted,
    alignment: "center",
  });
  addText(slide, "Ось Y начинается с 0,89", { left: 90, top: 596, width: 230, height: 20 }, {
    fontSize: "9pt",
    italic: true,
    color: COLORS.muted,
  });

  addChartTitle(slide, "Отдельная test-часть, macro-F1", 678, 160, 500);
  const holdoutChart = slide.charts.add("bar", {
    position: { left: 678, top: 194, width: 500, height: 360 },
    categories: ["CatBoost", "CNN", "Ансамбль"],
    series: [{ name: "Macro-F1", values: [0.8003026, 0.9402302, 0.941891], fill: COLORS.green }],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 58 },
    hasLegend: false,
    xAxis: { textStyle: { fontSize: "11pt" }, line: thinLine },
    yAxis: { min: 0.7, max: 1.0, majorUnit: 0.05, numberFormatCode: "0.00", majorGridlines: { style: "solid", fill: COLORS.line, width: 1 }, textStyle: { fontSize: "10pt" } },
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0.0000", textStyle: { fontSize: "11pt", bold: true } },
  });
  styleChart(holdoutChart);
  addText(slide, "+0,0017 к CNN", { left: 842, top: 572, width: 180, height: 34 }, {
    fontSize: "16pt",
    bold: true,
    color: COLORS.green,
    alignment: "center",
  });

  addNotes(
    slide,
    "Кросс-валидация выполнена на пяти стратифицированных фолдах. CNN показывает средний macro-F1 0,9105 и очень маленькое стандартное отклонение. CatBoost получает 0,8943. Итоговое сравнение сделано на отдельной test-части: модели обучены на 90 процентах данных, вес ансамбля выбран на validation. На test CNN достигает 0,9402, а ансамбль - 0,9419. Прирост небольшой, около 0,0017, но его 95-процентный интервал, от 0,0010 до 0,0023, не включает ноль.",
    ["docs/assets/report/cross_validation_summary.json.", "docs/assets/evaluation/holdout_evaluation.json."],
  );
}

// Slide 8: ROC and PR.
{
  const slide = createBodySlide(
    "ROC-AUC почти 1, а AP лучше различает модели",
    "При 252 классах One-vs-Rest ROC получает много легких отрицательных примеров",
    "Источник: docs/assets/evaluation/evaluation_diagnostics.json; docs/assets/evaluation/precision_recall_selected_classes.png",
  );

  addChartTitle(slide, "ROC-AUC и Average Precision, macro", 74, 160, 530);
  const aucChart = slide.charts.add("bar", {
    position: { left: 74, top: 194, width: 520, height: 374 },
    categories: ["CNN", "CatBoost", "Ансамбль"],
    series: [
      {
        name: "ROC-AUC",
        values: [diagnostics.metrics.cnn.roc_auc_ovr_macro, diagnostics.metrics.catboost.roc_auc_ovr_macro, diagnostics.metrics.ensemble.roc_auc_ovr_macro],
        fill: COLORS.cyan,
      },
      {
        name: "Average Precision",
        values: [diagnostics.metrics.cnn.average_precision_macro, diagnostics.metrics.catboost.average_precision_macro, diagnostics.metrics.ensemble.average_precision_macro],
        fill: COLORS.orange,
      },
    ],
    barOptions: { direction: "column", grouping: "clustered", gapWidth: 48 },
    legend: { position: "bottom", overlay: false, textStyle: { fontSize: "10pt" } },
    xAxis: { textStyle: { fontSize: "10pt" }, line: thinLine },
    yAxis: { min: 0.88, max: 1.0, majorUnit: 0.02, numberFormatCode: "0.00", majorGridlines: { style: "solid", fill: COLORS.line, width: 1 }, textStyle: { fontSize: "10pt" } },
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0.0000", textStyle: { fontSize: "9pt", bold: true } },
  });
  styleChart(aucChart);
  addText(slide, "Ось Y начинается с 0,88", { left: 94, top: 592, width: 230, height: 20 }, {
    fontSize: "9pt",
    italic: true,
    color: COLORS.muted,
  });

  addPanel(slide, { left: 626, top: 160, width: 578, height: 458 }, { fill: COLORS.white });
  await addEmbeddedPng(
    slide,
    path.join(PROJECT_DIR, "docs/assets/evaluation/precision_recall_selected_classes.png"),
    "Precision-Recall кривые выбранных классов ансамбля",
    { left: 642, top: 176, width: 546, height: 426 },
  );
  addText(slide, "Twitch AP 0,923; yandex_video AP 0,955", { left: 698, top: 620, width: 438, height: 24 }, {
    fontSize: "11.5pt",
    bold: true,
    color: COLORS.navy,
    alignment: "center",
  });

  addNotes(
    slide,
    "Дополнительно мы рассчитали ROC-AUC и Precision-Recall на ста тысячах объектов из validation-выборки. ROC-AUC у всех моделей почти равен единице. Для многоклассовой задачи это ожидаемо: в схеме One-vs-Rest у каждого класса очень много отрицательных примеров. Average Precision лучше показывает различия. У CatBoost она равна 0,905, у CNN и ансамбля - около 0,963. На отдельных сложных классах, например Twitch, кривая заметно хуже идеальной.",
    ["docs/assets/evaluation/evaluation_diagnostics.json.", "docs/assets/evaluation/precision_recall_selected_classes.png."],
  );
}

// Slide 9: errors.
{
  const slide = createBodySlide(
    "Ошибки сосредоточены в похожих парах сервисов",
    "Показаны самые частые направления ошибок ансамбля на диагностической выборке",
    "Источник: docs/assets/evaluation/confusion_pairs.csv; docs/assets/evaluation/per_class_metrics.csv",
  );

  const top = confusionRows.slice(0, 8);
  const errorChart = slide.charts.add("bar", {
    position: { left: 76, top: 172, width: 720, height: 438 },
    categories: top.map((row) => `${row.truth} → ${row.predicted}`),
    series: [{ name: "Ошибки", values: top.map((row) => row.count), fill: COLORS.orange }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 34 },
    hasLegend: false,
    xAxis: { min: 0, max: 820, majorUnit: 200, majorGridlines: { style: "solid", fill: COLORS.line, width: 1 }, textStyle: { fontSize: "10pt" } },
    yAxis: { textStyle: { fontSize: "10pt" }, line: thinLine },
    dataLabels: { showValue: true, position: "outEnd", numberFormatCode: "0", textStyle: { fontSize: "10pt", bold: true } },
  });
  styleChart(errorChart);

  addPanel(slide, { left: 834, top: 176, width: 350, height: 122 }, { fill: COLORS.white });
  addText(slide, "93 и 343", { left: 858, top: 198, width: 160, height: 28 }, {
    fontSize: "18pt",
    bold: true,
    color: COLORS.red,
  });
  addText(slide, "761 ошибок в одном направлении и 436 в обратном", { left: 858, top: 240, width: 286, height: 42 }, {
    fontSize: "12pt",
    color: COLORS.muted,
  });

  addPanel(slide, { left: 834, top: 320, width: 350, height: 122 }, { fill: COLORS.white });
  addText(slide, "Семейства сервисов", { left: 858, top: 342, width: 250, height: 28 }, {
    fontSize: "18pt",
    bold: true,
    color: COLORS.orange,
  });
  addText(slide, "kontur / Ktalk, t-bank / tinkoff, Apple / apple-community", { left: 858, top: 384, width: 286, height: 45 }, {
    fontSize: "12pt",
    color: COLORS.muted,
  });

  addPanel(slide, { left: 834, top: 464, width: 350, height: 146 }, { fill: COLORS.navy });
  addText(slide, "Что улучшать", { left: 858, top: 488, width: 220, height: 28 }, {
    fontSize: "18pt",
    bold: true,
    color: COLORS.white,
  });
  addText(slide, "Добавить временные признаки, TLS-метаданные и отдельный hard-negative этап для похожих пар", { left: 858, top: 532, width: 286, height: 60 }, {
    fontSize: "12pt",
    color: "#DCE8F0",
  });

  addNotes(
    slide,
    "Матрица ошибок показывает, что проблема не распределена равномерно. Самая крупная пара - классы 93 и 343. Также модель путает сервисы одного семейства или близких брендов: Kontur и Ktalk, t-bank и tinkoff, Apple и apple-community. Для дальнейшего улучшения полезно целенаправленно обучать модель на таких hard negative парах и добавить временные или TLS-признаки, если они доступны.",
    ["docs/assets/evaluation/confusion_pairs.csv.", "docs/assets/evaluation/per_class_metrics.csv."],
  );
}

// Slide 10: conclusion.
{
  const slide = createBodySlide(
    "Ансамбль готов к сабмиту и дальнейшим экспериментам",
    "Решение воспроизводимо в Colab и сохраняет полный путь от исходных данных до отправки результата",
    "Источник: README.md; scripts/main_task/predict_ensemble.py; scripts/main_task/apply_exact_lookup.py",
  );

  addPanel(slide, { left: 74, top: 166, width: 520, height: 452 }, { fill: COLORS.navy });
  addText(slide, "0,9489", { left: 104, top: 214, width: 460, height: 86 }, {
    fontSize: "48pt",
    bold: true,
    color: COLORS.white,
    alignment: "center",
  });
  addText(slide, "macro-F1 на скрытой выборке Kaggle при цели 0,92", { left: 128, top: 316, width: 412, height: 52 }, {
    fontSize: "17pt",
    color: "#DCE8F0",
    alignment: "center",
  });
  addRect(slide, { left: 130, top: 397, width: 408, height: 1 }, "#41627D");
  addText(slide, "10,0009% тестовых потоков точно совпадают с train: для них прогноз заменяет lookup-модуль", { left: 126, top: 426, width: 416, height: 94 }, {
    fontSize: "15pt",
    color: COLORS.white,
    alignment: "center",
  });

  addPanel(slide, { left: 634, top: 166, width: 570, height: 206 }, { fill: COLORS.white });
  addText(slide, "Что реализовано", { left: 662, top: 194, width: 260, height: 32 }, {
    fontSize: "20pt",
    bold: true,
    color: COLORS.navy,
  });
  addBulletList(slide, [
    "компактная подготовка 8,25 млн потоков",
    "CNN, CatBoost, ансамбль и exact lookup",
    "кросс-валидация, ROC/PR и анализ ошибок",
  ], { left: 664, top: 242, width: 490, height: 112 }, { fontSize: "14pt", spaceAfterPoints: 7 });

  addPanel(slide, { left: 634, top: 400, width: 570, height: 218 }, { fill: COLORS.cyanLight });
  addText(slide, "Следующий шаг", { left: 662, top: 428, width: 260, height: 32 }, {
    fontSize: "20pt",
    bold: true,
    color: COLORS.navy,
  });
  addBulletList(slide, [
    "измерить вклад lookup отдельным submission",
    "усилить редкие и часто путаемые классы",
    "оценить Transformer или TCN при том же split",
  ], { left: 664, top: 476, width: 490, height: 120 }, { fontSize: "14pt", spaceAfterPoints: 7 });

  addNotes(
    slide,
    "В результате получился воспроизводимый pipeline: подготовка данных, две модели, подбор ансамбля, диагностика и формирование submission. Итоговый submission - ансамбль с exact lookup - получил на скрытой выборке Kaggle 0,9489 при цели 0,92. На отдельной локальной test-части ансамбль дает 0,9419. Exact lookup заменяет прогноз для примерно десяти процентов теста, которые точно совпадают с train; локально его вклад измерить нельзя, потому что внутри train последовательности не повторяются. Следующий шаг - сосредоточиться на редких и часто путаемых классах.",
    ["README.md.", "scripts/main_task/predict_ensemble.py.", "scripts/main_task/apply_exact_lookup.py."],
  );
}

await fs.mkdir(BUILD_DIR, { recursive: true });
await fs.mkdir(HERE, { recursive: true });

// Render each slide and a montage for visual inspection.
for (const [index, slide] of presentation.slides.items.entries()) {
  const png = await presentation.export({ slide, format: "png", scale: 1 });
  await fs.writeFile(
    path.join(BUILD_DIR, `slide-${String(index + 1).padStart(2, "0")}.png`),
    new Uint8Array(await png.arrayBuffer()),
  );
}
const montage = await presentation.export({ format: "webp", montage: true });
await fs.writeFile(path.join(BUILD_DIR, "montage.webp"), new Uint8Array(await montage.arrayBuffer()));

const requirements = {
  explicitTotalSlideCount: 10,
  layoutArgs: ["--cover-role", "cover"],
  requiredNativeTableOwnerSlides: [],
  requiredNativeChartOwnerSlides: [3, 7, 8, 9],
};
const fontPolicy = { basis: "design", families: [FONT] };
const candidatePath = path.join(BUILD_DIR, "candidate.pptx");
await (await PresentationFile.exportPptx(presentation)).save(candidatePath);

const fontPatch = spawnSync(
  RUNTIME_PYTHON,
  [path.join(HERE, "patch_chart_workbook_fonts.py"), candidatePath, FONT],
  { encoding: "utf8" },
);
if (fontPatch.status !== 0) {
  throw new Error(`Не удалось оформить встроенные таблицы диаграмм:\n${fontPatch.stderr || fontPatch.stdout}`);
}

await finalizePresentation({
  ...requirements,
  workspaceDir: PROJECT_DIR,
  candidatePath,
  finalPath: FINAL_PPTX,
  pythonExecutable: RUNTIME_PYTHON,
  integrityValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(SKILL_DIR, "container_tools/inspect_presentation_layout_geometry.py"),
  layoutArgs: [
    "--expected-slide-size-emu", "12192000,6858000",
    "--validate-bullet-geometry",
    ...(requirements.layoutArgs ?? []),
  ],
  requiredNativeTableOwnerSlides: requirements.requiredNativeTableOwnerSlides,
  requiredNativeChartOwnerSlides: requirements.requiredNativeChartOwnerSlides,
  fontPolicy,
  verifyArtifactToolImport: true,
  receiptPath: path.join(BUILD_DIR, "traffic_detection_presentation.validation.json"),
});

console.log(FINAL_PPTX);
