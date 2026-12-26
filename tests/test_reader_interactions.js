const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(
  path.join(__dirname, "..", "static", "reader_interactions.js"),
  "utf8",
);

const window = {};
vm.runInNewContext(source, { window });
const api = window.Reader3ReaderInteractions;

test("deleting a card preserves EPUB contents and clears only matching PDF overlays", () => {
  const key = "0:1:example";
  const children = [{ textContent: "example" }, { tagName: "EM" }];
  let restored, removed = 0;
  const overlay = {
    dataset: { key },
    classList: { contains: name => name === "pdf-highlight" },
    remove: () => removed++,
  };
  const marks = [
    { dataset: { key }, childNodes: children, classList: { contains: () => false },
      replaceWith: (...nodes) => { restored = nodes; } },
    overlay, { ...overlay }, { ...overlay, dataset: { key: "0:2:example" } },
  ];
  api.removeSavedWordHighlights({ querySelectorAll: () => marks }, key);
  assert.deepEqual(restored, children);
  assert.equal(removed, 2);
});

test("PDF selection tolerates vertical drift but allows intentional line changes at any zoom", () => {
  for (const scale of [0.6, 1, 2]) {
    const line = { top: 100 * scale, bottom: 124 * scale };
    for (const direction of [-1, 1]) {
      const drift = (112 + direction * 14) * scale;
      const nextLine = (112 + direction * 25) * scale;
      assert.equal(api.pdfDragLineY(line, drift), (line.top + line.bottom) / 2);
      assert.equal(api.pdfDragLineY(line, nextLine), nextLine);
    }
  }
});

test("identifies a repeated PDF column gutter but ignores a full-width page", () => {
  const twoColumns = Array.from({ length: 12 }, (_, row) => [
    { left: 52, right: 448, top: 50 + row * 20, bottom: 64 + row * 20 },
    { left: 472, right: 875, top: 50 + row * 20, bottom: 64 + row * 20 },
  ]).flat();
  const heading = { left: 52, right: 875, top: 10, bottom: 30 };
  const gutter = api.pdfColumnGutter([heading, ...twoColumns], 920);
  assert.ok(gutter > 448 && gutter < 472);
  const fullWidth = twoColumns.filter((_, index) => index % 2 === 0)
    .map((line) => ({ ...line, right: 875 }));
  assert.equal(api.pdfColumnGutter(fullWidth, 920), null);
});

test("replacing a book's bookmark leaves other books' bookmarks intact", () => {
  const entries = new Map();
  const storage = {
    getItem: (key) => entries.get(key) ?? null,
    setItem: (key, value) => entries.set(key, value),
  };
  const first = { page: 1, anchor: { quote: "Opening line", start_offset: 0, end_offset: 12 } };
  const replacement = { page: 3, anchor: { quote: "New line", start_offset: 15, end_offset: 23 } };

  assert.equal(api.readBookmark(storage, "first"), null);
  api.writeBookmark(storage, "first", first);
  api.writeBookmark(storage, "second", first);
  api.writeBookmark(storage, "first", replacement);

  assert.deepEqual(plain(api.readBookmark(storage, "first")), replacement);
  assert.deepEqual(plain(api.readBookmark(storage, "second")), first);
});

test("punctuation around a selected phrase does not discard its last word", () => {
  assert.deepEqual(
    plain(api.parseVocabularySelection("hold on.")),
    { selectedText: "hold on", words: ["hold on"], isPhrase: true },
  );
  assert.deepEqual(
    plain(api.parseVocabularySelection("“hold on”")),
    { selectedText: "hold on", words: ["hold on"], isPhrase: true },
  );
  assert.deepEqual(
    plain(api.parseVocabularySelection("meticulous,")),
    { selectedText: "meticulous", words: ["meticulous"], isPhrase: false },
  );
});

test("an occurrence anchor resolves a repeated word to the selected copy", () => {
  assert.deepEqual(
    plain(api.resolveWordOccurrence("Echo first. Echo second.", "echo", {
      start_offset: 12,
      end_offset: 16,
    })),
    { startOffset: 12, endOffset: 16 },
  );
});

test("a structural DOM boundary keeps a PDF line-start anchor valid", () => {
  assert.deepEqual(
    plain(api.resolveWordOccurrence("he left. At duskhe returned.", "he", {
      start_offset: 16,
      end_offset: 18,
    }, [16])),
    { startOffset: 16, endOffset: 18 },
  );
});

test("a saved PDF phrase spanning lines keeps its original text-layer offsets", () => {
  const source = "bumpy and bendy. " + " ".repeat(225) + "bumpyand bendy,";
  const anchor = { start_offset: 242, end_offset: 256 };
  assert.deepEqual(
    plain(api.resolveWordOccurrence(source, "bumpy\nand bendy", anchor, [247])),
    { startOffset: 242, endOffset: 256 },
  );
});

test("phrase search treats only actual line breaks as missing spaces", () => {
  assert.deepEqual(
    plain(api.resolveWordOccurrence("A bumpyandbendy path", "bumpy and bendy", null, [2, 7, 10, 15])),
    { startOffset: 2, endOffset: 15 },
  );
  assert.equal(api.resolveWordOccurrence("A bumpyandbendy path", "bumpy and bendy", null), null);
});

test("legacy anchors with surrounding whitespace return trimmed word offsets", () => {
  assert.deepEqual(
    plain(api.resolveWordOccurrence("Echo first. Echo again.", "echo", {
      start_offset: 12,
      end_offset: 17,
    })),
    { startOffset: 12, endOffset: 16 },
  );
});

test("quoted phrases preserve their raw position while normalizing whitespace", () => {
  assert.deepEqual(
    plain(api.resolveWordOccurrence("hold on. “hold   on” now.", "hold on", {
      start_offset: 9,
      end_offset: 20,
    })),
    { startOffset: 10, endOffset: 19 },
  );
});

test("a missing or stale anchor falls back to the first whole-word occurrence", () => {
  assert.deepEqual(
    plain(api.resolveWordOccurrence("Echo first. Echo second.", "echo", null)),
    { startOffset: 0, endOffset: 4 },
  );
  assert.deepEqual(
    plain(api.resolveWordOccurrence("Echo first. Echo second.", "echo", {
      start_offset: 5,
      end_offset: 9,
    })),
    { startOffset: 0, endOffset: 4 },
  );
});

test("occurrence fallback respects word boundaries and missing words", () => {
  assert.deepEqual(
    plain(api.resolveWordOccurrence("the he", "he", null)),
    { startOffset: 4, endOffset: 6 },
  );
  assert.deepEqual(
    plain(api.resolveWordOccurrence("the he", "he", {
      start_offset: 1,
      end_offset: 3,
    })),
    { startOffset: 4, endOffset: 6 },
  );
  assert.equal(api.resolveWordOccurrence("the", "he", null), null);
});

test("context sentence follows the selected repeated occurrence", () => {
  assert.equal(
    api.sentenceForOffset("Echo first. Echo second.", 12),
    "Echo second.",
  );
});

test("source newlines inside a paragraph behave like spaces in its sentence", () => {
  assert.equal(
    api.sentenceForOffset("Echo first. Echo\nsecond.", 12),
    "Echo second.",
  );
});

test("text offsets resolve across nodes created by earlier highlights", () => {
  const nodes = [{ nodeValue: "Echo first. " }, { nodeValue: "Echo second." }];

  assert.deepEqual(
    plain(api.textPointAtOffset(nodes, 12, "forward")),
    { nodeIndex: 1, offset: 0 },
  );
  assert.deepEqual(
    plain(api.textPointAtOffset(nodes, 16, "backward")),
    { nodeIndex: 1, offset: 4 },
  );
});

test("text node points convert back to stable raw offsets", () => {
  const first = { nodeValue: "Echo first. " };
  const second = { nodeValue: "Echo second." };

  assert.equal(api.textOffsetForPoint([first, second], second, 4), 16);
  assert.equal(api.textOffsetForPoint([first, second], {}, 0), null);
});

test("duplicate saves keep separate cards and restore the previous one on deletion", () => {
  const entries = new api.SavedWordEntries();
  entries.set("page:12", { id: 8, word: "echo" });
  entries.set("page:12", { id: 5, word: "echo" });
  entries.set("page:27", { id: 9, word: "echo" });
  entries.set("page:12", { id: 5, word: "echo", meaning: "older" });
  assert.equal(entries.get("page:12").id, 8);
  entries.delete("page:12", 8);
  assert.equal(entries.get("page:12").meaning, "older");
  entries.delete("page:12", 5);
  assert.equal(entries.get("page:12"), undefined);
  assert.equal(entries.get("page:27").id, 9);
});

test("structured output without context does not expose examples as meaning", () => {
  const examplesOnly = fakeFragment(
    [fakeMeaningBlock("Examples", "First example. Second example. Third example.")],
    "Examples First example. Second example. Third example.",
  );
  const context = fakeFragment(
    [
      fakeMeaningBlock("Pronunciation", "/test/"),
      fakeMeaningBlock("Context meaning", "  Meaning in this sentence.  "),
      fakeMeaningBlock("Examples", "Three examples."),
    ],
    "/test/ Context meaning Meaning in this sentence. Examples Three examples.",
  );
  const unstructuredLegacy = fakeFragment([], "  A legacy plain-text meaning.  ");

  assert.equal(api.contextMeaningFromFragment(examplesOnly), "");
  assert.equal(api.contextMeaningFromFragment(context), "Meaning in this sentence.");
  assert.equal(api.contextMeaningFromFragment(unstructuredLegacy), "A legacy plain-text meaning.");
});

function plain(value) {
  return JSON.parse(JSON.stringify(value));
}

function fakeMeaningBlock(title, text) {
  return {
    querySelector(selector) {
      if (selector === ".meaning-title") {
        return { textContent: title };
      }
      if (selector === ".meaning-text") {
        return { textContent: text };
      }
      return null;
    },
  };
}

function fakeFragment(blocks, textContent) {
  return {
    textContent,
    querySelectorAll(selector) {
      return selector === ".meaning-block" ? blocks : [];
    },
  };
}

test("PDF saved words can be resolved from pointer coordinates", () => {
  const first = highlight({ left: 10, top: 20, right: 60, bottom: 40 });
  const second = highlight({ left: 70, top: 20, right: 120, bottom: 40 });

  assert.equal(api.savedWordAtPoint([first, second], 80, 30), second);
  assert.equal(api.savedWordAtPoint([first, second], 200, 30), null);
});

test("saved words are keyboard-focusable controls", () => {
  const element = fakeElement();

  api.makeSavedWordInteractive(element, "example");

  assert.equal(element.tabIndex, 0);
  assert.equal(element.getAttribute("role"), "button");
  assert.equal(element.getAttribute("aria-label"), "Show meaning and pronunciation for example");
});

test("hidden tooltip is removed from keyboard interaction", () => {
  const tooltip = fakeElement();

  api.setTooltipVisible(tooltip, true);
  assert.equal(tooltip.hasAttribute("inert"), false);
  assert.equal(tooltip.getAttribute("aria-hidden"), "false");

  api.setTooltipVisible(tooltip, false);
  assert.equal(tooltip.hasAttribute("inert"), true);
  assert.equal(tooltip.getAttribute("aria-hidden"), "true");
});

function highlight(rect) {
  return { getBoundingClientRect: () => rect };
}

function fakeElement() {
  const attributes = new Map();
  return {
    tabIndex: -1,
    setAttribute(name, value = "") {
      attributes.set(name, String(value));
    },
    removeAttribute(name) {
      attributes.delete(name);
    },
    getAttribute(name) {
      return attributes.get(name) ?? null;
    },
    hasAttribute(name) {
      return attributes.has(name);
    },
  };
}

test("an AI note passage resolves from its anchor even across block boundaries", () => {
  const text = "First line ends here.Second line starts here. Echo.";
  assert.deepEqual(
    plain(api.resolveTextOccurrence(text, "ends here. Second line", { start_offset: 11, end_offset: 32 })),
    { startOffset: 11, endOffset: 32 },
  );
});

test("an AI note passage falls back to the closest text match when offsets drift", () => {
  const text = "Echo one. Filler text. Echo one.";
  assert.deepEqual(
    plain(api.resolveTextOccurrence(text, "Echo one", { start_offset: 20, end_offset: 28 })),
    { startOffset: 23, endOffset: 31 },
  );
  assert.equal(api.resolveTextOccurrence(text, "missing words", null), null);
});

test("AI note context is clipped around the selection", () => {
  assert.equal(api.contextAroundOffsets("aaaa  bbbb  cccc", 6, 10, 2), "bbbb");
  assert.equal(api.contextAroundOffsets("abc", 0, 3, 100), "abc");
});
