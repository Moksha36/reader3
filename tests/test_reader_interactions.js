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

test("pending word reservations prevent overlapping duplicate saves", () => {
  const saved = new Set();
  const pending = new Set();
  const keyForWord = (word) => `page:${word.toLocaleLowerCase()}`;

  assert.deepEqual(
    plain(api.reserveUnsavedWords(["Echo"], keyForWord, saved, pending)),
    [{ word: "Echo", key: "page:echo" }],
  );
  assert.deepEqual(
    plain(api.reserveUnsavedWords(["Echo"], keyForWord, saved, pending)),
    [],
  );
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
