(function (global) {
  "use strict";

  function trimSurroundingPunctuation(value) {
    return String(value || "")
      .trim()
      .replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
  }

  function parseVocabularySelection(value) {
    const selectedText = trimSurroundingPunctuation(value);
    if (!selectedText) {
      return null;
    }

    const selectedWords = selectedText
      .split(/\s+/)
      .map(trimSurroundingPunctuation)
      .filter((word) => /^[\p{L}\p{N}][\p{L}\p{N}'’-]*$/u.test(word));
    if (selectedWords.length === 0) {
      return null;
    }

    const isPhrase = selectedWords.length > 1;
    return {
      selectedText,
      words: isPhrase ? [selectedText] : selectedWords,
      isPhrase,
    };
  }

  function normalizedText(value) {
    return String(value || "").replace(/\s+/g, " ").trim();
  }

  function escapeRegExp(value) {
    return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function resolveWordOccurrence(text, word, anchor, boundaryOffsets = []) {
    const source = String(text || "");
    const expected = normalizedText(word).toLocaleLowerCase();
    if (!expected) {
      return null;
    }

    const startOffset = anchor?.start_offset;
    const endOffset = anchor?.end_offset;
    const structuralBoundaries = new Set(boundaryOffsets);
    // PDF.js represents line breaks with <br>, which contributes no text offsets.
    // Search with those spaces restored, then map the match back to the DOM.
    if (expected.includes(" ") && structuralBoundaries.size) {
      const breaks = [...structuralBoundaries]
        .filter(i => i > 0 && i < source.length && !/\s/.test(source[i - 1] + source[i]))
        .sort((a, b) => a - b);
      if (breaks.length) {
        const edges = [0, ...breaks, source.length];
        const spaced = breaks.concat(source.length)
          .map((end, i) => source.slice(edges[i], end)).join(" ");
        const adjusted = Number.isInteger(startOffset) && Number.isInteger(endOffset) ? {
          start_offset: startOffset + breaks.filter(i => i <= startOffset).length,
          end_offset: endOffset + breaks.filter(i => i < endOffset).length,
        } : null;
        const match = resolveWordOccurrence(spaced, word, adjusted);
        if (match) {
          const raw = offset => offset - breaks.filter((i, n) => i + n < offset).length;
          return { startOffset: raw(match.startOffset), endOffset: raw(match.endOffset) };
        }
      }
    }
    const isWordCharacter = (character) => /[\p{L}\p{N}_]/u.test(character || "");
    const hasStartBoundary = (offset) => (
      offset === 0
      || structuralBoundaries.has(offset)
      || !isWordCharacter(source[offset - 1])
    );
    const hasEndBoundary = (offset) => (
      offset === source.length
      || structuralBoundaries.has(offset)
      || !isWordCharacter(source[offset])
    );
    if (
      Number.isInteger(startOffset)
      && Number.isInteger(endOffset)
      && startOffset >= 0
      && endOffset > startOffset
      && endOffset <= source.length
    ) {
      const anchoredText = source.slice(startOffset, endOffset);
      const wordCharacters = Array.from(anchoredText.matchAll(/[\p{L}\p{N}]/gu));
      if (wordCharacters.length > 0) {
        const trimmedStart = startOffset + wordCharacters[0].index;
        const finalCharacter = wordCharacters[wordCharacters.length - 1];
        const trimmedEnd = startOffset + finalCharacter.index + finalCharacter[0].length;
        if (
          normalizedText(source.slice(trimmedStart, trimmedEnd)).toLocaleLowerCase() === expected
          && hasStartBoundary(trimmedStart)
          && hasEndBoundary(trimmedEnd)
        ) {
          return { startOffset: trimmedStart, endOffset: trimmedEnd };
        }
      }
    }

    const pattern = new RegExp(
      normalizedText(word).split(/\s+/).map(escapeRegExp).join("\\s+"),
      "giu",
    );
    let match = pattern.exec(source);
    while (match) {
      const resolvedStart = match.index;
      const resolvedEnd = resolvedStart + match[0].length;
      if (hasStartBoundary(resolvedStart) && hasEndBoundary(resolvedEnd)) {
        return { startOffset: resolvedStart, endOffset: resolvedEnd };
      }
      match = pattern.exec(source);
    }
    return null;
  }

  // Locates a multi-word / multi-line passage. Prefers the saved offsets when the text
  // there still matches the quote (whitespace-insensitive), otherwise searches for it.
  function resolveTextOccurrence(text, quote, anchor) {
    const source = String(text || "");
    const expected = normalizedText(quote);
    if (!expected) {
      return null;
    }

    const startOffset = anchor?.start_offset;
    const endOffset = anchor?.end_offset;
    if (
      Number.isInteger(startOffset)
      && Number.isInteger(endOffset)
      && startOffset >= 0
      && endOffset > startOffset
      && endOffset <= source.length
      // Block boundaries carry no whitespace in the concatenated text nodes, while the
      // browser's selection text inserts newlines there, so compare without whitespace.
      && source.slice(startOffset, endOffset).replace(/\s+/g, "") === expected.replace(/\s+/g, "")
    ) {
      return { startOffset, endOffset };
    }

    const pattern = new RegExp(expected.split(" ").map(escapeRegExp).join("\\s*"), "gu");
    const matches = Array.from(source.matchAll(pattern));
    if (matches.length === 0) {
      return null;
    }
    const target = Number.isInteger(startOffset) ? startOffset : 0;
    const best = matches.reduce((closest, match) => (
      Math.abs(match.index - target) < Math.abs(closest.index - target) ? match : closest
    ));
    return { startOffset: best.index, endOffset: best.index + best[0].length };
  }

  function readBookmark(storage, bookId) {
    try {
      return JSON.parse(storage.getItem("reader3-bookmark:" + bookId));
    } catch {
      return null;
    }
  }

  function pdfDragLineY(firstRun, y) {
    // A small vertical wobble during a horizontal drag can otherwise select a
    // whole extra line. Scale the tolerance with the rendered text at any zoom.
    const middle = (firstRun.top + firstRun.bottom) / 2;
    const tolerance = (firstRun.bottom - firstRun.top) * 0.72;
    return Math.abs(y - middle) <= tolerance ? middle : y;
  }

  function pdfColumnGutter(rects, pageWidth) {
    // Count a gutter only if text repeatedly appears on both sides of it.
    const bands = new Map();
    const bandHeight = pageWidth * 0.025;
    for (const rect of rects) {
      const band = Math.floor((rect.top + rect.bottom) / (2 * bandHeight));
      if (!bands.has(band)) {
        bands.set(band, []);
      }
      bands.get(band).push(rect);
    }

    const step = pageWidth * 0.005;
    const probeOffset = pageWidth * 0.045;
    let start = null;
    let best = null;
    for (let sample = 70; sample <= 131; sample += 1) {
      const x = sample * step;
      let both = 0;
      let crossings = 0;
      for (const band of bands.values()) {
        const hasTextAt = (point) => band.some((rect) => rect.left < point && point < rect.right);
        if (hasTextAt(x - probeOffset) && hasTextAt(x + probeOffset)) {
          both += 1;
        }
        if (hasTextAt(x)) {
          crossings += 1;
        }
      }
      if (sample <= 130 && both >= 6 && crossings * 6 <= both) {
        start ??= sample;
      } else if (start !== null) {
        const length = sample - start;
        if (length >= 3 && (!best || length > best.length)) {
          best = { length, x: (start + (length - 1) / 2) * step };
        }
        start = null;
      }
    }
    return best?.x ?? null;
  }

  function writeBookmark(storage, bookId, bookmark) {
    storage.setItem("reader3-bookmark:" + bookId, JSON.stringify(bookmark));
  }

  function contextAroundOffsets(text, startOffset, endOffset, radius = 800) {
    const source = String(text || "");
    const start = Math.max(0, Math.min(startOffset, source.length) - radius);
    const end = Math.min(source.length, Math.max(endOffset, 0) + radius);
    return normalizedText(source.slice(start, end));
  }

  function sentenceForOffset(text, offset) {
    const source = String(text || "");
    const target = Math.max(0, Math.min(Number.isFinite(offset) ? offset : 0, source.length));
    const boundaryPattern = /[.!?][)"'\]]*\s+/g;
    let start = 0;
    let end = source.length;
    let match = boundaryPattern.exec(source);

    while (match) {
      const boundaryEnd = match.index + match[0].length;
      if (boundaryEnd <= target) {
        start = boundaryEnd;
      } else {
        end = match.index + match[0].trimEnd().length;
        break;
      }
      match = boundaryPattern.exec(source);
    }
    return normalizedText(source.slice(start, end)) || normalizedText(source);
  }

  function textPointAtOffset(nodes, offset, bias = "backward") {
    if (!Number.isInteger(offset) || offset < 0) {
      return null;
    }
    let cursor = 0;
    for (let nodeIndex = 0; nodeIndex < nodes.length; nodeIndex += 1) {
      const length = String(nodes[nodeIndex]?.nodeValue || "").length;
      const nextCursor = cursor + length;
      const isLast = nodeIndex === nodes.length - 1;
      if (offset < nextCursor || (offset === nextCursor && (bias !== "forward" || isLast))) {
        return { nodeIndex, offset: offset - cursor };
      }
      cursor = nextCursor;
    }
    return null;
  }

  function textOffsetForPoint(nodes, targetNode, offset) {
    if (!Number.isInteger(offset) || offset < 0) {
      return null;
    }
    let cursor = 0;
    for (const node of nodes) {
      const length = String(node?.nodeValue || "").length;
      if (node === targetNode) {
        return offset <= length ? cursor + offset : null;
      }
      cursor += length;
    }
    return null;
  }

  // A single highlighted occurrence can have several independently saved cards.
  class SavedWordEntries {
    constructor() {
      this.byLocation = new Map();
    }

    set(key, entry) {
      if (!this.byLocation.has(key)) this.byLocation.set(key, new Map());
      this.byLocation.get(key).set(entry.id, entry);
    }

    get(key) {
      let newest;
      for (const entry of this.byLocation.get(key)?.values() || []) {
        if (!newest || entry.id > newest.id) newest = entry;
      }
      return newest;
    }

    delete(key, id) {
      const cards = this.byLocation.get(key);
      if (!cards) return;
      cards.delete(id);
      if (!cards.size) this.byLocation.delete(key);
    }
  }

  function contextMeaningFromFragment(fragment) {
    const blocks = Array.from(fragment.querySelectorAll(".meaning-block"));
    for (const block of blocks) {
      const title = normalizedText(block.querySelector(".meaning-title")?.textContent).toLocaleLowerCase();
      if (title === "context meaning") {
        return normalizedText(block.querySelector(".meaning-text")?.textContent);
      }
    }
    return blocks.length === 0 ? normalizedText(fragment.textContent) : "";
  }

  function savedWordAtPoint(highlights, clientX, clientY) {
    for (const highlight of highlights) {
      const rect = highlight.getBoundingClientRect();
      if (
        clientX >= rect.left
        && clientX <= rect.right
        && clientY >= rect.top
        && clientY <= rect.bottom
      ) {
        return highlight;
      }
    }
    return null;
  }

  function removeSavedWordHighlights(scope, key) {
    scope.querySelectorAll(".saved-word").forEach(mark => {
      if (mark.dataset.key !== key) return;
      if (mark.classList.contains("pdf-highlight")) mark.remove();
      else mark.replaceWith(...mark.childNodes);
    });
  }

  function makeSavedWordInteractive(element, word) {
    element.tabIndex = 0;
    element.setAttribute("role", "button");
    element.setAttribute(
      "aria-label",
      `Show meaning and pronunciation for ${String(word || "saved word").trim()}`,
    );
  }

  function setTooltipVisible(tooltip, visible) {
    tooltip.setAttribute("aria-hidden", visible ? "false" : "true");
    if (visible) {
      tooltip.removeAttribute("inert");
    } else {
      tooltip.setAttribute("inert", "");
    }
  }

  global.Reader3ReaderInteractions = {
    contextAroundOffsets,
    contextMeaningFromFragment,
    parseVocabularySelection,
    pdfColumnGutter,
    pdfDragLineY,
    readBookmark,
    resolveTextOccurrence,
    SavedWordEntries,
    resolveWordOccurrence,
    savedWordAtPoint,
    sentenceForOffset,
    makeSavedWordInteractive,
    removeSavedWordHighlights,
    setTooltipVisible,
    textOffsetForPoint,
    textPointAtOffset,
    writeBookmark,
  };
})(window);
