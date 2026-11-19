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

  function resolveWordOccurrence(text, word, anchor) {
    const source = String(text || "");
    const expected = normalizedText(word).toLocaleLowerCase();
    if (!expected) {
      return null;
    }

    const startOffset = anchor?.start_offset;
    const endOffset = anchor?.end_offset;
    const isWordCharacter = (character) => /[\p{L}\p{N}_]/u.test(character || "");
    if (
      Number.isInteger(startOffset)
      && Number.isInteger(endOffset)
      && startOffset >= 0
      && endOffset > startOffset
      && endOffset <= source.length
      && normalizedText(source.slice(startOffset, endOffset)).toLocaleLowerCase() === expected
      && !isWordCharacter(source[startOffset - 1])
      && !isWordCharacter(source[endOffset])
    ) {
      return { startOffset, endOffset };
    }

    const pattern = new RegExp(
      "(^|[^\\p{L}\\p{N}_])(" + escapeRegExp(normalizedText(word)) + ")(?=$|[^\\p{L}\\p{N}_])",
      "iu",
    );
    const match = pattern.exec(source);
    if (!match) {
      return null;
    }
    const resolvedStart = match.index + (match[1] || "").length;
    return {
      startOffset: resolvedStart,
      endOffset: resolvedStart + match[2].length,
    };
  }

  function sentenceForOffset(text, offset) {
    const source = String(text || "");
    const target = Math.max(0, Math.min(Number.isFinite(offset) ? offset : 0, source.length));
    const boundaryPattern = /[.!?][)"'\]]*\s+|[\n\r]+/g;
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
    contextMeaningFromFragment,
    parseVocabularySelection,
    resolveWordOccurrence,
    savedWordAtPoint,
    sentenceForOffset,
    makeSavedWordInteractive,
    setTooltipVisible,
    textPointAtOffset,
  };
})(window);
