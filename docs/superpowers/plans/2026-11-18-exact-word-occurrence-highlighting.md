# Exact Word Occurrence Highlighting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Save and restore only the exact occurrence of a selected word while deriving context from that same occurrence.

**Architecture:** Add pure offset-resolution and sentence-selection helpers to the existing reader interaction module. The reader template will persist selection offsets for HTML and PDF content, reconstruct one DOM range from those offsets, and use a first-whole-word fallback only for legacy or stale anchors.

**Tech Stack:** Vanilla JavaScript, Jinja2 HTML template, Node.js test runner, Python unittest template tests

**Spec:** `docs/superpowers/specs/2026-11-18-exact-word-occurrence-highlighting-design.md`

## Global Constraints

- Keep one saved vocabulary entry per normalized word per page.
- Do not change the database schema, flashcards, export, AI generation, or highlight styling.
- Preserve existing PDF anchored-highlight behavior.
- Legacy entries without valid anchors highlight only their first whole-word occurrence.

## Review Focus

- Repeated words: a valid anchor must select the requested later occurrence, not the first or all occurrences.
- Stale or absent anchors: fallback must select only the first whole-word match.
- Word boundaries: saving `he` must not highlight the `he` inside `the`.
- Context sentences: a repeated word in a later sentence must use that later sentence.
- Existing DOM highlights: offset reconstruction must count text inside existing `.saved-word` spans without changing the section's textual offsets.

---

### Task 1: Anchor and Highlight One Occurrence

**Files:**
- Modify: `static/reader_interactions.js`
- Modify: `templates/reader.html`
- Test: `tests/test_reader_interactions.js`
- Test: `tests/test_vocabulary_templates.py`

**Interfaces:**
- Produces: `resolveWordOccurrence(text, word, anchor) -> { startOffset, endOffset } | null` on `window.Reader3ReaderInteractions`.
- Produces: `sentenceForOffset(text, offset) -> string` on `window.Reader3ReaderInteractions`.
- Consumes: the existing `selection_anchor` JSON shape with `start_offset`, `end_offset`, `quote`, `prefix`, and `suffix`.

- [ ] **Step 1: Write failing pure interaction tests**

Add Node tests proving that `resolveWordOccurrence` selects the second `echo` in `"Echo first. Echo second."` when given its offsets, falls back to the first occurrence for a missing or stale anchor, respects whole-word boundaries, and returns `null` when no whole-word match exists. Add a test proving `sentenceForOffset` returns `"Echo second."` for an offset inside the second sentence.

- [ ] **Step 2: Write a failing template integration test**

Add a Python template-source test proving HTML selections call `selectionAnchorForRange`, saved entries pass `entry.selection_anchor` into `highlightWord`, newly saved HTML words pass `payload.selectionAnchor`, and the old loop that wraps every regex match is absent.

- [ ] **Step 3: Run the focused tests and verify RED**

Run: `node --test tests/test_reader_interactions.js && uv run --cache-dir .uv-cache python -m unittest tests.test_vocabulary_templates -v`

Expected: FAIL because the new helpers and occurrence-specific template wiring do not exist.

- [ ] **Step 4: Implement the pure offset helpers**

In `static/reader_interactions.js`, implement and export `resolveWordOccurrence(text, word, anchor)` and `sentenceForOffset(text, offset)`. Validate an anchor against normalized selected text, otherwise locate only the first case-insensitive whole-word occurrence.

- [ ] **Step 5: Capture HTML selection anchors and exact context**

In `templates/reader.html`, make `selectionAnchorForRange(range, textScope, quote)` work for both HTML and PDF scopes. In `selectedWordPayload()`, compute the anchor once and pass its `start_offset` to `sentenceForOffset` so context follows the selected occurrence.

- [ ] **Step 6: Highlight one HTML DOM range**

Replace the regex-based all-occurrences `highlightWord` implementation with one that calls `resolveWordOccurrence`, maps its two offsets across all text nodes in the section, and wraps only that resulting range in one interactive `.saved-word` span. Pass anchors into this function from both saved-word loading and the immediate-save path.

- [ ] **Step 7: Share offset resolution with PDF highlights**

Update `highlightPdfEntry` to use `resolveWordOccurrence` while retaining its existing overlay drawing and stored anchor compatibility.

- [ ] **Step 8: Run focused and full verification**

Run: `node --test tests/test_reader_interactions.js && uv run --cache-dir .uv-cache python -m unittest tests.test_vocabulary_templates -v`

Expected: PASS.

Run: `uv run --cache-dir .uv-cache python -m unittest discover -s tests && node --test tests/*.js`

Expected: all Python and JavaScript tests PASS.

- [ ] **Step 9: Commit**

```bash
git add static/reader_interactions.js templates/reader.html tests/test_reader_interactions.js tests/test_vocabulary_templates.py
git commit -m "fix: highlight only selected word occurrence"
```
