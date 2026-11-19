# Exact Word Occurrence Highlighting

## Intent

When a reader selects and saves a word, highlight only that specific occurrence on the page. Repeated copies of the same word must remain unhighlighted, including after the page is reloaded.

## Goals

- Capture the selected occurrence's character offsets within its reader section.
- Derive the saved context sentence from that occurrence rather than the first matching word on the page.
- Store the occurrence anchor in the existing `selection_anchor` field.
- Reconstruct and highlight only the anchored occurrence for both HTML books and PDFs.
- Keep the current vocabulary rule of one saved entry per normalized word per page.

## Non-goals

- Saving multiple vocabulary entries for separate occurrences of the same word on one page.
- Changing flashcards, vocabulary export, AI explanation generation, or PDF rendering.
- Changing the visual style of saved-word highlights.

## Constraints

- Existing saved HTML words may not have an occurrence anchor. For those legacy entries, the reader will highlight only the first matching occurrence rather than every occurrence.
- Anchors must continue to work after existing highlight spans split text into multiple DOM nodes.
- PDF anchor behavior must remain compatible with existing saved records.

## Approaches

1. Persist exact occurrence offsets in the existing anchor field. This is the selected approach because it preserves the correct occurrence across reloads and requires no schema migration.
2. Highlight only the live browser selection. This is smaller but loses the occurrence after reload, so it does not meet the requested behavior.

## Design

The selection payload will calculate offsets against the selected section for HTML content and against the PDF text layer for PDFs. Sentence extraction will use the selected start offset. A shared offset resolver will validate a stored anchor against the expected word and fall back to the first whole-word match for legacy or stale anchors. HTML highlighting will convert the resolved offsets back into a DOM `Range` and wrap only that range; PDF highlighting will continue drawing its overlay from the same resolved offsets. Regression tests will cover repeated words, anchored selection, and legacy fallback behavior.
