async function requestJSON(url, payload) {
    const response = await fetch(url, payload && {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok || !data) {
        throw new Error(typeof data?.detail === "string" ? data.detail : "Request failed. Please try again.");
    }
    return data;
}

// Use the original position even after filtering, including for repeated words.
for (const book of document.querySelectorAll("details[data-book]")) {
    const list = book.querySelector(".words");
    if (!list) continue;
    const filter = book.querySelector("input");
    book.addEventListener("toggle", async () => {
        if (!book.open || book.dataset.loaded) return;
        book.dataset.loaded = "true";
        list.textContent = "Loading words…";
        try {
            const { words, batch_size } = await requestJSON("/api/flashcards/books/" + encodeURIComponent(book.dataset.book));
            const url = new URL(book.querySelector("a").href);
            const links = words.map((word, index) => {
                const link = document.createElement("a");
                url.searchParams.set("batch", Math.floor(index / batch_size) + 1);
                url.searchParams.set("index", index % batch_size);
                link.href = url.href;
                link.textContent = word;
                link.title = "Card " + (index + 1);
                return link;
            });
            function showMatches() {
                const query = filter.value.trim().toLowerCase();
                const matches = links.filter(link => link.textContent.toLowerCase().includes(query));
                list.replaceChildren(...matches);
                if (!matches.length) list.textContent = "No matching words.";
            }
            filter.addEventListener("input", showMatches);
            showMatches();
        } catch (error) {
            delete book.dataset.loaded;
            list.textContent = "Could not load words. Reopen this book to retry.";
        }
    });
}

// Share one iterator so only three AI requests run at once, even for a large paste.
async function runQueue(items, process) {
    const queue = items.values();
    async function worker() {
        for (const item of queue) await process(item);
    }
    await Promise.all([worker(), worker(), worker()]);
}

function setupImport(form) {
    const paste = document.getElementById("paste");
    const review = document.getElementById("review");
    const entries = document.getElementById("entries");
    const edit = document.getElementById("edit");
    const generate = document.getElementById("generate");
    const study = document.getElementById("study");
    const status = document.getElementById("status");
    const earlier = document.getElementById("earlier");
    const later = document.getElementById("later");
    const pageSize = 25;
    let cards = [];
    let start = 0;
    const analyzed = new Map();
    const visibleRows = new Map();

    function report(message, error = false) {
        status.textContent = message;
        status.classList.toggle("error", error);
    }

    async function analyzePaste() {
        const plan = await requestJSON("/api/flashcards/analyze?split=true", { text: paste.value });
        if (plan.entries) return plan.entries;

        // Cache completed batches across retries and restore paste order after parallel requests.
        const batches = [...new Set(plan.batches)];
        const pending = batches.filter(text => !analyzed.has(text));
        let completed = batches.length - pending.length;
        let failure;
        function progress() {
            report("Analyzed " + completed + " of " + batches.length + " batches. Keep this page open.");
        }
        progress();
        await runQueue(pending, async text => {
            if (failure) return;
            try {
                const result = await requestJSON("/api/flashcards/analyze", { text });
                analyzed.set(text, result.entries);
                completed++;
                progress();
            } catch (error) {
                failure = error;
            }
        });
        if (failure) {
            throw new Error(failure.message + " Click Analyze text to resume. " + completed + " batches completed.");
        }
        const unique = new Map();
        for (const text of batches) {
            for (const entry of analyzed.get(text)) {
                const key = JSON.stringify([entry.word, entry.meaning].map(
                    value => value.trim().replace(/\s+/g, " ").toLowerCase()
                ));
                if (!unique.has(key)) unique.set(key, entry);
            }
        }
        return [...unique.values()];
    }

    function updateActions() {
        const count = cards.filter(card => !card.done).length;
        generate.hidden = count === 0;
        study.hidden = count > 0;
        generate.textContent = "Create " + count + (count === 1 ? " flashcard" : " flashcards");
        edit.textContent = count ? "Back to text" : "Import more";
    }

    function showPaste() {
        if (!study.hidden) paste.value = "";
        review.hidden = true;
        form.hidden = false;
        report("");
        paste.focus();
    }
    edit.addEventListener("click", showPaste);

    function refreshRow(card) {
        const row = visibleRows.get(card);
        if (!row) return;
        const state = row.querySelector("[role=status]");
        state.textContent = card.message || "";
        state.classList.toggle("error", Boolean(card.error));
        row.classList.toggle("done", Boolean(card.done));
        row.disabled = generate.disabled || Boolean(card.done);
    }

    // Keep only one page of editable fields in the DOM. Saving uses the full list.
    function showPage(offset) {
        start = Math.max(0, Math.min(offset, Math.floor((cards.length - 1) / pageSize) * pageSize));
        const end = Math.min(start + pageSize, cards.length);
        document.getElementById("pages").hidden = cards.length <= pageSize;
        document.getElementById("range").textContent = (start + 1) + "–" + end + " of " + cards.length;
        earlier.disabled = start === 0;
        later.disabled = end === cards.length;
        entries.replaceChildren();
        visibleRows.clear();
        for (const card of cards.slice(start, end)) {
            const row = document.getElementById("entry").content.firstElementChild.cloneNode(true);
            for (const field of row.querySelectorAll("[name]")) {
                field.value = card.entry[field.name];
                field.addEventListener("input", () => { card.entry[field.name] = field.value; });
            }
            row.querySelector(".remove").addEventListener("click", () => {
                cards.splice(cards.indexOf(card), 1);
                if (!cards.length) return showPaste();
                showPage(start);
                updateActions();
                if (generate.hidden) report("Your cards are ready to study.");
            });
            visibleRows.set(card, row);
            refreshRow(card);
            entries.append(row);
        }
        entries.scrollTop = 0;
    }
    earlier.addEventListener("click", () => showPage(start - pageSize));
    later.addEventListener("click", () => showPage(start + pageSize));

    form.addEventListener("submit", async event => {
        event.preventDefault();
        const analyze = form.querySelector("button");
        if (analyze.disabled) return;
        analyze.disabled = paste.readOnly = true;
        report("Analyzing words and meanings…");
        try {
            cards = (await analyzePaste()).map(entry => ({ entry }));
            analyzed.clear();
            form.hidden = true;
            review.hidden = false;
            showPage(0);
            updateActions();
            report("");
            generate.focus({ preventScroll: true });
        } catch (error) {
            report(error.message, true);
        } finally {
            analyze.disabled = paste.readOnly = false;
        }
    });

    review.addEventListener("submit", async event => {
        event.preventDefault();
        if (generate.disabled || generate.hidden) return;
        const pending = cards.filter(card => !card.done);
        let completed = 0;
        generate.disabled = edit.disabled = true;
        showPage(start);
        function progress() {
            report(completed + " of " + pending.length + " processed. Keep this page open while AI creates your cards.");
        }
        progress();
        await runQueue(pending, async card => {
            card.error = false;
            card.message = "Generating…";
            refreshRow(card);
            try {
                const { saved } = await requestJSON("/api/flashcards/import", card.entry);
                card.message = saved ? "Saved" : "Already in imported words";
                card.done = true;
                if (saved) {
                    for (const id of ["imported-count", "total-count"]) {
                        const count = document.getElementById(id);
                        count.textContent = Number(count.textContent) + 1;
                    }
                }
            } catch (error) {
                card.error = true;
                card.message = error.message;
            }
            completed++;
            refreshRow(card);
            progress();
        });
        generate.disabled = edit.disabled = false;
        const failed = pending.filter(card => card.error);
        updateActions();
        if (failed.length) {
            showPage(Math.floor(cards.indexOf(failed[0]) / pageSize) * pageSize);
            report("Check the highlighted errors and retry. Saved cards will be skipped.", true);
            generate.textContent = "Retry " + failed.length + (failed.length === 1 ? " card" : " cards");
            entries.querySelector("fieldset:not(.done) input").focus();
        } else {
            showPage(0);
            report("Your cards are ready to study.");
            study.focus({ preventScroll: true });
        }
    });
}

const importForm = document.getElementById("analyze");
if (importForm) setupImport(importForm);
