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

function setupImport(form) {
    const paste = document.getElementById("paste");
    const review = document.getElementById("review");
    const entries = document.getElementById("entries");
    const edit = document.getElementById("edit");
    const generate = document.getElementById("generate");
    const study = document.getElementById("study");
    const status = document.getElementById("status");

    function report(message, error = false) {
        status.textContent = message;
        status.classList.toggle("error", error);
    }

    function updateActions() {
        const count = entries.querySelectorAll("fieldset:not(.done)").length;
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

    form.addEventListener("submit", async event => {
        event.preventDefault();
        const analyze = form.querySelector("button");
        if (analyze.disabled) return;
        analyze.disabled = paste.readOnly = true;
        report("Analyzing words and meanings…");
        try {
            const result = await requestJSON("/api/flashcards/analyze", { text: paste.value });
            entries.replaceChildren();
            for (const entry of result.entries) {
                const row = document.getElementById("entry").content.firstElementChild.cloneNode(true);
                for (const field of row.querySelectorAll("[name]")) field.value = entry[field.name];
                row.querySelector(".remove").addEventListener("click", () => {
                    row.remove();
                    if (!entries.childElementCount) showPaste();
                    else {
                        updateActions();
                        if (generate.hidden) report("Your cards are ready to study.");
                    }
                });
                entries.append(row);
            }
            form.hidden = true;
            review.hidden = false;
            entries.scrollTop = 0;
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
        const pending = [...entries.querySelectorAll("fieldset:not(.done)")];
        const total = pending.length;
        let completed = 0;
        let failed = 0;
        generate.disabled = edit.disabled = true;
        for (const row of pending) row.disabled = true;
        function progress() {
            report(completed + " of " + total + " processed. Keep this page open while AI creates your cards.");
        }
        async function generateNext() {
            while (pending.length) {
                const row = pending.shift();
                const state = row.querySelector("[role=status]");
                state.textContent = "Generating…";
                state.classList.remove("error");
                const entry = Object.fromEntries([...row.querySelectorAll("[name]")].map(field => [field.name, field.value]));
                try {
                    const { saved } = await requestJSON("/api/flashcards/import", entry);
                    state.textContent = saved ? "Saved" : "Already in imported words";
                    row.classList.add("done");
                    if (saved) {
                        for (const id of ["imported-count", "total-count"]) {
                            const count = document.getElementById(id);
                            count.textContent = Number(count.textContent) + 1;
                        }
                    }
                } catch (error) {
                    failed++;
                    state.textContent = error.message;
                    state.classList.add("error");
                }
                completed++;
                progress();
            }
        }
        progress();
        // Only submit unfinished rows on retry. Bound simultaneous AI requests.
        await Promise.all([generateNext(), generateNext(), generateNext()]);
        generate.disabled = edit.disabled = false;
        for (const row of entries.querySelectorAll("fieldset:not(.done)")) row.disabled = false;
        updateActions();
        if (failed) {
            report("Check the highlighted errors and retry. Saved cards will be skipped.", true);
            generate.textContent = "Retry " + failed + (failed === 1 ? " card" : " cards");
            entries.querySelector("fieldset:not(.done) input").focus();
        } else {
            report("Your cards are ready to study.");
            study.focus({ preventScroll: true });
        }
    });
}

const importForm = document.getElementById("analyze");
if (importForm) setupImport(importForm);
