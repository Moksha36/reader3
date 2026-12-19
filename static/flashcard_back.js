// Flashcard backs can also be opened on demand in the reader.
document.addEventListener("click", async event => {
    const button = event.target.closest(".card-back-content .add-definition");
    if (!button || button.disabled) return;
    button.disabled = true;
    button.textContent = "Generating…";
    try {
        const response = await fetch(`/api/vocabulary/${button.dataset.id}/dictionary`, { method: "POST" });
        const result = await response.json();
        if (!response.ok || !result.dictionary_meaning) throw new Error(result.detail);
        button.replaceWith(result.dictionary_meaning);
    } catch (error) {
        button.disabled = false;
        button.textContent = "Retry definition";
        button.title = error.message || "Could not generate a definition.";
    }
});
