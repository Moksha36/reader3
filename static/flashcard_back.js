// Flashcard backs can also be opened on demand in the reader.
document.addEventListener("click", async event => {
    const button = event.target.closest(".card-back-content :is(.add-definition, .add-association)");
    if (!button || button.disabled) return;
    const visual = button.classList.contains("add-association");
    const endpoint = visual ? "visual-association" : "dictionary";
    button.disabled = true;
    button.textContent = "Generating…";
    try {
        const response = await fetch(`/api/vocabulary/${button.dataset.id}/${endpoint}`, { method: "POST" });
        const result = await response.json();
        if (!response.ok) throw new Error(result.detail);
        if (visual) {
            if (!result.visual_association || !result.association_why) throw new Error("Incomplete association.");
            const block = button.closest(".visual-association");
            block.querySelector(".association-scene").textContent = result.visual_association;
            block.querySelector(".association-why span").textContent = result.association_why;
            block.querySelector(".association-why").hidden = false;
            button.closest(".association-action").remove();
        } else {
            if (!result.dictionary_meaning) throw new Error("Missing definition.");
            button.replaceWith(result.dictionary_meaning);
        }
    } catch (error) {
        button.disabled = false;
        button.textContent = visual ? "Retry visual association" : "Retry definition";
        button.title = error.message || "Could not generate this section.";
    }
});
