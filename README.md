# Reader 3

Reader 3 is a local reading app for EPUBs and PDFs. If a word trips you up in a novel, you can save it with the sentence it came from and quiz yourself later. If a textbook explanation doesn't click, you can ask a question about that passage and keep the answer for your next study session.

![Reader 3 library](reader3.png)

## Run it locally

You'll need [uv](https://docs.astral.sh/uv/) and PostgreSQL. With PostgreSQL running, create the database once.

```sh
createdb reader3
```

If you want AI explanations and notes, add `OPENAI_API_KEY=your_key_here` to a `.env` file in the project folder. Start the reader from that folder.

```sh
uv run server.py
```

## Read and study

Open the [local library](http://127.0.0.1:8123/), click **Add Books**, and upload an EPUB or PDF. Click the book title to start reading. Scroll through a PDF or use the left and right arrow keys to move through an EPUB.

- **Bookmark your spot.** Select a line and click **Bookmark**. Each book keeps one bookmark in your browser. Bookmark a new line to replace it, or click **Bookmark** with nothing selected to jump back.
- **Practice vocabulary.** Select a word or phrase and click **New Words**. Open **Flashcards** to quiz yourself, flip a card, and mark it **Again** or **Remembered**. Use **Export CSV** if you want a copy of your vocabulary.
- **Save a concept.** Highlight a definition or passage and click **Save Concept**. Open **Concept Review** to find saved passages from all your books and jump back to the source.
- **Ask about a passage.** Highlight it and click **AI Note**. Type a question or leave it blank for a general explanation. Click **Review** on the finished note to keep the answer alongside your saved concepts.
